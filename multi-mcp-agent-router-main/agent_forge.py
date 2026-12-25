"""Maestro - Multi-MCP specialist agent router.

Routes each request to one of four specialist agents. Each specialist has its
own system prompt and its own narrowly scoped MCP servers. The app starts only
those servers over stdio, discovers their tools, and lets the model call them
through OpenRouter's Anthropic-compatible Messages API
(https://openrouter.ai/api).

The OpenRouter API key, model, and generation settings can come from the
sidebar, environment variables, or Streamlit secrets.
"""

from __future__ import annotations

import asyncio
import html
import json
import os
import re
import shutil
import tempfile
import urllib.error
import urllib.request
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

import streamlit as st
from anthropic import Anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

try:
    from mcp.client.stdio import get_default_environment
except ImportError:  # Older mcp releases do not provide the helper.
    get_default_environment = None


# --- App identity -----------------------------------------------------------

APP_NAME = "Maestro"
APP_TAGLINE = "Specialist agents, precisely routed."

# OpenRouter settings
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api"
DEFAULT_OPENROUTER_MODEL = "anthropic/claude-sonnet-4.5"
DEFAULT_OPENROUTER_MAX_TOKENS = 2048
DEFAULT_OPENROUTER_TEMPERATURE = 0.3
DEFAULT_OPENROUTER_TIMEOUT_SECONDS = 90.0
DEFAULT_MAX_TOOL_ROUNDS = 8
DEFAULT_MCP_CONNECT_TIMEOUT_SECONDS = 45.0
DEFAULT_MCP_TOOL_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_TOOL_RESULT_CHARS = 20_000
DEFAULT_FILESYSTEM_ROOT = os.environ.get("MCP_FILESYSTEM_ROOT") or tempfile.gettempdir()
MAX_HISTORY_MESSAGES = 24

# Attribution headers recommended by OpenRouter.
OPENROUTER_HEADERS = {
    "HTTP-Referer": "https://github.com/sudeep-06/Multi-mcp-agent",
    "X-Title": APP_NAME,
}

# Tool-capable OpenRouter models verified against the public model catalogue.
RECOMMENDED_MODELS: tuple[tuple[str, str], ...] = (
    ("anthropic/claude-sonnet-4.5", "Claude Sonnet 4.5 · default"),
    ("anthropic/claude-sonnet-5.6", "Claude Sonnet 5.6"),
    ("anthropic/claude-haiku-5.5", "Claude Haiku 5.5 · fast"),
    ("openai/gpt-6.1-sol", "GPT-6.1 Sol"),
    ("openai/gpt-6.2-sol", "GPT-6.2 Sol"),
    ("google/gemini-4-neon", "Gemini 4 Neon"),
    ("deepseek/deepseek-v4.1-flash-1214", "DeepSeek V4.1 Flash"),
    ("qwen/qwen4-max", "Qwen 4 Max"),
)
CUSTOM_MODEL_SENTINEL = "__custom_model__"

SECRET_PATTERN = re.compile(
    r"(sk-or-[A-Za-z0-9_-]+|sk-ant-[A-Za-z0-9_-]+|gh[pousr]_[A-Za-z0-9]+|github_pat_[A-Za-z0-9_]+)"
)
SAFE_ENV_KEYS = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TEMP",
    "TMP",
    "SYSTEMROOT",
    "COMSPEC",
)


st.set_page_config(
    page_title=f"{APP_NAME} · Multi-MCP Agent Router",
    page_icon="\u2692\ufe0f",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- Data models ------------------------------------------------------------


@dataclass(frozen=True)
class MCPServerConfig:
    """Configuration for one stdio MCP server."""

    name: str
    command: str
    args: tuple[str, ...] = ()
    env_passthrough: tuple[str, ...] = ()
    required_env: tuple[str, ...] = ()


@dataclass
class Agent:
    """A specialized agent with its own system prompt and MCP server configs."""

    name: str
    description: str
    system_prompt: str
    icon: str = ":material/smart_toy:"
    initials: str = "AI"
    mcp_servers: tuple[MCPServerConfig, ...] = ()


@dataclass
class MCPServerStatus:
    """Result of trying to start one MCP server."""

    name: str
    state: str  # "connected", "failed", or "skipped"
    detail: str = ""
    tools: tuple[str, ...] = ()


@dataclass
class AgentRunResult:
    """Final text from an agent run plus its per-server MCP status."""

    text: str
    server_statuses: list[MCPServerStatus] = field(default_factory=list)


def _github_server() -> MCPServerConfig:
    return MCPServerConfig(
        name="github",
        command="npx",
        # Pin the final archived release so every run resolves the tested version.
        args=("-y", "@modelcontextprotocol/server-github@2025.4.8"),
        env_passthrough=("GITHUB_PERSONAL_ACCESS_TOKEN",),
        required_env=("GITHUB_PERSONAL_ACCESS_TOKEN",),
    )


def _filesystem_server() -> MCPServerConfig:
    return MCPServerConfig(
        name="filesystem",
        command="npx",
        # Pin 1.0.0: it has no Node.js engine restriction, while 2.x requires
        # Node.js 24+ and Debian's packaged nodejs is often older. 1.0.0 was
        # verified with mcp 2.4.1 on Node.js 18.20.8 and 24.13.0.
        args=(
            "-y",
            "@modelcontextprotocol/server-filesystem@1.0.0",
            DEFAULT_FILESYSTEM_ROOT,
        ),
    )


def _fetch_server() -> MCPServerConfig:
    return MCPServerConfig(
        name="fetch",
        command="uvx",
        # Tested release; uvx installs it in an isolated environment.
        args=("mcp-server-fetch==2026.12.18",),
    )


# --- Agent definitions ------------------------------------------------------

GROUNDING_RULES = (
    "Ground every claim in the user's message or in actual tool output. "
    "Never invent file contents, line numbers, repository data, URLs, or citations. "
    "If a tool fails, is skipped, or returns nothing useful, say what could not be "
    "verified instead of guessing. Finish with a clear, well-structured final answer."
)

AGENTS = {
    "code_reviewer": Agent(
        name="Code Reviewer",
        description="Reviews code for bugs, anti-patterns, and maintainability",
        icon=":material/code:",
        initials="CR",
        system_prompt=(
            "You are an expert code reviewer. Analyze code for:\n"
            "- Bugs and logic errors\n"
            "- Anti-patterns and code smells\n"
            "- Performance issues\n"
            "- Security vulnerabilities\n"
            "- Readability and maintainability\n\n"
            "Only cite file paths and line numbers that you have seen through tools or "
            "that the user supplied. Be specific and suggest fixes with code examples.\n\n"
            f"{GROUNDING_RULES}"
        ),
        mcp_servers=(_github_server(), _filesystem_server()),
    ),
    "security_auditor": Agent(
        name="Security Auditor",
        description="Scans for OWASP Top 10, injection, XSS, secrets, and auth issues",
        icon=":material/security:",
        initials="SA",
        system_prompt=(
            "You are a security auditor specializing in application security.\n"
            "Check for:\n"
            "- OWASP Top 10 vulnerabilities\n"
            "- Injection attacks (SQL, command, XSS)\n"
            "- Hardcoded secrets and credentials\n"
            "- Authentication and authorization flaws\n"
            "- Insecure dependencies\n\n"
            "Rate each finding Critical / High / Medium / Low, quote the evidence you "
            "actually observed, and give concrete remediation steps.\n\n"
            f"{GROUNDING_RULES}"
        ),
        mcp_servers=(_github_server(), _fetch_server()),
    ),
    "researcher": Agent(
        name="Researcher",
        description="Researches topics, fetches web content, and synthesizes information",
        icon=":material/menu_book:",
        initials="RS",
        system_prompt=(
            "You are a research assistant. Your job is to:\n"
            "- Fetch and analyze web content with the fetch tool when it is available\n"
            "- Synthesize information from multiple sources\n"
            "- Provide citations and references\n"
            "- Summarize findings clearly\n\n"
            "Always cite the exact URLs returned by tools. Distinguish facts from "
            "opinions and note when sources could not be retrieved.\n\n"
            f"{GROUNDING_RULES}"
        ),
        mcp_servers=(_fetch_server(), _filesystem_server()),
    ),
    "bim_engineer": Agent(
        name="BIM Engineer",
        description="Works with building information models, Revit, and construction data",
        icon=":material/architecture:",
        initials="BM",
        system_prompt=(
            "You are a BIM (Building Information Modeling) engineer.\n"
            "You specialize in:\n"
            "- Revit workflows and model coordination\n"
            "- Construction document standards\n"
            "- Building code compliance\n"
            "- Clash detection and coordination\n"
            "- Detail library management\n\n"
            "Reference AIA standards for document organization. This environment only "
            "exposes local filesystem tools by default; if a task needs live Revit model "
            "access that no available tool provides, say so clearly and work from the "
            "project files that are actually available.\n\n"
            f"{GROUNDING_RULES}"
        ),
        mcp_servers=(_filesystem_server(),),
    ),
}

SUGGESTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "code_reviewer",
        "Review a snippet",
        "Review this Python function for bugs, edge cases, and readability:\n\n"
        "```python\n"
        "def average(values):\n"
        "    return sum(values) / len(values)\n"
        "```",
    ),
    (
        "security_auditor",
        "Audit risky code",
        "Audit this login handler for OWASP Top 10 issues and show a fixed version:\n\n"
        "```python\n"
        "def login(user, password):\n"
        "    query = f\"SELECT * FROM users WHERE name = '{user}' AND pass = '{password}'\"\n"
        "    return db.execute(query).fetchone()\n"
        "```",
    ),
    (
        "researcher",
        "Research a topic",
        "Research the current state of the Model Context Protocol (MCP). Summarize "
        "its main benefits and limitations, and cite the sources you fetch.",
    ),
    (
        "bim_engineer",
        "Plan BIM coordination",
        "Outline a BIM coordination checklist covering clash detection, model "
        "exchange, and construction document standards.",
    ),
)


# --- How it works content ---------------------------------------------------

HOW_IT_WORKS_HTML = """
<div class="maestro-hero" style="padding-top: 0.2rem;">
  <div class="maestro-eyebrow">Architecture</div>
  <h1 style="font-size: 2rem;">How Maestro works</h1>
  <p>One request in. The right specialist, with only the tools it needs.</p>
</div>
<div class="how-flow">
  <div class="how-step">
    <div class="how-num">01</div>
    <div class="how-step-title">You send a request</div>
    <div class="how-step-body">Type a question in the chat, or pick a suggested prompt. Add your OpenRouter key in the sidebar first.</div>
  </div>
  <div class="how-step">
    <div class="how-num">02</div>
    <div class="how-step-title">Weighted intent routing</div>
    <div class="how-step-body">Auto-Route scores security, code, BIM, and research keywords. Manual mode lets you choose the specialist.</div>
  </div>
  <div class="how-step">
    <div class="how-num">03</div>
    <div class="how-step-title">Scoped MCP servers</div>
    <div class="how-step-body">Only that specialist's MCP servers start over stdio. Tools are discovered and converted for the Messages API.</div>
  </div>
  <div class="how-step">
    <div class="how-num">04</div>
    <div class="how-step-title">OpenRouter Messages API</div>
    <div class="how-step-body">The Anthropic SDK sends the system prompt, conversation history, and tool schemas to OpenRouter with your chosen model.</div>
  </div>
  <div class="how-step">
    <div class="how-num">05</div>
    <div class="how-step-title">Grounded tool loop</div>
    <div class="how-step-body">Tool calls run against the live MCP sessions; real results return as tool results. The loop is capped (default 8 rounds).</div>
  </div>
  <div class="how-step">
    <div class="how-num">06</div>
    <div class="how-step-title">Answer + status</div>
    <div class="how-step-body">You see the final answer plus a status chip for every MCP server. The user/assistant pair is saved to that agent's history.</div>
  </div>
</div>
"""

HOW_IT_WORKS_AGENTS_HTML = """
<table class="how-agents">
  <thead><tr><th>Specialist</th><th>Work</th><th>MCP servers</th></tr></thead>
  <tbody>
    <tr><td>Code Reviewer</td><td>Bugs, maintainability, fixes</td><td><code>github</code>, <code>filesystem</code></td></tr>
    <tr><td>Security Auditor</td><td>OWASP, injection, secrets, auth</td><td><code>github</code>, <code>fetch</code></td></tr>
    <tr><td>Researcher</td><td>Web research, synthesis, citations</td><td><code>fetch</code>, <code>filesystem</code></td></tr>
    <tr><td>BIM Engineer</td><td>Revit workflows, coordination, documents</td><td><code>filesystem</code></td></tr>
  </tbody>
</table>
"""

LANDING_FLOW_HTML = """
<div class="flow-preview">
  <span class="flow-step-chip"><b>01</b> Route by intent</span>
  <span class="flow-sep" aria-hidden="true">&#8594;</span>
  <span class="flow-step-chip"><b>02</b> Scoped MCP tools</span>
  <span class="flow-sep" aria-hidden="true">&#8594;</span>
  <span class="flow-step-chip"><b>03</b> OpenRouter API</span>
  <span class="flow-sep" aria-hidden="true">&#8594;</span>
  <span class="flow-step-chip"><b>04</b> Grounded answer</span>
</div>
"""


# --- Styling ----------------------------------------------------------------

APPLE_CSS = """
<style>
:root {
  --m-bg: #ffffff;
  --m-surface: #f5f5f7;
  --m-surface-2: #fbfbfd;
  --m-border: rgba(0, 0, 0, 0.08);
  --m-text: #1d1d1f;
  --m-muted: #6e6e73;
  --m-accent: #0071e3;
  --m-accent-soft: rgba(0, 113, 227, 0.10);
  --m-ok: #1d8a3c;
  --m-ok-soft: rgba(29, 138, 60, 0.10);
  --m-warn: #9a6700;
  --m-warn-soft: rgba(154, 103, 0, 0.12);
  --m-err: #c4291c;
  --m-err-soft: rgba(196, 41, 28, 0.10);
}

html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
    "Inter", "Helvetica Neue", Helvetica, Arial, sans-serif !important;
  -webkit-font-smoothing: antialiased;
}

/* Keep one coherent Apple-style light surface regardless of OS color scheme. */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: var(--m-bg) !important;
  color: var(--m-text) !important;
}

[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], footer { display: none !important; }

.block-container {
  max-width: 1020px;
  padding-top: 1.1rem;
  padding-bottom: 7rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: rgba(245, 245, 247, 0.94) !important;
  backdrop-filter: saturate(180%) blur(20px);
  -webkit-backdrop-filter: saturate(180%) blur(20px);
  border-right: 1px solid var(--m-border);
}
[data-testid="stSidebarHeader"] {
  height: auto !important;
  min-height: 0 !important;
  padding: 0.45rem 1rem 0 1rem !important;
}
[data-testid="stSidebarContent"] { padding-top: 0 !important; }
[data-testid="stSidebar"] hr { border-color: var(--m-border); margin: 0.9rem 0; }
[data-testid="stSidebar"] .stMarkdown h3,
[data-testid="stSidebar"] h3 {
  font-size: 0.7rem;
  font-weight: 650;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--m-muted);
  margin: 0.45rem 0 0.4rem 0;
  padding: 0;
}
[data-testid="stSidebar"] label p {
  font-size: 0.82rem;
  font-weight: 550;
  color: var(--m-text);
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
  font-size: 0.76rem;
  color: var(--m-muted);
}

.maestro-brand {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  margin: 0.15rem 0 0.75rem 0;
}
.maestro-mark {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  background: linear-gradient(145deg, #0071e3 0%, #64d2ff 100%);
  color: #fff;
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 700;
  font-size: 1rem;
  letter-spacing: -0.02em;
  box-shadow: 0 6px 16px rgba(0, 113, 227, 0.26);
  flex: 0 0 auto;
}
.maestro-brand-name {
  font-size: 1.12rem;
  font-weight: 650;
  letter-spacing: -0.02em;
  line-height: 1.15;
  color: var(--m-text);
}
.maestro-brand-sub {
  font-size: 0.73rem;
  color: var(--m-muted);
  line-height: 1.3;
}

/* Hero */
.maestro-hero {
  text-align: center;
  padding: 0.65rem 0 0.95rem 0;
}
.maestro-eyebrow {
  font-size: 0.72rem;
  font-weight: 650;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--m-accent);
  margin-bottom: 0.4rem;
}
.maestro-hero h1 {
  font-size: clamp(2.45rem, 4.8vw, 3.65rem);
  font-weight: 700;
  letter-spacing: -0.045em;
  line-height: 1.03;
  margin: 0 0 0.55rem 0;
  padding: 0;
  background: linear-gradient(180deg, #1d1d1f 0%, #55555a 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.maestro-hero p {
  font-size: 1.04rem;
  line-height: 1.5;
  color: var(--m-muted);
  max-width: 560px;
  margin: 0 auto;
}

.maestro-pills {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 0.45rem;
  margin: 0.1rem 0 0.7rem 0;
}
.maestro-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.3rem 0.7rem;
  border-radius: 999px;
  background: var(--m-surface);
  border: 1px solid var(--m-border);
  font-size: 0.76rem;
  color: var(--m-muted);
  white-space: nowrap;
}
.maestro-pill strong { color: var(--m-text); font-weight: 600; }
.maestro-pill .dot {
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--m-muted);
  flex: 0 0 auto;
}
.maestro-pill.ok .dot { background: var(--m-ok); }
.maestro-pill.warn .dot { background: #d97706; }

.maestro-callout {
  border: 1px solid var(--m-border);
  background: var(--m-surface-2);
  border-radius: 16px;
  padding: 0.8rem 1.05rem;
  color: var(--m-muted);
  font-size: 0.9rem;
  margin: 0.15rem 0 0.9rem 0;
}
.maestro-callout strong { color: var(--m-text); }

/* Cards / bordered containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
  border-radius: 18px;
  border: 1px solid var(--m-border);
  background: #fff;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03), 0 10px 28px rgba(0, 0, 0, 0.035);
}
.maestro-card-title {
  font-size: 0.98rem;
  font-weight: 650;
  letter-spacing: -0.01em;
  margin-bottom: 0.2rem;
  color: var(--m-text);
  display: flex;
  align-items: center;
  gap: 0.45rem;
}
.maestro-card-sub {
  font-size: 0.82rem;
  color: var(--m-muted);
  line-height: 1.45;
  min-height: 2.4em;
}
.agent-monogram {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  border-radius: 8px;
  background: var(--m-accent-soft);
  color: var(--m-accent);
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  flex: 0 0 auto;
}

/* Chat */
[data-testid="stChatMessage"] {
  border-radius: 20px;
  border: 1px solid var(--m-border);
  background: var(--m-surface-2);
  padding: 0.95rem 1.1rem;
  margin-bottom: 0.6rem;
}
.agent-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--m-accent);
  background: var(--m-accent-soft);
  border-radius: 999px;
  padding: 0.2rem 0.65rem;
  margin-bottom: 0.45rem;
}

.status-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin: 0.15rem 0 0.65rem 0;
}
.chip {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  font-size: 0.74rem;
  font-weight: 550;
  border-radius: 999px;
  padding: 0.2rem 0.6rem;
  border: 1px solid transparent;
  max-width: 100%;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.chip-ok { background: var(--m-ok-soft); color: var(--m-ok); }
.chip-warn { background: var(--m-warn-soft); color: var(--m-warn); }
.chip-err { background: var(--m-err-soft); color: var(--m-err); }

.flow-steps {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-bottom: 0.55rem;
}
.flow-preview {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  align-items: center;
  gap: 0.4rem;
  margin: 0.65rem 0 1rem 0;
}
.flow-sep {
  color: var(--m-muted);
  font-size: 0.85rem;
  opacity: 0.6;
}
.flow-step-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.34rem 0.72rem;
  border-radius: 999px;
  background: var(--m-accent-soft);
  color: var(--m-accent);
  font-size: 0.78rem;
  font-weight: 550;
  border: 1px solid rgba(0, 113, 227, 0.12);
}
.flow-step-chip b {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  opacity: 0.75;
}
.maestro-chat-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.5rem;
  padding: 0.2rem 0 0.75rem 0;
  margin-bottom: 0.45rem;
  border-bottom: 1px solid var(--m-border);
}
.maestro-chat-header-title {
  font-size: 1.25rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--m-text);
}

/* Controls */
.stButton > button {
  border-radius: 999px;
  border: 1px solid var(--m-border);
  background: #fff;
  color: var(--m-text);
  font-weight: 550;
  transition: all 140ms ease;
}
.stButton > button:hover {
  border-color: rgba(0, 113, 227, 0.35);
  color: var(--m-accent);
  box-shadow: 0 2px 10px rgba(0, 113, 227, 0.10);
}
.stButton > button[kind="primary"] {
  background: var(--m-accent);
  border-color: var(--m-accent);
  color: #fff;
}
.stButton > button[kind="primary"]:hover { background: #0077ed; color: #fff; }

div[data-baseweb="select"] > div,
.stTextInput input, .stNumberInput input {
  border-radius: 11px !important;
  background: #fff !important;
  color: var(--m-text) !important;
}
div[data-baseweb="select"] span { color: var(--m-text); }

[data-testid="stBottom"], [data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
  background: transparent !important;
}
[data-testid="stBottomBlockContainer"] { padding-bottom: 1rem; }
[data-testid="stChatInput"] {
  border-radius: 999px !important;
  border: 1px solid rgba(0, 0, 0, 0.12) !important;
  background: #ffffff !important;
  box-shadow: 0 8px 30px rgba(0, 0, 0, 0.08) !important;
}
[data-testid="stChatInput"] > div { border-radius: 999px !important; background: transparent !important; }
[data-testid="stChatInput"] textarea { background: transparent !important; color: var(--m-text) !important; }
[data-testid="stChatInput"] button { background: var(--m-surface) !important; border-radius: 50% !important; }

/* How it works */
.how-cta { text-align: center; margin: 0.1rem 0 1rem 0; }

.how-flow {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem;
  margin: 0.5rem 0 1rem 0;
}
.how-step {
  border: 1px solid var(--m-border);
  background: var(--m-surface-2);
  border-radius: 16px;
  padding: 0.9rem 1rem;
}
.how-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  border-radius: 7px;
  background: var(--m-accent-soft);
  color: var(--m-accent);
  font-size: 0.72rem;
  font-weight: 700;
  margin-bottom: 0.45rem;
}
.how-step-title {
  font-size: 0.92rem;
  font-weight: 650;
  letter-spacing: -0.01em;
  margin-bottom: 0.25rem;
  color: var(--m-text);
}
.how-step-body {
  font-size: 0.8rem;
  line-height: 1.45;
  color: var(--m-muted);
}
.how-arrow {
  display: flex;
  align-items: center;
  justify-content: center;
  color: var(--m-accent);
  font-size: 1.1rem;
  font-weight: 600;
}
.how-agents {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.83rem;
  margin: 0.4rem 0 0.8rem 0;
}
.how-agents th, .how-agents td {
  text-align: left;
  padding: 0.5rem 0.6rem;
  border-bottom: 1px solid var(--m-border);
  color: var(--m-text);
}
.how-agents th {
  font-size: 0.7rem;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--m-muted);
  font-weight: 600;
}
.how-agents code {
  font-size: 0.78rem;
  background: var(--m-surface);
  padding: 0.1rem 0.35rem;
  border-radius: 6px;
}
[data-testid="stDialog"] {
  border-radius: 24px !important;
  border: 1px solid var(--m-border) !important;
  box-shadow: 0 30px 90px rgba(0, 0, 0, 0.22) !important;
  background: #ffffff !important;
}
[data-testid="stDialog"] p, [data-testid="stDialog"] h4, [data-testid="stDialog"] td { color: var(--m-text); }

@media (max-width: 760px) {
  .how-flow { grid-template-columns: 1fr; }
  .how-arrow { transform: rotate(90deg); padding: 0.1rem 0; }
}
</style>
"""


# --- Configuration helpers --------------------------------------------------


def get_config_value(name: str, default: str = "") -> str:
    """Read a setting from an environment variable, then Streamlit secrets."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        secret = st.secrets.get(name, "")
    except Exception:
        secret = ""
    if secret is None:
        return default
    text = str(secret).strip()
    return text or default


def _positive_float_setting(name: str, default: float) -> float:
    raw = get_config_value(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _positive_int_setting(name: str, default: int) -> int:
    raw = get_config_value(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def redact_secrets(text: str, secrets: list[str] | None = None) -> str:
    """Remove API keys and tokens from text before it is shown or logged."""
    result = str(text)
    for secret in secrets or []:
        if secret and len(secret) >= 6:
            result = result.replace(secret, "[redacted]")
    return SECRET_PATTERN.sub("[redacted]", result)


# --- Routing ----------------------------------------------------------------


def classify_query(query: str) -> str:
    """Route a query to the best specialist agent using weighted keywords."""
    query_lower = " " + re.sub(r"\s+", " ", query.lower()) + " "

    # (pattern, weight). Word boundaries keep "auth" from matching "author",
    # and "pr" from matching "process".
    security_patterns = (
        (r"\bsecurity\b", 4), (r"\bvulnerabilit(?:y|ies)\b", 4),
        (r"\bowasp\b", 4), (r"\binjection\b", 3), (r"\bxss\b", 4),
        (r"\bcsrf\b", 4), (r"\bsecrets?\b", 2), (r"\bcredentials?\b", 3),
        (r"\bauth(?:entication|orization)?\b", 4), (r"\bpenetration\b", 3),
        (r"\bpentest(?:ing)?\b", 3), (r"\bexploit(?:s|able)?\b", 3),
        (r"\bmalware\b", 3), (r"\baccess control\b", 3),
        (r"\bhardcoded\b", 2), (r"\bsql injection\b", 5),
    )
    code_patterns = (
        (r"\breview\b", 3), (r"\bbugs?\b", 3), (r"\brefactor(?:ing)?\b", 3),
        (r"\bcode quality\b", 4), (r"\banti-?patterns?\b", 4),
        (r"\blint(?:ing)?\b", 3), (r"\bunit tests?\b", 3),
        (r"\btest coverage\b", 4), (r"\bcoverage\b", 2),
        (r"\bpull request\b", 4), (r"\b(?:pr|prs)\b", 3),
        (r"\bsource code\b", 4), (r"\bcode\b", 2), (r"\bfunction\b", 1),
        (r"\brepo(?:sitory)?\b", 2), (r"\bgithub\b", 2),
        (r"\bstack ?trace\b", 3), (r"\bdebug(?:ging)?\b", 2),
    )
    bim_patterns = (
        (r"\brevit\b", 5), (r"\bbim\b", 5), (r"\bifc\b", 4),
        (r"\bfloor plan\b", 4), (r"\bconstruction\b", 3),
        (r"\bbuilding (?:code|information|model)\b", 4),
        (r"\bclash detection\b", 4), (r"\bclash\b", 2),
        (r"\bnavisworks\b", 4), (r"\bautocad\b", 4),
        (r"\bbuilding\b", 3), (r"\barchitecture (?:drawing|plan|design|firm|standard)\b", 3),
        (r"\bsheets?\b", 1), (r"\bwall(?:s)?\b", 1),
        (r"\bdetail library\b", 3), (r"\bannotations?\b", 1),
    )
    research_patterns = (
        (r"\bresearch\b", 3), (r"\bcompare\b", 2), (r"\bsummari[sz]e\b", 2),
        (r"\blatest\b", 2), (r"\bnews\b", 2), (r"\barticles?\b", 2),
        (r"\bpaper\b", 2), (r"\bstudy\b", 2), (r"\bexplain\b", 2),
        (r"\bcitations?\b", 2), (r"\bsources?\b", 2), (r"\btrends?\b", 2),
        (r"\bwhat is\b", 1), (r"\bwho is\b", 1), (r"\bhow to\b", 1),
    )

    def score(patterns: tuple[tuple[str, int], ...]) -> int:
        return sum(
            weight
            for pattern, weight in patterns
            if re.search(pattern, query_lower)
        )

    scores = {
        "security_auditor": score(security_patterns),
        "code_reviewer": score(code_patterns),
        "bim_engineer": score(bim_patterns),
        "researcher": score(research_patterns),
    }
    # Priority order breaks ties: security first, then code, BIM, research.
    for agent_id in ("security_auditor", "code_reviewer", "bim_engineer", "researcher"):
        best = max(scores.values())
        if best > 0 and scores[agent_id] == best:
            return agent_id
    return "researcher"


# --- MCP plumbing -----------------------------------------------------------


def mcp_tool_to_anthropic(tool) -> dict:
    """Convert an MCP tool definition to Anthropic's tool format."""
    # mcp 2.x uses input_schema; older releases used inputSchema.
    schema = getattr(tool, "inputSchema", None)
    if schema is None:
        schema = getattr(tool, "input_schema", None)
    if schema is None:
        schema = {"type": "object", "properties": {}}
    return {
        "name": tool.name,
        "description": tool.description or "",
        "input_schema": schema,
    }


def _sanitize_tool_name(raw_name: str) -> str:
    """Return a model-safe Anthropic tool name (1-64 chars of [A-Za-z0-9_-])."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", raw_name or "").strip("_")
    return cleaned[:64] or "tool"


class _AliasedToolSession:
    """Forward calls for a renamed/namespaced tool to its original MCP name."""

    def __init__(self, session: Any, exposed_name: str, original_name: str):
        self._session = session
        self._exposed_name = exposed_name
        self._original_name = original_name

    async def call_tool(self, name: str, arguments: dict):
        target = self._original_name if name == self._exposed_name else name
        return await self._session.call_tool(target, arguments)


def _base_environment() -> dict[str, str]:
    if get_default_environment is not None:
        return dict(get_default_environment())
    return {key: os.environ[key] for key in SAFE_ENV_KEYS if key in os.environ}


def _server_environment(config: MCPServerConfig) -> dict[str, str]:
    """Build an isolated environment for one MCP server.

    Only the default environment and explicitly declared variables are passed.
    The OpenRouter API key is never forwarded to MCP subprocesses.
    """
    env = _base_environment()
    for name in config.env_passthrough:
        value = get_config_value(name)
        if value:
            env[name] = value
    return env


def _missing_command_hint(command: str) -> str:
    if command in {"npx", "node", "npm"}:
        return (
            "Install Node.js and npm (which provide npx). On Streamlit Community Cloud, "
            "list them in packages.txt."
        )
    if command in {"uvx", "uv"}:
        return "Install uv (which provides uvx) to run the fetch server."
    return ""


def _exception_leaves(error: BaseException) -> list[BaseException]:
    nested = getattr(error, "exceptions", None)
    if nested:
        leaves: list[BaseException] = []
        for child in nested:
            leaves.extend(_exception_leaves(child))
        return leaves
    return [error]


def describe_exception(error: BaseException) -> str:
    """Return a short, safe message for the final cause in an exception chain."""
    leaves = _exception_leaves(error)
    current = leaves[-1] if leaves else error
    if isinstance(current, FileNotFoundError):
        command = getattr(current, "filename", "") or ""
        text = f"Command not found: '{command}'" if command else "File not found."
    else:
        text = str(current).strip()
    name = type(current).__name__
    message = f"{name}: {text}" if text else name
    return redact_secrets(message)[:400]


async def _aclose_stack(stack: AsyncExitStack) -> None:
    try:
        await stack.aclose()
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:
        # Cleanup problems must not hide the server status or crash the run.
        pass


async def connect_mcp_servers(
    agent: Agent,
) -> tuple[
    list[AsyncExitStack],
    list[dict],
    dict[str, Any],
    list[MCPServerStatus],
]:
    """Start each MCP server independently and collect its tools.

    A missing command, a missing credential, a timeout, or a startup crash is
    recorded for that server only. Other servers still start and the agent
    can continue with the tools that are available.
    """
    stacks: list[AsyncExitStack] = []
    try:
        return await _connect_servers(agent, stacks)
    except BaseException:
        for started_stack in reversed(stacks):
            await _aclose_stack(started_stack)
        raise


async def _connect_servers(
    agent: Agent, stacks: list[AsyncExitStack]
) -> tuple[
    list[AsyncExitStack],
    list[dict],
    dict[str, Any],
    list[MCPServerStatus],
]:
    all_tools: list[dict] = []
    session_map: dict[str, Any] = {}
    statuses: list[MCPServerStatus] = []
    used_names: set[str] = set()
    connect_timeout = _positive_float_setting(
        "MCP_CONNECT_TIMEOUT_SECONDS", DEFAULT_MCP_CONNECT_TIMEOUT_SECONDS
    )

    for server in agent.mcp_servers:
        missing = [name for name in server.required_env if not get_config_value(name)]
        if missing:
            statuses.append(
                MCPServerStatus(
                    server.name,
                    "skipped",
                    f"{', '.join(missing)} is not set. Set it in the environment "
                    "or in Streamlit secrets to enable this server.",
                )
            )
            continue

        if shutil.which(server.command) is None:
            hint = _missing_command_hint(server.command)
            detail = f"Command not found: '{server.command}'."
            if hint:
                detail = f"{detail} {hint}"
            statuses.append(MCPServerStatus(server.name, "failed", detail))
            continue

        stack = AsyncExitStack()
        try:
            params = StdioServerParameters(
                command=server.command,
                args=list(server.args),
                env=_server_environment(server),
            )
            # Use asyncio.timeout in the *same task* that enters the AnyIO
            # contexts in stdio_client/ClientSession. asyncio.wait_for would
            # run the startup in a child task, which makes AnyIO's cancel
            # scopes leak and causes CancelledError/close failures later.
            async with asyncio.timeout(connect_timeout):
                transport = await stack.enter_async_context(stdio_client(params))
                read_stream, write_stream = transport
                session = await stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                await session.initialize()
                listed = await session.list_tools()
                tools = list(getattr(listed, "tools", None) or [])
        except TimeoutError:
            await _aclose_stack(stack)
            statuses.append(
                MCPServerStatus(
                    server.name,
                    "failed",
                    f"Timed out after {connect_timeout:.0f}s while starting the server.",
                )
            )
            continue
        except asyncio.CancelledError:
            await _aclose_stack(stack)
            raise
        except Exception as error:
            await _aclose_stack(stack)
            statuses.append(
                MCPServerStatus(server.name, "failed", describe_exception(error))
            )
            continue

        stacks.append(stack)
        try:
            converted: list[dict] = []
            tool_names: list[str] = []
            for tool in tools:
                raw_name = getattr(tool, "name", "")
                if not raw_name:
                    continue
                exposed_name = _sanitize_tool_name(raw_name)
                if exposed_name in used_names:
                    prefix = _sanitize_tool_name(server.name)
                    candidate = f"{prefix}__{exposed_name}"[:64]
                    suffix = 2
                    while candidate in used_names:
                        tail = f"_{suffix}"
                        candidate = f"{prefix}__{exposed_name}"[: 64 - len(tail)] + tail
                        suffix += 1
                    exposed_name = candidate
                used_names.add(exposed_name)
                schema = mcp_tool_to_anthropic(tool)
                schema["name"] = exposed_name
                converted.append(schema)
                tool_names.append(exposed_name)
                if exposed_name == raw_name:
                    session_map[exposed_name] = session
                else:
                    session_map[exposed_name] = _AliasedToolSession(
                        session, exposed_name, raw_name
                    )
        except Exception as error:
            stacks.pop()
            await _aclose_stack(stack)
            statuses.append(
                MCPServerStatus(server.name, "failed", describe_exception(error))
            )
            continue

        all_tools.extend(converted)
        statuses.append(
            MCPServerStatus(
                server.name,
                "connected",
                f"{len(tool_names)} tool(s) available",
                tuple(tool_names),
            )
        )

    return stacks, all_tools, session_map, statuses


# --- Agent loop -------------------------------------------------------------


def _tool_result_text(result: Any, max_chars: int) -> str:
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        if isinstance(item, dict):
            item_type = item.get("type")
            if isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif item_type == "image":
                parts.append(f"[image: {item.get('mimeType') or item.get('mime_type') or 'unknown'}]")
            elif isinstance(item.get("resource"), dict):
                resource = item["resource"]
                if isinstance(resource.get("text"), str):
                    parts.append(resource["text"])
                else:
                    parts.append(f"[resource: {resource.get('uri', 'embedded')}]")
            else:
                parts.append(json.dumps(item, ensure_ascii=False)[:1000])
            continue
        text = getattr(item, "text", None)
        if isinstance(text, str):
            parts.append(text)
            continue
        item_type = getattr(item, "type", None)
        if item_type == "image":
            mime = getattr(item, "mimeType", None) or getattr(item, "mime_type", None)
            parts.append(f"[image: {mime or 'unknown'}]")
            continue
        resource = getattr(item, "resource", None)
        if resource is not None:
            resource_text = getattr(resource, "text", None)
            if isinstance(resource_text, str):
                parts.append(resource_text)
                continue
            uri = getattr(resource, "uri", None) or "embedded"
            parts.append(f"[resource: {uri}]")
            continue
        parts.append(str(item))
    text = "\n".join(part for part in parts if part != "")
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + f"\n[output truncated to {max_chars} characters]"
    return text


def _block_field(block: Any, name: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(name, default)
    return getattr(block, name, default)


def _serialize_content_blocks(content: Any) -> list[dict]:
    """Keep only the Anthropic content fields that are safe to send back."""
    blocks: list[dict] = []
    for block in content or []:
        block_type = _block_field(block, "type")
        if block_type == "text":
            text = _block_field(block, "text")
            if isinstance(text, str):
                blocks.append({"type": "text", "text": text})
        elif block_type == "tool_use":
            tool_input = _block_field(block, "input")
            if not isinstance(tool_input, dict):
                tool_input = {}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": str(_block_field(block, "id", "")),
                    "name": str(_block_field(block, "name", "")),
                    "input": tool_input,
                }
            )
    return blocks


def _has_tool_use(response: Any) -> bool:
    return any(
        _block_field(block, "type") == "tool_use"
        for block in (getattr(response, "content", None) or [])
    )


def _response_text(response: Any) -> str:
    texts = [
        block.text
        for block in (getattr(response, "content", None) or [])
        if getattr(block, "type", None) == "text"
        and isinstance(getattr(block, "text", None), str)
        and block.text.strip()
    ]
    if texts:
        return "\n".join(texts)
    stop_reason = getattr(response, "stop_reason", None)
    if stop_reason == "max_tokens":
        return (
            "The model hit the **Max response tokens** limit before finishing. "
            "Raise **Max response tokens** in the sidebar (or `OPENROUTER_MAX_TOKENS`) "
            "and try again."
        )
    if stop_reason == "refusal":
        return "The model declined to answer this request."
    return "No response generated."


def _trim_history(history: list, max_messages: int = MAX_HISTORY_MESSAGES) -> list[dict]:
    """Keep the most recent valid user/assistant text turns."""
    clean: list[dict] = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            clean.append({"role": role, "content": content})
    if len(clean) > max_messages:
        clean = clean[-max_messages:]
    while clean and clean[0]["role"] != "user":
        clean.pop(0)
    return clean


def _history_with_query(history: list, query: str) -> list[dict]:
    messages = _trim_history(history)
    messages.append({"role": "user", "content": query})
    return messages


async def run_agent_async(
    client: Anthropic,
    agent: Agent,
    query: str,
    history: list,
    *,
    model: str = DEFAULT_OPENROUTER_MODEL,
    max_tokens: int = DEFAULT_OPENROUTER_MAX_TOKENS,
    temperature: float | None = None,
) -> AgentRunResult:
    """Run a query through an agent using its MCP tools."""
    messages = _history_with_query(history, query)
    stacks: list[AsyncExitStack] = []
    statuses: list[MCPServerStatus] = []
    max_tool_rounds = _positive_int_setting("AGENT_MAX_TOOL_ROUNDS", DEFAULT_MAX_TOOL_ROUNDS)
    tool_timeout = _positive_float_setting(
        "MCP_TOOL_TIMEOUT_SECONDS", DEFAULT_MCP_TOOL_TIMEOUT_SECONDS
    )
    max_result_chars = _positive_int_setting(
        "MCP_MAX_RESULT_CHARS", DEFAULT_MAX_TOOL_RESULT_CHARS
    )

    try:
        tools: list[dict] = []
        session_map: dict[str, Any] = {}
        if agent.mcp_servers:
            stacks, tools, session_map, statuses = await connect_mcp_servers(agent)

        def create_message(use_tools: bool = True) -> Any:
            kwargs: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "system": agent.system_prompt,
                "messages": messages,
            }
            if temperature is not None:
                kwargs["temperature"] = float(temperature)
            if use_tools and tools:
                kwargs["tools"] = tools
            return client.messages.create(**kwargs)

        response = create_message()

        rounds = 0
        while tools and _has_tool_use(response):
            if rounds >= max_tool_rounds:
                serialized = _serialize_content_blocks(response.content)
                text_blocks = [b for b in serialized if b.get("type") == "text"]
                messages.append(
                    {
                        "role": "assistant",
                        "content": text_blocks
                        or [{"type": "text", "text": "(Tool-call limit reached.)"}],
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"You have reached the tool-call limit of {max_tool_rounds} "
                            "rounds. Give your best final answer now using the "
                            "information already gathered, and state clearly what "
                            "remains unverified."
                        ),
                    }
                )
                try:
                    final_response = create_message(use_tools=False)
                    final_text = _response_text(final_response)
                except Exception:
                    final_text = _response_text(response)
                note = (
                    f"Stopped after {max_tool_rounds} tool rounds and summarized the "
                    "information gathered so far."
                )
                if final_text and final_text != "No response generated.":
                    return AgentRunResult(
                        text=f"{final_text}\n\n_{note}_",
                        server_statuses=statuses,
                    )
                return AgentRunResult(text=note, server_statuses=statuses)
            rounds += 1

            tool_use_blocks = [
                block
                for block in (getattr(response, "content", None) or [])
                if _block_field(block, "type") == "tool_use"
            ]
            tool_results: list[dict] = []

            for tool_use in tool_use_blocks:
                tool_use_id = str(_block_field(tool_use, "id", ""))
                tool_name = str(_block_field(tool_use, "name", ""))
                tool_input = _block_field(tool_use, "input")
                if not isinstance(tool_input, dict):
                    tool_input = {}

                session = session_map.get(tool_name)
                if session is None:
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": f"Error: Unknown tool '{tool_name}'",
                            "is_error": True,
                        }
                    )
                    continue

                try:
                    # Timeout in the same task so AnyIO cancel scopes inside the
                    # MCP session stay balanced and the session remains usable.
                    async with asyncio.timeout(tool_timeout):
                        result = await session.call_tool(tool_name, tool_input)
                    result_text = _tool_result_text(result, max_result_chars)
                    is_error = bool(
                        getattr(result, "isError", False)
                        or getattr(result, "is_error", False)
                    )
                    entry: dict[str, Any] = {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": result_text or "(no output)",
                    }
                    if is_error:
                        entry["is_error"] = True
                    tool_results.append(entry)
                except TimeoutError:
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": (
                                f"Error: tool '{tool_name}' timed out after "
                                f"{tool_timeout:.0f} seconds."
                            ),
                            "is_error": True,
                        }
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": f"Error calling tool: {describe_exception(error)}",
                            "is_error": True,
                        }
                    )

            messages.append(
                {
                    "role": "assistant",
                    "content": _serialize_content_blocks(response.content),
                }
            )
            messages.append({"role": "user", "content": tool_results})

            response = create_message()

        return AgentRunResult(text=_response_text(response), server_statuses=statuses)
    finally:
        for stack in reversed(stacks):
            await _aclose_stack(stack)


def run_agent(
    client: Anthropic,
    agent: Agent,
    query: str,
    history: list,
    *,
    model: str = DEFAULT_OPENROUTER_MODEL,
    max_tokens: int = DEFAULT_OPENROUTER_MAX_TOKENS,
    temperature: float | None = None,
) -> AgentRunResult:
    """Synchronous wrapper around the async agent runner."""
    return asyncio.run(
        run_agent_async(
            client,
            agent,
            query,
            history,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    )


# --- OpenRouter helpers -----------------------------------------------------


def _api_root(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root


def fetch_openrouter_key_info(
    api_key: str, base_url: str = DEFAULT_OPENROUTER_BASE_URL, timeout: float = 10.0
) -> dict:
    """Validate an OpenRouter key against the public /key endpoint."""
    url = f"{_api_root(base_url)}/v1/key"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        **OPENROUTER_HEADERS,
    }
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 401:
            raise RuntimeError("OpenRouter rejected this key (HTTP 401).") from None
        if error.code == 429:
            raise RuntimeError("OpenRouter rate limit reached while checking the key (HTTP 429).") from None
        raise RuntimeError(f"OpenRouter key check failed (HTTP {error.code}).") from None
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach OpenRouter: {error.reason}") from None
    except TimeoutError:
        raise RuntimeError("Timed out while checking the OpenRouter key.") from None
    data = payload.get("data", payload) if isinstance(payload, dict) else {}
    return data if isinstance(data, dict) else {}


def _format_key_info(info: dict) -> str:
    label = info.get("label") or "unnamed key"
    parts = [f"Key is valid ({label})"]
    usage = info.get("usage")
    limit = info.get("limit")
    if isinstance(usage, (int, float)):
        if isinstance(limit, (int, float)):
            parts.append(f"usage ${usage:.4f} of ${limit:.2f}")
        else:
            parts.append(f"usage ${usage:.4f}, no spend limit")
    if info.get("is_free_tier"):
        parts.append("free tier")
    return "; ".join(parts) + "."


def _friendly_error(error: Exception, secrets: list[str]) -> str:
    detail = redact_secrets(error, secrets).strip()
    if len(detail) > 400:
        detail = detail[:400].rstrip() + "..."
    status = getattr(error, "status_code", None)
    if status == 400 or status == 422:
        return (
            f"OpenRouter rejected the request (HTTP {status}). Check that the selected "
            "model supports tool calling and temperature, or lower Max response "
            f"tokens. Details: {detail}"
        )
    if status == 401:
        return (
            "OpenRouter rejected the API key (HTTP 401). Check the key in the sidebar "
            "or OPENROUTER_API_KEY in the environment or Streamlit secrets."
        )
    if status == 402:
        return (
            "OpenRouter says this account does not have enough credits for the "
            "requested max tokens (HTTP 402). Lower 'Max response tokens' in the "
            "sidebar, or add credits at https://openrouter.ai/settings/credits."
        )
    if status == 403:
        return (
            "OpenRouter refused the request (HTTP 403). Check the API key permissions "
            f"and model access. Details: {detail}"
        )
    if status == 404:
        return (
            "OpenRouter returned HTTP 404. Check OPENROUTER_MODEL and "
            f"OPENROUTER_BASE_URL. Details: {detail}"
        )
    if status == 429:
        return f"OpenRouter rate limit reached (HTTP 429). Try again later. Details: {detail}"
    if status is not None and status >= 500:
        return f"OpenRouter server error (HTTP {status}). Try again later. Details: {detail}"
    if status is None:
        name = type(error).__name__.lower()
        if "timeout" in name:
            return (
                "The request to OpenRouter timed out. Try again, raise "
                f"OPENROUTER_TIMEOUT_SECONDS, or lower Max response tokens. Details: {detail}"
            )
        if "connection" in name:
            return (
                "Could not connect to OpenRouter. Check your network connection and "
                f"OPENROUTER_BASE_URL, then try again. Details: {detail}"
            )
    return f"Request failed: {detail}"


# --- UI helpers -------------------------------------------------------------


def _render_hero() -> None:
    st.markdown(
        f"""
        <div class="maestro-hero">
          <div class="maestro-eyebrow">Multi-MCP Agent Router</div>
          <h1>{html.escape(APP_NAME)}</h1>
          <p>{html.escape(APP_TAGLINE)} Every request goes to a specialist
          with narrowly scoped MCP tools.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_pills(api_key: str, model: str, max_tokens: int) -> None:
    key_class = "ok" if api_key else "warn"
    key_label = "Key configured" if api_key else "Key required"
    st.markdown(
        f"""
        <div class="maestro-pills">
          <span class="maestro-pill {key_class}"><span class="dot"></span>{key_label}</span>
          <span class="maestro-pill"><strong>Model</strong> {html.escape(model)}</span>
          <span class="maestro-pill"><strong>Max tokens</strong> {int(max_tokens)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _status_chip_html(name: str, state: str, detail: str = "") -> str:
    css = {"connected": "chip-ok", "failed": "chip-err"}.get(state, "chip-warn")
    marker = {"connected": "\u2713", "failed": "\u2715"}.get(state, "\u2013")
    title = html.escape(detail, quote=True)
    label = html.escape(f"{name} · {state}")
    return f'<span class="chip {css}" title="{title}">{marker} {label}</span>'


def _render_status_chips(statuses: list) -> None:
    if not statuses:
        return
    chips: list[str] = []
    problems: list[str] = []
    for status in statuses:
        if isinstance(status, dict):
            name = status.get("name", "")
            state = status.get("state", "")
            detail = status.get("detail", "")
        else:
            name = status.name
            state = status.state
            detail = status.detail
        chips.append(_status_chip_html(name, state, detail))
        if state != "connected" and detail:
            problems.append(f"`{html.escape(name)}` {html.escape(state)}: {html.escape(detail)}")
    st.markdown(
        '<div class="status-row">' + "".join(chips) + "</div>",
        unsafe_allow_html=True,
    )
    for line in problems:
        st.caption(line)


@st.dialog(f"{APP_NAME} · How it works", width="large")
def show_how_it_works() -> None:
    """Apple-style modal sheet explaining the routing and tool flow."""
    st.markdown(HOW_IT_WORKS_HTML, unsafe_allow_html=True)
    st.markdown("#### Specialist agents")
    st.markdown(HOW_IT_WORKS_AGENTS_HTML, unsafe_allow_html=True)
    st.caption(
        "Secrets stay local: the OpenRouter key is sent only to OpenRouter and is "
        "never forwarded to MCP subprocesses. A failed or skipped server is shown "
        "as a status chip; the remaining tools still work."
    )
    if st.button("Done", key="how_done", use_container_width=True):
        st.rerun()


def _render_suggestions() -> None:
    st.markdown(
        '<div class="maestro-card-title" style="margin: 0.4rem 0 0.7rem 0;">'
        "Start with a specialist</div>",
        unsafe_allow_html=True,
    )
    rows = [SUGGESTIONS[0:2], SUGGESTIONS[2:4]]
    for row in rows:
        columns = st.columns(2, gap="medium")
        for column, (agent_id, title, prompt) in zip(columns, row):
            agent = AGENTS[agent_id]
            with column:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="maestro-card-title">'
                        f'<span class="agent-monogram">{html.escape(agent.initials)}</span>'
                        f"{html.escape(title)}</div>"
                        f'<div class="maestro-card-sub">{html.escape(agent.name)} · '
                        f"{html.escape(agent.description)}</div>",
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "Use prompt",
                        key=f"suggestion_{agent_id}",
                        use_container_width=True,
                    ):
                        st.session_state.pending_prompt = prompt
                        st.rerun()


def _render_sidebar_agents() -> None:
    for agent in AGENTS.values():
        with st.expander(agent.name):
            st.markdown(f"**{agent.description}**")
            if agent.mcp_servers:
                st.markdown("**MCP servers**")
                for server in agent.mcp_servers:
                    requirement = (
                        f" (needs `{', '.join(server.required_env)}`)"
                        if server.required_env
                        else ""
                    )
                    st.markdown(
                        f"- `{server.name}` (`{server.command}`){requirement}"
                    )
            else:
                st.markdown("No MCP servers configured.")


def main():
    st.markdown(APPLE_CSS, unsafe_allow_html=True)

    configured_key = get_config_value("OPENROUTER_API_KEY")
    configured_model = get_config_value("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
    base_url = _api_root(
        get_config_value("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL)
    )
    configured_max_tokens = _positive_int_setting(
        "OPENROUTER_MAX_TOKENS", DEFAULT_OPENROUTER_MAX_TOKENS
    )

    # --- Sidebar ------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            f"""
            <div class="maestro-brand">
              <div class="maestro-mark">M</div>
              <div>
                <div class="maestro-brand-name">{html.escape(APP_NAME)}</div>
                <div class="maestro-brand-sub">Multi-MCP Agent Router</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Connection")
        api_key_input = st.text_input(
            "OpenRouter API key",
            type="password",
            placeholder="sk-or-...",
            help=(
                "Enter your OpenRouter API key. Create one at "
                "https://openrouter.ai/keys. The key is sent only to OpenRouter, "
                "is never logged or written to disk, and is cleared when this "
                "browser session ends. You can also set OPENROUTER_API_KEY in "
                "the environment or in Streamlit secrets."
            ),
            key="openrouter_api_key",
        )
        sidebar_key = (api_key_input or "").strip()
        api_key = sidebar_key or configured_key
        if sidebar_key:
            st.caption("Using the OpenRouter key entered in this session.")
        elif configured_key:
            st.caption("Using OPENROUTER_API_KEY from the environment or secrets.")
        else:
            st.caption(
                "No OpenRouter key configured. Enter one above or set "
                "OPENROUTER_API_KEY in the environment or Streamlit secrets."
            )

        if st.button("Verify key", use_container_width=True, key="verify_key"):
            if not api_key:
                st.session_state.key_check = {
                    "ok": False,
                    "message": "Enter an OpenRouter API key first.",
                    "fingerprint": "",
                }
            else:
                with st.spinner("Contacting OpenRouter..."):
                    try:
                        info = fetch_openrouter_key_info(api_key, base_url)
                        st.session_state.key_check = {
                            "ok": True,
                            "message": _format_key_info(info),
                            "fingerprint": api_key[-6:],
                        }
                    except Exception as error:
                        st.session_state.key_check = {
                            "ok": False,
                            "message": redact_secrets(str(error), [api_key])[:300],
                            "fingerprint": api_key[-6:],
                        }
        key_check = st.session_state.get("key_check")
        if key_check and key_check.get("fingerprint") == api_key[-6:] and api_key:
            if key_check.get("ok"):
                st.success(key_check.get("message", ""))
            else:
                st.error(key_check.get("message", ""))

        # Model selection: curated tool-capable models plus a custom ID escape hatch.
        option_ids = [model_id for model_id, _ in RECOMMENDED_MODELS]
        labels = {model_id: label for model_id, label in RECOMMENDED_MODELS}
        if configured_model not in option_ids:
            option_ids.append(configured_model)
            labels[configured_model] = f"{configured_model} · configured"
        option_ids.append(CUSTOM_MODEL_SENTINEL)
        labels[CUSTOM_MODEL_SENTINEL] = "Custom model ID…"

        default_index = (
            option_ids.index(configured_model)
            if configured_model in option_ids
            else 0
        )
        selected_option = st.selectbox(
            "OpenRouter model",
            options=option_ids,
            index=default_index,
            format_func=lambda option: labels.get(option, option),
            help=(
                "Tool-capable OpenRouter model used for every request. "
                f"Default: {DEFAULT_OPENROUTER_MODEL}. Requests are sent to "
                f"{base_url}."
            ),
            key="model_select",
        )
        if selected_option == CUSTOM_MODEL_SENTINEL:
            custom_model = st.text_input(
                "Custom model ID",
                placeholder="provider/model",
                help="Any OpenRouter model ID that supports tool calling.",
                key="model_custom",
            )
            model = (custom_model or "").strip() or DEFAULT_OPENROUTER_MODEL
        else:
            model = selected_option

        max_tokens = int(
            st.number_input(
                "Max response tokens",
                min_value=64,
                max_value=65536,
                value=min(max(configured_max_tokens, 64), 65536),
                step=64,
                help=(
                    "Maximum response tokens per model call. Lower this value if "
                    "OpenRouter returns HTTP 402 (not enough credits). "
                    f"Default: {DEFAULT_OPENROUTER_MAX_TOKENS}."
                ),
                key="openrouter_max_tokens",
            )
        )
        temperature = float(
            st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=DEFAULT_OPENROUTER_TEMPERATURE,
                step=0.1,
                help=(
                    "Lower values give more precise, consistent answers; higher "
                    "values give more varied answers."
                ),
                key="temperature",
            )
        )
        st.caption(f"Endpoint: {base_url}")

        if st.button("New chat", use_container_width=True, key="new_chat"):
            st.session_state.messages = []
            st.session_state.histories = {agent_id: [] for agent_id in AGENTS}
            st.session_state.pop("pending_prompt", None)
            st.rerun()

        st.markdown("---")
        st.markdown("### Routing")
        mode = st.radio(
            "Agent selection",
            ["Auto-Route", "Manual"],
            key="agent_mode",
            horizontal=True,
            label_visibility="collapsed",
        )
        selected = None
        if mode == "Manual":
            selected = st.selectbox(
                "Choose agent",
                options=list(AGENTS.keys()),
                format_func=lambda agent_id: AGENTS[agent_id].name,
                key="manual_agent",
            )

        st.markdown("---")
        st.markdown("### Agents")
        _render_sidebar_agents()

        st.markdown("---")
        if not get_config_value("GITHUB_PERSONAL_ACCESS_TOKEN"):
            st.caption(
                "GitHub MCP server is skipped until GITHUB_PERSONAL_ACCESS_TOKEN "
                "is set in the environment or Streamlit secrets."
            )
        st.caption(
            "Built with [cadre-ai](https://github.com/WeberG619/cadre-ai) · "
            "Apache-2.0"
        )

    # Chat state per agent
    if "histories" not in st.session_state:
        st.session_state.histories = {agent_id: [] for agent_id in AGENTS}
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # --- One unified landing page (when chat is empty) or compact chat header ---
    if not st.session_state.messages:
        _render_hero()
        _render_pills(api_key, model, max_tokens)

        cta_left, cta_center, cta_right = st.columns([2.2, 1.6, 2.2])
        with cta_center:
            if st.button(
                "How it works",
                key="how_main",
                type="primary",
                use_container_width=True,
            ):
                show_how_it_works()

        st.markdown(LANDING_FLOW_HTML, unsafe_allow_html=True)

        if not api_key:
            st.markdown(
                '<div class="maestro-callout"><strong>Add your OpenRouter API key</strong> '
                "in the sidebar to start. Create one at "
                '<a href="https://openrouter.ai/keys" target="_blank">openrouter.ai/keys</a>.</div>',
                unsafe_allow_html=True,
            )

        if mode == "Auto-Route":
            st.caption(
                "Auto-Route is on. Send a request and Maestro will pick the best "
                "specialist for it."
            )
        else:
            active_agent = AGENTS.get(selected or "researcher")
            if active_agent:
                st.caption(
                    f"Manual routing: every request goes to **{active_agent.name}**."
                )

        _render_suggestions()
    else:
        st.markdown(
            f'<div class="maestro-chat-header">'
            f'<span class="maestro-chat-header-title">{html.escape(APP_NAME)}</span>'
            f'<span class="maestro-pill {"ok" if api_key else "warn"}">'
            f'<span class="dot"></span>{"Key configured" if api_key else "Key required"}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if not api_key:
            st.markdown(
                '<div class="maestro-callout"><strong>Add your OpenRouter API key</strong> '
                "in the sidebar to continue. Create one at "
                '<a href="https://openrouter.ai/keys" target="_blank">openrouter.ai/keys</a>.</div>',
                unsafe_allow_html=True,
            )

    # Display chat
    for message in st.session_state.messages:
        with st.chat_message(
            message["role"],
            avatar=message.get("avatar"),
        ):
            if message.get("agent") and message["role"] == "assistant":
                st.markdown(
                    f'<div class="agent-badge">{html.escape(message["agent"])}</div>',
                    unsafe_allow_html=True,
                )
            if message.get("statuses"):
                _render_status_chips(message["statuses"])
            st.markdown(message["content"])

    # Chat input
    typed_prompt = st.chat_input(
        "Message Maestro..." if api_key else "Add an OpenRouter API key to start...",
        disabled=not api_key,
    )
    pending_prompt = st.session_state.pop("pending_prompt", None)
    prompt = typed_prompt or pending_prompt

    if prompt:
        if not api_key:
            st.error(
                "Please enter an OpenRouter API key in the sidebar, or set "
                "OPENROUTER_API_KEY in the environment or Streamlit secrets."
            )
            return

        if mode == "Auto-Route":
            agent_id = classify_query(prompt)
        else:
            agent_id = selected or "researcher"

        agent = AGENTS[agent_id]

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=agent.icon):
            st.markdown(
                f'<div class="agent-badge">{html.escape(agent.name)}</div>',
                unsafe_allow_html=True,
            )
            servers = ", ".join(server.name for server in agent.mcp_servers)
            st.caption(f"MCP servers: {servers}" if servers else "No MCP servers")

            client = Anthropic(
                api_key=api_key,
                base_url=base_url,
                timeout=_positive_float_setting(
                    "OPENROUTER_TIMEOUT_SECONDS",
                    DEFAULT_OPENROUTER_TIMEOUT_SECONDS,
                ),
                max_retries=2,
                default_headers=OPENROUTER_HEADERS,
            )

            try:
                with st.spinner(
                    f"{agent.name} is connecting to MCP servers and waiting for OpenRouter..."
                ):
                    result = run_agent(
                        client,
                        agent,
                        prompt,
                        st.session_state.histories[agent_id],
                        model=model,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
            except Exception as error:
                secrets_to_hide = [
                    api_key,
                    configured_key,
                    get_config_value("GITHUB_PERSONAL_ACCESS_TOKEN"),
                ]
                friendly = _friendly_error(error, secrets_to_hide)
                st.error(friendly)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": f"**Request failed.** {friendly}",
                        "avatar": agent.icon,
                        "agent": agent.name,
                        "error": True,
                    }
                )
                return

            _render_status_chips(result.server_statuses)
            st.markdown(result.text)

        history = st.session_state.histories[agent_id]
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": result.text})
        st.session_state.histories[agent_id] = history[-MAX_HISTORY_MESSAGES:]

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.text,
                "avatar": agent.icon,
                "agent": agent.name,
                "statuses": [
                    {
                        "name": status.name,
                        "state": status.state,
                        "detail": status.detail,
                    }
                    for status in result.server_statuses
                ],
            }
        )


if __name__ == "__main__":
    main()

"""Multi-MCP Agent Forge - Specialized agents with MCP tool routing.

Each agent connects to different MCP servers based on its domain expertise.
This demonstrates the pattern of routing queries to specialized agents
rather than giving one agent access to all tools.

Uses the Anthropic Python SDK with the Messages API against OpenRouter
(https://openrouter.ai/api). The OpenRouter API key and model can come from
the sidebar, environment variables, or Streamlit secrets.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import tempfile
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


# OpenRouter settings
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api"
DEFAULT_OPENROUTER_MODEL = "anthropic/claude-sonnet-4.5"
DEFAULT_OPENROUTER_MAX_TOKENS = 2048
DEFAULT_OPENROUTER_TIMEOUT_SECONDS = 90.0
DEFAULT_MAX_TOOL_ROUNDS = 8
DEFAULT_MCP_CONNECT_TIMEOUT_SECONDS = 45.0
DEFAULT_MCP_TOOL_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_TOOL_RESULT_CHARS = 20_000
DEFAULT_FILESYSTEM_ROOT = os.environ.get("MCP_FILESYSTEM_ROOT") or tempfile.gettempdir()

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
    page_title="Agent Forge - Multi-MCP Agents",
    page_icon="\u2692\ufe0f",
    layout="wide",
)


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
    icon: str = "\U0001f916"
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


# --- Agent Definitions ---
AGENTS = {
    "code_reviewer": Agent(
        name="Code Reviewer",
        description="Reviews code for bugs, anti-patterns, and maintainability",
        icon="\U0001f50d",
        system_prompt=(
            "You are an expert code reviewer. Analyze code for:\n"
            "- Bugs and logic errors\n"
            "- Anti-patterns and code smells\n"
            "- Performance issues\n"
            "- Security vulnerabilities\n"
            "- Readability and maintainability\n\n"
            "Be specific. Reference line numbers. Suggest fixes with code.\n"
            "Use the available tools to read files and fetch repository data."
        ),
        mcp_servers=(_github_server(), _filesystem_server()),
    ),
    "security_auditor": Agent(
        name="Security Auditor",
        description="Scans for OWASP Top 10, injection, XSS, secrets, and auth issues",
        icon="\U0001f6e1\ufe0f",
        system_prompt=(
            "You are a security auditor specializing in application security.\n"
            "Check for:\n"
            "- OWASP Top 10 vulnerabilities\n"
            "- Injection attacks (SQL, command, XSS)\n"
            "- Hardcoded secrets and credentials\n"
            "- Authentication and authorization flaws\n"
            "- Insecure dependencies\n\n"
            "Rate each finding: Critical / High / Medium / Low.\n"
            "Provide remediation steps for each issue.\n"
            "Use the available tools to fetch content and inspect repositories."
        ),
        mcp_servers=(_github_server(), _fetch_server()),
    ),
    "researcher": Agent(
        name="Researcher",
        description="Researches topics, fetches web content, and synthesizes information",
        icon="\U0001f4da",
        system_prompt=(
            "You are a research assistant. Your job is to:\n"
            "- Fetch and analyze web content\n"
            "- Synthesize information from multiple sources\n"
            "- Provide citations and references\n"
            "- Summarize findings clearly\n\n"
            "Always cite your sources. Distinguish facts from opinions.\n"
            "Use the available tools to fetch web pages and save research notes."
        ),
        mcp_servers=(_fetch_server(), _filesystem_server()),
    ),
    "bim_engineer": Agent(
        name="BIM Engineer",
        description="Works with building information models, Revit, and construction data",
        icon="\U0001f3d7\ufe0f",
        system_prompt=(
            "You are a BIM (Building Information Modeling) engineer.\n"
            "You specialize in:\n"
            "- Revit API and model manipulation\n"
            "- Construction document standards\n"
            "- Building code compliance\n"
            "- Clash detection and coordination\n"
            "- Detail library management\n\n"
            "When working with Revit, use the MCP bridge for direct model access.\n"
            "Reference AIA standards for document organization.\n"
            "Use the available tools to read and write project files."
        ),
        mcp_servers=(_filesystem_server(),),
    ),
}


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


def classify_query(query: str) -> str:
    """Route a query to the best agent based on keywords."""
    query_lower = query.lower()

    security_keywords = [
        "security", "vulnerability", "owasp", "injection", "xss",
        "csrf", "secret", "credential", "auth", "penetration",
    ]
    code_keywords = [
        "review", "bug", "refactor", "code quality", "anti-pattern",
        "lint", "test", "coverage", "pull request", "pr ",
    ]
    bim_keywords = [
        "revit", "bim", "wall", "floor plan", "sheet", "construction",
        "building", "architecture", "detail", "annotation",
    ]

    if any(keyword in query_lower for keyword in security_keywords):
        return "security_auditor"
    if any(keyword in query_lower for keyword in code_keywords):
        return "code_reviewer"
    if any(keyword in query_lower for keyword in bim_keywords):
        return "bim_engineer"
    return "researcher"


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
    dict[str, ClientSession],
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
    dict[str, ClientSession],
    list[MCPServerStatus],
]:
    all_tools: list[dict] = []
    session_map: dict[str, ClientSession] = {}
    statuses: list[MCPServerStatus] = []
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

            async def _start(
                params: StdioServerParameters = params,
                stack: AsyncExitStack = stack,
            ) -> tuple[ClientSession, list[Any]]:
                transport = await stack.enter_async_context(stdio_client(params))
                read_stream, write_stream = transport
                session = await stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                await session.initialize()
                listed = await session.list_tools()
                return session, list(getattr(listed, "tools", None) or [])

            session, tools = await asyncio.wait_for(_start(), timeout=connect_timeout)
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
                tool_name = getattr(tool, "name", "")
                if not tool_name:
                    continue
                converted.append(mcp_tool_to_anthropic(tool))
                tool_names.append(tool_name)
        except Exception as error:
            stacks.pop()
            await _aclose_stack(stack)
            statuses.append(
                MCPServerStatus(server.name, "failed", describe_exception(error))
            )
            continue

        for tool_name, schema in zip(tool_names, converted):
            all_tools.append(schema)
            session_map[tool_name] = session
        statuses.append(
            MCPServerStatus(
                server.name,
                "connected",
                f"{len(tool_names)} tool(s) available",
                tuple(tool_names),
            )
        )

    return stacks, all_tools, session_map, statuses


def _tool_result_text(result: Any, max_chars: int) -> str:
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        parts.append(text if isinstance(text, str) else str(item))
    text = "\n".join(part for part in parts if part != "")
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + f"\n[output truncated to {max_chars} characters]"
    return text


def _serialize_content_blocks(content: Any) -> list[dict]:
    blocks: list[dict] = []
    for block in content or []:
        if hasattr(block, "model_dump"):
            blocks.append(block.model_dump(exclude_none=True))
        elif isinstance(block, dict):
            blocks.append(block)
    return blocks


def _response_text(response: Any) -> str:
    texts = [
        block.text
        for block in (getattr(response, "content", None) or [])
        if getattr(block, "type", None) == "text" and isinstance(getattr(block, "text", None), str)
    ]
    return "\n".join(texts) if texts else "No response generated."


async def run_agent_async(
    client: Anthropic,
    agent: Agent,
    query: str,
    history: list,
    *,
    model: str = DEFAULT_OPENROUTER_MODEL,
    max_tokens: int = DEFAULT_OPENROUTER_MAX_TOKENS,
) -> AgentRunResult:
    """Run a query through an agent using its MCP tools."""
    messages = list(history) + [{"role": "user", "content": query}]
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
        session_map: dict[str, ClientSession] = {}
        if agent.mcp_servers:
            stacks, tools, session_map, statuses = await connect_mcp_servers(agent)

        tool_kwargs: dict[str, Any] = {"tools": tools} if tools else {}
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=agent.system_prompt,
            messages=messages,
            **tool_kwargs,
        )

        rounds = 0
        while getattr(response, "stop_reason", None) == "tool_use" and tools:
            if rounds >= max_tool_rounds:
                stop_text = _response_text(response)
                note = (
                    f"Stopped after {max_tool_rounds} tool rounds before the model "
                    "returned a final answer."
                )
                return AgentRunResult(
                    text=f"{stop_text}\n\n{note}" if stop_text else note,
                    server_statuses=statuses,
                )
            rounds += 1

            tool_use_blocks = [
                block
                for block in (getattr(response, "content", None) or [])
                if getattr(block, "type", None) == "tool_use"
            ]
            tool_results: list[dict] = []

            for tool_use in tool_use_blocks:
                tool_use_id = getattr(tool_use, "id", "")
                tool_name = getattr(tool_use, "name", "")
                tool_input = getattr(tool_use, "input", None)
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
                    result = await asyncio.wait_for(
                        session.call_tool(tool_name, tool_input),
                        timeout=tool_timeout,
                    )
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

            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=agent.system_prompt,
                messages=messages,
                **tool_kwargs,
            )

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
        )
    )


def _friendly_error(error: Exception, secrets: list[str]) -> str:
    detail = redact_secrets(error, secrets).strip()
    if len(detail) > 400:
        detail = detail[:400].rstrip() + "..."
    status = getattr(error, "status_code", None)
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
    return f"Request failed: {detail}"


def main():
    st.markdown("# \u2692\ufe0f Agent Forge")
    st.markdown(
        "**Specialized AI agents with MCP tool routing.** "
        "Each agent connects to different MCP servers based on its expertise."
    )

    configured_key = get_config_value("OPENROUTER_API_KEY")
    configured_model = get_config_value("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)
    base_url = get_config_value(
        "OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL
    ).rstrip("/")
    configured_max_tokens = _positive_int_setting(
        "OPENROUTER_MAX_TOKENS", DEFAULT_OPENROUTER_MAX_TOKENS
    )

    # Sidebar
    with st.sidebar:
        st.header("\U0001f511 OpenRouter")
        api_key_input = st.text_input(
            "OpenRouter API key",
            type="password",
            placeholder="sk-or-...",
            help=(
                "Enter your OpenRouter API key to use this app. Create one at "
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
            st.caption(
                "Using OPENROUTER_API_KEY from the environment or Streamlit secrets."
            )
        else:
            st.caption(
                "No OpenRouter key configured. Enter one above or set "
                "OPENROUTER_API_KEY in the environment or Streamlit secrets."
            )

        model_input = st.text_input(
            "OpenRouter model",
            value=configured_model,
            help=(
                "OpenRouter model ID used for every request. Default: "
                f"{DEFAULT_OPENROUTER_MODEL}. Anthropic Messages API requests "
                f"are sent to {base_url}."
            ),
            key="openrouter_model",
        )
        model = (model_input or "").strip() or DEFAULT_OPENROUTER_MODEL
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
        st.caption(f"OpenRouter endpoint: {base_url}")
        if not get_config_value("GITHUB_PERSONAL_ACCESS_TOKEN"):
            st.caption(
                "GitHub MCP server disabled until GITHUB_PERSONAL_ACCESS_TOKEN is set "
                "in the environment or Streamlit secrets."
            )

        st.markdown("---")
        st.header("\U0001f916 Agents")
        for agent in AGENTS.values():
            with st.expander(f"{agent.icon} {agent.name}"):
                st.markdown(f"**{agent.description}**")
                st.markdown(f"*System:* {agent.system_prompt[:100]}...")
                if agent.mcp_servers:
                    st.markdown("**MCP Servers:**")
                    for server in agent.mcp_servers:
                        requirement = (
                            f" (needs {', '.join(server.required_env)})"
                            if server.required_env
                            else ""
                        )
                        st.markdown(
                            f"- `{server.name}` (`{server.command}`){requirement}"
                        )
                else:
                    st.markdown("No MCP servers configured.")

        st.markdown("---")
        st.markdown("Built with [cadre-ai](https://github.com/WeberG619/cadre-ai)")

    # Agent selection
    col1, col2 = st.columns([3, 1])
    with col2:
        mode = st.radio("Agent Selection", ["Auto-Route", "Manual"], key="agent_mode")
        selected = None
        if mode == "Manual":
            selected = st.selectbox(
                "Choose Agent",
                options=list(AGENTS.keys()),
                format_func=lambda agent_id: (
                    f"{AGENTS[agent_id].icon} {AGENTS[agent_id].name}"
                ),
                key="manual_agent",
            )

    # Chat history per agent
    if "histories" not in st.session_state:
        st.session_state.histories = {agent_id: [] for agent_id in AGENTS}
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat
    for message in st.session_state.messages:
        with st.chat_message(
            message["role"],
            avatar=message.get("avatar"),
        ):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask anything..."):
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

        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
        })
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=agent.icon):
            st.caption(f"Routed to **{agent.icon} {agent.name}**")
            servers = ", ".join(server.name for server in agent.mcp_servers)
            st.caption(
                f"MCP servers: {servers}" if servers else "No MCP servers"
            )

            client = Anthropic(
                api_key=api_key,
                base_url=base_url,
                timeout=_positive_float_setting(
                    "OPENROUTER_TIMEOUT_SECONDS", DEFAULT_OPENROUTER_TIMEOUT_SECONDS
                ),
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
                    )
            except Exception as error:
                secrets_to_hide = [
                    api_key,
                    configured_key,
                    get_config_value("GITHUB_PERSONAL_ACCESS_TOKEN"),
                ]
                st.error(_friendly_error(error, secrets_to_hide))
                return

            for status in result.server_statuses:
                if status.state == "connected":
                    st.caption(f"MCP `{status.name}`: connected, {status.detail}")
                elif status.state == "skipped":
                    st.warning(f"MCP `{status.name}` skipped: {status.detail}")
                else:
                    st.warning(f"MCP `{status.name}` failed: {status.detail}")

            st.markdown(result.text)

        st.session_state.histories[agent_id].append({
            "role": "user",
            "content": prompt,
        })
        st.session_state.histories[agent_id].append({
            "role": "assistant",
            "content": result.text,
        })
        st.session_state.messages.append({
            "role": "assistant",
            "content": result.text,
            "avatar": agent.icon,
        })


if __name__ == "__main__":
    main()

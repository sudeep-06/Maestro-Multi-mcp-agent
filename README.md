<div align="center">

# 🧭 Multi-MCP Agent Router

### Route requests to specialist agents with narrowly scoped MCP tool access

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MCP](https://img.shields.io/badge/Protocol-MCP-6B5CE7)](https://modelcontextprotocol.io/)
[![OpenRouter](https://img.shields.io/badge/LLM-OpenRouter-6467F2)](https://openrouter.ai/)

</div>

## Overview

Multi-MCP Agent Router is a Streamlit app that routes each request to one of four specialist agents. Each specialist has its own system prompt and its own set of MCP servers. The app starts only those MCP servers over stdio, discovers their tools, and lets the model call them through the Anthropic Messages API.

The LLM provider is **OpenRouter**. The app uses the Anthropic Python SDK, configured to send Messages API requests to `https://openrouter.ai/api` (the SDK appends `/v1/messages`). The default model is `anthropic/claude-sonnet-4.5`, and the model is configurable in the sidebar, with `OPENROUTER_MODEL`, or in Streamlit secrets.

## Specialist agents

| Specialist | Intended work | MCP servers |
|---|---|---|
| Code Reviewer | Inspect code and suggest improvements | GitHub, filesystem |
| Security Auditor | Review code and web content for security concerns | GitHub, fetch |
| Researcher | Gather and organize information | Fetch, filesystem |
| BIM Engineer | Handle BIM/Revit-related tasks | Filesystem |

## Routing architecture

```text
                 User request
                      │
                      ▼
                 Intent router (keyword based)
                      │
       ┌──────────────┼──────────────┐
       ▼              ▼              ▼
  Code review     Security       Research / BIM
       │           audit              │
       ▼              ▼              ▼
  Scoped MCP     Scoped MCP       Scoped MCP
    tools           tools             tools
       └──────────────┼──────────────┘
                      ▼
     Anthropic SDK → OpenRouter Messages API
                      │
                      ▼
                Streamlit UI
```

## How a request runs

1. The user sends a message. With **Auto-Route**, `classify_query()` picks the specialist by keywords. Security keywords always send the request to the Security Auditor. With **Manual**, the user picks the specialist in the sidebar.
2. If no OpenRouter API key is found, the app shows an error and sends nothing. No MCP server starts.
3. `connect_mcp_servers()` starts each MCP server for that specialist in its own process. A server that is missing a command or credential, times out, or fails to start is recorded as `failed` or `skipped`; the other servers still start.
4. The app builds an `Anthropic(api_key=..., base_url=...)` client and calls `client.messages.create()` with the specialist's system prompt, that specialist's conversation history, and the discovered tools as Anthropic tool definitions.
5. If the model returns `tool_use` blocks, the app runs the matching MCP tools, returns the real results as `tool_result` blocks, and repeats until the model returns final text. The tool loop is capped by `AGENT_MAX_TOOL_ROUNDS` (default 8).
6. The app shows the final text, one status line per MCP server, and saves the user/assistant text pair in that specialist's history. Server processes and sessions close when the run ends.
7. If OpenRouter returns an error, the app shows a short message (HTTP 401/403/404/429/5xx are explained) with API-key-like text redacted.

The app does not stream model output; it waits for each model response and shows final text. Each specialist keeps a separate conversation history in Streamlit session state.

## Prerequisites

- **Python 3.11 or newer.** Validation was done on Python 3.12 with the package ranges in `requirements.txt`.
- **OpenRouter API key.** Create one at <https://openrouter.ai/keys>. This app was built for OpenRouter; an Anthropic API key is not used.
- **Node.js and npm** (which provide `npx`). The GitHub and filesystem MCP server configs run with `npx -y`. The filesystem server is pinned to `@modelcontextprotocol/server-filesystem@1.0.0`, which has no Node.js engine restriction; the latest 2.x releases require Node.js 24+, which Debian's packaged `nodejs` may not provide. The bundled MCP setup was verified with Node.js 18.20.8 and Node.js 24.13.0. Without `npx`, those servers report `Command not found: 'npx'` and the app continues without them.
- **uv** (which provides `uvx`). The fetch MCP server runs `uvx mcp-server-fetch`. `requirements.txt` installs `uv`, so `uvx` is available after `pip install -r requirements.txt`. Without `uvx`, the fetch server reports `Command not found: 'uvx'`.
- **GitHub personal access token** (optional). Needed only for the GitHub MCP server. Without it, the GitHub server is skipped with a warning and the specialist continues with its other tools.
- **Network access** for OpenRouter, for the first `npx`/`uvx` package download, and for MCP servers that call remote services.

## Configuration

Read settings from environment variables or Streamlit secrets. For the OpenRouter key, model, and max response tokens, the sidebar values take priority; an empty sidebar key falls back to the environment variable, then Streamlit secrets. Do not commit secrets.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENROUTER_API_KEY` | Yes (or enter in sidebar) | — | OpenRouter API key. Also read from Streamlit secrets. |
| `OPENROUTER_MODEL` | No | `anthropic/claude-sonnet-4.5` | OpenRouter model ID. Can be edited in the sidebar. |
| `OPENROUTER_BASE_URL` | No | `https://openrouter.ai/api` | Anthropic-compatible API base URL. |
| `OPENROUTER_MAX_TOKENS` | No | `2048` | Maximum response tokens per model call. Can be edited in the sidebar as **Max response tokens**. Lower it if OpenRouter returns HTTP 402 (not enough credits). |
| `OPENROUTER_TIMEOUT_SECONDS` | No | `90` | Request timeout for OpenRouter calls. |
| `GITHUB_PERSONAL_ACCESS_TOKEN` | No | — | Token passed only to the GitHub MCP server. Also read from Streamlit secrets. |
| `MCP_FILESYSTEM_ROOT` | No | System temp directory | Directory the filesystem MCP server can access. |
| `MCP_CONNECT_TIMEOUT_SECONDS` | No | `45` | Timeout for starting one MCP server. |
| `MCP_TOOL_TIMEOUT_SECONDS` | No | `60` | Timeout for one MCP tool call. |
| `MCP_MAX_RESULT_CHARS` | No | `20000` | Maximum tool result characters returned to the model. |
| `AGENT_MAX_TOOL_ROUNDS` | No | `8` | Maximum tool-call rounds per request. |

**Default model:** OpenRouter's public model catalogue did not list `anthropic/claude-sonnet-4` on December 24, 2026; `anthropic/claude-sonnet-4.5` was listed, so it is the default. Set `OPENROUTER_MODEL` or edit **OpenRouter model** in the sidebar to use another model. OpenRouter model availability and tool-calling support can change.

### Secret handling

- The sidebar key field is a masked password input. The key is kept in the browser session, sent only to the configured OpenRouter base URL, and is not logged or written to disk by the app.
- Error text shown in the UI passes through `redact_secrets()`, which removes the current key/token values and strings matching common OpenRouter, Anthropic, and GitHub token prefixes.
- MCP subprocesses get the MCP default environment plus only the variables declared in `env_passthrough`. The OpenRouter API key is never passed to MCP servers.
- `.gitignore` excludes `.env`, `.streamlit/secrets.toml`, and virtual environments.

## MCP server configuration

| Server | Command | Used by | Requirements |
|---|---|---|---|
| `github` | `npx -y @modelcontextprotocol/server-github@2025.4.8` | Code Reviewer, Security Auditor | `npx` and `GITHUB_PERSONAL_ACCESS_TOKEN`. Skipped with a warning if the token is not set. The npm package is marked archived and unmaintained on npm; it is pinned to its final release. |
| `filesystem` | `npx -y @modelcontextprotocol/server-filesystem@1.0.0 <root>` | Code Reviewer, Researcher, BIM Engineer | `npx` and Node.js (tested with 18.20.8 and 24.13.0). Pinned to `1.0.0` because `2.x` requires Node.js 24+. `<root>` is `MCP_FILESYSTEM_ROOT` or the system temp directory. |
| `fetch` | `uvx mcp-server-fetch==2026.12.18` | Security Auditor, Researcher | `uvx` (from `uv`). Runs the official Python fetch server, `mcp-server-fetch` from PyPI, in an isolated environment. |

Notes:

- Earlier versions used `npx -y @modelcontextprotocol/server-fetch`. That npm package is not published (HTTP 404), so that config could never start. The fetch entries now use the official Python `uvx mcp-server-fetch` server.
- All bundled MCP server versions are pinned to releases tested with `mcp` 2.4.1: `@modelcontextprotocol/server-github@2025.4.8`, `@modelcontextprotocol/server-filesystem@1.0.0`, and `mcp-server-fetch==2026.12.18`. The npm servers were tested on Node.js 18.20.8 and 24.13.0. The filesystem pin avoids the Node.js 24 requirement of `server-filesystem` 2.x. `npx` and `uvx` still download packages on first use.
- Earlier versions also forwarded the whole host environment to MCP subprocesses and did not pass credentials explicitly. The GitHub server now receives only its token (from `GITHUB_PERSONAL_ACCESS_TOKEN` in the environment or secrets), and other host secrets stay out of MCP subprocesses.
- MCP startup happens per server with a timeout. The app catches `ExceptionGroup` wrappers from `stdio_client`, reports the final underlying exception for that server, and closes any server that started but failed during tool discovery. The response shows which server connected, failed, or was skipped, and the agent continues with the remaining tools.
- MCP tool schemas are converted for the Anthropic Messages API. The converter accepts both `input_schema` (used by `mcp` 2.x) and `inputSchema` (older `mcp` releases).
- `npx` and `uvx` download packages on first use, so the first start can be slow. If it exceeds `MCP_CONNECT_TIMEOUT_SECONDS`, raise that value.
- The MCP servers run with the permissions of the host process. Review the filesystem root and server configs before use.

## Installation and local run

```bash
git clone https://github.com/sudeep-06/Multi-mcp-agent.git
cd Multi-mcp-agent
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set the secrets in your shell (or use Streamlit secrets below):

```bash
export OPENROUTER_API_KEY="sk-or-..."
export GITHUB_PERSONAL_ACCESS_TOKEN="github_pat_..."   # optional, for the GitHub MCP server
# Optional:
# export OPENROUTER_MODEL="anthropic/claude-sonnet-4.5"
```

Run the app from the repository root:

```bash
streamlit run streamlit_app.py
```

The root `streamlit_app.py` is a small entry point that runs `multi-mcp-agent-router-main/agent_forge.py`. You can also run `streamlit run multi-mcp-agent-router-main/agent_forge.py` directly.

Open the printed URL (default `http://localhost:8501`), enter the key in the sidebar if it is not set in the environment, pick a model, and send a request.

### Local Streamlit secrets

Instead of environment variables, create `.streamlit/secrets.toml` in the repository root or next to `agent_forge.py` (both places are gitignored when named `.streamlit/secrets.toml`). The root `streamlit_app.py` entry point reads secrets from the repository root and the user's global `.streamlit` directory. A file next to `agent_forge.py` is read when you run `agent_forge.py` directly with `streamlit run`:

```toml
OPENROUTER_API_KEY = "sk-or-..."
GITHUB_PERSONAL_ACCESS_TOKEN = "github_pat_..."
```

Streamlit reads `secrets.toml` from the project directory, the app script directory, and the user's global `.streamlit` directory. On Streamlit Community Cloud, use the app's **Secrets** settings.

## Deployment on Streamlit Community Cloud

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app with:
   - **Main file path:** `streamlit_app.py` (or `multi-mcp-agent-router-main/agent_forge.py`)
   - **Python version:** 3.11 or newer (validation used 3.12).

   Do not set the main file path to `tests/test_agent_forge.py`. That file is a pytest module, and `pytest` is not in `requirements.txt`. If the app already uses a wrong main file path, open the app's settings on Streamlit Community Cloud, change **Main file path** to `streamlit_app.py`, save, and reboot the app.
3. Add secrets in the app's **Secrets** settings:
   ```toml
   OPENROUTER_API_KEY = "sk-or-..."
   GITHUB_PERSONAL_ACCESS_TOKEN = "github_pat_..."   # optional
   ```
4. Deploy.

Deployment files in the repository root:

- `requirements.txt` installs the Python packages, including `anthropic`, `mcp`, `streamlit`, and `uv`. `uv` provides `uvx` for the fetch MCP server.
- `packages.txt` lists `nodejs` and `npm`. Streamlit Community Cloud installs listed OS packages with `apt-get`; this provides `npx` for the GitHub and filesystem MCP servers. Because the filesystem server is pinned to `1.0.0` (no Node.js 24 requirement), the host's Debian `nodejs` package does not need to be version 24. Node.js 18 or newer is recommended; the pinned MCP servers were verified with Node.js 18.20.8 and 24.13.0.

The Community Cloud deployment itself was not run as part of this change. If an MCP server still cannot start on the host, the app shows that server as failed or skipped and still answers with the remaining tools.

## Troubleshooting

- **`Command not found: 'npx'`** — Node.js/npm is missing on the host. Install Node.js (18 or newer) and npm locally, or keep `nodejs` and `npm` in `packages.txt` on Streamlit Community Cloud.
- **`Command not found: 'uvx'`** — Install the Python dependencies from `requirements.txt` (which includes `uv`) or install uv separately.
- **Filesystem or GitHub server fails on a deployment host** — Check the server status warning shown in the chat. Both servers need `npx` from Node.js/npm. The pinned filesystem server `1.0.0` avoids the Node.js 24 requirement of 2.x; if the host's Node.js is older than 18, install a newer Node.js.
- **GitHub server skipped** — Set `GITHUB_PERSONAL_ACCESS_TOKEN` in the environment or Streamlit secrets, then restart the app or rerun the request.
- **Fetch server times out on first use** — `uvx` downloads the package and its Python dependencies on first start. Raise `MCP_CONNECT_TIMEOUT_SECONDS` and try again.
- **`ModuleNotFoundError: No module named 'pytest'` with a traceback pointing at `tests/test_agent_forge.py`** — The Streamlit app's **Main file path** is set to the test file. Set it to `streamlit_app.py` or `multi-mcp-agent-router-main/agent_forge.py`, save, and reboot the app. `pytest` is a development dependency in `requirements-dev.txt` and is not installed in production.
- **OpenRouter 402 (not enough credits)** — OpenRouter rejected the request because the account cannot afford the requested `max_tokens`. Lower **Max response tokens** in the sidebar (or set `OPENROUTER_MAX_TOKENS`), or add credits at <https://openrouter.ai/settings/credits>. The default is now 2048 tokens.
- **OpenRouter 401** — Check the key entered in the sidebar or `OPENROUTER_API_KEY`. OpenRouter 404 usually means the selected model ID is not available; update **OpenRouter model** or `OPENROUTER_MODEL`.

## Testing

Install the development requirements and run the mocked test suite from the repository root:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests mock OpenRouter and the MCP client, so they need no OpenRouter API key, GitHub token, network access, Node.js, or running MCP servers. They cover per-server MCP startup failures, `mcp` 2.x tool schema conversion, skipping the GitHub server without a token, configuration key lookup and redaction, and a mocked tool-call turn through the agent loop.

## Security considerations

- Treat the OpenRouter API key and GitHub token as secrets. Do not put them in source files, commit them, or paste them into shared logs.
- The app never logs requests, keys, or tokens. Tool output is sent back to the model as tool results, not executed.
- The GitHub MCP server can access repositories allowed by the provided token; use a token with the minimum scopes needed.
- The filesystem MCP server can read and write under its configured root. On a local machine, the default is the system temp directory.
- The specialist pattern limits which tools each agent receives, but it does not sandbox MCP servers. Review each server's permissions and require human approval for destructive or externally visible actions.
- The sensitive-tool guard from the larger router version is not part of this single-file app; the model can call any tool discovered for its specialist.

## License

Apache License 2.0. See [LICENSE](multi-mcp-agent-router-main/LICENSE).

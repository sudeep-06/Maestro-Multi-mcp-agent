<div align="center">

# Maestro

### Multi-MCP Agent Router — specialist agents, precisely routed

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MCP](https://img.shields.io/badge/Protocol-MCP-6B5CE7)](https://modelcontextprotocol.io/)
[![OpenRouter](https://img.shields.io/badge/LLM-OpenRouter-6467F2)](https://openrouter.ai/)

</div>

Maestro is a Streamlit app that routes each request to one of four specialist agents. Each specialist has its own system prompt and its own narrowly scoped MCP servers. Maestro starts only that specialist's servers over stdio, discovers their tools, and lets the model call them through OpenRouter's Anthropic-compatible Messages API using the Anthropic Python SDK.

The interface uses a restrained Apple-inspired design system (SF-style typography, translucent sidebar, soft surfaces, rounded cards, status chips, and a **How it works** modal sheet).

## How it works

Open **How it works** in the main app, sidebar, or landing page for the interactive walkthrough. In short:

```text
  User request
       │
       ▼
  Weighted intent router (Auto-Route)  ──or──  Manual agent choice
       │
       ▼
  Specialist agent (own system prompt)
       │
       ▼
  Scoped stdio MCP servers (only this agent's servers start)
       │
       ▼
  Anthropic SDK ──► OpenRouter Messages API
       │
       ▼
  Tool-use loop (real MCP tool results fed back to the model)
       │
       ▼
  Grounded answer + MCP server status chips
```

1. **Route.** In **Auto-Route**, `classify_query()` scores weighted word-boundary keywords for security, code, BIM, and research; critical security terms win ties. In **Manual**, choose the specialist in the sidebar.
2. **Authorize.** If no OpenRouter API key is present, Maestro shows a setup callout and sends nothing; no MCP server starts. The sidebar has a **Verify key** check against OpenRouter's `/api/v1/key` endpoint.
3. **Start only the needed MCP servers.** `connect_mcp_servers()` starts each server independently with a startup timeout. A missing command, missing credential, timeout, or crash is isolated to that server and reported as `failed` or `skipped`; other servers continue.
4. **Call OpenRouter.** `Anthropic(api_key=..., base_url=..., default_headers=...)` sends the specialist's system prompt, that agent's recent conversation history, the temperature and max-token settings, and the discovered tools as Anthropic tool definitions to `https://openrouter.ai/api/v1/messages`.
5. **Run the tool loop.** `tool_use` blocks are dispatched to the matching MCP session, and real tool output is returned as `tool_result` blocks until the model produces final text. The loop is capped by `AGENT_MAX_TOOL_ROUNDS` (default 8) and then asks the model for a grounded final answer without tools.
6. **Show the result.** Maestro renders the answer, a status chip per MCP server, and saves the user/assistant text pair in that specialist's history. All server processes and sessions are closed in LIFO order when the run ends.

The app does not stream tokens; it waits for each model response and shows the final answer. Prompts instruct the model to ground claims in actual tool output, cite fetched URLs, and explicitly state what could not be verified instead of guessing.

## Specialist agents

| Specialist | Intended work | MCP servers |
|---|---|---|
| Code Reviewer | Inspect code and suggest improvements | GitHub, filesystem |
| Security Auditor | Review code and web content for security concerns | GitHub, fetch |
| Researcher | Gather and organize information | Fetch, filesystem |
| BIM Engineer | Handle BIM/Revit-related tasks | Filesystem |

## UI highlights

- **Landing page** with one-click specialist prompts and a four-step flow preview.
- **How it works** modal sheet (main button, sidebar button, and landing-page button) with the six-step architecture flow and agent/tool matrix.
- **Connection panel** in the sidebar: masked key input, **Verify key** (shows key label/usage/limit), curated tool-capable OpenRouter model list plus custom model ID, max tokens, temperature, and **New chat**.
- **Transparent MCP status**: connected / failed / skipped chips with details, so degraded tool availability never hides the answer.

## Prerequisites

- **Python 3.11 or newer** (validated on Python 3.12).
- **OpenRouter API key** from <https://openrouter.ai/keys>. An Anthropic API key is not used.
- **Node.js and npm** (which provide `npx`) for the GitHub and filesystem MCP servers. `packages.txt` installs `nodejs` and `npm` on Streamlit Community Cloud. The filesystem server is pinned to `@modelcontextprotocol/server-filesystem@1.0.0` (no Node.js 24 engine requirement); the bundled setup was verified on Node.js 18.20.8 and 24.13.0.
- **uv** (which provides `uvx`) for the fetch MCP server. `requirements.txt` installs `uv`.
- **GitHub personal access token** (optional) for the GitHub MCP server. Without it, the server is skipped with a warning.
- **Network access** for OpenRouter, the first `npx`/`uvx` package download, and remote fetches.

## Configuration

Settings are read from the sidebar first (for key, model, max tokens, and temperature), then environment variables, then Streamlit secrets. Never commit secrets.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENROUTER_API_KEY` | Yes (or sidebar) | — | OpenRouter API key. Also read from Streamlit secrets. |
| `OPENROUTER_MODEL` | No | `anthropic/claude-sonnet-4.5` | OpenRouter model ID. Also selectable in the sidebar. |
| `OPENROUTER_BASE_URL` | No | `https://openrouter.ai/api` | Anthropic-compatible API base URL (the SDK appends `/v1/messages`). |
| `OPENROUTER_MAX_TOKENS` | No | `2048` | Maximum response tokens per model call. Lower if OpenRouter returns HTTP 402. |
| `OPENROUTER_TIMEOUT_SECONDS` | No | `90` | Request timeout for OpenRouter calls. |
| `GITHUB_PERSONAL_ACCESS_TOKEN` | No | — | Passed only to the GitHub MCP server. Also read from secrets. |
| `MCP_FILESYSTEM_ROOT` | No | System temp directory | Directory the filesystem MCP server can access. |
| `MCP_CONNECT_TIMEOUT_SECONDS` | No | `45` | Timeout for starting one MCP server. |
| `MCP_TOOL_TIMEOUT_SECONDS` | No | `60` | Timeout for one MCP tool call. |
| `MCP_MAX_RESULT_CHARS` | No | `20000` | Maximum tool result characters returned to the model. |
| `AGENT_MAX_TOOL_ROUNDS` | No | `8` | Maximum tool-call rounds per request. |

The sidebar model list contains tool-capable OpenRouter models (including the default `anthropic/claude-sonnet-4.5`); **Custom model ID…** accepts any other OpenRouter model ID. OpenRouter model availability and tool-calling support can change.

### Secret handling

- The sidebar key field is masked. The key is sent only to the configured OpenRouter base URL, is not logged or written to disk by the app, and is cleared when the browser session ends.
- Error text shown in the UI passes through `redact_secrets()`, which removes the current key/token values and strings matching common OpenRouter, Anthropic, and GitHub token prefixes.
- MCP subprocesses receive the MCP default environment plus only explicitly declared variables. The OpenRouter API key is never passed to MCP servers.
- `.gitignore` excludes `.env` and `.streamlit/secrets.toml`.

## MCP server configuration

| Server | Command | Used by | Requirements |
|---|---|---|---|
| `github` | `npx -y @modelcontextprotocol/server-github@2025.4.8` | Code Reviewer, Security Auditor | `npx` and `GITHUB_PERSONAL_ACCESS_TOKEN`. Skipped with a warning if the token is unset. The npm package is archived; this is its final release. |
| `filesystem` | `npx -y @modelcontextprotocol/server-filesystem@1.0.0 <root>` | Code Reviewer, Researcher, BIM Engineer | `npx` and Node.js 18+. `<root>` is `MCP_FILESYSTEM_ROOT` or the system temp directory. |
| `fetch` | `uvx mcp-server-fetch==2026.12.18` | Security Auditor, Researcher | `uvx` (from `uv`), official Python fetch server. |

Notes:

- Earlier versions used `npx -y @modelcontextprotocol/server-fetch`, which is not published on npm (HTTP 404). The fetch server now uses the official Python package.
- All bundled server versions are pinned to releases tested with `mcp` 2.4.1. `npx` and `uvx` download packages on first use, so the first start can take longer; raise `MCP_CONNECT_TIMEOUT_SECONDS` if needed.
- MCP startup and tool calls use `asyncio.timeout` in the same task as the AnyIO cancel scopes inside `mcp`'s stdio client. This isolates timeouts to the affected server, keeps sessions usable after a tool timeout, and closes subprocesses cleanly instead of leaking them or crashing with `CancelledError`.
- Tool names are sanitized to Anthropic's allowed `[A-Za-z0-9_-]{1,64}` format and namespaced on collisions; aliases still call the original MCP tool name.
- MCP servers run with the permissions of the host process. Review the filesystem root and server configs before use.

## Installation and local run

```bash
git clone https://github.com/sudeep-06/Multi-mcp-agent.git
cd Multi-mcp-agent
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export OPENROUTER_API_KEY="sk-or-..."
export GITHUB_PERSONAL_ACCESS_TOKEN="github_pat_..."   # optional

streamlit run streamlit_app.py
```

Open the printed URL (default <http://localhost:8501>), enter or confirm the key, optionally click **Verify key** and **How it works**, and send a request. You can also run `streamlit run multi-mcp-agent-router-main/agent_forge.py` directly; the root `streamlit_app.py` is the recommended entry point.

### Local Streamlit secrets

Instead of environment variables, create `.streamlit/secrets.toml` in the repository root or next to `agent_forge.py`:

```toml
OPENROUTER_API_KEY = "sk-or-..."
GITHUB_PERSONAL_ACCESS_TOKEN = "github_pat_..."   # optional
```

## Deployment

### Streamlit Community Cloud

1. Push this repository to GitHub.
2. Create an app with **Main file path:** `streamlit_app.py` and **Python version:** 3.11 or newer (validated on 3.12).
   Do **not** set the main file path to `tests/test_agent_forge.py` or `tests/test_ui.py`; `pytest` is a development dependency in `requirements-dev.txt` and is not installed in production.
3. In the app's **Secrets** settings, add `OPENROUTER_API_KEY` (and optionally `GITHUB_PERSONAL_ACCESS_TOKEN`).
4. Deploy.

Deployment files in the repository root:

- `requirements.txt` — Python dependencies including `anthropic`, `mcp`, `streamlit`, and `uv` (provides `uvx`).
- `packages.txt` — `nodejs` and `npm`, installed by Streamlit Community Cloud via apt to provide `npx`.
- `.streamlit/config.toml` — Apple-inspired light theme, minimal toolbar, usage stats disabled.
- `.github/workflows/ci.yml` — runs the mocked pytest suite on Python 3.11 and 3.12 for pushes to `main` and pull requests.

### Docker (self-hosted)

```bash
docker build -t maestro .
docker run --rm -p 8501:8501 \
  -e OPENROUTER_API_KEY="sk-or-..." \
  -e GITHUB_PERSONAL_ACCESS_TOKEN="github_pat_..." \
  maestro
```

The image uses `python:3.12-slim` with `nodejs`/`npm`, installs `requirements.txt`, and includes a health check on `/_stcore/health`. MCP subprocesses inherit only safe defaults plus explicitly declared variables.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The mocked test suite needs no API key, GitHub token, network access, Node.js, or running MCP servers. It covers per-server MCP startup failures and timeouts, `mcp` 2.x tool schema conversion, tool-name sanitization/collisions, skipping GitHub without a token, config lookup and redaction, routing accuracy, tool-round limits, OpenRouter error messages, history trimming, and Streamlit UI/flow rendering via `AppTest`.

## Troubleshooting

- **`Command not found: 'npx'`** — Node.js/npm is missing. Install Node.js 18+ and npm locally, or keep `nodejs` and `npm` in `packages.txt` on Streamlit Community Cloud.
- **`Command not found: 'uvx'`** — Install `requirements.txt` (which includes `uv`) or install uv separately.
- **MCP server failed or skipped** — Expand the status chip details in the chat. GitHub requires `GITHUB_PERSONAL_ACCESS_TOKEN`; filesystem/fetch require `npx`/`uvx`; first-use package downloads may need a higher `MCP_CONNECT_TIMEOUT_SECONDS`.
- **`ModuleNotFoundError: No module named 'pytest'` with a traceback pointing at `tests/`** — The Streamlit **Main file path** is set to a test file. Change it to `streamlit_app.py`, save, and reboot.
- **OpenRouter 402 (not enough credits)** — Lower **Max response tokens** in the sidebar (or set `OPENROUTER_MAX_TOKENS`), or add credits at <https://openrouter.ai/settings/credits>.
- **OpenRouter 401 / 404** — 401 means the key is invalid or missing; check the sidebar key or `OPENROUTER_API_KEY`. 404 usually means the selected model ID is unavailable; pick another model or set `OPENROUTER_MODEL`.
- **OpenRouter 400 / 422** — The model may not support tool calling or the request exceeded limits; try a tool-capable model from the sidebar or lower max tokens.

## Security considerations

- Treat the OpenRouter API key and GitHub token as secrets. Do not commit them or paste them into shared logs.
- The app never logs requests, keys, or tokens. Tool output is sent back to the model as tool results, not executed.
- The GitHub MCP server can access repositories allowed by its token; use minimal scopes.
- The filesystem MCP server can read and write under its configured root (system temp by default locally).
- The specialist pattern limits which tools each agent receives, but does not sandbox MCP servers. Review server permissions and require human approval for destructive or externally visible actions.

## License

Apache License 2.0. See [LICENSE](multi-mcp-agent-router-main/LICENSE).

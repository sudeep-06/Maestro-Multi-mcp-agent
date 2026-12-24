<div align="center">

# 🧭 Multi-MCP Agent Router

### Route requests to specialist agents with narrowly scoped MCP tool access

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![MCP](https://img.shields.io/badge/Protocol-MCP-6B5CE7)](https://modelcontextprotocol.io/)
[![Anthropic](https://img.shields.io/badge/LLM-Claude-D97757)](https://www.anthropic.com/)

</div>

## Overview

Multi-MCP Agent Router is a Streamlit demonstration of a specialist-agent architecture. Instead of giving one general-purpose agent access to every tool, the router directs a request to a domain-specific agent with the MCP servers relevant to its task.

The included specialists cover code review, security auditing, research and BIM/Revit workflows.

## Specialist agents

| Specialist | Intended work | Example tool access |
|---|---|---|
| Code Reviewer | Inspect code and suggest improvements | GitHub, filesystem |
| Security Auditor | Review code for security concerns | GitHub, fetch |
| Researcher | Gather and organize information | Fetch, filesystem |
| BIM Engineer | Handle BIM/Revit-related tasks | Custom MCP integration |

## Routing architecture

```text
                 User request
                      │
                      ▼
                 Intent router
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
              Claude response stream
                      │
                      ▼
                Streamlit UI
```

## Features

- Four specialist agents: Code Reviewer, Security Auditor, Researcher and BIM Engineer.
- Automatic routing based on request type, with manual agent selection.
- Separate MCP tool connections for each specialist.
- Streaming responses through the Anthropic API.
- Per-agent conversation history within a session.

## Prerequisites

- Python 3.10 or newer.
- Anthropic API key.
- MCP servers configured for the tools you intend to use.
- Optional MCP servers can be omitted where the application supports it.

## Installation

```bash
git clone https://github.com/sudeep-06/multi-mcp-agent-router.git
cd multi-mcp-agent-router
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set the Anthropic API key and configure MCP server connections using the settings expected by `agent_forge.py`. Do not commit credentials or local machine paths.

## Run the app

```bash
streamlit run agent_forge.py
```

Open the Streamlit URL printed in the terminal.

## Design and security considerations

The specialist pattern reduces unnecessary tool exposure, but it does not by itself guarantee isolation or safe execution. Review each MCP server's permissions, validate tool inputs, and require human approval for destructive or externally visible actions. Treat retrieved tool output as untrusted data.

## License

See [LICENSE](LICENSE).

"""Mocked pytest suite for the Multi-MCP Agent Forge app.

No API keys, network access, Node.js, or running MCP servers are needed.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.types import Tool as MCPTool

APP_DIR = Path(__file__).resolve().parents[1] / "multi-mcp-agent-router-main"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import agent_forge as af  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    """Keep tests independent of real environment variables and secrets."""
    for name in (
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENROUTER_BASE_URL",
        "GITHUB_PERSONAL_ACCESS_TOKEN",
        "MCP_CONNECT_TIMEOUT_SECONDS",
        "MCP_TOOL_TIMEOUT_SECONDS",
        "MCP_MAX_RESULT_CHARS",
        "AGENT_MAX_TOOL_ROUNDS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(af.st, "secrets", {}, raising=False)


class _FakeTransport:
    def __init__(self, error: BaseException | None = None):
        self._error = error

    async def __aenter__(self):
        if self._error is not None:
            raise self._error
        return (object(), object())

    async def __aexit__(self, *exc_info):
        return False


class _FakeSession:
    def __init__(self, tools):
        self._tools = tools

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def initialize(self):
        return None

    async def list_tools(self):
        return SimpleNamespace(tools=self._tools)


class _ApiError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def test_per_server_mcp_startup_failures_do_not_block_other_servers(monkeypatch):
    agent = af.Agent(
        name="Test",
        description="",
        system_prompt="",
        mcp_servers=(
            af.MCPServerConfig(name="missing", command="missing-cmd"),
            af.MCPServerConfig(name="crashing", command="npx", args=("fail",)),
            af.MCPServerConfig(name="working", command="uvx", args=("mcp-server-fetch",)),
        ),
    )
    monkeypatch.setattr(
        af.shutil,
        "which",
        lambda command: None if command == "missing-cmd" else f"/usr/bin/{command}",
    )

    def fake_transport(params):
        if params.args and params.args[0] == "fail":
            error = ExceptionGroup(
                "unhandled errors in a TaskGroup",
                [RuntimeError("spawn exploded")],
            )
            return _FakeTransport(error)
        return _FakeTransport()

    tool = MCPTool(
        name="read_file",
        description="Read a file",
        input_schema={"type": "object", "properties": {}},
    )
    monkeypatch.setattr(af, "stdio_client", fake_transport)
    monkeypatch.setattr(af, "ClientSession", lambda read, write: _FakeSession([tool]))

    async def scenario():
        stacks, tools, sessions, statuses = await af.connect_mcp_servers(agent)
        for stack in stacks:
            await stack.aclose()
        return tools, sessions, statuses

    tools, sessions, statuses = asyncio.run(scenario())
    by_name = {status.name: status for status in statuses}

    assert by_name["missing"].state == "failed"
    assert "Command not found: 'missing-cmd'" in by_name["missing"].detail
    assert by_name["crashing"].state == "failed"
    assert "RuntimeError: spawn exploded" in by_name["crashing"].detail
    assert by_name["working"].state == "connected"
    assert by_name["working"].tools == ("read_file",)
    assert [tool["name"] for tool in tools] == ["read_file"]
    assert list(sessions) == ["read_file"]


def test_mcp_2_tool_schema_conversion():
    schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    }
    tool = MCPTool(name="read_file", description="Read a file", input_schema=schema)
    assert af.mcp_tool_to_anthropic(tool) == {
        "name": "read_file",
        "description": "Read a file",
        "input_schema": schema,
    }

    legacy_tool = SimpleNamespace(name="legacy", description=None, inputSchema=schema)
    assert af.mcp_tool_to_anthropic(legacy_tool) == {
        "name": "legacy",
        "description": "",
        "input_schema": schema,
    }

    no_schema_tool = SimpleNamespace(name="no_schema", description="No schema", input_schema=None)
    assert af.mcp_tool_to_anthropic(no_schema_tool)["input_schema"] == {
        "type": "object",
        "properties": {},
    }


def test_github_server_is_skipped_without_token(monkeypatch):
    agent = af.Agent(
        name="GitHub only",
        description="",
        system_prompt="",
        mcp_servers=(af._github_server(),),
    )

    def fail_if_called(command):
        raise AssertionError("No command should be looked up when the token is missing")

    monkeypatch.setattr(af.shutil, "which", fail_if_called)

    stacks, tools, sessions, statuses = asyncio.run(af.connect_mcp_servers(agent))

    assert stacks == []
    assert tools == []
    assert sessions == {}
    assert len(statuses) == 1
    status = statuses[0]
    assert status.name == "github"
    assert status.state == "skipped"
    assert "GITHUB_PERSONAL_ACCESS_TOKEN" in status.detail


def test_key_lookup_prefers_env_then_secrets_then_default(monkeypatch):
    assert af.get_config_value("OPENROUTER_API_KEY", "fallback") == "fallback"

    monkeypatch.setattr(af.st, "secrets", {"OPENROUTER_API_KEY": " secret-key "})
    assert af.get_config_value("OPENROUTER_API_KEY") == "secret-key"

    monkeypatch.setenv("OPENROUTER_API_KEY", " env-key ")
    assert af.get_config_value("OPENROUTER_API_KEY") == "env-key"


def test_redaction_hides_explicit_and_pattern_keys():
    explicit = "sk-or-v1-explicitsecret1234567890"
    text = (
        f"key {explicit} and sk-ant-api03-abcdef123456 and ghp_abc123456789 "
        "and github_pat_abc123456789 and status ok"
    )
    redacted = af.redact_secrets(text, [explicit])

    assert explicit not in redacted
    assert "sk-ant-api03-abcdef123456" not in redacted
    assert "ghp_abc123456789" not in redacted
    assert "github_pat_abc123456789" not in redacted
    assert redacted.count("[redacted]") == 4
    assert "status ok" in redacted

    message = af._friendly_error(
        _ApiError(f"auth failed for {explicit}", 401),
        [explicit],
    )
    assert "HTTP 401" in message
    assert explicit not in message


def test_low_credit_error_suggests_lowering_max_tokens():
    message = af._friendly_error(
        _ApiError("Error code: 402 - {'error': {'type': 'billing_error'}}", 402),
        [],
    )
    assert "HTTP 402" in message
    assert "Max response tokens" in message
    assert "https://openrouter.ai/settings/credits" in message


def test_mocked_tool_call_turn_through_agent_loop(monkeypatch):
    class Block:
        def __init__(self, **fields):
            self.__dict__.update(fields)

        def model_dump(self, exclude_none=True):
            return dict(self.__dict__)

    class Response:
        def __init__(self, content, stop_reason):
            self.content = content
            self.stop_reason = stop_reason

    class FakeSession:
        def __init__(self):
            self.calls = []

        async def call_tool(self, name, arguments):
            self.calls.append((name, arguments))
            return SimpleNamespace(content=[SimpleNamespace(text="file says hello")], isError=False)

    class FakeMessages:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            # Snapshot messages: the agent loop reuses and extends this list.
            self.calls.append({**kwargs, "messages": list(kwargs.get("messages", []))})
            if len(self.calls) == 1:
                return Response(
                    [
                        Block(
                            type="tool_use",
                            id="toolu_1",
                            name="read_file",
                            input={"path": "notes.txt"},
                        )
                    ],
                    "tool_use",
                )
            return Response([Block(type="text", text="The file says hello.")], "end_turn")

    session = FakeSession()
    tools = [
        {
            "name": "read_file",
            "description": "Read a file",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
        }
    ]
    statuses = [
        af.MCPServerStatus("filesystem", "connected", "1 tool(s) available", ("read_file",))
    ]

    async def fake_connect(agent):
        return [], tools, {"read_file": session}, statuses

    monkeypatch.setattr(af, "connect_mcp_servers", fake_connect)

    client = SimpleNamespace(messages=FakeMessages())
    result = asyncio.run(
        af.run_agent_async(
            client,
            af.AGENTS["code_reviewer"],
            "Read notes.txt",
            [],
            model="anthropic/claude-sonnet-4.5",
            max_tokens=256,
        )
    )

    assert result.text == "The file says hello."
    assert result.server_statuses == statuses
    assert session.calls == [("read_file", {"path": "notes.txt"})]

    first, second = client.messages.calls
    assert first["model"] == "anthropic/claude-sonnet-4.5"
    assert first["max_tokens"] == 256
    assert first["system"] == af.AGENTS["code_reviewer"].system_prompt
    assert first["tools"] == tools
    assert first["messages"] == [{"role": "user", "content": "Read notes.txt"}]

    assistant_message = second["messages"][-2]
    tool_message = second["messages"][-1]
    assert assistant_message["role"] == "assistant"
    assert assistant_message["content"][0]["type"] == "tool_use"
    assert assistant_message["content"][0]["name"] == "read_file"
    assert tool_message["role"] == "user"
    assert tool_message["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": "file says hello",
        }
    ]

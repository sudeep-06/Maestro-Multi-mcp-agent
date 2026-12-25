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
    assert "temperature" not in first


def test_connect_timeout_is_isolated_and_other_servers_still_connect(monkeypatch):
    agent = af.Agent(
        name="Timeout",
        description="",
        system_prompt="",
        mcp_servers=(
            af.MCPServerConfig(name="slow", command="npx", args=("slow",)),
            af.MCPServerConfig(name="fast", command="uvx", args=("fast",)),
        ),
    )
    monkeypatch.setenv("MCP_CONNECT_TIMEOUT_SECONDS", "0.05")
    monkeypatch.setattr(af.shutil, "which", lambda command: f"/usr/bin/{command}")

    class SlowTransport:
        async def __aenter__(self):
            await asyncio.sleep(5)
            return (object(), object())

        async def __aexit__(self, *exc_info):
            return False

    def fake_transport(params):
        if params.args and params.args[0] == "slow":
            return SlowTransport()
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
        try:
            return tools, sessions, statuses
        finally:
            # AnyIO cancel scopes are nested in the task: close in LIFO order.
            for stack in reversed(stacks):
                await stack.aclose()

    tools, sessions, statuses = asyncio.run(scenario())
    by_name = {status.name: status for status in statuses}

    assert by_name["slow"].state == "failed"
    assert "Timed out" in by_name["slow"].detail
    assert by_name["fast"].state == "connected"
    assert by_name["fast"].tools == ("read_file",)
    assert list(sessions) == ["read_file"]


def test_tool_names_are_sanitized_and_collisions_are_namespaced(monkeypatch):
    agent = af.Agent(
        name="Tools",
        description="",
        system_prompt="",
        mcp_servers=(
            af.MCPServerConfig(name="alpha", command="npx", args=("alpha",)),
            af.MCPServerConfig(name="beta", command="npx", args=("beta",)),
        ),
    )
    monkeypatch.setattr(af.shutil, "which", lambda command: f"/usr/bin/{command}")

    class RecordingSession(_FakeSession):
        def __init__(self, tools, label):
            super().__init__(tools)
            self.label = label
            self.calls = []

        async def call_tool(self, name, arguments):
            self.calls.append((name, arguments))
            return SimpleNamespace(content=[], isError=False)

    alpha_tool = MCPTool(
        name="read.file",
        description="Read",
        input_schema={"type": "object", "properties": {}},
    )
    beta_tool = MCPTool(
        name="read_file",
        description="Read",
        input_schema={"type": "object", "properties": {}},
    )
    beta_same = MCPTool(
        name="read.file",
        description="Read",
        input_schema={"type": "object", "properties": {}},
    )
    sessions_created = {}

    def fake_transport(params):
        return _FakeTransport()

    def fake_session(read, write):
        # The server label is not passed to ClientSession, so use the order of
        # calls: first two sessions are alpha, the third is beta.
        idx = len(sessions_created)
        tools = [alpha_tool] if idx == 0 else [beta_tool, beta_same]
        session = RecordingSession(tools, "alpha" if idx == 0 else "beta")
        sessions_created[idx] = session
        return session

    monkeypatch.setattr(af, "stdio_client", fake_transport)
    monkeypatch.setattr(af, "ClientSession", fake_session)

    async def scenario():
        stacks, tools, session_map, statuses = await af.connect_mcp_servers(agent)
        calls = []
        for exposed_name, session in session_map.items():
            await session.call_tool(exposed_name, {"x": 1})
        for session in sessions_created.values():
            calls.extend(session.calls)
        for stack in reversed(stacks):
            await stack.aclose()
        return tools, session_map, statuses, calls

    tools, session_map, statuses, calls = asyncio.run(scenario())
    names = [tool["name"] for tool in tools]
    for name in names:
        assert af.re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)

    # read.file -> read_file from alpha; beta's read_file and read.file are renamed.
    assert names[0] == "read_file"
    assert len(set(names)) == 3
    assert set(session_map) == set(names)
    assert all(status.state == "connected" for status in statuses)
    # Aliases still call the original MCP tool names.
    assert ("read.file", {"x": 1}) in calls


def test_max_tool_rounds_requests_final_answer_without_tools(monkeypatch):
    monkeypatch.setenv("AGENT_MAX_TOOL_ROUNDS", "1")

    class Block:
        def __init__(self, **fields):
            self.__dict__.update(fields)

    class Response:
        def __init__(self, content, stop_reason):
            self.content = content
            self.stop_reason = stop_reason

    class FakeSession:
        async def call_tool(self, name, arguments):
            return SimpleNamespace(content=[SimpleNamespace(text="partial data")], isError=False)

    class FakeMessages:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append({**kwargs, "messages": list(kwargs.get("messages", []))})
            if "tools" in kwargs:
                return Response(
                    [Block(type="tool_use", id=f"toolu_{len(self.calls)}", name="read_file", input={})],
                    "tool_use",
                )
            return Response([Block(type="text", text="Final synthesized answer.")], "end_turn")

    async def fake_connect(agent):
        return [], [{"name": "read_file", "description": "", "input_schema": {}}], {"read_file": FakeSession()}, []

    monkeypatch.setattr(af, "connect_mcp_servers", fake_connect)
    client = SimpleNamespace(messages=FakeMessages())
    result = asyncio.run(
        af.run_agent_async(
            client,
            af.AGENTS["code_reviewer"],
            "Read notes",
            [],
            model="test/model",
            max_tokens=128,
            temperature=0.2,
        )
    )

    assert result.text.startswith("Final synthesized answer.")
    assert "tool rounds" in result.text
    assert len(client.messages.calls) == 3
    assert client.messages.calls[0]["temperature"] == 0.2
    final_call = client.messages.calls[-1]
    assert "tools" not in final_call
    assert "tool-call limit" in final_call["messages"][-1]["content"]
    # The assistant message before the nudge must not contain unanswered tool_use blocks.
    assert all(block["type"] != "tool_use" for block in final_call["messages"][-2]["content"])


def test_serialize_content_blocks_keeps_only_safe_anthropic_fields():
    blocks = [
        {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}},
        {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}, "extra": 1},
        {"type": "thinking", "thinking": "secret thoughts", "signature": "sig"},
    ]
    assert af._serialize_content_blocks(blocks) == [
        {"type": "text", "text": "hello"},
        {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}},
    ]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Who is the author of this paper?", "researcher"),
        ("Review this process for bugs", "code_reviewer"),
        ("Check this code for SQL injection vulnerabilities", "security_auditor"),
        ("Design a BIM clash detection workflow in Revit", "bim_engineer"),
        ("Explain software architecture and refactor this code", "code_reviewer"),
        ("Summarize the latest AI news", "researcher"),
        ("Set up authentication and authorization checks", "security_auditor"),
        ("Analyze the login handler for XSS and CSRF", "security_auditor"),
        ("Open a pull request review for the refactor", "code_reviewer"),
    ],
)
def test_classify_query_routes_by_weighted_keywords(query, expected):
    assert af.classify_query(query) == expected


def test_friendly_error_explains_timeouts_and_connection_failures():
    class APITimeoutError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    timeout_message = af._friendly_error(APITimeoutError("read timed out"), [])
    assert "timed out" in timeout_message.lower()
    connection_message = af._friendly_error(APIConnectionError("refused"), [])
    assert "Could not connect" in connection_message


def test_format_key_info_summarizes_usage_and_limit():
    text = af._format_key_info(
        {"label": "my-key", "usage": 1.25, "limit": 10.0, "is_free_tier": False}
    )
    assert "my-key" in text
    assert "$1.2500" in text
    assert "$10.00" in text

    unlimited = af._format_key_info({"label": "dev", "usage": 0.0, "limit": None})
    assert "no spend limit" in unlimited


def test_trim_history_keeps_recent_user_assistant_pairs():
    history = [
        {"role": "assistant", "content": "orphan"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "q3"},
    ]
    trimmed = af._trim_history(history, max_messages=3)
    assert trimmed[0]["role"] == "user"
    assert trimmed[-1]["content"] == "q3"
    assert all(item["role"] in {"user", "assistant"} for item in trimmed)

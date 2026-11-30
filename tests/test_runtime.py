import json

import pytest

from zackagent.agent import AgentRuntime
from zackagent.llm import Message, ScriptedProvider, ToolCall
from zackagent.tools import Tool, ToolRegistry

ADD_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"],
}


def registry_with_add(calls=None) -> ToolRegistry:
    registry = ToolRegistry()

    def add(a, b):
        if calls is not None:
            calls.append((a, b))
        return a + b

    registry.register(Tool("add", "Add two integers", add, ADD_SCHEMA))
    return registry


def test_plain_answer_completes_in_one_step():
    provider = ScriptedProvider([Message("assistant", "hello")])
    result = AgentRuntime(provider).run("hi")
    assert result.output == "hello"
    assert result.stop_reason == "completed"
    assert result.steps == 1
    # No tools registered -> provider is not offered any tools.
    assert provider.calls[0].tools is None


def test_tool_call_then_answer():
    calls = []
    provider = ScriptedProvider(
        [
            Message("assistant", "", tool_calls=[ToolCall("add", {"a": 2, "b": 3})]),
            Message("assistant", "2 + 3 = 5"),
        ]
    )
    runtime = AgentRuntime(provider, registry_with_add(calls), system_prompt="be brief", model="m")
    result = runtime.run("what is 2+3?")

    assert result.output == "2 + 3 = 5"
    assert result.steps == 2
    assert calls == [(2, 3)]
    second_request = provider.calls[1]
    assert second_request.model == "m"
    assert [m.role for m in second_request.messages] == ["system", "user", "assistant", "tool"]
    assert second_request.messages[-1].content == "5"
    assert second_request.messages[-1].tool_name == "add"
    assert [s.name for s in provider.calls[0].tools] == ["add"]
    assert [e.type for e in result.events] == [
        "model_response",
        "tool_call",
        "tool_result",
        "model_response",
    ]


def test_unregistered_tool_is_not_executed_and_error_is_fed_back():
    provider = ScriptedProvider(
        [
            Message("assistant", "", tool_calls=[ToolCall("shell", {"cmd": "rm -rf /"})]),
            Message("assistant", "sorry"),
        ]
    )
    result = AgentRuntime(provider, registry_with_add()).run("do it")
    tool_msg = provider.calls[1].messages[-1]
    assert tool_msg.role == "tool"
    assert "Unknown tool" in json.loads(tool_msg.content)["error"]
    assert result.events[2].data["ok"] is False


def test_invalid_arguments_are_reported_to_model():
    calls = []
    provider = ScriptedProvider(
        [
            Message("assistant", "", tool_calls=[ToolCall("add", {"a": "x"})]),
            Message("assistant", "oops"),
        ]
    )
    AgentRuntime(provider, registry_with_add(calls)).run("add")
    assert calls == []
    assert "Invalid arguments" in provider.calls[1].messages[-1].content


def test_max_steps_stops_runaway_loop():
    loop = [Message("assistant", "", tool_calls=[ToolCall("add", {"a": 1, "b": 1})])] * 5
    provider = ScriptedProvider(loop)
    result = AgentRuntime(provider, registry_with_add(), max_steps=3).run("loop")
    assert result.stop_reason == "max_steps"
    assert result.steps == 3
    assert len(provider.calls) == 3


def test_history_is_included():
    provider = ScriptedProvider([Message("assistant", "ok")])
    AgentRuntime(provider).run("next", history=[Message("user", "first"), Message("assistant", "r")])
    assert [m.content for m in provider.calls[0].messages] == ["first", "r", "next"]


def test_invalid_max_steps():
    with pytest.raises(ValueError):
        AgentRuntime(ScriptedProvider([]), max_steps=0)

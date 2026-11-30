import json

import httpx
import pytest

from zackagent.llm import LLMProviderError, Message, OllamaProvider, ToolCall, ToolSpec
from zackagent.llm.ollama import is_loopback_url


@pytest.mark.parametrize(
    "url, expected",
    [
        ("http://127.0.0.1:11434", True),
        ("http://localhost:11434", True),
        ("http://[::1]:11434", True),
        ("http://127.5.5.5", True),
        ("http://192.168.1.10:11434", False),
        ("https://api.example.com", False),
        ("not a url", False),
    ],
)
def test_is_loopback_url(url, expected):
    assert is_loopback_url(url) is expected


def test_remote_endpoint_refused_by_default():
    with pytest.raises(ValueError):
        OllamaProvider("http://192.168.1.10:11434")


def test_remote_endpoint_allowed_when_opted_in():
    OllamaProvider("http://192.168.1.10:11434", allow_remote=True).close()


def _provider(handler) -> OllamaProvider:
    return OllamaProvider(default_model="m", transport=httpx.MockTransport(handler))


def test_chat_sends_tools_and_parses_tool_calls():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "m",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "add", "arguments": {"a": 1, "b": 2}}},
                        {"function": {"name": "add", "arguments": '{"a": 3, "b": 4}'}},
                    ],
                },
            },
        )

    provider = _provider(handler)
    spec = ToolSpec("add", "Add", {"type": "object", "properties": {}})
    history = [
        Message("user", "hi"),
        Message("assistant", "", tool_calls=[ToolCall("add", {"a": 0, "b": 0})]),
        Message("tool", "0", tool_name="add"),
    ]
    response = provider.chat(history, tools=[spec])

    assert seen["path"] == "/api/chat"
    body = seen["body"]
    assert body["model"] == "m" and body["stream"] is False
    assert body["tools"][0]["function"]["name"] == "add"
    assert body["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"a": 0, "b": 0}
    assert body["messages"][2] == {"role": "tool", "content": "0", "tool_name": "add"}

    assert response.message.tool_calls == [
        ToolCall("add", {"a": 1, "b": 2}),
        ToolCall("add", {"a": 3, "b": 4}),
    ]


def test_chat_without_tools_omits_tools_field():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"model": "x", "message": {"role": "assistant", "content": "hello"}})

    response = _provider(handler).chat([Message("user", "hi")], model="x")
    assert "tools" not in seen["body"]
    assert response.message.content == "hello"
    assert response.model == "x"


def test_http_error_becomes_provider_error():
    provider = _provider(lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(LLMProviderError):
        provider.chat([Message("user", "hi")])


def test_connection_error_becomes_provider_error():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMProviderError):
        _provider(handler).list_models()


def test_missing_message_becomes_provider_error():
    with pytest.raises(LLMProviderError):
        _provider(lambda r: httpx.Response(200, json={"done": True})).chat([Message("user", "hi")])


def test_list_models():
    def handler(request):
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "llama3.1:8b"}, {"name": "qwen2.5:7b"}]})

    assert _provider(handler).list_models() == ["llama3.1:8b", "qwen2.5:7b"]

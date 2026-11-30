"""Ollama provider (https://github.com/ollama/ollama), talking to a local server.

Privacy-first: by default the base URL must point at a loopback address, so
conversations never leave the machine by accident. Pass ``allow_remote=True``
to opt out deliberately (e.g. a home server on the LAN).
"""

from __future__ import annotations

import ipaddress
import json
from typing import Any
from urllib.parse import urlparse

import httpx

from zackagent.llm.base import (
    ChatResponse,
    LLMProvider,
    LLMProviderError,
    Message,
    ToolCall,
    ToolSpec,
)


def is_loopback_url(url: str) -> bool:
    host = urlparse(url).hostname
    if host is None:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        default_model: str = "llama3.1:8b",
        *,
        allow_remote: bool = False,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not allow_remote and not is_loopback_url(base_url):
            raise ValueError(
                f"Refusing non-loopback LLM endpoint {base_url!r}; "
                "set allow_remote=True to opt in explicitly."
            )
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    # ------------------------------------------------------------------ API
    def chat(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": [_message_to_wire(m) for m in messages],
            "stream": False,
        }
        if tools:
            payload["tools"] = [_tool_to_wire(t) for t in tools]

        data = self._post("/api/chat", payload)
        wire_msg = data.get("message")
        if not isinstance(wire_msg, dict):
            raise LLMProviderError("Ollama response has no 'message' object")
        return ChatResponse(
            message=_message_from_wire(wire_msg),
            model=str(data.get("model", payload["model"])),
            raw=data,
        )

    def list_models(self) -> list[str]:
        try:
            response = self._client.get("/api/tags")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMProviderError(f"Ollama request failed: {exc}") from exc
        models = response.json().get("models", [])
        return [m["name"] for m in models if isinstance(m, dict) and "name" in m]

    # -------------------------------------------------------------- helpers
    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._client.post(path, json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            raise LLMProviderError(f"Ollama request failed: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise LLMProviderError("Ollama returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise LLMProviderError("Ollama returned an unexpected payload")
        return data


def _tool_to_wire(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _message_to_wire(message: Message) -> dict[str, Any]:
    wire: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        wire["tool_calls"] = [
            {"function": {"name": c.name, "arguments": c.arguments}} for c in message.tool_calls
        ]
    if message.role == "tool" and message.tool_name:
        wire["tool_name"] = message.tool_name
    return wire


def _message_from_wire(wire: dict[str, Any]) -> Message:
    calls: list[ToolCall] = []
    for raw in wire.get("tool_calls") or []:
        fn = raw.get("function", {}) if isinstance(raw, dict) else {}
        name = fn.get("name")
        if not isinstance(name, str):
            continue
        args = fn.get("arguments", {})
        if isinstance(args, str):
            # Some models return arguments as a JSON string.
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        if not isinstance(args, dict):
            args = {"_raw": args}
        calls.append(ToolCall(name=name, arguments=args, id=raw.get("id")))
    return Message(
        role=wire.get("role", "assistant"),
        content=wire.get("content") or "",
        tool_calls=calls,
    )

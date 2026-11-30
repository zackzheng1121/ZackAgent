"""Provider-agnostic LLM interface.

Every provider (Ollama today; others later) converts between these neutral
types and its own wire format, so the agent runtime never depends on a
specific backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


class LLMProviderError(RuntimeError):
    """Raised when a provider cannot fulfil a request."""


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str | None = None


@dataclass(frozen=True)
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # For role == "tool": which tool produced this result.
    tool_name: str | None = None
    tool_call_id: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    """What the model is told about a tool (JSON-schema parameters)."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ChatResponse:
    message: Message
    model: str
    raw: dict[str, Any] | None = None


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> ChatResponse:
        """Send a conversation and return the assistant's next message."""

    @abstractmethod
    def list_models(self) -> list[str]:
        """Return the model names available locally."""

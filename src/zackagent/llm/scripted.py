"""A deterministic provider that replays pre-written responses.

Useful for tests and for exercising the runtime without a model installed.
It records every request it receives in ``calls``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from zackagent.llm.base import ChatResponse, LLMProvider, LLMProviderError, Message, ToolSpec


@dataclass
class RecordedCall:
    messages: list[Message]
    model: str | None
    tools: list[ToolSpec] | None


class ScriptedProvider(LLMProvider):
    name = "scripted"

    def __init__(self, responses: Iterable[Message], model: str = "scripted") -> None:
        self._responses = list(responses)
        self._model = model
        self.calls: list[RecordedCall] = []

    def chat(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> ChatResponse:
        self.calls.append(RecordedCall(list(messages), model, tools))
        if not self._responses:
            raise LLMProviderError("ScriptedProvider has no responses left")
        return ChatResponse(message=self._responses.pop(0), model=model or self._model)

    def list_models(self) -> list[str]:
        return [self._model]

"""Basic agent loop: model -> (tool calls -> tool results)* -> final answer.

The runtime is synchronous and framework-free. It only executes tools that
exist in the ``ToolRegistry`` it was given, and it stops after
``max_steps`` model calls to avoid runaway loops.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from zackagent.llm.base import LLMProvider, Message
from zackagent.tools.registry import ToolRegistry

StopReason = Literal["completed", "max_steps"]


@dataclass(frozen=True)
class AgentEvent:
    type: Literal["model_response", "tool_call", "tool_result"]
    data: dict[str, Any]


@dataclass
class AgentRunResult:
    output: str
    stop_reason: StopReason
    steps: int
    messages: list[Message] = field(default_factory=list)
    events: list[AgentEvent] = field(default_factory=list)


class AgentRuntime:
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry | None = None,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
        max_steps: int = 8,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.provider = provider
        self.tools = tools if tools is not None else ToolRegistry()
        self.model = model
        self.system_prompt = system_prompt
        self.max_steps = max_steps

    def run(self, user_input: str, history: list[Message] | None = None) -> AgentRunResult:
        messages: list[Message] = []
        if self.system_prompt:
            messages.append(Message(role="system", content=self.system_prompt))
        messages.extend(history or [])
        messages.append(Message(role="user", content=user_input))

        events: list[AgentEvent] = []
        specs = self.tools.specs() or None

        for step in range(1, self.max_steps + 1):
            response = self.provider.chat(messages, model=self.model, tools=specs)
            reply = response.message
            messages.append(reply)
            events.append(
                AgentEvent(
                    "model_response",
                    {
                        "step": step,
                        "model": response.model,
                        "content": reply.content,
                        "tool_calls": [c.name for c in reply.tool_calls],
                    },
                )
            )

            if not reply.tool_calls:
                return AgentRunResult(reply.content, "completed", step, messages, events)

            for call in reply.tool_calls:
                events.append(
                    AgentEvent("tool_call", {"step": step, "name": call.name, "arguments": call.arguments})
                )
                result = self.tools.call(call.name, call.arguments)
                events.append(
                    AgentEvent(
                        "tool_result",
                        {"step": step, "name": call.name, "ok": result.ok, "output": result.output, "error": result.error},
                    )
                )
                content = result.output if result.ok else json.dumps({"error": result.error})
                messages.append(
                    Message(role="tool", content=content, tool_name=call.name, tool_call_id=call.id)
                )

        last = messages[-1].content if messages[-1].role == "assistant" else ""
        return AgentRunResult(last, "max_steps", self.max_steps, messages, events)

"""Basic agent loop: model -> (tool calls -> tool results)* -> final answer.

The runtime is synchronous and framework-free. It only executes tools that
exist in the ``ToolRegistry`` it was given. Two independent limits apply:

* ``max_steps``: maximum number of model calls per run.
* ``max_tool_calls``: maximum number of tool executions per run, counted
  across all steps (one model response may request many tool calls).
  When a response would exceed it, none of the tool calls beyond the limit
  are executed and the run stops with ``stop_reason == "max_tool_calls"``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from zackagent.llm.base import LLMProvider, Message
from zackagent.tools.registry import ToolRegistry

StopReason = Literal["completed", "max_steps", "max_tool_calls"]


@dataclass(frozen=True)
class AgentEvent:
    type: Literal["model_response", "tool_call", "tool_result", "limit_reached"]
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
        max_tool_calls: int = 32,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if max_tool_calls < 0:
            raise ValueError("max_tool_calls must be >= 0")
        self.provider = provider
        self.tools = tools if tools is not None else ToolRegistry()
        self.model = model
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls

    def run(self, user_input: str, history: list[Message] | None = None) -> AgentRunResult:
        messages: list[Message] = []
        if self.system_prompt:
            messages.append(Message(role="system", content=self.system_prompt))
        messages.extend(history or [])
        messages.append(Message(role="user", content=user_input))

        events: list[AgentEvent] = []
        specs = self.tools.specs() or None
        tool_calls_used = 0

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

            for i, call in enumerate(reply.tool_calls):
                if tool_calls_used >= self.max_tool_calls:
                    skipped = [c.name for c in reply.tool_calls[i:]]
                    events.append(
                        AgentEvent(
                            "limit_reached",
                            {"step": step, "limit": "max_tool_calls", "value": self.max_tool_calls, "skipped": skipped},
                        )
                    )
                    return AgentRunResult("", "max_tool_calls", step, messages, events)
                tool_calls_used += 1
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

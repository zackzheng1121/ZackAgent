"""FastAPI app: a thin layer that only wires core objects to HTTP.

Everything is injected through ``create_app`` so the core stays independent
of the web framework and tests can supply fakes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from zackagent import __version__
from zackagent.agent import AgentRuntime
from zackagent.config import Settings
from zackagent.hardware import HardwareProfile, detect_hardware
from zackagent.llm import LLMProvider, LLMProviderError, OllamaProvider
from zackagent.storage import RunStore
from zackagent.tools import ToolRegistry, register_builtin_tools


class RunRequest(BaseModel):
    input: str = Field(min_length=1)
    model: str | None = None


def create_app(
    *,
    provider: LLMProvider,
    tools: ToolRegistry,
    store: RunStore,
    default_model: str | None = None,
    max_steps: int = 8,
    max_tool_calls: int = 32,
    system_prompt: str | None = None,
    hardware_provider: Callable[[], HardwareProfile] = detect_hardware,
) -> FastAPI:
    app = FastAPI(title="ZackAgent", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/hardware")
    def hardware() -> dict:
        return hardware_provider().to_dict()

    @app.get("/tools")
    def list_tools() -> list[dict]:
        return [asdict(spec) for spec in tools.specs()]

    @app.get("/models")
    def list_models() -> dict:
        try:
            return {"provider": provider.name, "models": provider.list_models()}
        except LLMProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/agent/run")
    def run_agent(request: RunRequest) -> dict:
        model = request.model or default_model
        runtime = AgentRuntime(
            provider,
            tools,
            model=model,
            system_prompt=system_prompt,
            max_steps=max_steps,
            max_tool_calls=max_tool_calls,
        )
        try:
            result = runtime.run(request.input)
        except LLMProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        run_id = store.save_run(request.input, result, model=model)
        return {
            "run_id": run_id,
            "output": result.output,
            "stop_reason": result.stop_reason,
            "steps": result.steps,
            "events": [asdict(e) for e in result.events],
        }

    @app.get("/runs")
    def list_runs(limit: int = 20) -> list[dict]:
        return store.list_runs(limit=max(1, min(limit, 200)))

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="run not found")
        return run

    @app.delete("/runs/{run_id}", status_code=204)
    def delete_run(run_id: str) -> None:
        if not store.delete_run(run_id):
            raise HTTPException(status_code=404, detail="run not found")

    return app


def build_default_app(settings: Settings | None = None) -> FastAPI:
    """App wired with the local Ollama provider and the built-in tools."""
    settings = settings or Settings.from_env()
    provider = OllamaProvider(
        settings.ollama_base_url,
        settings.default_model,
        allow_remote=settings.allow_remote_llm,
    )
    registry = ToolRegistry()
    register_builtin_tools(registry)
    return create_app(
        provider=provider,
        tools=registry,
        store=RunStore(settings.db_path),
        default_model=settings.default_model,
        max_steps=settings.max_agent_steps,
        max_tool_calls=settings.max_tool_calls,
    )

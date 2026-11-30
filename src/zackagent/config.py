"""Runtime configuration.

Privacy-first defaults:
* the HTTP API binds to loopback only,
* the LLM provider must be a loopback address unless explicitly overridden,
* all persistent data lives in a local directory (``~/.zackagent`` by default).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path.home() / ".zackagent")
    api_host: str = "127.0.0.1"
    api_port: int = 8765
    ollama_base_url: str = "http://127.0.0.1:11434"
    default_model: str = "llama3.1:8b"
    allow_remote_llm: bool = False
    max_agent_steps: int = 8
    max_tool_calls: int = 32

    @property
    def db_path(self) -> Path:
        return self.data_dir / "zackagent.db"

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            data_dir=Path(os.environ.get("ZACKAGENT_DATA_DIR", str(defaults.data_dir))),
            api_host=os.environ.get("ZACKAGENT_API_HOST", defaults.api_host),
            api_port=int(os.environ.get("ZACKAGENT_API_PORT", defaults.api_port)),
            ollama_base_url=os.environ.get("ZACKAGENT_OLLAMA_URL", defaults.ollama_base_url),
            default_model=os.environ.get("ZACKAGENT_MODEL", defaults.default_model),
            allow_remote_llm=_env_bool("ZACKAGENT_ALLOW_REMOTE_LLM", defaults.allow_remote_llm),
            max_agent_steps=int(os.environ.get("ZACKAGENT_MAX_STEPS", defaults.max_agent_steps)),
            max_tool_calls=int(os.environ.get("ZACKAGENT_MAX_TOOL_CALLS", defaults.max_tool_calls)),
        )

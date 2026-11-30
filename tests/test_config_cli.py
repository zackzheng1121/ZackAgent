import json
from pathlib import Path

from zackagent.cli import main
from zackagent.config import Settings


def test_defaults_are_local_only():
    s = Settings()
    assert s.api_host == "127.0.0.1"
    assert s.ollama_base_url.startswith("http://127.0.0.1")
    assert s.allow_remote_llm is False


def test_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ZACKAGENT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ZACKAGENT_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("ZACKAGENT_ALLOW_REMOTE_LLM", "yes")
    monkeypatch.setenv("ZACKAGENT_MAX_STEPS", "3")
    s = Settings.from_env()
    assert s.db_path == Path(tmp_path) / "zackagent.db"
    assert s.default_model == "qwen2.5:7b"
    assert s.allow_remote_llm is True
    assert s.max_agent_steps == 3


def test_cli_hardware_prints_json(capsys):
    assert main(["hardware"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert "cpu" in data


def test_core_does_not_import_fastapi():
    import subprocess
    import sys

    code = (
        "import sys, zackagent.agent, zackagent.hardware, zackagent.llm, "
        "zackagent.tools, zackagent.storage, zackagent.cli; "
        "assert 'fastapi' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

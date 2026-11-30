import json
from pathlib import Path

import pytest

from zackagent.cli import main, warn_if_exposed
from zackagent.config import Settings
from zackagent.netutil import is_loopback_host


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


def test_max_tool_calls_from_env(monkeypatch):
    monkeypatch.setenv("ZACKAGENT_MAX_TOOL_CALLS", "5")
    assert Settings.from_env().max_tool_calls == 5
    assert Settings().max_tool_calls == 32


@pytest.mark.parametrize(
    "host, expected",
    [("127.0.0.1", True), ("localhost", True), ("::1", True), ("[::1]", True),
     ("0.0.0.0", False), ("192.168.0.2", False), ("", False), (None, False)],
)
def test_is_loopback_host(host, expected):
    assert is_loopback_host(host) is expected


def test_warn_if_exposed(capsys):
    assert warn_if_exposed("127.0.0.1") is False
    assert capsys.readouterr().err == ""
    assert warn_if_exposed("0.0.0.0") is True
    assert "no authentication" in capsys.readouterr().err


def test_serve_warns_before_starting(monkeypatch, capsys):
    started = {}
    monkeypatch.setattr("zackagent.cli._serve", lambda s, h, p: started.update(host=h, port=p))
    assert main(["serve", "--host", "0.0.0.0", "--port", "9000"]) == 0
    assert started == {"host": "0.0.0.0", "port": 9000}
    assert "WARNING" in capsys.readouterr().err


def test_serve_default_host_is_loopback_and_silent(monkeypatch, capsys):
    started = {}
    monkeypatch.delenv("ZACKAGENT_API_HOST", raising=False)
    monkeypatch.setattr("zackagent.cli._serve", lambda s, h, p: started.update(host=h))
    main(["serve"])
    assert started["host"] == "127.0.0.1"
    assert capsys.readouterr().err == ""

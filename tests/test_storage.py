import os
import stat

import pytest

from zackagent.agent import AgentRuntime
from zackagent.llm import Message, ScriptedProvider, ToolCall
from zackagent.storage import RunStore
from zackagent.tools import Tool, ToolRegistry


def _result():
    registry = ToolRegistry()
    registry.register(Tool("ping", "d", lambda: "pong"))
    provider = ScriptedProvider(
        [Message("assistant", "", tool_calls=[ToolCall("ping", {})]), Message("assistant", "done")]
    )
    return AgentRuntime(provider, registry).run("ping please")
def test_save_and_get_run(tmp_path):
    store = RunStore(tmp_path / "nested" / "db.sqlite3")
    run_id = store.save_run("ping please", _result(), model="m")
    run = store.get_run(run_id)
    assert run["user_input"] == "ping please"
    assert run["output"] == "done"
    assert run["model"] == "m"
    assert run["stop_reason"] == "completed"
    assert [e["type"] for e in run["events"]] == [
        "model_response",
        "tool_call",
        "tool_result",
        "model_response",
    ]
    assert run["events"][2]["data"]["output"] == "pong"


def test_list_runs_newest_first_and_limit(tmp_path):
    store = RunStore(tmp_path / "db.sqlite3")
    ids = [store.save_run(f"q{i}", _result()) for i in range(3)]
    listed = store.list_runs(limit=2)
    assert [r["id"] for r in listed] == [ids[2], ids[1]]


def test_delete_run_cascades_events(tmp_path):
    store = RunStore(tmp_path / "db.sqlite3")
    run_id = store.save_run("q", _result())
    assert store.delete_run(run_id) is True
    assert store.get_run(run_id) is None
    assert store.delete_run(run_id) is False
    with store._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM run_events").fetchone()[0] == 0


def test_data_persists_across_instances(tmp_path):
    path = tmp_path / "db.sqlite3"
    run_id = RunStore(path).save_run("q", _result())
    assert RunStore(path).get_run(run_id) is not None

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


@pytest.fixture
def loose_umask():
    old = os.umask(0o022)  # common default that would yield 0644 files
    yield
    os.umask(old)


@posix_only
def test_new_db_and_data_dir_are_owner_only(tmp_path, loose_umask):
    db = tmp_path / "data" / "zackagent.db"
    store = RunStore(db)
    store.save_run("secret question", _result())
    assert _mode(db) == 0o600
    assert _mode(db.parent) == 0o700


@posix_only
def test_existing_db_permissions_are_tightened(tmp_path, loose_umask):
    db = tmp_path / "zackagent.db"
    db.touch()
    os.chmod(db, 0o644)
    RunStore(db)
    assert _mode(db) == 0o600


@posix_only
def test_existing_data_dir_is_not_modified(tmp_path, loose_umask):
    shared = tmp_path / "shared"
    shared.mkdir()
    os.chmod(shared, 0o755)
    RunStore(shared / "zackagent.db")
    assert _mode(shared) == 0o755

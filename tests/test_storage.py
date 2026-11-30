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

import pytest
from fastapi.testclient import TestClient

from zackagent.api import create_app
from zackagent.hardware import CPUInfo, HardwareProfile, MemoryInfo
from zackagent.llm import LLMProviderError, Message, ScriptedProvider, ToolCall
from zackagent.llm.base import LLMProvider
from zackagent.storage import RunStore
from zackagent.tools import Tool, ToolRegistry

PROFILE = HardwareProfile(
    os="Linux",
    os_release="6",
    python_version="3.11",
    cpu=CPUInfo("Test CPU", "x86_64", 8, 4),
    memory=MemoryInfo(16, 8),
)


class FailingProvider(LLMProvider):
    name = "failing"

    def chat(self, messages, *, model=None, tools=None):
        raise LLMProviderError("ollama not running")

    def list_models(self):
        raise LLMProviderError("ollama not running")


def make_client(tmp_path, provider):
    registry = ToolRegistry()
    registry.register(Tool("ping", "Reply pong", lambda: "pong"))
    app = create_app(
        provider=provider,
        tools=registry,
        store=RunStore(tmp_path / "db.sqlite3"),
        default_model="m",
        hardware_provider=lambda: PROFILE,
    )
    return TestClient(app)


@pytest.fixture
def client(tmp_path):
    provider = ScriptedProvider(
        [Message("assistant", "", tool_calls=[ToolCall("ping", {})]), Message("assistant", "pong!")]
    )
    return make_client(tmp_path, provider)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_hardware(client):
    assert client.get("/hardware").json()["cpu"]["model"] == "Test CPU"


def test_tools_lists_only_registered(client):
    assert [t["name"] for t in client.get("/tools").json()] == ["ping"]


def test_models(client):
    assert client.get("/models").json() == {"provider": "scripted", "models": ["scripted"]}


def test_run_persists_and_can_be_fetched_and_deleted(client):
    response = client.post("/agent/run", json={"input": "ping"})
    assert response.status_code == 200
    body = response.json()
    assert body["output"] == "pong!"
    assert body["steps"] == 2

    run = client.get(f"/runs/{body['run_id']}").json()
    assert run["model"] == "m"
    assert len(run["events"]) == 4
    assert [r["id"] for r in client.get("/runs").json()] == [body["run_id"]]

    assert client.delete(f"/runs/{body['run_id']}").status_code == 204
    assert client.get(f"/runs/{body['run_id']}").status_code == 404
    assert client.delete(f"/runs/{body['run_id']}").status_code == 404


def test_empty_input_rejected(client):
    assert client.post("/agent/run", json={"input": ""}).status_code == 422


def test_provider_failure_maps_to_gateway_errors(tmp_path):
    client = make_client(tmp_path, FailingProvider())
    assert client.get("/models").status_code == 503
    assert client.post("/agent/run", json={"input": "hi"}).status_code == 502
    assert client.get("/runs").json() == []


def test_max_tool_calls_is_enforced_through_api(tmp_path):
    calls = []
    registry = ToolRegistry()
    registry.register(Tool("ping", "d", lambda: calls.append(1) or "pong"))
    burst = Message("assistant", "", tool_calls=[ToolCall("ping", {})] * 5)
    app = create_app(
        provider=ScriptedProvider([burst]),
        tools=registry,
        store=RunStore(tmp_path / "db.sqlite3"),
        max_tool_calls=2,
        hardware_provider=lambda: PROFILE,
    )
    body = TestClient(app).post("/agent/run", json={"input": "x"}).json()
    assert body["stop_reason"] == "max_tool_calls"
    assert len(calls) == 2

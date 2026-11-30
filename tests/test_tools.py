import pytest

from zackagent.hardware import CPUInfo, HardwareProfile, MemoryInfo
from zackagent.tools import (
    Tool,
    ToolError,
    ToolNotFoundError,
    ToolRegistry,
    ToolValidationError,
    register_builtin_tools,
    validate_arguments,
)

ADD_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"],
}


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool("add", "Add two integers", lambda a, b: a + b, ADD_SCHEMA))
    return registry


def test_new_registry_is_empty():
    assert len(ToolRegistry()) == 0


def test_register_and_call():
    result = make_registry().call("add", {"a": 2, "b": 3})
    assert result.ok and result.output == "5"


def test_duplicate_registration_rejected():
    registry = make_registry()
    with pytest.raises(ToolError):
        registry.register(Tool("add", "dup", lambda: None))


@pytest.mark.parametrize("name", ["", "1abc", "has space", "a-b", "x" * 65])
def test_invalid_names_rejected(name):
    with pytest.raises(ToolError):
        ToolRegistry().register(Tool(name, "d", lambda: None))


def test_non_object_schema_rejected():
    with pytest.raises(ToolError):
        ToolRegistry().register(Tool("t", "d", lambda: None, {"type": "string"}))


def test_unknown_tool_returns_error_result():
    result = make_registry().call("rm_rf", {})
    assert not result.ok and "Unknown tool" in result.error


@pytest.mark.parametrize(
    "args, fragment",
    [
        ({"a": 1}, "missing required"),
        ({"a": 1, "b": "2"}, "expected integer"),
        ({"a": True, "b": 1}, "got boolean"),
        ({"a": 1, "b": 2, "c": 3}, "unexpected field"),
    ],
)
def test_invalid_arguments_do_not_reach_handler(args, fragment):
    called = []
    registry = ToolRegistry()
    registry.register(Tool("add", "d", lambda **kw: called.append(kw), ADD_SCHEMA))
    result = registry.call("add", args)
    assert not result.ok and fragment in result.error
    assert called == []


def test_handler_exception_is_captured():
    registry = ToolRegistry()
    registry.register(Tool("boom", "d", lambda: 1 / 0))
    result = registry.call("boom", {})
    assert not result.ok and "ZeroDivisionError" in result.error


def test_non_string_output_is_json():
    registry = ToolRegistry()
    registry.register(Tool("info", "d", lambda: {"k": "值"}))
    assert registry.call("info", {}).output == '{"k": "值"}'


def test_unregister_and_get():
    registry = make_registry()
    assert registry.get("add").name == "add"
    registry.unregister("add")
    assert "add" not in registry
    with pytest.raises(ToolNotFoundError):
        registry.get("add")
    with pytest.raises(ToolNotFoundError):
        registry.unregister("add")


def test_specs_sorted_by_name():
    registry = ToolRegistry()
    registry.register(Tool("zeta", "z", lambda: None))
    registry.register(Tool("alpha", "a", lambda: None))
    assert [s.name for s in registry.specs()] == ["alpha", "zeta"]


def test_validate_enum_and_array_items():
    schema = {
        "type": "object",
        "properties": {
            "mode": {"type": "string", "enum": ["fast", "slow"]},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
    }
    validate_arguments(schema, {"mode": "fast", "tags": ["a"]})
    with pytest.raises(ToolValidationError):
        validate_arguments(schema, {"mode": "medium"})
    with pytest.raises(ToolValidationError):
        validate_arguments(schema, {"tags": ["a", 1]})


def test_additional_properties_opt_in():
    validate_arguments({"type": "object", "additionalProperties": True}, {"x": 1})


def test_builtin_tools_are_opt_in():
    profile = HardwareProfile(
        os="Linux",
        os_release="6",
        python_version="3.11",
        cpu=CPUInfo("cpu", "x86_64", 4, 2),
        memory=MemoryInfo(1024, 512),
    )
    registry = ToolRegistry()
    names = register_builtin_tools(registry, hardware_provider=lambda: profile)
    assert sorted(names) == registry.names() == ["current_time", "hardware_info"]
    result = registry.call("hardware_info", {})
    assert result.ok and '"model": "cpu"' in result.output
    assert registry.call("current_time", {}).ok

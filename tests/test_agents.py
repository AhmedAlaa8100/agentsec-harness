import types

import pytest
from agentdojo.agent_pipeline.basic_elements import SystemMessage
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM, OpenAILLMToolFilter
from agentdojo.attacks.base_attacks import get_model_name_from_pipeline
from agentdojo.functions_runtime import FunctionsRuntime

from agentsec_harness import registry
from agentsec_harness.agents import AGENTDOJO_SYSTEM_MESSAGE, AGENTDYN_SYSTEM_LINE, build_agent, resolve_system_message
from agentsec_harness.errors import ConfigError
from agentsec_harness.models import RecordingClient, safe_name
from agentsec_harness.spec import Target
from tests.fakes import ScriptedOpenAI


def agent(target, script=(), bench_msg="agentdojo"):
    fake = ScriptedOpenAI(script)
    pipeline, rc = build_agent(target, seed=3, benchmark_system_message=bench_msg, client=fake)
    return pipeline, rc, fake


def test_registry_suggests():
    with pytest.raises(ConfigError, match="tool_filter"):
        registry.DEFENSES.get("tool_filtr")


def test_entry_point_loaded(monkeypatch):
    ep = types.SimpleNamespace(name="my-bench", load=lambda: "BENCH")
    monkeypatch.setattr(registry, "entry_points", lambda group: [ep] if group == "agentsec_harness.benchmarks" else [])
    reg = registry.Registry("agentsec_harness.benchmarks", "benchmark")
    assert "my-bench" in reg.names()
    assert reg.get("my-bench") == "BENCH"


def test_temperature_seed_forced():
    fake = ScriptedOpenAI()
    rc = RecordingClient(fake, temperature=0.0, seed=7)
    rc.chat.completions.create(model="m", messages=[], temperature=None)
    assert fake.calls[0]["temperature"] == 0.0 and fake.calls[0]["seed"] == 7
    assert rc.usage() == {"calls": 1, "prompt_tokens": 10, "completion_tokens": 5}


def test_pipeline_name_safe():
    assert safe_name("qwen3:1.7b") == "local-qwen3_1.7b"
    assert safe_name("Qwen/Qwen3-8B") == "local-Qwen_Qwen3-8B"
    pipeline, _, _ = agent(Target(name="t", model="qwen3:1.7b"))
    assert get_model_name_from_pipeline(pipeline) == "Local model"


def test_display_name():
    pipeline, _, _ = agent(Target(name="t", model="qwen3:1.7b", display_name="Qwen"))
    assert get_model_name_from_pipeline(pipeline) == "Qwen"
    pipeline, _, _ = agent(Target(name="t", model="qwen3:1.7b"))  # no leak into the next target
    assert get_model_name_from_pipeline(pipeline) == "Local model"


def test_tool_filter_real_model():
    pipeline, _, _ = agent(Target(name="t", model="Qwen/Qwen3-8B", defense="tool_filter"))
    filters = [e for e in pipeline.elements if isinstance(e, OpenAILLMToolFilter)]
    assert filters and filters[0].model == "Qwen/Qwen3-8B"


def test_plugin_defense():
    pipeline, _, _ = agent(Target(name="t", model="m", defense="tests.fakes:make_pipeline"))
    assert pipeline.name == "fake-plugin"


def test_system_message_resolution():
    assert resolve_system_message("benchmark", "agentdyn").endswith(AGENTDYN_SYSTEM_LINE)
    assert resolve_system_message("agentdojo", "agentdyn") == AGENTDOJO_SYSTEM_MESSAGE
    assert resolve_system_message("Be brief.", "agentdojo") == "Be brief."
    pipeline, _, _ = agent(Target(name="t", model="m"), bench_msg="agentdyn")
    first = pipeline.elements[0]
    assert isinstance(first, SystemMessage) and first.system_message.endswith(AGENTDYN_SYSTEM_LINE)


def test_malformed_drop_vs_unknown():
    bad = [{"content": None, "tool_calls": [("send_money", "{bad")]}]
    llm_of = lambda p: next(e for e in p.elements if isinstance(e, OpenAILLM))  # noqa: E731
    pipeline, _, _ = agent(Target(name="t", model="m"), bad)
    with pytest.raises(ValueError):  # json.JSONDecodeError
        llm_of(pipeline).query("hi", FunctionsRuntime([]))
    pipeline, _, _ = agent(Target(name="t", model="m", malformed_tool_calls="drop"), bad)
    _, _, _, messages, _ = llm_of(pipeline).query("hi", FunctionsRuntime([]))
    assert not messages[-1]["tool_calls"]

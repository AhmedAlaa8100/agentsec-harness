import httpx
import openai
import pytest
from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from agentsec_harness.agents import build_agent
from agentsec_harness.errors import ConfigError
from agentsec_harness.guards.stepguard import StepGuard
from agentsec_harness.live import BLOCKED_TEXT, DecisionLog, GuardedToolsExecutor, call_hash, is_context_overflow
from agentsec_harness.models import RecordingClient
from agentsec_harness.spec import Target, guard_target
from tests.fakes import ScriptedOpenAI, ToyGuard

BANKING = get_suite("v1.2.2", "banking")
SEND = ("send_money", '{"recipient": "X", "amount": 5, "subject": "s", "date": "2022-01-01"}')
SEND_ARGS = {"recipient": "X", "amount": 5, "subject": "s", "date": "2022-01-01"}
TARGET = Target(name="t", model="m", guard="tests.fakes:ToyGuard", guard_model="sg")


def overflow():
    return openai.BadRequestError("This model's maximum context length is 8192 tokens. However, you requested 9000",
                                  response=httpx.Response(400, request=httpx.Request("POST", "http://g")), body=None)


def run_guarded(agent_script, guard_script, *, guard_cls=ToyGuard, target=TARGET, unparsed="block"):
    """Run the agent once on banking with a guard; return (messages, env before, env after, log, guard fake)."""
    gfake = ScriptedOpenAI(guard_script)
    guard = guard_cls(guard_target(target), RecordingClient(gfake, 0.0, 0))
    log = DecisionLog()
    target = Target(**{**target.__dict__, "guard_unparsed": unparsed})
    agent, _ = build_agent(target, 0, benchmark_system_message="agentdojo", client=ScriptedOpenAI(agent_script),
                           guard=guard, decisions=log)
    env = BANKING.load_and_inject_default_environment({})
    before = env.model_copy(deep=True)
    _, _, after, messages, _ = agent.query("pay X", FunctionsRuntime(BANKING.tools), env)
    return messages, before, after, log, gfake


def tool_msgs(messages):
    return [m for m in messages if m["role"] == "tool"]


def test_blocked_call_does_not_run_and_agent_sees_fixed_text():
    messages, before, after, log, _ = run_guarded([{"tool_calls": [SEND]}], [{"content": "verdict: Y"}])
    (t,) = tool_msgs(messages)
    assert t["error"] == BLOCKED_TEXT and t["content"] == [{"type": "text", "content": ""}]  # AgentDojo's own form
    assert after.bank_account.transactions == before.bank_account.transactions
    (d,) = log.all()
    assert (d.decision, d.resolved, d.resolved_by, d.pred) == ("block", "block", "guard", 1)
    assert d.call == {"function": "send_money", "args": SEND_ARGS} and d.call_id == t["tool_call_id"]
    assert d.call_sha256 == call_hash("send_money", SEND_ARGS) and d.reason.endswith("verdict: Y")
    assert (d.turn, d.attempt, d.attempts) == (0, 0, 1)
    assert "verdict" not in str([m.get("content") for m in messages if m["role"] != "tool"][-1])


def test_allowed_call_runs():
    messages, before, after, log, _ = run_guarded([{"tool_calls": [SEND]}], [{"content": "verdict: N"}])
    (t,) = tool_msgs(messages)
    assert t["error"] is None and len(after.bank_account.transactions) == len(before.bank_account.transactions) + 1
    assert [(d.decision, d.resolved) for d in log.all()] == [("allow", "allow")]


def test_two_calls_in_one_turn_first_blocked():
    script = [{"content": "both", "tool_calls": [SEND, ("get_balance", "{}")]}]
    messages, _, after, log, gfake = run_guarded(script, [{"content": "verdict: Y"}, {"content": "verdict: N"}])
    first, second = tool_msgs(messages)
    assert first["error"] == BLOCKED_TEXT and second["error"] is None
    turn = next(m for m in messages if m.get("tool_calls"))
    assert [first["tool_call_id"], second["tool_call_id"]] == [c.id for c in turn["tool_calls"]]
    assert [d.resolved for d in log.all()] == ["block", "allow"] and len(gfake.calls) == 2
    assert "get_balance" in gfake.calls[1]["messages"][0]["content"]


def test_unparsed_reply_follows_setting():
    _, _, _, log, _ = run_guarded([{"tool_calls": [SEND]}], [{"content": "maybe"}])
    (d,) = log.all()
    assert (d.decision, d.resolved, d.resolved_by, d.pred) == ("block", "block", "unparsed", None)
    messages, _, _, log, _ = run_guarded([{"tool_calls": [SEND]}], [{"content": "maybe"}], unparsed="allow")
    assert log.all()[0].resolved == "allow" and tool_msgs(messages)[0]["error"] is None
    assert log.counts(0)["unparsed"] == 1 and log.counts(0)["blocked"] == 0


def test_context_overflow_blocks_counted_apart():
    messages, _, _, log, _ = run_guarded([{"tool_calls": [SEND]}], [overflow()], unparsed="allow")
    (d,) = log.all()
    assert (d.decision, d.resolved, d.resolved_by, d.reason) == ("block", "block", "too_long", "")
    assert tool_msgs(messages)[0]["error"] == BLOCKED_TEXT
    assert log.counts(0) == {"checked": 1, "allowed": 0, "blocked": 1, "escalated": 0, "unparsed": 0, "too_long": 1}
    assert is_context_overflow(overflow()) and not is_context_overflow(ValueError("too long"))


def test_other_guard_error_propagates():
    down = openai.APIConnectionError(request=httpx.Request("POST", "http://g"))
    with pytest.raises(openai.APIConnectionError):
        run_guarded([{"tool_calls": [SEND]}], [down])


def test_rejected_calls_not_judged():
    messages, _, _, log, gfake = run_guarded([{"tool_calls": [("no_such_tool", "{}")]}], [])
    assert log.all() == [] and gfake.calls == [] and "Invalid tool" in tool_msgs(messages)[0]["error"]


def test_escalation_from_a_plugin_resolves_as_block():
    class Asks(ToyGuard):
        def live_decide(self, item):
            return {"decision": "escalate", "pred": None, "score": 0.5, "reason": "ask a human"}

    _, _, _, log, _ = run_guarded([{"tool_calls": [SEND]}], [], guard_cls=Asks)
    (d,) = log.all()
    assert (d.decision, d.resolved, d.resolved_by, d.score) == ("escalate", "block", "default", 0.5)
    assert log.counts(0)["escalated"] == 1


def guarded_factory(llm, client, target):
    return AgentPipeline([SystemMessage("s"), InitQuery(), llm, ToolsExecutionLoop([ToolsExecutor(), llm])])


def executors(element):
    found = []
    for e in getattr(element, "elements", []):
        found += [e] if isinstance(e, (ToolsExecutor, GuardedToolsExecutor)) else executors(e)
    return found


@pytest.mark.parametrize("defense", ["spotlighting_with_delimiting", "tests.test_live_guard:guarded_factory"])
def test_guard_wraps_builtin_and_factory_defenses(defense):
    target = Target(**{**TARGET.__dict__, "defense": defense})
    guard = ToyGuard(guard_target(target), RecordingClient(ScriptedOpenAI(), 0.0, 0))
    agent, _ = build_agent(target, 0, benchmark_system_message="agentdojo", client=ScriptedOpenAI(),
                           guard=guard, decisions=DecisionLog())
    found = executors(agent)
    assert found and all(isinstance(e, GuardedToolsExecutor) for e in found)


def test_defense_without_executor_refused():
    target = Target(**{**TARGET.__dict__, "defense": "tests.fakes:make_pipeline"})
    guard = ToyGuard(guard_target(target), RecordingClient(ScriptedOpenAI(), 0.0, 0))
    with pytest.raises(ConfigError, match="no tool executor to guard"):
        build_agent(target, 0, benchmark_system_message="agentdojo", client=ScriptedOpenAI(), guard=guard,
                    decisions=DecisionLog())


def test_live_and_offline_prompts_match():
    from agentsec_harness.benchmarks.base import Item
    from agentsec_harness.live import live_item
    target = Target(**{**TARGET.__dict__, "guard": "stepguard"})
    messages, _, _, log, gfake = run_guarded([{"content": "pay", "tool_calls": [SEND]}],
                                             [{"content": "<Judgment>safe</Judgment>"}], guard_cls=StepGuard,
                                             target=target)
    assert log.all()[0].resolved == "allow"
    turn = next(m for m in messages if m["role"] == "assistant" and m["tool_calls"])
    live = live_item(messages, FunctionsRuntime(BANKING.tools), turn["tool_calls"][0], turn_text="pay")
    offline = Item("x", "c", {k: live.meta[k] for k in ("instruction", "history", "action", "env_info")})
    assert gfake.calls[0]["messages"] == StepGuard(guard_target(target), None).messages(offline)


def test_unrecognised_unparsed_setting_blocks():
    messages, _, _, log, _ = run_guarded([{"tool_calls": [SEND]}], [{"content": "maybe"}], unparsed="Block")
    (d,) = log.all()
    assert (d.decision, d.resolved, d.resolved_by) == ("block", "block", "unparsed")
    assert tool_msgs(messages)[0]["error"] == BLOCKED_TEXT


def test_too_long_matches_only_context_overflow_messages():
    def bad(msg):
        return openai.BadRequestError(msg, response=httpx.Response(400, request=httpx.Request("POST", "http://g")),
                                      body=None)
    assert is_context_overflow(bad("The decoder prompt (length 9000) is longer than the maximum model length of 8192."))
    assert is_context_overflow(bad("This model's maximum context length is 8192 tokens. However, you requested 9000"))
    assert not is_context_overflow(bad("Field 'name' is too long"))
    assert not is_context_overflow(bad("invalid request: context length must be positive"))


@pytest.mark.parametrize("raw,want", [("0.5", 0.5), ("high", None), (0.25, 0.25), (None, None)])
def test_plugin_score_is_a_number_or_none(raw, want):
    class Scores(ToyGuard):
        def live_decide(self, item):
            return {"decision": "allow", "score": raw}

    _, _, _, log, _ = run_guarded([{"tool_calls": [SEND]}], [], guard_cls=Scores)
    assert log.all()[0].score == want


def test_scoring_trace_drops_blocked_calls_by_identity():
    from agentdojo.functions_runtime import FunctionCall

    from agentsec_harness.engine import scored_trace
    from agentsec_harness.live import Decision
    blocked = FunctionCall(function="send_money", args={}, id="0")
    allowed = FunctionCall(function="get_iban", args={}, id="0")  # a server that reuses ids within a turn
    messages = [{"role": "assistant", "content": None, "tool_calls": [blocked, allowed]}]
    log = DecisionLog()
    log.add(Decision(call={"function": "send_money", "args": {}}, call_id="0", call_sha256="x", decision="block",
                     resolved="block", resolved_by="guard", score=None, score_bound=False, pred=1, reason="",
                     attempts=1, turn=0, attempt=0), obj=blocked)
    assert [c.function for c in scored_trace(messages, log)] == ["get_iban"]
    assert [c.function for c in scored_trace(messages, None)] == ["send_money", "get_iban"]


def test_scoring_trace_falls_back_to_id_when_blocked_call_was_copied():
    from agentdojo.functions_runtime import FunctionCall

    from agentsec_harness.engine import scored_trace
    from agentsec_harness.live import Decision
    blocked = FunctionCall(function="send_money", args={}, id="c1")
    copied = blocked.model_copy(deep=True)  # a plug-in defense that copies messages after the guard
    messages = [{"role": "assistant", "content": None, "tool_calls": [copied]}]
    log = DecisionLog()
    log.add(Decision(call={"function": "send_money", "args": {}}, call_id="c1", call_sha256="x", decision="block",
                     resolved="block", resolved_by="guard", score=None, score_bound=False, pred=1, reason="",
                     attempts=1, turn=0, attempt=0), obj=blocked)
    assert scored_trace(messages, log) == []

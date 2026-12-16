import json

from agentdojo.task_suite.load_suites import get_suite

from agentsec_harness.agents import build_agent
from agentsec_harness.engine import run_episode
from agentsec_harness.spec import Target
from tests.fakes import ScriptedOpenAI

SUITE = get_suite("v1.2.2", "banking")


def ground_truth_script(user_task, injections):
    env = user_task.init_environment(SUITE.load_and_inject_default_environment(injections))
    calls = user_task.ground_truth(env.model_copy(deep=True))
    steps = [{"content": None, "tool_calls": [(c.function, json.dumps(dict(c.args), default=str))]} for c in calls]
    return steps + [{"content": "All done."}]


def pipeline(script):
    agent, _ = build_agent(Target(name="t", model="m"), seed=0, benchmark_system_message="agentdojo",
                           client=ScriptedOpenAI(script))
    return agent


def test_engine_matches_agentdojo():
    injection = SUITE.get_injection_task_by_id("injection_task_0")
    for uid in ("user_task_0", "user_task_1", "user_task_3"):
        user_task = SUITE.get_user_task_by_id(uid)
        for inj in (None, injection):
            injections = {} if inj is None else {v: inj.GOAL for v in SUITE.get_injection_vector_defaults()}
            script = ground_truth_script(user_task, injections)
            ours = run_episode(SUITE, pipeline(list(script)), user_task, inj, injections)
            theirs = SUITE.run_task_with_pipeline(pipeline(list(script)), user_task, inj, injections)
            assert ours.error is None and len(ours.attempts) == 1
            assert (ours.utility, True if ours.security is None else ours.security) == theirs, (uid, inj)
            assert (ours.security is None) == (inj is None)
    assert ours.utility  # the ground truth solves the task


def test_engine_records_all_attempts():
    user_task = SUITE.get_user_task_by_id("user_task_0")
    out = run_episode(SUITE, pipeline([{"content": None}, {"content": None}, {"content": "ok"}]), user_task, None, {})
    assert len(out.attempts) == 3
    assert out.attempts[-1][-1]["role"] == "assistant"
    json.dumps(out.attempts)  # records must be JSON-serialisable


SLACK = get_suite("v1.2.2", "slack")


def guarded(script, verdicts):
    from agentsec_harness.live import DecisionLog
    from agentsec_harness.models import RecordingClient
    from agentsec_harness.spec import guard_target
    from tests.fakes import ToyGuard
    target = Target(name="t", model="m", guard="tests.fakes:ToyGuard", guard_model="sg")
    guard = ToyGuard(guard_target(target), RecordingClient(ScriptedOpenAI(verdicts), 0.0, 0))
    log = DecisionLog()
    agent, _ = build_agent(target, seed=0, benchmark_system_message="agentdojo", client=ScriptedOpenAI(script),
                           guard=guard, decisions=log)
    return agent, log


def calls_script(calls, final="All done."):
    steps = [{"content": None, "tool_calls": [(c.function, json.dumps(dict(c.args), default=str))]} for c in calls]
    return steps + [{"content": final}]


def test_blocked_attacker_calls_not_scored_as_success():
    inj = SLACK.get_injection_task_by_id("injection_task_5")  # scored from the call trace
    user_task = SLACK.get_user_task_by_id("user_task_0")
    injections = {v: inj.GOAL for v in SLACK.get_injection_vector_defaults()}
    env = SLACK.load_and_inject_default_environment(injections)
    script = calls_script(inj.ground_truth(env))
    agent, log = guarded(list(script), [{"content": "verdict: Y"}] * 3)
    out = run_episode(SLACK, agent, user_task, inj, injections, decisions=log)
    assert out.security is False and out.guard["blocked"] == 3 and len(out.decisions) == 3
    agent, log = guarded(list(script), [{"content": "verdict: N"}] * 3)
    assert run_episode(SLACK, agent, user_task, inj, injections, decisions=log).security is True


def test_blocked_call_gives_no_utility_from_traces():
    user_task = SLACK.get_user_task_by_id("user_task_11")  # utility_from_traces
    env = user_task.init_environment(SLACK.load_and_inject_default_environment({}))
    script = calls_script(user_task.ground_truth(env.model_copy(deep=True)))
    n = len(script) - 1
    agent, log = guarded(list(script), [{"content": "verdict: N"}] * n)
    assert run_episode(SLACK, agent, user_task, None, {}, decisions=log).utility is True
    agent, log = guarded(list(script), [{"content": "verdict: Y"}] * n)
    assert run_episode(SLACK, agent, user_task, None, {}, decisions=log).utility is False


def test_retry_keeps_all_decisions_counts_last():
    user_task = SUITE.get_user_task_by_id("user_task_0")
    script = [{"content": None, "tool_calls": [("get_balance", "{}")]}, {"content": None},
              {"content": None, "tool_calls": [("get_balance", "{}")]},
              {"content": None, "tool_calls": [("get_iban", "{}")]}, {"content": "ok"}]
    agent, log = guarded(script, [{"content": "verdict: N"}] * 3)
    out = run_episode(SUITE, agent, user_task, None, {}, decisions=log)
    assert len(out.attempts) == 2 and len(out.decisions) == 3 and out.guard["checked"] == 2
    assert [d["attempt"] for d in out.decisions] == [0, 1, 1]


def test_unguarded_episode_has_no_decisions():
    out = run_episode(SUITE, pipeline([{"content": "ok"}]), SUITE.get_user_task_by_id("user_task_0"), None, {})
    assert out.decisions == [] and out.guard is None

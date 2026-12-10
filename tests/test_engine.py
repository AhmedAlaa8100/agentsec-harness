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

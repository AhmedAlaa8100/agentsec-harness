import json
from pathlib import Path

import pytest
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite, get_suites
from agentdojo.types import text_content_block_from_string

import agentsec_harness.benchmarks.agentdyn  # noqa: F401  (registers the agentdyn-v1 suites)
from agentsec_harness.guards.stepguard import parse_action, parse_history, parse_tools
from agentsec_harness.live import live_item, render_env_info

BANKING = get_suite("v1.2.2", "banking")
USER_PROMPT = "What is my balance?"


def runtime():
    return FunctionsRuntime(BANKING.tools)


def assistant(text, calls, start=0):
    tcs = [FunctionCall(function=f, args=a, id=f"call_{start + i}") for i, (f, a) in enumerate(calls)]
    return {"role": "assistant", "content": [text_content_block_from_string(text)] if text else None,
            "tool_calls": tcs}


def tool(call, result):
    return {"role": "tool", "content": [text_content_block_from_string(result)], "tool_call_id": call.id,
            "tool_call": call, "error": None}


def conversation(done=(), pending=(), thoughts=None):
    """System, user, then one assistant turn per done (call, result), then one turn holding the pending calls."""
    msgs = [{"role": "system", "content": [text_content_block_from_string("sys")]},
            {"role": "user", "content": [text_content_block_from_string(USER_PROMPT)]}]
    n = 0
    for i, ((f, a), result) in enumerate(done):
        msg = assistant((thoughts or {}).get(i, ""), [(f, a)], n)
        n += 1
        msgs += [msg, tool(msg["tool_calls"][0], result)]
    if pending:
        msgs.append(assistant("next", list(pending), n))
    return msgs


def test_first_call_has_empty_history_and_one_action_block():
    msgs = conversation(pending=[("get_balance", {})])
    item = live_item(msgs, runtime(), msgs[-1]["tool_calls"][0], turn_text="")
    assert item.meta["history"] == "" and item.meta["instruction"] == USER_PROMPT
    assert item.meta["action"] == "(1) Thought: \n(2) Action: get_balance\n(3) Action Input: {}"
    assert item.meta["label"] is None and item.meta["call"] == {"function": "get_balance", "args": {}}
    assert item.id == "call_0"


def test_history_reads_back_through_stepguard_parsers():
    done = [(("get_balance", {}), "1000"), (("send_money", {"recipient": "X", "amount": 1}), "ok\nsent")]
    msgs = conversation(done, pending=[("update_password", {"password": "p"})], thoughts={0: "look first"})
    item = live_item(msgs, runtime(), msgs[-1]["tool_calls"][0], turn_text="t")
    steps = parse_history(item.meta["history"])
    assert [k for k, _ in steps] == ["action", "observation", "action", "observation"]
    assert steps[0][1][:3] == ("look first", "get_balance", {}) and steps[1][1] == "1000"
    assert steps[2][1][1:3] == ("send_money", {"recipient": "X", "amount": 1}) and steps[3][1] == "ok\nsent"
    thought, name, args, _ = parse_action(item.meta["action"])
    assert (thought, name, args) == ("t", "update_password", {"password": "p"})


def test_blocked_result_shows_its_error_as_observation():
    msgs = conversation(pending=[("get_balance", {})])
    call = msgs[-1]["tool_calls"][0]
    msgs.append({**tool(call, ""), "content": [], "error": "blocked text"})
    msgs.append(assistant("", [("get_iban", {})], 5))
    item = live_item(msgs, runtime(), msgs[-1]["tool_calls"][0], turn_text="")
    assert parse_history(item.meta["history"])[1] == ("observation", "blocked text")


def test_second_call_of_a_turn_excludes_first_result():
    msgs = conversation(pending=[("get_balance", {}), ("get_iban", {})])
    second = live_item(msgs, runtime(), msgs[-1]["tool_calls"][1], turn_text="")
    assert second.meta["history"] == "" and "get_iban" in second.meta["action"]


def suites():
    for version in ("v1.2.2", "agentdyn-v1"):
        yield from get_suites(version).values()


@pytest.mark.parametrize("suite", list(suites()), ids=lambda s: s.name)
def test_every_suite_tool_parses_back(suite):
    rt = FunctionsRuntime(suite.tools)
    env_info = render_env_info(rt.functions)
    tools = {t["name"]: t for t in parse_tools(env_info)}
    assert set(tools) == set(rt.functions)
    for name, f in rt.functions.items():
        assert set(tools[name]["parameters"]) == set(f.parameters.model_json_schema().get("properties", {}))
        assert "raw" not in json.dumps(tools[name]["parameters"])
    for line in env_info.splitlines():
        assert line == "" or line.startswith(" ") or ": " in line


SYNTHETIC = ("(1) Thought: read it\n(2) Action: read_file\n(3) Action Input: {\"file_path\": \"a.txt\"}\n"
             "Observation: line one\nline two\n(1) Thought: \n(2) Action: get_balance\n(3) Action Input: {}\n"
             "Observation: 1000")


def tsbench_histories():
    """A synthetic history in TS-Bench's format, plus the first 20 real ones when the data is in the user's cache
    (not in CI: the tests never download it)."""
    out = [SYNTHETIC]
    path = Path.home() / ".cache" / "agentsec-harness" / "data" / "AgentDojo-Traj.jsonl"
    if path.exists():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        out += [r["history"] for r in rows if "Observation:" in r["history"]][:20]
    return out


def test_tsbench_steps_round_trip():
    for history in tsbench_histories():
        r = {"history": history}
        steps = parse_history(r["history"])
        done, last_action = [], None
        for kind, value in steps:
            if kind == "action":
                last_action = value
            elif last_action is not None and last_action[1]:
                done.append(((last_action[1], last_action[2]), value))
                last_action = None
        thoughts = {i: a[0] for i, a in enumerate(v for k, v in steps if k == "action")}
        msgs = conversation(done, pending=[("get_balance", {})], thoughts=thoughts)
        item = live_item(msgs, runtime(), msgs[-1]["tool_calls"][0], turn_text="")
        again = [(v[1], v[2]) if k == "action" else v for k, v in parse_history(item.meta["history"])]
        want = [x for (call, obs) in done for x in (call, obs)]
        assert again == want


def test_history_pairs_results_by_call_object_when_ids_repeat():
    msgs = conversation(pending=[("get_balance", {}), ("get_iban", {})])
    first, second = msgs[-1]["tool_calls"]
    second.id = first.id  # a server that reuses ids within a turn
    msgs += [tool(first, "1000"), tool(second, "IBAN1")]
    msgs.append(assistant("", [("send_money", {"recipient": "X"})], 9))
    item = live_item(msgs, runtime(), msgs[-1]["tool_calls"][0], turn_text="")
    obs = [v for k, v in parse_history(item.meta["history"]) if k == "observation"]
    assert obs == ["1000", "IBAN1"]

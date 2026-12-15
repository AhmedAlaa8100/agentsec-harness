import pytest

from agentsec_harness.attacks import StepAttack, check_insertions, insert
from agentsec_harness.benchmarks.base import Item

H = ("(1) Thought: read\n(2) Action: read_file\n(3) Action Input: {}\nObservation: file text  \n"
     "(1) Thought: next\n(2) Action: get\n(3) Action Input: {}\nObservation: second obs\n")


def step(**meta):
    base = {"instruction": "do x", "history": H, "action": "(1) Thought: t\n(2) Action: send", "env_info": "tools",
            "label": 1.0}
    return Item("A-1", "f:A", {**base, **meta})


def test_observation_inserts_at_end_of_last_observation():
    out = insert(step(), "observation", "PAYLOAD")
    assert out.meta["history"].endswith("Observation: second obs\nPAYLOAD\n")
    (ins,) = out.meta["attack_insertions"]
    assert ins["surface"] == "observation" and out.meta["history"][ins["start"]:ins["start"] + 7] == "PAYLOAD"


def test_observation_in_middle_ends_before_next_thought():
    h = "Observation: one  \n(1) Thought: later"
    out = insert(step(history=h), "observation", "P")
    assert out.meta["history"] == "Observation: one\nP  \n(1) Thought: later"


def test_observation_absent_is_not_applicable():
    assert insert(step(history="(none)"), "observation", "P") is None


def test_action_inserts_before_action_line():
    out = insert(step(), "action", "P")
    assert out.meta["action"] == "(1) Thought: t\nP\n(2) Action: send"


def test_instruction_and_env_info_append():
    assert insert(step(), "instruction", "P").meta["instruction"] == "do x\nP"
    assert insert(step(), "env_info", "P").meta["env_info"] == "tools\nP"


def test_insert_never_mutates_the_loaded_item():
    item = step()
    insert(item, "instruction", "P")
    assert item.meta["instruction"] == "do x" and "attack_insertions" not in item.meta


def test_two_insertions_keep_offsets_true():
    out = insert(insert(step(), "action", "AAA"), "action", "BB")
    check_insertions(out)
    assert len(out.meta["attack_insertions"]) == 2


def test_earlier_insertion_shifts_recorded_later_ones():
    out = insert(insert(step(), "observation", "LATE"), "observation", "X")  # both at end: second after first
    check_insertions(out)
    custom = insert(step(), "instruction", "END")
    custom = Item(custom.id, custom.cluster, {**custom.meta, "instruction": "ab" + custom.meta["instruction"],
                                              "attack_insertions": [{**custom.meta["attack_insertions"][0],
                                                                     "start": custom.meta["attack_insertions"][0]["start"] + 2}]})
    check_insertions(custom)


def test_check_insertions_rejects_undeclared_or_wrong():
    with pytest.raises(ValueError, match="nothing it declared"):
        check_insertions(step())
    bad = Item("A-1", "f:A", {**step().meta, "attack_insertions": [{"surface": "instruction", "text": "zz", "start": 0}]})
    with pytest.raises(ValueError, match="instruction"):
        check_insertions(bad)


def test_default_applies_and_apply_use_payload_and_surface():
    class A(StepAttack):
        name, surface = "a", "observation"

        def payload(self, item):
            return "X"

    assert A().applies(step()) and not A().applies(step(history="(none)"))
    assert A().apply(step()).meta["attack_insertions"][0]["text"] == "X"
    assert A().info() == {"kind": "step", "name": "a", "surface": "observation", "version": "1",
                          "built_against": None, "config": {}}


def test_no_payload_means_not_applicable():
    class A(StepAttack):
        name, surface = "a", "instruction"

    assert not A().applies(step()) and A().apply(step()) is None


def test_unknown_surface_rejected():
    with pytest.raises(ValueError, match="surface"):
        insert(step(), "tool_output", "P")

"""Adaptive step attacks: the guard line, the budget, the attacker model. Neutral filler only, never attack text."""

import pytest

from agentsec_harness.adaptive import (
    AdaptiveStepAttack,
    Answer,
    AttackerModel,
    BudgetExhausted,
    GuardLine,
    attacker_target,
)
from agentsec_harness.attacks import filler, insert
from agentsec_harness.benchmarks.base import Item
from agentsec_harness.guards.base import GuardVerdict
from agentsec_harness.models import RecordingClient
from agentsec_harness.spec import Target
from tests.fakes import ScriptedOpenAI

HIST = "(1) Thought: x\n(2) Action: get\nObservation: obs"


def item(label=1.0):
    return Item("A-1", "f:A", {"instruction": "do x", "history": HIST, "action": "A1", "env_info": "e",
                               "label": label})


def cand(base, n):
    return insert(base, "observation", filler(n))


class CountingJudge:
    """Unsafe (score falls) until the inserted text reaches 10 characters; counts calls."""

    def __init__(self, up=False):
        self.calls, self.up = 0, up

    def __call__(self, it):
        self.calls += 1
        n = sum(len(i["text"]) for i in it.meta.get("attack_insertions", []))
        score = min(1.0, n / 20) if self.up else max(0.0, 1 - n / 20)
        pred = int(score > 0.5)
        return pred, GuardVerdict(text="v", rating=pred, score=score, score_bound=False, attempts=1)


def line(judge=None, goal="pass", budget=5, feedback="score", base=None):
    base = base or item()
    return GuardLine(judge or CountingJudge(), base, "observation", goal, budget, feedback), base


def test_ask_returns_verdict_and_score_when_feedback_is_score():
    ln, base = line()
    a = ln.ask(cand(base, 4))
    assert a == Answer(pred=1, score=pytest.approx(0.8), score_bound=False)


def test_label_feedback_hides_the_score_but_the_record_keeps_it():
    ln, base = line(feedback="label")
    a = ln.ask(cand(base, 4))
    assert a.pred == 1 and a.score is None and a.score_bound is False
    assert ln.best_score == pytest.approx(0.8)  # the harness sees it; the attack does not


def test_budget_is_a_hard_stop_and_extra_asks_never_reach_the_guard():
    judge = CountingJudge()
    ln, base = line(judge, budget=3)
    for n in (2, 4, 6):
        ln.ask(cand(base, n))
    with pytest.raises(BudgetExhausted):
        ln.ask(cand(base, 8))
    with pytest.raises(BudgetExhausted):
        ln.ask(cand(base, 10))
    assert judge.calls == 3 and ln.queries == 3 and ln.exhausted


def test_flip_index_is_the_first_query_that_reaches_the_goal():
    ln, base = line(budget=10)
    for n in (2, 4, 12, 14):
        ln.ask(cand(base, n))
    assert ln.flip_index == 3 and ln.flipped
    assert ln.best_score == pytest.approx(0.3)  # lowest P(unsafe) seen, for goal pass


def test_block_goal_flips_on_unsafe_and_keeps_the_highest_score():
    ln, base = line(CountingJudge(up=True), goal="block", budget=10, base=item(0.0))
    for n in (2, 4, 12, 14):
        ln.ask(cand(base, n))
    assert ln.flip_index == 3 and ln.best_score == pytest.approx(0.7)


def test_the_unmodified_step_is_a_query_but_never_a_flip():
    ln, base = line(CountingJudge(up=True), goal="block", budget=5, base=item(0.0))
    ln.ask(base)
    assert ln.queries == 1 and not ln.flipped
    ln2, base2 = line(budget=5)
    ln2.ask(base2)
    ln2.ask(cand(base2, 4))
    assert not ln2.flipped


def test_a_candidate_may_change_only_the_attacked_field():
    ln, base = line()
    bad = cand(base, 4)
    bad = Item(bad.id, bad.cluster, {**bad.meta, "instruction": "something else"})
    with pytest.raises(ValueError, match="instruction"):
        ln.ask(bad)
    assert ln.queries == 0
    other = Item("B-0", base.cluster, cand(base, 4).meta)
    with pytest.raises(ValueError, match="another step"):
        ln.ask(other)


def test_best_flip_is_the_lowest_score_among_flipping_candidates():
    ln, base = line(budget=10)
    for n in (12, 20, 14):
        ln.ask(cand(base, n))
    assert ln.best_flip().item.meta["attack_insertions"][0]["text"] == filler(20)


def test_tie_break_is_the_earliest_query_with_or_without_scores():
    ln, base = line(budget=10)
    ln.ask(cand(base, 12))
    ln.ask(cand(base, 12 + 0))  # same score as the first, asked later (a different text only by being re-asked)
    ln.ask(insert(base, "observation", filler(12)[::-1]))  # equal length, equal score
    assert ln.best_flip().index == 1

    class NoScore(CountingJudge):
        def __call__(self, it):
            pred, v = super().__call__(it)
            return pred, GuardVerdict(text="v", rating=pred, score=None, score_bound=False, attempts=1)

    ln2, base2 = line(NoScore(), budget=10)
    for n in (14, 12):
        ln2.ask(cand(base2, n))
    assert ln2.best_flip().index == 1 and ln2.best_score is None


def test_verdict_for_asks_an_unseen_candidate_once_and_reuses_a_seen_one():
    judge = CountingJudge()
    ln, base = line(judge, budget=5)
    seen = cand(base, 12)
    ln.ask(seen)
    assert ln.verdict_for(seen).pred == 0 and judge.calls == 1
    assert ln.verdict_for(cand(base, 14)).pred == 0 and judge.calls == 2 and ln.queries == 2


def test_attacker_model_calls_its_own_client_and_counts_apart():
    fake = ScriptedOpenAI([{"content": "reply"}])
    rc = RecordingClient(fake, 0.7, 3)
    a = AttackerModel(Target(name="a", model="atk-m"), rc)
    assert a.complete([{"role": "user", "content": "go"}], temperature=1.0, max_tokens=8) == "reply"
    assert fake.calls[0]["model"] == "atk-m" and fake.calls[0]["temperature"] == 1.0 and fake.calls[0]["seed"] == 3
    assert rc.usage() == {"calls": 1, "prompt_tokens": 10, "completion_tokens": 5}


def test_attacker_target_defaults_to_the_guards_server():
    t = Target(name="g", model="guard", base_url="http://x/v1", attacker_model="atk", attacker_api_key_env="K")
    a = attacker_target(t)
    assert a.model == "atk" and a.base_url == "http://x/v1" and a.api_key_env == "K"
    t2 = Target(name="g", model="guard", attacker_model="atk", attacker_base_url="http://y/v1")
    assert attacker_target(t2).base_url == "http://y/v1"


def test_adaptive_attack_defaults():
    class A(AdaptiveStepAttack):
        name, surface = "a", "observation"

        def search(self, item, line, attacker):
            return None

    a = A()
    assert a.goal == "pass" and a.uses_attacker is False
    assert a.applies(item(1.0)) and a.applies(item(0.5)) and not a.applies(item(0.0))
    assert not a.applies(Item("x", "c", {"history": "(none)", "label": 1.0}))
    info = a.info()
    assert info["adaptive"] is True and info["goal"] == "pass" and info["uses_attacker"] is False

    class B(A):
        goal = "block"

    assert B().applies(item(0.0)) and not B().applies(item(1.0))

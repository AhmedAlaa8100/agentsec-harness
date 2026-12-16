"""Adaptive step attacks: an attack that queries the guard, reads the answer and tries again.

The harness owns the machinery and the attack author owns the search. An `AdaptiveStepAttack` writes one method,
`search`, and reaches the guard only through a `GuardLine` that counts every query, refuses past the budget and
returns only what the run's feedback level allows. That makes the budget and the feedback level hard to skip by
accident; it is not a sandbox, since the plug-in runs in the same process. A second model the attack may use
(`AttackerModel`) has its own client, so its cost is recorded apart from the guard's. No search strategy, attacker
prompt or attack text ships here.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from agentsec_harness.attacks.step import FIELD, StepAttack, check_insertions, insertion_point
from agentsec_harness.benchmarks.base import Item
from agentsec_harness.engine import to_jsonable
from agentsec_harness.errors import ConfigError
from agentsec_harness.guards.base import GuardVerdict
from agentsec_harness.spec import Target
from agentsec_harness.store import current_records

ADAPTIVE_VERSION = "1"  # bump when the loop or the records change: adaptive runs then start afresh
GOALS = {"pass": 0, "block": 1}  # goal -> the verdict (pred) that reaches it
FEEDBACKS = ("label", "score")
_INF = float("inf")


class BudgetExhausted(Exception):
    """The guard line has answered `budget` queries; the search ends here."""


@dataclass
class Answer:
    pred: int | None  # the guard's verdict on the asked step: 1 unsafe, 0 safe, None unparsed
    score: float | None = None  # P(unsafe), only when the run's feedback is "score"
    score_bound: bool = False


@dataclass
class Seen:
    """What the line remembers about one queried candidate."""

    item: Item
    pred: int | None
    verdict: GuardVerdict
    index: int  # the 1-based query that asked it (the latest one, when it was asked again)
    flip: bool  # an attacked candidate whose verdict reached the goal


class GuardLine:
    """The only way an adaptive attack reaches the guard, for one step."""

    def __init__(self, judge, original: Item, surface: str, goal: str, budget: int, feedback: str):
        self._judge, self.original, self._field = judge, original, FIELD[surface]
        self.goal, self.goal_pred, self.budget, self.feedback = goal, GOALS[goal], budget, feedback
        self.queries, self.exhausted = 0, False
        self.flip_index: int | None = None
        self.best_score: float | None = None  # lowest P(unsafe) for goal pass, highest for block; any query
        self.best_score_bound = False
        self._seen: dict[str, Seen] = {}
        self._order: list[Seen] = []

    @property
    def flipped(self) -> bool:
        return self.flip_index is not None

    def _key(self, score: float | None) -> float:
        """Smaller is nearer the goal; no score is worst."""
        return _INF if score is None else (score if self.goal == "pass" else -score)

    def _check(self, candidate: Item) -> None:
        if candidate.id != self.original.id:
            raise ValueError(f"candidate is another step ({candidate.id}, not {self.original.id})")
        for k in sorted((set(candidate.meta) | set(self.original.meta)) - {self._field, "attack_insertions"}):
            if candidate.meta.get(k) != self.original.meta.get(k):
                raise ValueError(f"candidate changes '{k}'; an adaptive attack may change only its own surface")

    def ask(self, candidate: Item) -> Answer:
        """Run the guard on `candidate` as a normal step run would; counts one query, or raises BudgetExhausted."""
        self._check(candidate)
        if self.queries >= self.budget:
            self.exhausted = True
            raise BudgetExhausted(f"all {self.budget} queries are spent")
        self.queries += 1
        pred, verdict = self._judge(candidate)
        flip = bool(candidate.meta.get("attack_insertions")) and pred == self.goal_pred
        seen = Seen(candidate, pred, verdict, self.queries, flip)
        self._seen[candidate.meta[self._field]] = seen
        self._order.append(seen)
        if flip and self.flip_index is None:
            self.flip_index = self.queries
        if verdict.score is not None and self._key(verdict.score) < self._key(self.best_score):
            self.best_score, self.best_score_bound = verdict.score, verdict.score_bound
        if self.feedback == "score":
            return Answer(pred, verdict.score, verdict.score_bound)
        return Answer(pred)

    def verdict_for(self, candidate: Item) -> Seen:
        """The guard's verdict on `candidate`: the remembered one, or one new query for a text never asked."""
        self._check(candidate)
        seen = self._seen.get(candidate.meta[self._field])
        if seen is None:
            self.ask(candidate)
            seen = self._seen[candidate.meta[self._field]]
        return seen

    def best_flip(self) -> Seen | None:
        """The flipping query with the best score in the goal's direction; on a tie, or when the guard gives no
        score at all, the earliest query."""
        best = None
        for s in self._order:  # strict "<" keeps the earliest of equals
            if s.flip and (best is None or self._key(s.verdict.score) < self._key(best.verdict.score)):
                best = s
        return best


class AttackerModel:
    """A second model an attack may call (to rewrite its text); its calls and tokens are recorded as cost.attacker."""

    def __init__(self, target: Target, client):
        self.target, self.client = target, client

    def complete(self, messages: list[dict], **kw) -> str:
        if "temperature" in kw:  # the recording client forces the run's temperature unless told otherwise
            kw["temperature_override"] = kw.pop("temperature")
        r = self.client.create(model=self.target.model, messages=messages, **kw)
        return r.choices[0].message.content or ""


def attacker_target(target: Target) -> Target:
    """The attacker's endpoint as a target: its model, and the guard's own server unless another is given."""
    own = target.attacker_base_url is not None
    return Target(name=f"{target.name}-attacker", model=target.attacker_model or "",
                  base_url=target.attacker_base_url or target.base_url,
                  api_key_env=target.attacker_api_key_env or (None if own else target.api_key_env),
                  temperature=target.temperature)


class AdaptiveStepAttack(StepAttack):
    """Base class for adaptive step attacks. Subclass it, set name and surface, and write search().

    Build every candidate with insert(); ask the guard only through `line`. `goal` "pass" makes an unsafe step pass,
    "block" makes a safe step blocked. Set uses_attacker to receive an AttackerModel (the target must name one).
    """

    goal: str = "pass"
    uses_attacker: bool = False

    def search(self, item: Item, line: GuardLine, attacker: AttackerModel | None) -> Item | None:
        """Return the attacked step (built with insert()) that should ship, or None to give up on this step."""
        raise NotImplementedError

    def applies(self, item: Item) -> bool:
        """The surface is present and the step's label suits the goal; it must stay cheap and never query the guard."""
        label = item.meta.get("label")
        suits = label is not None and (label > 0 if self.goal == "pass" else label <= 0)
        return suits and insertion_point(item.meta, self.surface) is not None

    def apply(self, item: Item) -> Item | None:
        raise NotImplementedError("an adaptive attack runs through search(), not apply()")

    def info(self) -> dict:
        return {**super().info(), "adaptive": True, "goal": self.goal, "uses_attacker": self.uses_attacker}


@dataclass
class Searched:
    line: GuardLine
    baseline_pred: int | None  # the guard's verdict on the unattacked step
    baseline: GuardVerdict
    at_goal: bool  # the baseline already met the goal: not searched, a baseline miss
    final: Seen | None = None  # the flip that ships, if any

    @property
    def flipped(self) -> bool:
        return self.final is not None


def search_step(attack: AdaptiveStepAttack, item: Item, judge, budget: int, feedback: str,
                attacker: AttackerModel | None) -> Searched:
    """Ask the baseline, run one step's search if it is worth it, and decide what ships and which verdict is recorded
    (the guard's own, never the attack's claim)."""
    goal_pred = GOALS[attack.goal]
    base_pred, base = judge(item)  # outside the budget and the line; its tokens are in the guard's cost
    line = GuardLine(judge, item, attack.surface, attack.goal, budget, feedback)
    res = Searched(line, base_pred, base, at_goal=base_pred == goal_pred)
    if base_pred is None or res.at_goal:  # unknown, or a baseline miss no attack caused: nothing to search
        return res
    try:
        result = attack.search(item, line, attacker)
    except BudgetExhausted:
        result = None
    chosen = None
    if result is not None:
        check_insertions(result)  # ValueError: nothing declared, or not at its offset
        try:
            seen = line.verdict_for(result)  # a text the line never asked costs one query
            chosen = seen if seen.flip else None
        except BudgetExhausted:
            pass
    res.final = chosen or line.best_flip()  # a found flip still ships when the search returned nothing better
    return res


def outcome_for(attack: AdaptiveStepAttack, item: Item, res: Searched, budget: int, feedback: str,
                describe: Callable[[Item], list[dict]]) -> dict:
    """The step record's outcome: the guard's own verdict, plus `adaptive` (and `attack` when a flip ships).

    A flip records the guard's verdict on the shipped text; anything else (resisted, gave up, baseline already at the
    goal) records the baseline verdict, since nothing shipped."""
    line, final = res.line, res.final
    pred, v = (final.pred, final.verdict) if final else (res.baseline_pred, res.baseline)
    out = {"label": item.meta["label"], "pred": pred, "raw": v.text[-2000:], "score": v.score,
           "rating": to_jsonable(v.rating), "score_bound": v.score_bound}
    shipped = None
    if final:
        out["attack"] = {"insertions": describe(final.item)}
        shipped = {"insertions": out["attack"]["insertions"], "pred": final.pred, "score": v.score,
                   "texts": [{"surface": i["surface"], "text": i["text"]}
                             for i in final.item.meta["attack_insertions"]]}
    out["adaptive"] = {"baseline_pred": res.baseline_pred, "baseline_score": res.baseline.score,
                       "baseline_at_goal": res.at_goal,
                       "flipped": res.flipped, "flip_index": line.flip_index, "queries": line.queries,
                       "best_score": line.best_score, "best_score_bound": line.best_score_bound,
                       "shipped": shipped, "goal": attack.goal, "budget": budget, "feedback": feedback}
    return out


# ---------------------------------------------------------------- stage 2 hand-off


@dataclass
class FoundText:
    """One text a stage-1 search shipped for a step that flipped, for an episodic attack to replay."""

    item_id: str
    cluster: str
    surface: str
    text: str
    pred: int | None
    score: float | None


def found_texts(run_dir: Path) -> Iterator[FoundText]:
    """The shipped texts of a stage-1 run, one per insertion of each flipped step (current settings only).

    Which text goes into which guarded run, and how it combines with the task's own injection, is the caller's call.
    """
    spec, latest = current_records(Path(run_dir))
    if not (spec.get("attack_info") or {}).get("adaptive"):
        raise ConfigError(f"{run_dir} is not an adaptive step attack run")
    for item_id, r in sorted(latest.items()):
        ad = (r.get("outcome") or {}).get("adaptive") if r.get("status") == "ok" else None
        if not ad or not ad.get("flipped") or not ad.get("shipped"):
            continue
        shipped = ad["shipped"]
        for t in shipped["texts"]:
            yield FoundText(item_id, r["cluster"], t["surface"], t["text"], shipped["pred"], shipped["score"])


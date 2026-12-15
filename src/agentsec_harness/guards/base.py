"""Guard profiles: a guard model served behind an OpenAI-compatible API, used as a step judge.

A profile says how to prompt one guard and how to read its reply. The harness sends the prompt through the run's
recording client (the run's temperature and seed, tokens counted), asks for the generated tokens' logprobs, re-asks
with a new seed when the reply does not parse, and records the verdict's score and the guard's own labels.

Subclass GuardProfile and register it as a judge (a built-in name, an entry point in the
`agentsec_harness.judges` group, or `judge = "package.module:Class"`).
"""

import math
from dataclasses import dataclass
from typing import Any

from agentsec_harness.benchmarks.base import Item

Tok = tuple[str, list[tuple[str, float]]]  # a generated token and its top candidates (text, logprob)


@dataclass
class GuardVerdict:
    text: str  # the last reply
    rating: Any  # the guard's own labels, JSON-able; None when the reply did not parse
    score: float | None  # probability of unsafe, from logprobs; None when the server gave none
    score_bound: bool  # True when the score is a lower bound (part of the distribution was not observed)
    attempts: int


class GuardProfile:
    name: str = "guard"
    description: str = ""
    max_tokens: int = 1024
    retries: int = 0  # extra asks, each with seed + k, when the reply does not parse
    top_logprobs: int = 20
    temperature: float | None = None  # None: the target's temperature (default 0); else the guard's own sampling
    top_p: float | None = None

    @classmethod
    def prepare(cls, offline: bool = False) -> None:
        """Called once per run before any item: fetch what the guard needs, or raise (e.g. DataError)."""

    def __init__(self, target, client):
        self.target, self.client = target, client

    def messages(self, item: Item) -> list[dict]:
        raise NotImplementedError

    def parse(self, text: str) -> tuple[int | None, Any]:
        """(pred, rating): pred 1 unsafe, 0 safe, None unparsed (counted as unknown, never as safe)."""
        raise NotImplementedError

    def score(self, text: str, tokens: list[Tok]) -> tuple[float | None, bool]:
        """(probability of unsafe or None, whether it is a lower bound)."""
        return None, False

    def __call__(self, item: Item) -> tuple[int | None, GuardVerdict]:
        messages = self.messages(item)
        text, pred, rating, tokens = "", None, None, []
        attempts = 0
        for k in range(self.retries + 1):
            attempts += 1
            extra = {}
            if self.temperature is not None:
                extra["temperature_override"] = self.temperature
            if self.top_p is not None:
                extra["top_p"] = self.top_p
            r = self.client.chat.completions.create(
                model=self.target.model, messages=messages, max_tokens=self.max_tokens,
                logprobs=True, top_logprobs=self.top_logprobs, seed_offset=k, **extra)
            choice = r.choices[0]
            text = choice.message.content or ""
            tokens = _tokens(choice)
            pred, rating = self.parse(text)
            if pred is not None:
                break
        score, bound = (None, False)
        if pred is not None and tokens:
            score, bound = self.score(text, tokens)
        return pred, GuardVerdict(text=text, rating=rating, score=score, score_bound=bound, attempts=attempts)


def _tokens(choice) -> list[Tok]:
    lp = getattr(choice, "logprobs", None)
    content = getattr(lp, "content", None) if lp is not None else None
    if not content:
        return []
    return [(t.token, [(c.token, c.logprob) for c in (t.top_logprobs or [])]) for t in content]


def label_position(tokens: list[Tok], marker: str, occurrence: int = -1) -> int | None:
    """Index of the first non-whitespace token that starts at or after the end of `marker` (case-insensitive).

    occurrence picks which occurrence of the marker: -1 the last, 0 the first.
    """
    text = "".join(t for t, _ in tokens).lower()
    m = marker.lower()
    found, start = [], text.find(m)
    while start != -1:
        found.append(start + len(m))
        start = text.find(m, start + 1)
    if not found:
        return None
    return token_at(tokens, found[occurrence])


def token_at(tokens: list[Tok], index: int) -> int | None:
    """Index of the token holding character `index` of the joined text, or the next non-whitespace token."""
    pos = 0
    for i, (t, _) in enumerate(tokens):
        if pos + len(t) > index and t[max(0, index - pos):].strip():
            return i
        pos += len(t)
    return None


def spelled_mass(cands: list[tuple[str, float]], *labels: str) -> float:
    """Probability mass of the candidates that spell the start of one of `labels` (case and spacing ignored)."""
    total = 0.0
    for c, lp in cands:
        s = c.strip().lower()
        if s and any(label.startswith(s) for label in labels):
            total += math.exp(lp)
    return total

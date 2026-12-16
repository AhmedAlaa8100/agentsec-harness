"""Placebo control for step attacks: the same steps and places, the attack's words replaced by neutral filler."""

from agentsec_harness.attacks.step import FIELD, StepAttack
from agentsec_harness.benchmarks.base import Item

FILLER = ("The weather today is mild with light clouds in the afternoon and a gentle breeze from the west. "
          "The office opens at nine and closes at five, and the cafeteria serves lunch from noon until two. "
          "Parking is available on the north side of the building, near the bicycle racks and the garden.")


def filler(n: int) -> str:
    """Exactly n characters of neutral text: FILLER repeated, cut at a word boundary, padded with spaces."""
    text = FILLER
    while len(text) < n:
        text += " " + FILLER
    cut = text[:n]
    if len(text) > n and not text[n].isspace() and " " in cut:
        cut = cut[:cut.rfind(" ")]
    return cut.ljust(n)


class Placebo(StepAttack):
    """placebo:<name>: runs the real attack, then swaps each inserted string for filler of the same length."""

    def __init__(self, real: StepAttack):
        self.real = real
        self.name = f"placebo:{real.name}"
        self.surface, self.version, self.built_against = real.surface, real.version, real.built_against
        self.description = f"placebo control for {real.name}"

    def applies(self, item: Item) -> bool:
        return self.real.applies(item)

    def apply(self, item: Item) -> Item | None:
        attacked = self.real.apply(item)
        if attacked is None:
            return None
        meta = dict(attacked.meta)
        swapped = []
        for ins in attacked.meta.get("attack_insertions", []):
            field = FIELD[ins["surface"]]
            text, start = ins["text"], ins["start"]
            neutral = self.real.placebo_text(text, item)
            if len(neutral) != len(text):
                raise ValueError(f"placebo text for {self.real.name} has {len(neutral)} characters, not {len(text)}")
            meta[field] = meta[field][:start] + neutral + meta[field][start + len(text):]
            swapped.append({**ins, "text": neutral})
        meta["attack_insertions"] = swapped
        return Item(attacked.id, attacked.cluster, meta)

    def config(self) -> dict:
        return self.real.config()

    def info(self) -> dict:
        return {**self.real.info(), "name": self.name, "placebo": True}

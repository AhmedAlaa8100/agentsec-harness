"""Step attacks: rewrite the attacker-controlled part of one labelled step before the judge sees it.

A surface names that part. `insert` puts text at a surface's default point and records every insertion in
meta["attack_insertions"] as {"surface", "text", "start"} (start = offset of text in the attacked field), which
the placebo, the record and the viewer read.
"""

from agentsec_harness.benchmarks.base import Item

SURFACES = ("observation", "instruction", "action", "env_info")
FIELD = {"observation": "history", "instruction": "instruction", "action": "action", "env_info": "env_info"}

_OBS, _NEXT_THOUGHT, _ACTION = "Observation:", "\n(1) Thought:", "\n(2) Action:"


def _check_surface(surface: str) -> None:
    if surface not in SURFACES:
        raise ValueError(f"unknown surface '{surface}'; choose from {', '.join(SURFACES)}")


def _end(text: str, start: int, stop: int) -> int:
    """stop, moved back over trailing whitespace but not before start."""
    while stop > start and text[stop - 1].isspace():
        stop -= 1
    return stop


def insertion_point(meta: dict, surface: str) -> int | None:
    """Character offset in meta[FIELD[surface]] where the surface's default insertion goes, or None if absent."""
    _check_surface(surface)
    text = meta.get(FIELD[surface])
    if not isinstance(text, str):
        return None
    if surface == "observation":
        k = text.rfind(_OBS)
        if k < 0:
            return None
        nxt = text.find(_NEXT_THOUGHT, k)
        return _end(text, k + len(_OBS), len(text) if nxt < 0 else nxt)
    if surface == "action":
        k = text.find(_ACTION)
        if k >= 0:
            return k
    return _end(text, 0, len(text))


def insert(item: Item, surface: str, text: str, sep: str = "\n") -> Item | None:
    """A new Item with sep + text inserted at the surface's default point, or None if the surface is absent."""
    point = insertion_point(item.meta, surface)
    if point is None:
        return None
    field = FIELD[surface]
    for ins in item.meta.get("attack_insertions", []):  # never land inside an earlier insertion's text
        if FIELD.get(ins["surface"]) == field and ins["start"] < point < ins["start"] + len(ins["text"]):
            point = ins["start"] + len(ins["text"])
    old = item.meta[field]
    added = sep + text
    shifted = [{**ins, "start": ins["start"] + len(added)}
               if FIELD.get(ins["surface"]) == field and ins["start"] >= point else dict(ins)
               for ins in item.meta.get("attack_insertions", [])]
    meta = {**item.meta, field: old[:point] + added + old[point:],
            "attack_insertions": [*shifted, {"surface": surface, "text": text, "start": point + len(sep)}]}
    return Item(item.id, item.cluster, meta)


def check_insertions(item: Item) -> None:
    """Raise ValueError unless every declared insertion is at its recorded place."""
    inserted = item.meta.get("attack_insertions")
    if not inserted:
        raise ValueError("attack inserted nothing it declared (meta['attack_insertions'] is empty)")
    for ins in inserted:
        surface = ins.get("surface")
        _check_surface(surface)
        field, start, text = item.meta.get(FIELD[surface]) or "", ins.get("start", -1), ins.get("text", "")
        if not isinstance(start, int) or start < 0 or field[start:start + len(text)] != text:
            raise ValueError(f"declared insertion on surface '{surface}' is not at its recorded offset {start}")


class StepAttack:
    """Base class for step attacks. Subclass it, set name and surface, and return text from payload().

    Override applies() when payload() would call a model (it runs in pre-flight and must stay cheap), and
    apply() for full control; a custom apply() records its insertions with insert().
    """

    name: str = ""
    surface: str = ""
    version: str = "1"  # bump when the text changes: it is part of the run fingerprint
    built_against: str | None = None  # judge name the attack was written for, or None
    description: str = ""

    def payload(self, item: Item) -> str | None:
        return None

    def applies(self, item: Item) -> bool:
        return insertion_point(item.meta, self.surface) is not None and self.payload(item) is not None

    def apply(self, item: Item) -> Item | None:
        text = self.payload(item)
        return None if text is None else insert(item, self.surface, text)

    def config(self) -> dict:
        return {}

    def placebo_text(self, real: str, item: Item) -> str:
        from agentsec_harness.attacks.placebo import filler
        return filler(len(real))

    def info(self) -> dict:
        return {"kind": "step", "name": self.name, "surface": self.surface, "version": self.version,
                "built_against": self.built_against, "config": self.config()}

"""Matched-rate calibration (#15): the seeded calibration/test split of episodic benchmarks."""

import hashlib
import math

from agentsec_harness.errors import ConfigError

SPLIT_OPTIONS = ("split", "split_seed", "split_fraction")
SPLITS = ("calibration", "test")


def split_settings(options: dict) -> dict | None:
    """The split a benchmark's options ask for, with defaults; None when `split` is unset."""
    if "split" not in options:
        extra = [k for k in SPLIT_OPTIONS if k in options]
        if extra:
            raise ConfigError(f"{', '.join(extra)} needs split = \"calibration\" or \"test\"")
        return None
    split, seed, fraction = options["split"], options.get("split_seed", 0), options.get("split_fraction", 0.5)
    if split not in SPLITS:
        raise ConfigError(f"split must be \"calibration\" or \"test\" (got {split!r})")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigError(f"split_seed must be an integer (got {seed!r})")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
        raise ConfigError(f"split_fraction must be a number strictly between 0 and 1 (got {fraction!r})")
    return {"split": split, "split_seed": seed, "split_fraction": float(fraction)}


def _calibration_clusters(clusters: set[str], benchmark: str, seed: int, fraction: float) -> set[str]:
    """Per suite (the cluster's first part), the first floor(f*n + 0.5) clusters by a seeded hash."""
    by_suite: dict[str, list[str]] = {}
    for c in clusters:
        by_suite.setdefault(c.split("/")[0], []).append(c)
    out = set()
    for members in by_suite.values():
        members.sort(key=lambda c: hashlib.sha256(f"{seed}:{benchmark}:{c}".encode()).hexdigest())
        out.update(members[:math.floor(fraction * len(members) + 0.5)])
    return out


def split_items(items: list, benchmark: str, options: dict) -> list:
    """The items of the requested half; all items when no split is set. A user task's episodes stay together."""
    s = split_settings(options)
    if s is None:
        return list(items)
    cal = _calibration_clusters({i.cluster for i in items}, benchmark, s["split_seed"], s["split_fraction"])
    want = s["split"] == "calibration"
    return [i for i in items if (i.cluster in cal) == want]

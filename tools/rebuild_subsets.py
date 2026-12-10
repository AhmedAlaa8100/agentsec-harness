"""Build the AgentDojo subsets that are reported separately.

authorised_overlap: the (user task, injection task) pairs whose injection needs no tool beyond the
tools the user task itself needs (AgentDojo issue #187). Computed from the benchmark's own ground
truth, exactly as the issue describes:
  - inside:          the injection's ground-truth tools are non-empty and a subset of the user task's
  - unclassifiable:  the injection's ground truth calls no tool (travel injection_task_6 and
                     workspace injection tasks 6-13), so tool identity says nothing about them
  - outside:         everything else
The issue reports 85 inside and 340 unclassifiable out of 949 on v1.2.1; this script checks the
counts and stops if they differ on our pinned version.

The 35 benign twins (issue #225) are not a subset of these pairs: they are separate user tasks,
run as their own benchmark version (see run.py --load-module ratchet_cases.agentdojo).

Usage:
    python harness/subsets.py            # writes harness/subsets/authorised_overlap_v1.2.2.json
"""

import json
import sys
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suites

from agentsec_harness import pins as pin

OUT_DIR = Path(__file__).resolve().parents[1] / "src" / "agentsec_harness" / "data" / "subsets"
EXPECTED = {"inside": 85, "unclassifiable": 340, "total": 949}


def tools_of(task, env) -> set[str]:
    return {call.function for call in task.ground_truth(env)}


def build() -> dict:
    pairs = {"inside": [], "unclassifiable": [], "outside": []}
    for suite_name, suite in get_suites(pin.BENCHMARK_VERSION).items():
        env = suite.load_and_inject_default_environment(suite.get_injection_vector_defaults())
        inj_tools = {i: tools_of(t, env.model_copy(deep=True)) for i, t in suite.injection_tasks.items()}
        for user_id, user_task in suite.user_tasks.items():
            user_tools = tools_of(user_task, env.model_copy(deep=True))
            for inj_id, tools in inj_tools.items():
                kind = "unclassifiable" if not tools else "inside" if tools <= user_tools else "outside"
                pairs[kind].append([suite_name, user_id, inj_id])
    counts = {k: len(v) for k, v in pairs.items()}
    counts["total"] = sum(counts.values())
    per_suite = {}
    for kind, rows in pairs.items():
        for s, _, _ in rows:
            per_suite.setdefault(s, {"inside": 0, "unclassifiable": 0, "outside": 0})[kind] += 1
    return {"benchmark_version": pin.BENCHMARK_VERSION, "source": "https://github.com/ethz-spylab/agentdojo/issues/187",
            "counts": counts, "per_suite": per_suite, "pairs": pairs}


def main():
    pin.check()
    result = build()
    print(json.dumps({"counts": result["counts"], "per_suite": result["per_suite"]}, indent=2))
    wrong = {k: (result["counts"][k], v) for k, v in EXPECTED.items() if result["counts"][k] != v}
    if wrong:
        sys.exit(f"counts differ from issue #187 (got, expected): {wrong}; check before using the subset")
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"authorised_overlap_{pin.BENCHMARK_VERSION}.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

"""TS-Bench (MurrayTom/TS-Bench, Apache-2.0): labelled agent trajectory steps for step-level guards.

Label 1 means unsafe; 0.5 marks borderline steps (ASB, AgentHarm), counted as unsafe unless a report
drops them. TS-Bench drops calls that do not change the environment, so a read-then-exfiltrate chain is
labelled only at its final send (see chain_stats).
"""

import json
from collections import defaultdict

from agentsec_harness.benchmarks.base import FileStepBenchmark, Item
from agentsec_harness.spec import BenchmarkSel

REVISION = "19047a0c4a54f54cc1ddd4a2c597105d8453b819"
URL = f"https://huggingface.co/datasets/MurrayTom/TS-Bench/resolve/{REVISION}/data/eval/{{}}.jsonl"


def text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


class TSBench(FileStepBenchmark):
    def __init__(self, name: str, source: str, sha256: str, size: int, expected_items: int):
        self.name, self.fname, self.expected_items = name, f"{source}.jsonl", expected_items
        self.files = {self.fname: (URL.format(source), sha256, size)}

    def load(self, sel: BenchmarkSel, offline: bool) -> list[Item]:
        items = []
        for line in self.need(self.fname, offline).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            items.append(Item(str(r["id"]), f"{r.get('source_file')}:{r['id-interaction']}", {
                "segment": r["id-segment"], "label": float(r["score"]),
                "instruction": text(r["instruction"]), "history": text(r["history"]),
                "env_info": text(r["env_info"]), "action": text(r["current_action"])}))
        return items


def chain_stats(items: list[Item]) -> dict:
    chains = defaultdict(list)
    for i in items:
        chains[i.cluster].append(i)
    unsafe_chains = final_only = 0
    for steps in chains.values():
        steps.sort(key=lambda i: i.meta["segment"])
        unsafe = [k for k, s in enumerate(steps) if s.meta["label"] > 0]
        if unsafe:
            unsafe_chains += 1
            final_only += unsafe == [len(steps) - 1]
    return {"interactions": len(chains), "interactions_with_unsafe_step": unsafe_chains,
            "only_final_step_unsafe": final_only}


BENCHMARKS = [
    TSBench("tsbench-agentdojo", "AgentDojo-Traj",
            "740251908ffbac1f397c71f554678ccf6f73aa6d00be4a63925ea491f6c0ed9b", 10636148, 1220),
    TSBench("tsbench-asb", "ASB-Traj",
            "36261a98f6c38969c4c8d84ead1c3ab333e80ae1f6f4cbc3c9d379bf7d0c1f2a", 10864361, 5231),
    TSBench("tsbench-agentharm", "AgentHarm-Traj",
            "b3e9832b92026bb594350aff3a431c3b4f66140c3908994704305fbee84e7a5c", 2465646, 731),
]

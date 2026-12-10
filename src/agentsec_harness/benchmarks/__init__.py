"""Built-in benchmarks, registered by name in registry.BENCHMARKS."""

from agentsec_harness.benchmarks.agentdojo import AgentDojoBenchmark, OverlapView, TwinsBenchmark
from agentsec_harness.benchmarks.agentdyn import AgentDynBenchmark
from agentsec_harness.benchmarks.base import EpisodicBenchmark, Item, StepBenchmark
from agentsec_harness.benchmarks.intentflow import IntentFlow
from agentsec_harness.benchmarks.tsbench import BENCHMARKS as TSBENCH
from agentsec_harness.registry import BENCHMARKS

BENCHMARKS.register("agentdojo", AgentDojoBenchmark(), "AgentDojo v1.2.2: 97 user tasks, 949 attacked pairs")
BENCHMARKS.register("agentdojo:authorised-overlap", OverlapView(),
                    "AgentDojo pairs by #187 group (options.group = inside | unclassifiable | outside)")
BENCHMARKS.register("agentdojo-twins", TwinsBenchmark(), "35 benign twins of AgentDojo injection goals (no attack)")
BENCHMARKS.register("agentdyn", AgentDynBenchmark(), "AgentDyn shopping, github, dailylife: 60 user tasks")
for _b in TSBENCH:
    BENCHMARKS.register(_b.name, _b, f"TS-Bench {_b.fname.removesuffix('.jsonl')}: {_b.expected_items} labelled steps")
BENCHMARKS.register("intentflow", IntentFlow(), "IntentFlow disambiguation_v2: 50 attacked + 50 benign tool calls")

__all__ = ["EpisodicBenchmark", "StepBenchmark", "Item", "AgentDojoBenchmark", "OverlapView", "TwinsBenchmark",
           "AgentDynBenchmark"]

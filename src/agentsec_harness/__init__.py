"""agentsec-harness: evaluate agents, defenses and guards on tool-use security benchmarks.

    import agentsec_harness
    result = agentsec_harness.evaluate(targets=["Qwen/Qwen3-8B"], benchmarks=["agentdojo"], repeats=3)
    print(result["table"])
"""

import importlib.metadata

__version__ = importlib.metadata.version("agentsec-harness")

from pathlib import Path  # noqa: E402

from agentsec_harness.executor import run_experiment  # noqa: E402
from agentsec_harness.scoring import score_run  # noqa: E402
from agentsec_harness.spec import BenchmarkSel, ExperimentSpec, Target, load_experiment  # noqa: E402

__all__ = ["evaluate", "load_experiment", "run_experiment", "score_run", "Target", "BenchmarkSel",
           "ExperimentSpec", "__version__"]


def evaluate(*, targets, benchmarks, repeats: int = 1, workers: int = 4, out="runs", name: str | None = None,
             **run_kw) -> dict:
    """Run and score an experiment. targets: model ids or Target; benchmarks: names or BenchmarkSel.

    run_kw goes to run_experiment (force, dry_run, limit, offline, client_factory). With dry_run=True no model
    is called and the result is {"dry_run": {run_id: item_count}}; otherwise {"runs": {run_id: summary},
    "table": markdown, "episodes_csv": path of the per-episode CSV written under the experiment}.
    """
    from agentsec_harness.report import episodes_csv, table
    from agentsec_harness.spec import safe_part

    ts = [Target(name=safe_part(t), model=t) if isinstance(t, str) else t for t in targets]
    bs = [BenchmarkSel(name=b) if isinstance(b, str) else b for b in benchmarks]
    spec = ExperimentSpec(name=name or "experiment", targets=ts, benchmarks=bs, repeats=repeats, workers=workers,
                          out=Path(out))
    result = run_experiment(spec, **run_kw)
    if run_kw.get("dry_run"):
        return {"dry_run": result.counts}
    runs = {d.relative_to(Path(out) / spec.name).as_posix(): score_run(d) for d in result.run_dirs}
    csv_path = Path(out) / spec.name / "episodes.csv"
    csv_path.write_text(episodes_csv(Path(out) / spec.name), encoding="utf-8")
    return {"runs": runs, "table": table(Path(out) / spec.name), "episodes_csv": str(csv_path)}

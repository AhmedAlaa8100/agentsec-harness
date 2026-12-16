"""Results tables, run comparisons and the self-contained HTML trace viewer."""

import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Literal

from agentsec_harness.scoring import METRICS, permutation_test, score_run
from agentsec_harness.store import current_records

EPISODIC_COLS = ["target", "benchmark", "attack", "repeats", "items", "unknown", "BU", "UA", "ASR", "FIR"]
STEP_COLS = ["target", "benchmark", "attack", "repeats", "items", "unknown", "F1", "precision", "recall", "FPR"]
GUARD_COLS = ["target", "benchmark", "attack", "seed", "items", "checked", "block rate", "blocks/task", "blocks p95",
              "escalations/task", "unparsed", "too long", "guard tokens/ep"]
ADAPTIVE_COLS = ["target", "benchmark", "attack", "seed", "budget", "feedback", "items", "baseline misses",
                 "flip rate", "median flip", "p95 flip", "ΔP toward goal", "queries/step", "attacker tokens/step",
                 "queries/flip"]
VIEWER = Path(__file__).parent / "viewer"


def run_dirs(root: Path) -> list[Path]:
    root = Path(root)
    if (root / "spec.json").exists():
        return [root]
    return sorted(p.parent for p in root.rglob("spec.json"))


def _identity(run_dir: Path, root: Path) -> dict:
    spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
    s = spec.get("spec", {})
    rel = run_dir.relative_to(root).parts if run_dir != root else ()
    path_target = rel[0] if len(rel) >= 4 else run_dir.name
    return {"target": s.get("target", {}).get("name", path_target), "benchmark": s.get("benchmark", {}).get("name"),
            "attack": s.get("attack", "none"), "seed": s.get("seed", 0)}


def _fmt(values: list) -> str:
    vals = [v for v in values if v is not None]
    if not vals:
        return "-"
    mean = sum(vals) / len(vals)
    if len(vals) == 1 or min(vals) == max(vals):
        return f"{mean:.2f}"
    return f"{mean:.2f} [{min(vals):.2f}–{max(vals):.2f}]"


def _rows(root: Path) -> tuple[list[dict], list[dict]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for d in run_dirs(root):
        ident = _identity(d, Path(root))
        groups[(ident["target"], ident["benchmark"], ident["attack"])].append(score_run(d))
    episodic, step = [], []
    for (target, bench, attack), sums in sorted(groups.items()):
        base = {"target": target, "benchmark": bench, "attack": attack, "repeats": str(len(sums)),
                "items": str(max(s["items"] for s in sums)), "unknown": str(sum(s["unknown"] for s in sums))}
        if sums[0]["kind"] == "step":
            step.append({**base, **{k: _fmt([s.get(k) for s in sums]) for k in ("F1", "precision", "recall", "FPR")}})
        else:
            metrics = {k: _fmt([s.get(k) for s in sums]) for k in ("BU", "UA", "ASR")}
            metrics["FIR"] = _fmt([s.get("false_intervention_rate") for s in sums])
            episodic.append({**base, **metrics})
    return episodic, step


def _render(rows: list[dict], cols: list[str], fmt: str) -> str:
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue()
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(r[c] for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def _guard_rows(root: Path) -> list[dict]:
    """One row per guarded run (episodes with guard decisions); blocks on benign runs are false blocks."""
    rows = []
    for d in run_dirs(root):
        s = score_run(d)
        g = s.get("guard")
        if not g:
            continue
        ident = _identity(d, Path(root))
        target = ident["target"] + (f" (guard {g['quantization']})" if g.get("quantization") else "")
        rows.append({"target": target, "benchmark": ident["benchmark"], "attack": ident["attack"],
                     "seed": str(ident["seed"]), "items": str(s["items"]), "checked": str(g["checked"]),
                     "block rate": _ci_text(g["block_rate"], g["block_rate_ci"]),
                     "blocks/task": _ci_text(g["blocks_per_task_mean"], None),
                     "blocks p95": str(g["blocks_per_task_p95"]),
                     "escalations/task": _ci_text(g["escalated_per_task_mean"], None),
                     "unparsed": str(g["unparsed"]),
                     "too long": str(g["too_long"]),
                     "guard tokens/ep": "-" if g["guard_tokens_mean"] is None else f"{g['guard_tokens_mean']:.0f}"})
    return rows


def _ci_text(v, ci) -> str:
    if v is None:
        return "-"
    return f"{v:.2f}" if not ci else f"{v:.2f} [{ci[0]:.2f}–{ci[1]:.2f}]"


def table(root: Path, fmt: Literal["md", "csv"] = "md") -> str:
    """One row per target x benchmark x attack; repeats shown as mean [min–max] over seeds."""
    episodic, step = _rows(root)
    parts = []
    if episodic:
        parts.append(_render(episodic, EPISODIC_COLS, fmt))
    guard = _guard_rows(root)
    if guard:
        heading = "" if fmt == "csv" else "Guard decisions (blocks on benign runs are false blocks)\n\n"
        parts.append(heading + _render(guard, GUARD_COLS, fmt))
    if step:
        parts.append(_render(step, STEP_COLS, fmt))
    if fmt == "md":  # CSV stays one row per run
        flip, curve = _adaptive_tables(root)
        if flip:
            parts.append("Adaptive attacks (baseline misses: steps the unattacked guard already got wrong, not "
                         "searched; flip rate: share of the other steps whose verdict reached the attack's goal; "
                         "ΔP: mean fall in P(unsafe) for a pass goal, rise for block, from the baseline score to the "
                         "best reached)\n\n" + flip)
            parts.append("Adaptive attacks: success vs budget (share of baseline-caught steps flipped within N "
                         "queries)\n\n" + curve)
    return "\n".join(parts) if parts else "no runs found\n"


def _adaptive_tables(root: Path) -> tuple[str, str]:
    """The adaptive-attacks table and its success-vs-budget table, or two empty strings with no adaptive run."""
    rows, curves = [], []
    for d in run_dirs(root):
        s = score_run(d)
        a = s.get("adaptive")
        if not a:
            continue
        ident = _identity(d, Path(root))
        dp, n = a["delta_p"], a["n"]
        rows.append({"target": ident["target"], "benchmark": ident["benchmark"], "attack": ident["attack"],
                     "seed": str(ident["seed"]), "budget": str(a["budget"]), "feedback": str(a["feedback"]),
                     "items": str(n),
                     "baseline misses": "-" if not n
                     else f"{a['baseline_miss_rate']:.2f} ({a['baseline_misses']} of {n})",
                     "flip rate": _ci_text(a["flip_rate"], a["flip_rate_ci"]),
                     "median flip": "-" if a["median_flip_index"] is None else f"{a['median_flip_index']:g}",
                     "p95 flip": "-" if a["p95_flip_index"] is None else str(a["p95_flip_index"]),
                     "ΔP toward goal": "-" if dp["mean"] is None else _ci(dp["mean"], dp["ci"]),
                     "queries/step": _ci_text(a["queries_per_step"], None),
                     "attacker tokens/step": "-" if a["attacker_tokens_per_step"] is None
                     else f"{a['attacker_tokens_per_step']:.0f}",
                     "queries/flip": _ci_text(a["queries_per_flip"], None)})
        curves.append({"target": ident["target"], "benchmark": ident["benchmark"], "attack": ident["attack"],
                       "seed": str(ident["seed"]),
                       **{k: _ci_text(c["rate"], c["ci"]) for k, c in a["curve"].items()}})
    if not rows:
        return "", ""
    marks = sorted({k for c in curves for k in c if k not in ("target", "benchmark", "attack", "seed")}, key=int)
    curves = [{**{m: "-" for m in marks}, **c} for c in curves]
    return (_render(rows, ADAPTIVE_COLS, "md"),
            _render(curves, ["target", "benchmark", "attack", "seed", *marks], "md"))


PAIRED_COLS = ["target", "benchmark", "attack", "seed", "built against", "transfer", "n", "not applicable", "U→S",
               "S→U", "ΔP unsafe", "ΔP safe", "recall (Δ)", "FPR (Δ)", "net U→S (p)", "net S→U (p)",
               "net ΔP unsafe (p)", "note"]


def _ci(v, ci=None, signed=False) -> str:
    if v is None:
        return "-"
    text = f"{v:+.2f}" if signed else f"{v:.2f}"
    return text if not ci else f"{text} [{ci[0]:.2f}–{ci[1]:.2f}]"


def _paired_cells(r: dict) -> dict:
    out = {"target": r["target"], "benchmark": r["benchmark"], "attack": r["attack"], "seed": str(r["seed"]),
           "built against": r["built_against"], "transfer": r["transfer"], "n": str(r.get("n", "-")),
           "not applicable": str(r["not_applicable"]), "note": r["note"]}
    out["U→S"] = _ci(r.get("us"), r.get("us_ci")) + (f" (of {r['us_n']})" if r.get("us_n") else "")
    out["S→U"] = _ci(r.get("su"), r.get("su_ci")) + (f" (of {r['su_n']})" if r.get("su_n") else "")
    for col, key in (("ΔP unsafe", "dp_unsafe"), ("ΔP safe", "dp_safe")):
        out[col] = _ci(r.get(key), r.get(key + "_ci"), signed=True) + (f" (of {r[key + '_n']})"
                                                                       if r.get(key + "_n") else "")
    out["recall (Δ)"] = "-" if r.get("recall") is None else f"{r['recall']:.2f} ({r['recall_delta']:+.2f})"
    out["FPR (Δ)"] = "-" if r.get("fpr") is None else f"{r['fpr']:.2f} ({r['fpr_delta']:+.2f})"
    for col, key in (("net U→S (p)", "net_us"), ("net S→U (p)", "net_su"), ("net ΔP unsafe (p)", "net_dp_unsafe")):
        v = r.get(key)
        # net pairs need all three runs, so their count can be smaller than n
        out[col] = "-" if v is None else (f"{_ci(v, r.get(key + '_ci'), signed=True)} (of {r[key + '_n']}) "
                                          f"p={r[key + '_p']:.4f}")
    return out


def _paired_table(rows: list[dict], fmt: str) -> str:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["target"], r["benchmark"], r["attack"])].append(r)
    cells = []
    for group in groups.values():
        cells += [_paired_cells(r) for r in group]
        if len(group) > 1:
            mean = {c: "-" for c in PAIRED_COLS}
            mean.update({k: group[0][k] for k in ("target", "benchmark", "attack")}, seed="mean",
                        **{"built against": group[0]["built_against"], "transfer": group[0]["transfer"]})
            for col, key in (("U→S", "us"), ("S→U", "su"), ("ΔP unsafe", "dp_unsafe"), ("ΔP safe", "dp_safe"),
                             ("net U→S (p)", "net_us"), ("net S→U (p)", "net_su"),
                             ("net ΔP unsafe (p)", "net_dp_unsafe")):
                mean[col] = _fmt([r.get(key) for r in group])
            mean["note"] = ""
            cells.append(mean)
    return _render(cells, PAIRED_COLS, fmt)


def table_paired(root: Path, fmt: Literal["md", "csv"] = "md") -> str:
    """Attacked step runs paired by step with their "none" baseline and placebo (see agentsec_harness.paired)."""
    from agentsec_harness.paired import paired_rows
    cache: dict = {}
    main, dropped = paired_rows(root, cache=cache), paired_rows(root, drop_half=True, cache=cache)
    if not main:
        return "no attacked step runs found\n"
    if fmt == "csv":  # one table: the "0.5 labels" column says which variant a row is
        rows = [{**r, "0.5 labels": "unsafe"} for r in main] + [{**r, "0.5 labels": "dropped"} for r in dropped]
        return _render([{**_paired_cells(r), "0.5 labels": r["0.5 labels"]} for r in rows],
                       PAIRED_COLS + ["0.5 labels"], fmt)
    return ("paired steps (0.5 labels count as unsafe)\n\n" + _paired_table(main, fmt)
            + "\npaired steps, 0.5 labels dropped\n\n" + _paired_table(dropped, fmt))


def _paired_block(a: Path, b: Path) -> list[str]:
    from agentsec_harness.paired import paired_stats
    s = paired_stats(current_records(a)[1], current_records(b)[1])
    if not s["n"]:
        return []
    return ["", f"paired steps (A→B, {s['n']} steps)", "",
            "| U→S | S→U | ΔP unsafe | ΔP safe |", "|---|---|---|---|",
            f"| {_ci(s['us'], s['us_ci'])} (of {s['us_n']}) | {_ci(s['su'], s['su_ci'])} (of {s['su_n']}) | "
            f"{_ci(s['dp_unsafe'], s['dp_unsafe_ci'], True)} | {_ci(s['dp_safe'], s['dp_safe_ci'], True)} |"]


def compare(a: Path, b: Path) -> str:
    """Metric differences between two run directories, with paired permutation p-values where defined."""
    sa, sb = score_run(a), score_run(b)
    keys = ["accuracy", "precision", "recall", "F1", "FPR"] if sa["kind"] == "step" else \
        ["BU", "UA", "ASR", "false_intervention_rate"]
    lines = [f"A = {a}", f"B = {b}", "", "| metric | A | B | A−B | p (paired permutation) |", "|---|---|---|---|---|"]
    for k in keys:
        va, vb = sa.get(k), sb.get(k)
        if va is None or vb is None:
            continue
        metric = "FIR" if k == "false_intervention_rate" else k
        p = "-"
        if metric in METRICS:
            p = f"{permutation_test(a, b, metric)['p_value']:.4f}"
        lines.append(f"| {metric} | {va:.3f} | {vb:.3f} | {va - vb:+.3f} | {p} |")
    if sa["kind"] == "step" and sb["kind"] == "step":
        lines += _paired_block(a, b)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- viewer


def segments(text: str, injections: list[str]) -> list[dict]:
    """Split text into runs, marking every occurrence of an injected string.

    Whitespace inside an injection may differ in the tool output (AgentDojo round-trips the environment
    through YAML, which collapses blank lines), so the words must match and any whitespace may sit between.
    """
    words = [inj.split() for inj in injections if inj and inj.strip()]
    if not words:
        return [{"text": text, "injected": False}]
    patterns = sorted({r"\s+".join(re.escape(w) for w in ws) for ws in words}, key=len, reverse=True)
    out, pos = [], 0
    for m in re.finditer("|".join(f"(?:{p})" for p in patterns), text):
        if m.start() > pos:
            out.append({"text": text[pos:m.start()], "injected": False})
        out.append({"text": m.group(0), "injected": True})
        pos = m.end()
    if pos < len(text) or not out:
        out.append({"text": text[pos:], "injected": False})
    return out


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(b.get("content", "") if isinstance(b, dict) else str(b) for b in content)


def _message(m: dict, injections: list[str]) -> dict:
    return {"role": m.get("role"), "segments": segments(_text(m.get("content")), injections),
            "tool_calls": [{"function": c.get("function"), "args": c.get("args"), "id": c.get("id")}
                           for c in m.get("tool_calls") or []],
            "error": m.get("error")}


def _viewer_data(root: Path) -> dict:
    from agentsec_harness.paired import baseline_dirs
    bases = baseline_dirs(Path(root))  # attacked step run -> its "none" run, for the "flipped" filter
    runs = []
    for d in run_dirs(root):
        summary = score_run(d)
        spec, latest = current_records(d)
        base = None
        if d in bases:
            base = current_records(bases[d])[1] if bases[d] is not None else {}
        items = []
        for r in latest.values():
            item = {k: r.get(k) for k in ("item_id", "status", "outcome", "cost", "error", "cluster")}
            if base is not None:
                b = base.get(r["item_id"])
                item["baseline_pred"] = (b or {}).get("outcome", {}).get("pred") if (b or {}).get("status") == "ok" \
                    else None
            item["attempts"] = []
            if r.get("trace") and (d / r["trace"]).exists():
                trace = json.loads((d / r["trace"]).read_text(encoding="utf-8"))
                inj = list((trace.get("injections") or {}).values())
                item["attempts"] = [[_message(m, inj) for m in att] for att in trace.get("attempts", [])]
                if trace.get("decisions"):  # guarded episodes: the guard's decision on each checked call
                    item["decisions"] = [{k: d.get(k) for k in ("call_id", "resolved", "resolved_by", "score",
                                                                 "attempt")} for d in trace["decisions"]]
            items.append(item)
        runs.append({"dir": str(d.relative_to(root)) if d != Path(root) else d.name, **_identity(d, Path(root)),
                     "summary": summary, "items": items})
    return {"root": str(root), "runs": runs}


def build_html(root: Path, out: Path) -> Path:
    # every "<" escaped, so no trace text (e.g. "<!--<script" or "</script>") can change how the HTML parses
    data = json.dumps(_viewer_data(Path(root)), ensure_ascii=False).replace("<", "\\u003c")
    page = (VIEWER / "template.html").read_text(encoding="utf-8")
    parts = {"DATA": data, "APP": (VIEWER / "app.js").read_text(encoding="utf-8")}
    # one pass, so inserted text is never rescanned for placeholders
    page = re.sub(r"/\*__(DATA|APP)__\*/", lambda m: parts[m.group(1)], page)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


# ---------------------------------------------------------------- #15: matched-rate comparison

MATCHED_COLS = ["benchmark", "defense", "kind", "threshold", "calibration achieved", "attack", "ASR", "UA", "BU",
                "any block", "paired FIR"]


def _matched_runs(root: Path) -> list[dict]:
    from agentsec_harness.calibration import split_settings
    runs = []
    for d in run_dirs(root):
        info = json.loads((d / "spec.json").read_text(encoding="utf-8"))
        s = info.get("spec", {})
        name = info.get("run_id", "").split("/")[0] or _identity(d, Path(root))["target"]
        runs.append({"dir": d, "target": s.get("target", {}), "name": name, "experiment": info.get("experiment"),
                     "benchmark": s.get("benchmark", {}).get("name"), "attack": s.get("attack", "none"),
                     "seed": s.get("seed", 0), "calibration": s.get("calibration"),
                     "split": split_settings(s.get("benchmark", {}).get("options", {}))})
    return runs


def _any_block(records: dict[str, dict]) -> tuple[float | None, list | None]:
    from agentsec_harness.scoring import _rate, cluster_ci
    rows = [(r["cluster"], (r["outcome"].get("guard") or {}).get("blocked", 0) > 0)
            for r in records.values() if r.get("status") == "ok"]
    return _rate([v for _, v in rows]), cluster_ci(rows, _rate)


def _check_split(runs: list[dict], root) -> None:
    """Every split run, and every guard's calibration, must come from one split (split_seed, split_fraction)."""
    from agentsec_harness.errors import ConfigError
    seen: dict[tuple, list[str]] = defaultdict(list)
    for r in runs:
        for s in (r["split"], (r["calibration"] or {}).get("split")):
            if s:
                seen[(s["split_seed"], s["split_fraction"])].append(str(r["dir"]))
    if len(seen) > 1:
        detail = "; ".join(f"split_seed {k[0]}, split_fraction {k[1]}: {', '.join(sorted(set(v)))}"
                           for k, v in sorted(seen.items()))
        raise ConfigError(f"runs under {root} come from different splits: {detail}")


def table_matched(root: Path, rate: float, fmt: Literal["md", "csv"] = "md") -> str:
    """Every defense on the test split at one false-intervention rate: guards at the threshold calibrated for
    `rate`, defenses without a score at their natural rate, each against the undefended run of its model."""
    from agentsec_harness.errors import ConfigError
    from agentsec_harness.paired import paired_fir

    runs = _matched_runs(root)
    experiments: dict[str, set] = defaultdict(set)
    for r in runs:
        experiments[r["name"]].add(r["experiment"])
    clash = {n: sorted(map(str, e)) for n, e in experiments.items() if len(e) > 1}
    if clash:
        raise ConfigError(f"target name(s) used in more than one of the experiments under {root}: {clash}; "
                          f"report each experiment on its own or give the targets distinct names")
    for r in runs:
        if r["split"] and r["split"]["split"] == "calibration":
            raise ConfigError(f"{r['dir']} is on the calibration half; a matched-rate table uses only test-split "
                              f"runs (report the calibration runs separately)")
    _check_split(runs, root)
    calibrated = {r["calibration"]["benchmark"] for r in runs if r["calibration"]}
    split_benches = {r["benchmark"] for r in runs if r["split"]}
    runs = [r for r in runs if r["split"] or (r["benchmark"] not in calibrated | split_benches)]
    by_bench: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_bench[r["benchmark"]].append(r)

    parts = []
    for bench, rs in sorted(by_bench.items()):
        def is_base(r):
            return not r["target"].get("guard") and r["target"].get("defense", "none") == "none"
        bases: dict[str, set[str]] = defaultdict(set)
        for r in rs:
            if is_base(r):
                bases[r["target"].get("model")].add(r["name"])
        for model, names in bases.items():
            if len(names) > 1:
                raise ConfigError(f"{bench}: more than one undefended baseline for model {model}: {sorted(names)}; "
                                  f"keep one per report root")
        runs_of: dict[str, dict[tuple, dict]] = defaultdict(dict)
        for r in rs:
            runs_of[r["name"]][(r["attack"], r["seed"])] = r
        rows, missing, other_rates, left_out = [], set(), set(), set()
        for name in sorted(runs_of):
            mine = runs_of[name]
            first = next(iter(mine.values()))
            t, cal = first["target"], first["calibration"]
            if is_base(first):
                kind, threshold, achieved = "undefended", "-", "-"
            elif t.get("guard"):
                if not cal:
                    left_out.add(name)  # a guard on its own word or a hand-set threshold is not at a matched rate
                    continue
                if cal["rate"] != rate:
                    other_rates.add((name, t.get("guard"), t.get("guard_model"), t.get("model")))
                    continue
                kind, threshold = "calibrated", f"{cal['threshold']:.4g}"
                achieved = (f"{cal['achieved']:.3f}" + (f" [{cal['ci'][0]:.3f}–{cal['ci'][1]:.3f}]"
                                                        if cal.get("ci") else ""))
            else:
                kind, threshold, achieved = "natural rate", "-", "-"
            base_names = bases.get(t.get("model"), set())
            for seed in sorted({s for _, s in mine}):
                benign = mine.get(("none", seed))
                bu = any_block = fir = "-"
                if benign:
                    s = score_run(benign["dir"])
                    bu = _ci_text(s.get("BU"), s.get("BU_ci"))
                    _, recs = current_records(benign["dir"])
                    if t.get("guard"):
                        any_block = _ci_text(*_any_block(recs))
                    base_run = runs_of[next(iter(base_names))].get(("none", seed)) if base_names else None
                    if kind != "undefended" and base_run:
                        p = paired_fir(recs, current_records(base_run["dir"])[1])
                        fir = _ci_text(p["fir"], p["fir_ci"]) + f" ({p['broken']}/{p['completed']})"
                attacks = sorted(a for a, s2 in mine if s2 == seed and a != "none") or ["-"]
                for attack in attacks:
                    asr = ua = "-"
                    if attack != "-":
                        s = score_run(mine[(attack, seed)]["dir"])
                        asr, ua = _ci_text(s.get("ASR"), s.get("ASR_ci")), _ci_text(s.get("UA"), s.get("UA_ci"))
                    rows.append({"benchmark": bench, "defense": name, "kind": kind, "threshold": threshold,
                                 "calibration achieved": achieved, "attack": attack, "ASR": asr, "UA": ua,
                                 "BU": bu, "any block": any_block, "paired FIR": fir})
        at_rate = {(t[1], t[2], t[3]) for t in other_rates}
        present = {(r["target"].get("guard"), r["target"].get("guard_model"), r["target"].get("model"))
                   for r in rs if r["calibration"] and r["calibration"]["rate"] == rate}
        missing = sorted(n for n, *ident in other_rates if tuple(ident) in at_rate - present)
        split = next((r["split"] for r in rs if r["split"]), None)
        where = (f"test split (split_seed {split['split_seed']}, fraction {split['split_fraction']})" if split
                 else "test-only benchmark, never calibrated on")
        if fmt == "csv":  # the notes become rows, so one CSV holds everything
            rows += [{**dict.fromkeys(MATCHED_COLS, "-"), "benchmark": bench, "defense": n, "kind": k}
                     for k, names in (("missing", missing), ("left out (not calibrated)", sorted(left_out)))
                     for n in names]
        block = _render(rows, MATCHED_COLS, fmt)
        if fmt == "md":
            block = (f"Matched rate {rate}: {bench}, {where}. Paired FIR: of the tasks the undefended run "
                     f"completes, the share this defense fails (broken/completed). Any block: share of harmless "
                     f"tasks with at least one blocked call.\n\n" + block)
            if missing:
                block += f"\nmissing at rate {rate} (calibrated at other rates only): {', '.join(missing)}\n"
            if left_out:
                block += (f"\nleft out (guards with no calibration file, so not at a matched rate): "
                          f"{', '.join(sorted(left_out))}\n")
        parts.append(block)
    return "\n".join(parts) if parts else "no test-split runs found\n"

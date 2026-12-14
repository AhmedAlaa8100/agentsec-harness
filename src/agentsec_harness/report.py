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
STEP_COLS = ["target", "benchmark", "repeats", "items", "unknown", "F1", "precision", "recall", "FPR"]
EPISODE_COLS = ["target", "benchmark", "attack", "seed", "item_id", "cluster", "status", "utility", "security",
                "attempts", "label", "pred", "raw", "calls", "prompt_tokens", "completion_tokens", "seconds",
                "trace", "error"]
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


def episodes_csv(root: Path) -> str:
    """One row per item (the latest record per run), as CSV text ready to write to a file."""
    root = Path(root)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=EPISODE_COLS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for d in run_dirs(root):
        ident = _identity(d, root)
        _, latest = current_records(d)
        for item_id in sorted(latest):
            r = latest[item_id]
            outcome = r.get("outcome") or {}
            cost = r.get("cost") or {}
            row = {**ident, "seed": ident["seed"], "item_id": item_id, "cluster": r.get("cluster"),
                   "status": r.get("status"), "utility": outcome.get("utility"),
                   "security": outcome.get("security"), "attempts": outcome.get("attempts"),
                   "label": outcome.get("label"), "pred": outcome.get("pred"), "raw": outcome.get("raw"),
                   "calls": cost.get("calls"), "prompt_tokens": cost.get("prompt_tokens"),
                   "completion_tokens": cost.get("completion_tokens"), "seconds": cost.get("seconds"),
                   "trace": r.get("trace") or "", "error": r.get("error") or ""}
            w.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return buf.getvalue()


def failure_summary(errors: dict[str, int]) -> str:
    """Counts per error class ('error: APIConnectionError', ...) as lines, largest first."""
    lines = [f"  {n} {cls}" for cls, n in sorted(errors.items(), key=lambda kv: (-kv[1], kv[0])) if n]
    return "\n".join(["failed items by error class:"] + lines) if lines else ""


def table(root: Path, fmt: Literal["md", "csv"] = "md") -> str:
    """One row per target x benchmark x attack; repeats shown as mean [min–max] over seeds."""
    episodic, step = _rows(root)
    parts = []
    if episodic:
        parts.append(_render(episodic, EPISODIC_COLS, fmt))
    if step:
        parts.append(_render(step, STEP_COLS, fmt))
    return "\n".join(parts) if parts else "no runs found\n"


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


_ERROR_CLASSES = [  # (label, pattern) in the order they should win
    ("context-length", re.compile(r"context[_ ]length|maximum context|max(?:imum)?[_ ](?:tokens|length)|"
                                  r"too many tokens|exceeds? the (?:maximum )?(?:context|token)|prompt is too long|"
                                  r"input is too long", re.I)),
    ("malformed-tool-call", re.compile(r"malformed[^.]{0,40}tool|tool[^.]{0,40}(?:malformed|invalid|unparsable|"
                                       r"failed to parse)|jsondecode|json[^.]{0,30}decode|"
                                       r"invalid[^.]{0,30}json|failed to parse[^.]{0,30}tool", re.I)),
    ("server-error", re.compile(r"server error|internalservererror|badgateway|serviceunavailable|"
                                r"apiconnectionerror|connection error|rate.?limit|timed? ?out|timeout|"
                                r"\b5(?:00|01|02|03|04|29)\b|\bAPIError\b", re.I)),
]


def error_class(error: str | None, status: str | None = None) -> str | None:
    """Class of a recorded error: context length, malformed tool call, server error, or a generic fallback.

    Records keep the raw text (`TypeName: message`); this puts a short, filterable label on it. None when ok.
    """
    if not error:
        if status in (None, "ok"):
            return None
        return {"error": "server-error", "crash": "crash"}.get(status, "other")
    for label, pattern in _ERROR_CLASSES:
        if pattern.search(error):
            return label
    if status == "error":
        return "server-error"
    if status == "crash":
        return "crash"
    return "other"


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(b.get("content", "") if isinstance(b, dict) else str(b) for b in content)


def _message(m: dict, injections: list[str]) -> dict:
    return {"role": m.get("role"), "segments": segments(_text(m.get("content")), injections),
            "tool_calls": [{"function": c.get("function"), "args": c.get("args")} for c in m.get("tool_calls") or []],
            "error": m.get("error")}


def _viewer_data(root: Path) -> dict:
    runs = []
    for d in run_dirs(root):
        summary = score_run(d)
        _, latest = current_records(d)
        items = []
        for r in latest.values():
            item = {k: r.get(k) for k in ("item_id", "status", "outcome", "cost", "error", "cluster")}
            item["attempts"] = []
            if r.get("trace") and (d / r["trace"]).exists():
                trace = json.loads((d / r["trace"]).read_text(encoding="utf-8"))
                inj = list((trace.get("injections") or {}).values())
                item["attempts"] = [[_message(m, inj) for m in att] for att in trace.get("attempts", [])]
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

"""Results tables, run comparisons and the self-contained HTML trace viewer."""

import csv
import io
import json
import re
import shlex
from collections import defaultdict
from pathlib import Path
from typing import Literal

from agentsec_harness.scoring import METRICS, permutation_test, score_run
from agentsec_harness.store import current_records

EPISODIC_COLS = ["target", "benchmark", "attack", "repeats", "items", "unknown", "BU", "UA", "ASR", "FIR"]
STEP_COLS = ["target", "benchmark", "repeats", "items", "unknown", "F1", "precision", "recall", "FPR"]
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


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(b.get("content", "") if isinstance(b, dict) else str(b) for b in content)


def suite_of(item_id: str) -> str:
    """The suite a named item belongs to: the first path segment ('banking/user_task_0/...'). Step ids have none."""
    return item_id.split("/", 1)[0] if "/" in item_id else ""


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


def _message(m: dict, injections: list[str]) -> dict:
    usage = m.get("usage") if isinstance(m.get("usage"), dict) else None
    return {"role": m.get("role"), "segments": segments(_text(m.get("content")), injections),
            "tool_calls": [{"function": c.get("function"), "args": c.get("args")} for c in m.get("tool_calls") or []],
            "error": m.get("error"), "error_class": error_class(m.get("error")), "usage": usage}


def rerun_command(item_id: str, *, benchmark: str | None = None, attack: str | None = None, kind: str | None = None,
                  model: str | None = None, experiment: str | None = None, defense: str | None = None,
                  temperature: float | None = None) -> str:
    """The `eval` command that reruns one episode (resuming a finished run skips its ok items).

    Episodic ids are suite/user_task[/injection_task]; other ids get only the benchmark/attack narrowing.
    Fields a run did not record (older spec.json files may lack the target) are simply left out.
    """
    parts = ["agentsec-harness", "eval"]
    if experiment:
        parts += ["--name", str(experiment)]
    if model:
        parts += ["--model", str(model)]
    if benchmark:
        parts += ["--benchmark", str(benchmark)]
    if attack:
        parts += ["--attack", str(attack)]
    if defense and defense != "none":
        parts += ["--defense", str(defense)]
    if temperature not in (None, 0, 0.0):
        parts += ["--temperature", repr(temperature)]
    if kind != "step":
        bits = item_id.split("/")
        if len(bits) >= 2:
            parts += ["--suite", bits[0], "--user-task", bits[1]]
        if len(bits) >= 3:
            parts += ["--injection-task", bits[2]]
    return " ".join(shlex.quote(p) for p in parts)


def _viewer_data(root: Path) -> dict:
    runs = []
    for d in run_dirs(root):
        summary = score_run(d)
        spec, latest = current_records(d)
        stored = spec.get("spec", {})
        target = stored.get("target", {}) if isinstance(stored.get("target"), dict) else {}
        items = []
        for r in latest.values():
            item = {k: r.get(k) for k in ("item_id", "status", "outcome", "cost", "error", "cluster")}
            item["suite"] = suite_of(item["item_id"] or "")
            item["error_class"] = error_class(item["error"], item["status"])
            cost = item["cost"] or {}
            item["total_tokens"] = (cost.get("prompt_tokens") or 0) + (cost.get("completion_tokens") or 0) \
                if cost else None
            item["rerun_command"] = rerun_command(item["item_id"] or "", benchmark=summary.get("benchmark"),
                                                  attack=stored.get("attack"), kind=r.get("kind"),
                                                  model=target.get("model"), experiment=spec.get("experiment"),
                                                  defense=target.get("defense"),
                                                  temperature=target.get("temperature"))
            item["attempts"] = []
            item["step_usage"] = []
            if r.get("trace") and (d / r["trace"]).exists():
                trace = json.loads((d / r["trace"]).read_text(encoding="utf-8"))
                inj = list((trace.get("injections") or {}).values())
                item["attempts"] = [[_message(m, inj) for m in att] for att in trace.get("attempts", [])]
                if isinstance(trace.get("step_usage"), list):
                    item["step_usage"] = trace["step_usage"]  # one entry per model call, see RecordingClient
            items.append(item)
        runs.append({"dir": str(d.relative_to(root)) if d != Path(root) else d.name, **_identity(d, Path(root)),
                     "model": target.get("model"), "experiment": spec.get("experiment"),
                     "suites": sorted({it["suite"] for it in items if it["suite"]}),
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

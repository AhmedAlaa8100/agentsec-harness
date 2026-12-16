"""The agentsec-harness command line. Handlers stay thin: they parse, call the library, print."""

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import traceback
import webbrowser
from pathlib import Path

from agentsec_harness.errors import ConfigError, HarnessError

REPO_ROOT = Path(__file__).resolve().parents[2]  # a source checkout; tools/ and configs/ live here

# Every user-facing command, for `--help` checks. Dev commands are hidden from the top-level help.
COMMANDS = ["eval", "list", "doctor", "report", "compare", "view", "data fetch", "data info", "pin check"]


def _parser(prog: str, help_text: str, example: str, sub=None, **kw) -> argparse.ArgumentParser:
    text = f"{help_text}\n\nexample:\n  {example}"
    if sub is None:
        return argparse.ArgumentParser(prog=prog, description=text,
                                       formatter_class=argparse.RawDescriptionHelpFormatter, **kw)
    return sub.add_parser(prog, description=text, help=help_text.split("\n")[0],
                          formatter_class=argparse.RawDescriptionHelpFormatter, **kw)


# ---------------------------------------------------------------- eval


def _spec_from_args(a):
    from agentsec_harness.spec import BenchmarkSel, from_flags, load_experiment, split_list

    if a.config is None:
        return from_flags(a, a.set)
    spec = load_experiment(a.config, a.set)
    target_flags = {k: getattr(a, k) for k in ("model", "base_url", "defense", "judge", "display_name",
                                               "api_key_env", "temperature", "system_message",
                                               "malformed_tool_calls") if getattr(a, k) is not None}
    for t in spec.targets:
        for k, v in target_flags.items():
            setattr(t, k, v)
    if a.benchmark:
        spec.benchmarks = [BenchmarkSel(name=b) for b in a.benchmark]
    for b in spec.benchmarks:
        if a.attack:
            b.attacks = a.attack
        if a.suite:
            b.suites = split_list(a.suite)
        if a.user_task:
            b.user_tasks = split_list(a.user_task)
        if a.injection_task:
            b.injection_tasks = split_list(a.injection_task)
        if getattr(a, "item_ids", None):
            b.item_ids = split_list(a.item_ids)
    for k in ("repeats", "workers", "name"):
        if getattr(a, k) is not None:
            setattr(spec, k, getattr(a, k))
    if a.out is not None:
        spec.out = Path(a.out)
    return spec


def cmd_eval(a) -> int:
    from agentsec_harness.executor import run_experiment
    from agentsec_harness.report import episodes_csv, failure_summary, table
    from agentsec_harness.scoring import score_run
    from agentsec_harness.spec import save_experiment

    spec = _spec_from_args(a)
    if a.save_config:
        save_experiment(spec, a.save_config)
        print(f"saved the experiment to {a.save_config}", file=sys.stderr)
    result = run_experiment(spec, force=a.force, dry_run=a.dry_run, limit=a.limit, offline=a.offline)
    if a.dry_run:
        for run_id, n in result.counts.items():
            print(f"{run_id}\t{n}")
        return 0
    for d in result.run_dirs:
        score_run(d)
    root = Path(spec.out) / spec.name
    csv_path = root / "episodes.csv"
    csv_path.write_text(episodes_csv(root), encoding="utf-8")
    print(table(root))
    print(f"per-episode results: {csv_path}", file=sys.stderr)
    if result.failed or result.errors:
        print(f"{result.failed} items did not finish (unknown in the scores); rerun the same command to retry them",
              file=sys.stderr)
        summary = failure_summary(result.errors)
        if summary:
            print(summary, file=sys.stderr)
    return 0


def add_eval(sub):
    p = _parser("eval", "Run an experiment from a config file and/or flags, score it and print the results table.",
                "agentsec-harness eval configs/quickstart.toml --set targets.0.model=Qwen/Qwen3-8B\n"
                "  agentsec-harness eval --model qwen3:1.7b --base-url http://localhost:11434/v1 "
                "--benchmark agentdojo --suite banking --attack important_instructions --limit 4", sub)
    p.add_argument("config", nargs="?", type=Path, help="experiment TOML (see configs/); flags override it")
    g = p.add_argument_group("target")
    g.add_argument("--model")
    g.add_argument("--base-url")
    g.add_argument("--api-key-env", help="environment variable holding the API key (never the key itself)")
    g.add_argument("--display-name", help="how attacks address the model (default: 'Local model')")
    g.add_argument("--temperature", type=float)
    g.add_argument("--defense", help="none, an AgentDojo defense, or package.module:factory")
    g.add_argument("--judge", help="step benchmarks: package.module:function instead of the LLM judge")
    g.add_argument("--system-message", help="benchmark (default), agentdojo, agentdyn, or literal text")
    g.add_argument("--malformed-tool-calls", choices=["unknown", "drop"])
    g = p.add_argument_group("what to run")
    g.add_argument("--benchmark", action="append", help="repeatable; see `agentsec-harness list benchmarks`")
    g.add_argument("--attack", action="append", help="repeatable; 'none' is the benign run")
    g.add_argument("--suite", action="append",
                   help="repeatable or comma-separated; AgentDojo/AgentDyn suites")
    g.add_argument("--user-task", action="append", help="repeatable or comma-separated user task ids")
    g.add_argument("--injection-task", action="append", help="repeatable or comma-separated injection task ids")
    g.add_argument("--item", "--task", dest="item_ids", action="append", metavar="ID",
                   help="repeatable or comma-separated exact item ids (e.g. banking/user_task_0); "
                        "works for episodic and step benchmarks without editing the config")
    g.add_argument("--repeats", type=int,
                   help="seeds per run (at temperature 0 the seed does not resample; variation is "
                        "server/GPU nondeterminism only)")
    g.add_argument("--limit", type=int, help="only the first N items of each run")
    g = p.add_argument_group("experiment")
    g.add_argument("--name", help="experiment name (its directory under --out)")
    g.add_argument("--out", help="results root (default runs)")
    g.add_argument("--workers", type=int)
    g.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config key, e.g. targets.0.temperature=0.2 (repeatable)")
    g.add_argument("--save-config", type=Path, metavar="FILE", help="write the resolved experiment as TOML")
    g.add_argument("--dry-run", action="store_true", help="count items and estimate cost; call no model")
    g.add_argument("--force", action="store_true", help="add to a run made with different settings")
    g.add_argument("--offline", action="store_true", help="never download data")
    p.set_defaults(fn=cmd_eval)


# ---------------------------------------------------------------- list


def cmd_list(a) -> int:
    from agentsec_harness.registry import ATTACKS, BENCHMARKS, DEFENSES, JUDGES
    from agentsec_harness.spec import BenchmarkSel

    if a.what == "benchmarks":
        for name, desc in BENCHMARKS.describe().items():
            b = BENCHMARKS.get(name)
            if b.kind == "step":
                size = f"{b.expected_items} steps"
            else:
                try:
                    benign = len(b.items(BenchmarkSel(name=name), "none"))
                    size = f"{benign} tasks"
                    if name != "agentdojo-twins":
                        size += f", {len(b.items(BenchmarkSel(name=name), 'important_instructions'))} attacked pairs"
                except HarnessError as e:
                    size = f"unavailable: {e}"
            print(f"{name:30} {b.kind:9} {size:32} {desc}")
    elif a.what == "configs":
        for path in sorted((Path.cwd() / "configs").glob("*.toml")) or sorted((REPO_ROOT / "configs").glob("*.toml")):
            first = next((ln.lstrip("# ").strip() for ln in path.read_text(encoding="utf-8").splitlines()
                          if ln.startswith("#")), "")
            print(f"{path.name:28} {first}")
    else:
        reg = {"attacks": ATTACKS, "defenses": DEFENSES, "judges": JUDGES}[a.what]
        if a.what == "judges":
            print(f"{'(default)':30} the target model as an LLM judge with the built-in guard prompt")
        for name, desc in reg.describe().items():
            print(f"{name:30} {desc}")
    return 0


def add_list(sub):
    p = _parser("list", "List what can be chosen: benchmarks (with sizes), attacks, defenses, judges, configs.",
                "agentsec-harness list benchmarks", sub)
    p.add_argument("what", choices=["benchmarks", "attacks", "defenses", "judges", "configs"])
    p.set_defaults(fn=cmd_list)


# ---------------------------------------------------------------- doctor


def cmd_doctor(a) -> int:
    results = []
    if os.environ.get("AGENTHARNESS_CACHE"):  # the variable's name before the project was renamed
        print("warn  AGENTHARNESS_CACHE is no longer read; use AGENTSEC_HARNESS_CACHE")

    def check(name, fn):
        try:
            status, detail = fn()
        except HarnessError as e:
            status, detail = "fail", str(e)
        except Exception as e:  # noqa: BLE001 - doctor reports everything
            status, detail = "fail", f"{type(e).__name__}: {e}"
        results.append(status)
        print(f"{status:5} {name:16} {detail}")

    def python():
        ok = sys.version_info >= (3, 11)
        return ("ok" if ok else "fail"), f"{platform.python_version()} ({sys.executable})"

    def packages():
        from agentsec_harness.store import _versions
        v = _versions()
        return ("ok" if all(v.values()) else "fail"), ", ".join(f"{k} {x}" for k, x in v.items())

    def pin():
        from agentsec_harness import pins
        rec = pins.check()
        return "ok", f"agentdojo {rec['agentdojo_version']}, {rec['file_count']} files match the pin"

    def agentdyn():
        from agentsec_harness.benchmarks.agentdyn import utf8_ok, verify_pack
        n, problems = verify_pack()
        if problems:
            return "fail", "; ".join(problems[:3])
        note = "" if utf8_ok() else " (Windows: run with python -X utf8 for AgentDyn episodes)"
        return ("ok" if utf8_ok() else "warn"), f"{n} vendored files verified against upstream{note}"

    def twins():
        from agentsec_harness.benchmarks.agentdojo import TwinsBenchmark
        return "ok", f"{sum(len(s.user_tasks) for s in TwinsBenchmark().suites().values())} twin tasks"

    def cache():
        from agentsec_harness.cache import cache_dir
        d = cache_dir()
        d.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(d).free / 1e9
        return ("ok" if free > 5 else "warn"), f"{d} ({free:.0f} GB free)"

    def server():
        from agentsec_harness.models import wait_for_server
        try:
            models = wait_for_server(a.base_url, timeout_s=3, poll_s=1)
        except ConnectionError as e:
            return "warn", str(e)
        return "ok", f"{a.base_url} serves {', '.join(models) or 'no models'}"

    def gpu():
        if not shutil.which("nvidia-smi"):
            return "warn", "nvidia-smi not found (fine for a remote server or a CPU-only check)"
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return "ok", out.replace("\n", "; ")

    for name, fn in (("python", python), ("packages", packages), ("agentdojo pin", pin), ("agentdyn pack", agentdyn),
                     ("benign twins", twins), ("cache", cache), ("model server", server), ("gpu", gpu)):
        check(name, fn)
    return 1 if "fail" in results else 0


def add_doctor(sub):
    p = _parser("doctor", "Check the installation, pins, vendored data, cache, model server and GPU.",
                "agentsec-harness doctor --base-url http://localhost:8000/v1", sub)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.set_defaults(fn=cmd_doctor)


# ---------------------------------------------------------------- results


def cmd_report(a) -> int:
    from agentsec_harness.report import episodes_csv, table, table_paired
    if a.format == "episodes":
        if a.paired:
            raise ConfigError("--paired does not support --format episodes (use --format md or csv)")
        text = episodes_csv(a.root)
    else:
        text = table_paired(a.root, a.format) if a.paired else table(a.root, a.format)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"wrote {a.out}", file=sys.stderr)
    else:
        print(text, end="")
    return 0


def cmd_compare(a) -> int:
    from agentsec_harness.report import compare
    print(compare(a.run_a, a.run_b), end="")
    return 0


def cmd_view(a) -> int:
    from agentsec_harness.report import build_html
    out = build_html(a.root, a.out or Path(a.root) / "view.html")
    print(f"wrote {out}")
    if a.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


def add_results(sub):
    p = _parser("report", "Print the results table of an experiment (repeats as mean [min–max]), "
                "or one row per episode/item with --format episodes (CSV).",
                "agentsec-harness report runs/gate --format csv --out gate.csv\n"
                "  agentsec-harness report runs/gate --format episodes --out episodes.csv", sub)
    p.add_argument("root", type=Path)
    p.add_argument("--format", choices=["md", "csv", "episodes"], default="md",
                   help="md/csv: the aggregated table; episodes: one CSV row per episode/item")
    p.add_argument("--out", type=Path)
    p.add_argument("--paired", action="store_true",
                   help="step attacks: pair each attacked run with its \"none\" run and placebo, step by step")
    p.set_defaults(fn=cmd_report)
    p = _parser("compare", "Compare two runs: metric differences with paired permutation p-values.",
                "agentsec-harness compare runs/gate/base/agentdojo/important_instructions/seed0 "
                "runs/gate/filter/agentdojo/important_instructions/seed0", sub)
    p.add_argument("run_a", type=Path)
    p.add_argument("run_b", type=Path)
    p.set_defaults(fn=cmd_compare)
    p = _parser("view", "Write a self-contained HTML viewer of an experiment's results and traces.",
                "agentsec-harness view runs/gate --open", sub)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--open", action="store_true", help="open it in the default browser")
    p.set_defaults(fn=cmd_view)


# ---------------------------------------------------------------- data and pins


def cmd_data_fetch(a) -> int:
    from agentsec_harness.registry import BENCHMARKS
    names = a.benchmarks or [n for n in BENCHMARKS.names() if BENCHMARKS.get(n).kind == "step"] + ["ts-guard"]
    for name in names:
        if name == "ts-guard":  # the TS-Guard judge's prompt file (ToolSafe's repository has no licence)
            from agentsec_harness.guards import tsguard
            tsguard.load_template()
            print(f"ok {name}: {tsguard.template_path()}")
            continue
        b = BENCHMARKS.get(name)
        if b.kind != "step":
            print(f"{name}: ships with the package, nothing to fetch")
            continue
        for path in b.fetch_all(offline=False):
            print(f"ok {name}: {path}")
    return 0


def _fmt_mb(n: float) -> str:
    return f"{n / 1e6:6.1f} MB" if n >= 1e6 else f"{n / 1e3:6.1f} KB"


def cmd_data_info(a) -> int:
    from agentsec_harness.cache import cache_dir, sha256_of
    from agentsec_harness.registry import BENCHMARKS
    print(f"cache: {cache_dir()}  (set AGENTSEC_HARNESS_CACHE to move it)")
    for name in BENCHMARKS.names():
        b = BENCHMARKS.get(name)
        if b.kind != "step":
            continue
        for fname, (_, digest, size) in b.files.items():
            path = b.path(fname)
            if not path.exists():
                print(f"{name:20} {fname:34} expected {_fmt_mb(size)}  missing")
                continue
            actual = path.stat().st_size
            try:
                state = "hash ok" if sha256_of(path) == digest else "hash MISMATCH"
            except OSError as e:
                state = f"hash unreadable ({e})"
            print(f"{name:20} {fname:34} {_fmt_mb(actual)} on disk, {_fmt_mb(size)} expected  {state}")
    return 0


def cmd_pin_check(a) -> int:
    from agentsec_harness import pins
    print(json.dumps(pins.check(), indent=1))
    return 0


def add_data(sub):
    p = sub.add_parser("data", help="Fetch or inspect benchmark data in the cache.")
    dsub = p.add_subparsers(dest="data_cmd", required=True)
    q = _parser("fetch", "Download and hash-check benchmark data and the ts-guard prompt file (all by default).",
                "agentsec-harness data fetch tsbench-agentdojo intentflow ts-guard", dsub)
    q.add_argument("benchmarks", nargs="*")
    q.set_defaults(fn=cmd_data_fetch)
    q = _parser("info", "Show the cache location, each data file's size on disk vs expected, "
                "and whether its SHA-256 hash check passes.", "agentsec-harness data info", dsub)
    q.set_defaults(fn=cmd_data_info)
    p = sub.add_parser("pin", help="Check the installed AgentDojo against the pin.")
    psub = p.add_subparsers(dest="pin_cmd", required=True)
    q = _parser("check", "Hash the installed agentdojo and compare it with the pinned 0.1.35.",
                "agentsec-harness pin check", psub)
    q.set_defaults(fn=cmd_pin_check)


# ---------------------------------------------------------------- dev (hidden)


def _dev_tool(script: str, extra: list[str]) -> int:
    path = REPO_ROOT / "tools" / script
    if not path.exists():
        raise ConfigError(f"{path} not found; dev commands need a source checkout of the repository")
    return subprocess.call([sys.executable, str(path), *extra])


def add_dev(sub):
    p = sub.add_parser("dev")
    dsub = p.add_subparsers(dest="dev_cmd", required=True)
    q = _parser("vendor-agentdyn", "Re-vendor the AgentDyn suite pack (network).",
                "agentsec-harness dev vendor-agentdyn --commit 5353cf7615b135cace8d07c8f12dac53a16b6db3", dsub)
    q.add_argument("--commit", default="5353cf7615b135cace8d07c8f12dac53a16b6db3")
    q.set_defaults(fn=lambda a: _dev_tool("vendor_agentdyn.py", ["--commit", a.commit]))
    q = _parser("rebuild-subsets", "Recompute the #187 authorised-overlap subset file.",
                "agentsec-harness dev rebuild-subsets --write", dsub)
    q.add_argument("--write", action="store_true")
    q.set_defaults(fn=lambda a: _dev_tool("rebuild_subsets.py", ["--write"] if a.write else []))


# ---------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    p = _parser("agentsec-harness", "Evaluate agents, defenses and guards on tool-use security benchmarks.",
                "agentsec-harness doctor && agentsec-harness eval configs/quickstart.toml")
    p.add_argument("--debug", action="store_true", help="show tracebacks")
    version = __import__("agentsec_harness").__version__
    p.add_argument("--version", action="version", version=f"agentsec-harness {version}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="{eval,list,doctor,report,compare,view,data,pin}")
    for add in (add_eval, add_list, add_doctor, add_results, add_data, add_dev):
        add(sub)
    return p


def _reexec_utf8(args: list[str]) -> int:
    """Run the CLI again in a UTF-8 mode child and return its exit code.

    The child shares the console, so Ctrl-C reaches it directly and it finishes in-flight items and leaves a
    resumable store; the parent ignores Ctrl-C meanwhile instead of killing the child.
    """
    env = {**os.environ, "AGENTSEC_HARNESS_NO_REEXEC": "1"}
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        return subprocess.Popen([sys.executable, "-X", "utf8", "-m", "agentsec_harness", *args], env=env).wait()
    finally:
        signal.signal(signal.SIGINT, previous)


def main(argv: list[str] | None = None) -> int:
    windows_without_utf8 = os.name == "nt" and not sys.flags.utf8_mode
    if argv is None and windows_without_utf8 and not os.environ.get("AGENTSEC_HARNESS_NO_REEXEC"):
        # AgentDojo opens suite data with the platform encoding; AgentDyn's data is UTF-8.
        return _reexec_utf8(sys.argv[1:])
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except HarnessError as e:
        if args.debug:
            traceback.print_exc()
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130

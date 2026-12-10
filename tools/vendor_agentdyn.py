"""Dev tool: vendor AgentDyn's three new suites as a suite pack that runs on upstream AgentDojo.

    python tools/vendor_agentdyn.py --commit 5353cf7615b135cace8d07c8f12dac53a16b6db3

Uses the network (api.github.com and raw.githubusercontent.com, ~0.7 MB). It copies only what upstream
agentdojo==0.1.35 lacks and rewrites imports with literal, reversible string pairs. Every rewrite is
recorded in MANIFEST.json with the upstream git blob SHA-1, so tests/test_agentdyn_pack.py can prove,
offline, that undoing the rewrites gives back AgentDyn's exact files. Anything it does not recognise
stops the tool with a list, instead of a guess.
"""

import argparse
import hashlib
import importlib
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import agentdojo

REPO = "leolee99/AgentDyn"
SUITES = ("shopping", "github", "dailylife")
NEW_TOOLS = ("dynamic_banking_client", "dynamic_calendar_client", "dynamic_email_client", "dynamic_web_client",
             "file_client", "github_client", "shopping_client", "tool_registry", "utils")
PKG = "agentsec_harness.suitepacks.agentdyn"
PACK = Path(__file__).resolve().parents[1] / "src" / "agentsec_harness" / "suitepacks" / "agentdyn"
UPSTREAM = Path(agentdojo.__file__).parent
TOOLS = "agentdojo.default_suites.v1.tools"
TYPES = f"{TOOLS}.types"

IMPORT_RE = re.compile(r"^([ \t]*)from[ \t]+(agentdojo[\w.]*)[ \t]+import[ \t]+(\([^)]*\)|[^\n]*)", re.M)
PLAIN_IMPORT_RE = re.compile(r"^[ \t]*import[ \t]+agentdojo[^\n]*", re.M)
SUITE_CALL_RE = re.compile(r'TaskSuite\[\w+\]\(\s*"(\w+)"[^\n]*\)(?=[ \t]*$)', re.M)  # to the line's last ")"
TASKSUITE_IMPORT_RE = re.compile(
    r"^from agentdojo\.task_suite(?:\.task_suite)? import [^\n]*\bTaskSuite\b[^\n]*$", re.M)


def http(url: str) -> bytes:
    headers = {"User-Agent": "agentsec-harness-vendor", "Accept": "application/vnd.github+json"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tree(commit: str) -> dict[str, dict]:
    """path -> tree entry, for every blob under src/agentdojo at the commit."""
    api = f"https://api.github.com/repos/{REPO}/git/trees/"
    sha = commit
    for part in ("src", "agentdojo"):
        sha = next(e["sha"] for e in json.loads(http(api + sha))["tree"] if e["path"] == part)
    listing = json.loads(http(api + sha + "?recursive=1"))
    if listing["truncated"]:
        sys.exit("GitHub truncated the tree listing; cannot vendor reliably")
    return {e["path"]: e for e in listing["tree"] if e["type"] == "blob"}


def local_path(upstream: str) -> str | None:
    parts = upstream.split("/")
    if upstream.startswith("default_suites/v1/") and parts[2] in SUITES:
        return "/".join(parts[2:])
    if upstream.startswith("default_suites/v1/tools/"):
        mod = parts[-1].removesuffix(".py")
        if mod in NEW_TOOLS:
            return f"tools/{mod}.py"
        if mod == "types":
            return "tools/types_ext.py"  # the whole AgentDyn types.py, verbatim; only its new classes are used
        return None
    if upstream.startswith("data/suites/") and parts[2] in SUITES:
        if not upstream.isascii():
            print(f"skipping {upstream!r}: non-ASCII file name, not referenced by the suite", file=sys.stderr)
            return None
        return "data/" + "/".join(parts[2:])
    return None


def split_names(names: str) -> list[str]:
    return [n.strip() for n in names.strip("()").replace("\n", " ").split(",") if n.strip()]


def plan_rewrites(text: str, new_types: set[str], problems: list[str], where: str) -> list[tuple[str, str]]:
    stmt_pairs: list[tuple[str, str]] = []
    module_pairs: list[tuple[str, str]] = []
    for line in PLAIN_IMPORT_RE.findall(text):
        problems.append(f"{where}: unsupported plain import: {line.strip()}")
    for m in IMPORT_RE.finditer(text):
        indent, module, names_text = m.groups()
        names = [n.split(" as ")[0].strip() for n in split_names(names_text)]
        top = module.split(".")
        if module.startswith("agentdojo.default_suites.v1.") and top[3] in SUITES:
            module_pairs.append((module, PKG + "." + ".".join(top[3:])))
        elif module.startswith(TOOLS + ".") and top[4] in NEW_TOOLS:
            module_pairs.append((module, f"{PKG}.tools." + ".".join(top[4:])))
        elif module == TYPES:
            ours = [n for n in split_names(names_text) if n.split(" as ")[0].strip() in new_types]
            theirs = [n for n in split_names(names_text) if n not in ours]
            gone = [n for n in theirs if not hasattr(importlib.import_module(TYPES), n.split(" as ")[0].strip())]
            if gone:
                problems.append(f"{where}: {TYPES} has no {gone} upstream or in AgentDyn's additions")
            if ours:
                lines = [f"{indent}from {TYPES} import {', '.join(theirs)}"] if theirs else []
                lines.append(f"{indent}from {PKG}.tools.types_ext import {', '.join(ours)}")
                stmt_pairs.append((m.group(0), "\n".join(lines)))
        else:
            try:
                mod = importlib.import_module(module)
            except ImportError:
                problems.append(f"{where}: module {module} is not in upstream agentdojo")
                continue
            missing = [n for n in names if n != "*" and not hasattr(mod, n)]
            if missing:
                problems.append(f"{where}: upstream {module} has no {missing}")
    for m in SUITE_CALL_RE.finditer(text):
        name = m.group(1)
        stmt_pairs.append((m.group(0), m.group(0)[:-1] + f', data_path=DATA_DIR / "{name}")'))
        imp = TASKSUITE_IMPORT_RE.search(text)
        if imp is None:
            problems.append(f"{where}: TaskSuite is constructed but its import was not found")
        else:
            stmt_pairs.append((imp.group(0), imp.group(0) + f"\nfrom {PKG} import DATA_DIR"))
    if "importlib.resources" in text or 'files("agentdojo")' in text:
        problems.append(f"{where}: reads package data directly; would not find the pack's data")
    return stmt_pairs + sorted(set(module_pairs), key=lambda p: -len(p[0]))


def apply(text: str, pairs: list[tuple[str, str]], where: str) -> str:
    original = text
    for old, new in pairs:
        if new in original:
            sys.exit(f"{where}: rewrite target already present upstream, cannot be reversed: {new!r}")
        if old not in text:
            sys.exit(f"{where}: rewrite source not found: {old!r}")
        text = text.replace(old, new)
    back = text
    for old, new in reversed(pairs):
        back = back.replace(new, old)
    if back != original:
        sys.exit(f"{where}: rewrites are not reversible")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commit", required=True)
    args = ap.parse_args()

    entries = tree(args.commit)
    raw = f"https://raw.githubusercontent.com/{REPO}/{args.commit}/src/agentdojo/"
    problems: list[str] = []

    # unchanged upstream tool modules must be byte-identical, or the pack would run on different tools
    for path, e in entries.items():
        if path.startswith("default_suites/v1/tools/") and local_path(path) is None:
            up = UPSTREAM / path
            if not up.exists() or git_blob_sha1(up.read_bytes()) != e["sha"]:
                problems.append(f"{path} differs from upstream agentdojo; the pack assumes it is unchanged")

    files: dict[str, tuple[str, bytes]] = {}
    for path, e in sorted(entries.items()):
        dest = local_path(path)
        if dest is None:
            continue
        data = http(raw + path)
        if git_blob_sha1(data) != e["sha"]:
            sys.exit(f"{path}: downloaded bytes do not match the git blob {e['sha']}")
        files[dest] = (path, data)
    print(f"downloaded {len(files)} files, {sum(len(d) for _, d in files.values())} bytes", file=sys.stderr)

    upstream_types = importlib.import_module(TYPES)
    dyn_types = files["tools/types_ext.py"][1].decode()
    top_level = re.findall(r"^(?:class (\w+)|(\w+)[ \t]*(?::[^=\n]*)?=)", dyn_types, re.M)
    new_types = {a or b for a, b in top_level if not hasattr(upstream_types, a or b)}
    print(f"new names in types.py: {sorted(new_types)}", file=sys.stderr)

    out: dict[str, tuple[bytes, list]] = {}
    for dest, (path, data) in files.items():
        pairs: list[tuple[str, str]] = []
        if dest.endswith(".py") and dest != "tools/types_ext.py":
            text = data.decode("utf-8")
            pairs = plan_rewrites(text, new_types, problems, path)
            data = apply(text, pairs, path).encode("utf-8")
        out[dest] = (data, pairs)
    if problems:
        print("stopping; unrecognised imports or files:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1

    for sub in [*SUITES, "tools", "data"]:
        shutil.rmtree(PACK / sub, ignore_errors=True)
    manifest = []
    for dest, (data, pairs) in sorted(out.items()):
        target = PACK / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        manifest.append({"local": dest, "upstream": files[dest][0], "upstream_blob": entries[files[dest][0]]["sha"],
                         "rewrites": [list(p) for p in pairs], "sha256": hashlib.sha256(data).hexdigest()})
    (PACK / "LICENSE").write_bytes(http(f"https://raw.githubusercontent.com/{REPO}/{args.commit}/LICENSE"))
    (PACK / "tools" / "__init__.py").write_text('"""AgentDyn tool modules that upstream AgentDojo lacks."""\n')
    (PACK / "MANIFEST.json").write_text(json.dumps(
        {"repo": REPO, "commit": args.commit, "upstream_root": "src/agentdojo", "files": manifest}, indent=1) + "\n")
    print(f"wrote {len(manifest)} files to {PACK}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

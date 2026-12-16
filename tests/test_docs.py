import argparse
import dataclasses
from pathlib import Path

from agentsec_harness.cli import build_parser
from agentsec_harness.registry import BENCHMARKS
from agentsec_harness.spec import BenchmarkSel, ExperimentSpec, Target

ROOT = Path(__file__).resolve().parent.parent


def _options(parser: argparse.ArgumentParser) -> set[str]:
    out = set()
    for action in parser._actions:
        out.update(s for s in action.option_strings if s.startswith("--") and s not in ("--help",))
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                if name != "dev":
                    out |= _options(sub)
    return out


def test_every_option_documented():
    usage = (ROOT / "docs" / "usage.md").read_text(encoding="utf-8")
    missing = [o for o in sorted(_options(build_parser())) if f"`{o}" not in usage]
    missing += [f"{cls.__name__}.{f.name}" for cls in (Target, BenchmarkSel, ExperimentSpec)
                for f in dataclasses.fields(cls) if f"`{f.name}`" not in usage]
    missing += [b for b in BENCHMARKS.names() if f"`{b}`" not in usage]
    assert not missing, f"not in docs/usage.md: {missing}"


def test_step_attacks_documented():
    usage = (ROOT / "docs" / "usage.md").read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert all(w in usage for w in ("## Step attacks", "`placebo:", "`file:", "--paired", "not applicable"))
    assert "class " in contributing and "StepAttack" in contributing and "attack_insertions" in contributing


def test_matched_rate_documented():
    usage = (ROOT / "docs" / "usage.md").read_text(encoding="utf-8")
    for w in ("## Matched-rate comparison", "`calibrate`", "`--matched-rate`", "`split`", "`split_seed`",
              "`split_fraction`", "paired FIR", "any block", "natural rate", "calibrate-example.toml", "watch"):
        assert w in usage, w


def test_adaptive_attacks_documented():
    usage = (ROOT / "docs" / "usage.md").read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert all(w in usage for w in ("## Adaptive attacks", "`BudgetExhausted`", "`cost.attacker`", "found_texts",
                                    "success vs budget", "`flip_index`", "`baseline_at_goal`",
                                    "hard to skip by accident"))
    assert "AdaptiveStepAttack" in contributing and "line.ask" in contributing


def test_live_guards_documented():
    from agentsec_harness.live import BLOCKED_TEXT
    usage = (ROOT / "docs" / "usage.md").read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert all(w in usage for w in ("## Guards as live defenses", "`guard_unparsed`", "`guard_quantization`",
                                    BLOCKED_TEXT, "agent-guard", "AGENT=qwen3-8b-fp8", "too_long"))
    assert "live_item" in contributing and "agentsec_decisions" in contributing
    assert "`call_id`" in usage and "label, reply" not in usage
    assert "decisions=None" in contributing and "only on guarded targets" in contributing


def test_readme_short_and_linked():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(readme.splitlines()) <= 80 and "docs/usage.md" in readme and "Fidelity" in readme


# ---------------------------------------------------------------- public-facing files

import re  # noqa: E402

import yaml  # noqa: E402

import agentsec_harness  # noqa: E402


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_readme_install_and_reporting():
    r = read("README.md")
    assert "pip install agentsec-harness" in r and "ghcr.io/ahmedalaa8100/agentsec-harness" in r
    assert "issues/new/choose" in r and "CHANGELOG.md" in r and len(r.splitlines()) <= 80


def test_changelog_has_current_version():
    assert f"## [{agentsec_harness.__version__}] - " in read("CHANGELOG.md")


def test_issue_forms_valid():
    for name in ("bug_report.yml", "question.yml"):
        form = yaml.safe_load(read(f".github/ISSUE_TEMPLATE/{name}"))
        assert {"name", "description", "body"} <= form.keys()
    assert yaml.safe_load(read(".github/ISSUE_TEMPLATE/config.yml"))["blank_issues_enabled"] is False
    assert "agentsec-harness doctor" in read(".github/ISSUE_TEMPLATE/bug_report.yml")


def test_community_files():
    coc = read("CODE_OF_CONDUCT.md")
    assert "Contributor Covenant" in coc and not re.search(r"[\w.+-]+@[\w-]+\.\w+", coc)  # no e-mail address
    assert "security/advisories/new" in read("SECURITY.md")
    assert yaml.safe_load(read(".github/dependabot.yml"))["updates"][0]["package-ecosystem"] == "github-actions"
    assert (ROOT / ".github/pull_request_template.md").exists()


def test_usage_documents_guard_judges():
    usage = (ROOT / "docs" / "usage.md").read_text(encoding="utf-8")
    for needle in ("`ts-guard`", "`stepguard`", "score_bound", "GUARD=ts-guard", "repro-tsguard.toml",
                   "data fetch ts-guard"):
        assert needle in usage, needle
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "GuardProfile" in contributing and "`score`" in contributing

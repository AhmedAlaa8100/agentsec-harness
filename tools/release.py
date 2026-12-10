"""Release helpers for the release workflow (stdlib only).

    python tools/release.py check-version v1.2.3   # prints 1.2.3, or exits non-zero if pyproject disagrees
    python tools/release.py notes 1.2.3 > notes.md # the CHANGELOG.md section of that version
"""
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_version(tag: str, pyproject: Path) -> str:
    """The version in pyproject.toml, if the tag is exactly `v` + that version; otherwise SystemExit."""
    version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    if tag != f"v{version}":
        raise SystemExit(f"tag {tag} does not match the version in {pyproject.name}: {version} (expected v{version})")
    return version


def changelog_section(version: str, changelog: Path) -> str:
    """The text under `## [version] - DATE`, up to the next `## [` heading; SystemExit if there is none."""
    text = changelog.read_text(encoding="utf-8")
    m = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", text, re.M | re.S)
    if not m:
        raise SystemExit(f"{changelog.name} has no '## [{version}] - DATE' section")
    return m.group(1).strip() + "\n"


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "check-version":
        print(check_version(argv[1], ROOT / "pyproject.toml"))
        return 0
    if len(argv) == 2 and argv[0] == "notes":
        sys.stdout.write(changelog_section(argv[1], ROOT / "CHANGELOG.md"))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

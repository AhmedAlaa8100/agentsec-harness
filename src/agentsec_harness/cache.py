"""Where downloaded benchmark data lives, and a verified download."""

import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

from agentsec_harness.errors import DataError


def cache_dir() -> Path:
    """$AGENTSEC_HARNESS_CACHE, else ~/.cache/agentsec-harness."""
    env = os.environ.get("AGENTSEC_HARNESS_CACHE")
    return Path(env) if env else Path.home() / ".cache" / "agentsec-harness"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, sha256: str, dest: Path, *, offline: bool = False, size_hint: int | None = None) -> Path:
    """Return dest, downloading it first if missing. The file is only kept if its SHA-256 matches."""
    if dest.exists() and sha256_of(dest) == sha256:
        return dest
    if offline:
        raise DataError(f"{dest.name} is not in the cache ({dest.parent}) and --offline forbids downloading it")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    size = ""
    if size_hint:
        size = f" ({size_hint / 1e6:.1f} MB)" if size_hint >= 1e6 else f" ({round(size_hint / 1e3)} KB)"
    print(f"downloading {dest.name}{size} from {url}", file=sys.stderr)
    try:
        with urllib.request.urlopen(url) as resp, part.open("wb") as out:
            shutil.copyfileobj(resp, out)
    except OSError as e:
        part.unlink(missing_ok=True)
        raise DataError(f"could not download {dest.name} from {url}: {e}") from e
    got = sha256_of(part)
    if got != sha256:
        part.unlink(missing_ok=True)
        raise DataError(f"{dest.name}: SHA-256 {got} does not match the pinned {sha256}; not using it")
    part.replace(dest)
    return dest

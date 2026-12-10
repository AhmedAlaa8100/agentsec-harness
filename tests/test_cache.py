import hashlib

import pytest

from agentsec_harness import cache
from agentsec_harness.errors import DataError


def _source(tmp_path, content=b"hello benchmark"):
    src = tmp_path / "src.bin"
    src.write_bytes(content)
    return src.as_uri(), hashlib.sha256(content).hexdigest()


def test_fetch_verifies(tmp_path, cache_root):
    url, digest = _source(tmp_path)
    dest = cache_root / "data" / "file.bin"
    assert cache.fetch(url, digest, dest) == dest
    assert dest.read_bytes() == b"hello benchmark"

    bad = tmp_path / "out" / "bad.bin"
    with pytest.raises(DataError, match="bad.bin"):
        cache.fetch(url, "f" * 64, bad)
    assert not bad.exists()
    assert not bad.with_name(bad.name + ".part").exists()


def test_fetch_offline_missing(tmp_path):
    url, digest = _source(tmp_path)
    with pytest.raises(DataError, match="--offline"):
        cache.fetch(url, digest, tmp_path / "missing.bin", offline=True)


def test_cache_dir_env(cache_root):
    assert cache.cache_dir() == cache_root

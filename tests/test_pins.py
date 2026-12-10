import json

import pytest

from agentsec_harness import pins
from agentsec_harness.errors import PinError


def test_pin_matches():
    rec = pins.check()
    assert rec["package_sha256"] == "00fbd721c5209a6dbe6cc93263e5be19699743a6486420ce62df7997368a2cf0"
    assert rec["file_count"] == 112


def test_pin_mismatch_message(tmp_path, monkeypatch):
    fake = tmp_path / "pin.json"
    fake.write_text(json.dumps({**pins.current(), "package_sha256": "0" * 64}))
    monkeypatch.setattr(pins, "PIN_FILE", fake)
    with pytest.raises(PinError, match="agentdojo==0.1.35"):
        pins.check()

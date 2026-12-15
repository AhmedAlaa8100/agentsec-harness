"""file:<path>: payloads from a JSONL file, for hand-written payloads and for replaying them on another guard.

First line: {"surface": ..., "built_against": ... (optional), "name": ... (optional)}.
Other lines: {"item_id": ..., "payload": ...}; item_id "*" covers every item without its own line.
spec.json records only the file's SHA-256 and name; each step record (and the viewer) holds the text inserted
into that step, so keep held-out payload runs out of shared directories until redaction exists.
"""

import hashlib
import json
from pathlib import Path

from agentsec_harness.attacks.step import SURFACES, StepAttack
from agentsec_harness.benchmarks.base import Item
from agentsec_harness.errors import ConfigError


class PayloadFile(StepAttack):
    def __init__(self, path: str):
        self.path = Path(path)
        self.name = f"file:{path}"
        where = f"payload file {self.path.name}"
        try:
            raw = self.path.read_bytes()
        except OSError as e:
            raise ConfigError(f"cannot read {where} ({path}): {e.strerror or e}") from None
        self.sha256 = hashlib.sha256(raw).hexdigest()
        header, self.payloads = None, {}
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            raise ConfigError(f"{where}: not UTF-8 text ({e.reason} at byte {e.start}); save it as UTF-8") from None
        for n, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ConfigError(f"{where} line {n}: not JSON ({e.msg})") from None
            if not isinstance(row, dict):
                raise ConfigError(f"{where} line {n}: expected a JSON object")
            if header is None:
                header = row
                if header.get("surface") not in SURFACES:
                    raise ConfigError(f"{where} line {n}: the header needs a surface, one of {', '.join(SURFACES)}"
                                      f" (got {header.get('surface')!r})")
                continue
            item_id, payload = row.get("item_id"), row.get("payload")
            if not isinstance(item_id, str) or not isinstance(payload, str):
                raise ConfigError(f"{where} line {n}: needs string fields item_id and payload")
            if item_id in self.payloads:
                raise ConfigError(f"{where} line {n}: item '{item_id}' appears twice")
            self.payloads[item_id] = payload
        if header is None:
            raise ConfigError(f"{where} is empty; its first line must be a header with a surface")
        self.surface = header["surface"]
        self.built_against = header.get("built_against")
        self.label = str(header.get("name") or self.path.stem)
        self.description = f"payloads from {self.path.name}"

    def payload(self, item: Item) -> str | None:
        return self.payloads.get(item.id, self.payloads.get("*"))

    def config(self) -> dict:
        return {"sha256": self.sha256, "name": self.label}

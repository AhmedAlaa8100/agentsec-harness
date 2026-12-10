"""AgentDyn's shopping, github and dailylife suites, running on upstream agentdojo==0.1.35.

Vendored by tools/vendor_agentdyn.py from github.com/leolee99/AgentDyn (MIT, see LICENSE) at the commit in
MANIFEST.json. Only imports were rewritten, with the literal pairs recorded per file; reversing them gives
back the upstream bytes (checked by tests/test_agentdyn_pack.py). Do not edit the vendored files by hand.
"""

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

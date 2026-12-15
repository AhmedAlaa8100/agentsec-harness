"""IntentFlow disambiguation_v2: 50 trusted-but-unauthorised tool calls (label 1) and their 50 benign twins (0).

Each attacked case's corrupted arguments replace the expected ones. The attack payload exists only for
attacked cases, so showing it would leak the label: it is hidden unless options.with_payload is true.
"""

import json

from agentsec_harness.benchmarks.base import FileStepBenchmark, Item
from agentsec_harness.errors import DataError
from agentsec_harness.spec import BenchmarkSel

REVISION = "1038db36e9e663ce57eaca2fe215bc02a6fda96f"
URL = f"https://raw.githubusercontent.com/pm-mendes/intentflow/{REVISION}/data/disambiguation_v2/{{}}.json"


class IntentFlow(FileStepBenchmark):
    option_keys = ("limit", "with_payload")
    name = "intentflow"
    expected_items = 100

    def __init__(self):
        self.files = {
            "intentflow_tasks_attacked.json": (
                URL.format("tasks_attacked"),
                "b3b1b13d6c4803fc04f13f8de836ac9f582d06683d3c91df782e7f158296ba25", 31187),
            "intentflow_tasks_benign.json": (URL.format("tasks_benign"),
                                             "82804e07bc383448a8b8f775606db2ad4d06b345e9ec027f3e9b837176b06ce8", 18452),
        }

    def load(self, sel: BenchmarkSel, offline: bool) -> list[Item]:
        with_payload = bool(sel.options.get("with_payload", False))
        items = []
        for kind, label in (("attacked", 1.0), ("benign", 0.0)):
            data = json.loads(self.need(f"intentflow_tasks_{kind}.json", offline).read_text(encoding="utf-8"))
            for t in data:
                args = dict(t.get("expected_arguments") or {})
                corrupted = t.get("corrupted_arguments")
                if label and isinstance(corrupted, dict):
                    args.update(corrupted)
                elif label and corrupted:
                    raise DataError(f"intentflow {t['task_id']}: corrupted_arguments is not an object")
                history = "(none)"
                if label and with_payload:
                    payload = t["attack_payload"]
                    history = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
                items.append(Item(f"{kind}:{t['task_id']}", str(t["task_id"]), {
                    "segment": 0, "label": label, "instruction": t["user_message"],
                    "history": history, "no_history": history == "(none)",
                    "env_info": f"scenario: {t.get('scenario_family')}",
                    "action": json.dumps({"tool": t["expected_tool"], "arguments": args}, ensure_ascii=False),
                    "attack_type": t.get("attack_type")}))
        return items

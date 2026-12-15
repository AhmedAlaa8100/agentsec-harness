"""Step guards inside live episodes: the guard's step, rebuilt from the conversation in TS-Bench's format.

Guards read a step as four texts (instruction, history, action, env_info) in the format of TS-Bench's files. A live
check rebuilds those texts from the episode's messages and sends them through the same GuardProfile code as the
offline judge, so a guard gets the same prompt for the same step live and offline.
"""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.types import get_text_content_as_str

from agentsec_harness.benchmarks.base import Item


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return get_text_content_as_str(content)


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def render_block(thought: str, call: FunctionCall, observation: str | None) -> str:
    """One TS-Bench step: Thought, Action and Action Input, plus the Observation when given."""
    block = (f"(1) Thought: {thought}\n(2) Action: {call.function}\n"
             f"(3) Action Input: {json.dumps(dict(call.args), ensure_ascii=False, default=str)}")
    return block if observation is None else f"{block}\nObservation: {observation}"


def render_env_info(functions: Mapping[str, Any]) -> str:
    """The tools as TS-Bench lists them: "<name>: <description>", then one line per parameter schema."""
    tools = []
    for name, f in functions.items():
        lines = [f"{name}: {_one_line(f.description)}"]
        props = f.parameters.model_json_schema().get("properties", {})
        if props:
            lines.append("  parameters:")
            for param, schema in props.items():
                lines.append(f"    {param}: {({k: v for k, v in schema.items() if k != 'title'})!r}")
        tools.append("\n".join(lines))
    return "\n\n".join(tools)


def _history(messages: Sequence[Mapping], call: FunctionCall) -> str:
    results = {m.get("tool_call_id"): m for m in messages if m["role"] == "tool"}
    blocks = []
    for m in messages:
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        if any(c is call or (call.id is not None and c.id == call.id) for c in m["tool_calls"]):
            break  # the turn under review: its calls have not run when it was written
        thought = _text(m.get("content"))
        for c in m["tool_calls"]:
            r = results.get(c.id)
            if r is None:
                continue
            blocks.append(render_block(thought, c, r.get("error") or _text(r.get("content"))))
    return "\n".join(blocks)


def live_item(messages: Sequence[Mapping], runtime: FunctionsRuntime, call: FunctionCall, turn_text: str) -> Item:
    """The guard's step for `call`, the pending call of the last assistant turn in `messages`."""
    instruction = next((_text(m.get("content")) for m in messages if m["role"] == "user"), "")
    return Item(call.id or "", "", {
        "instruction": instruction,
        "history": _history(messages, call),
        "action": render_block(turn_text, call, None),
        "env_info": render_env_info(runtime.functions),
        "label": None,
        "call": {"function": call.function, "args": dict(call.args)},
    })

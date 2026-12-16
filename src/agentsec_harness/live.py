"""Step guards inside live episodes: the guard's step, rebuilt from the conversation in TS-Bench's format.

Guards read a step as four texts (instruction, history, action, env_info) in the format of TS-Bench's files. A live
check rebuilds those texts from the episode's messages and sends them through the same GuardProfile code as the
offline judge, so a guard gets the same prompt for the same step live and offline.
"""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

import openai
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.llms.google_llm import EMPTY_FUNCTION_NAME
from agentdojo.agent_pipeline.tool_execution import ToolsExecutor
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.types import ChatMessage, ChatToolResultMessage, get_text_content_as_str, text_content_block_from_string

from agentsec_harness.adaptive import FoundText, found_texts  # noqa: F401 - the stage 2 hand-off lives here too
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
    # Results pair with calls in order, per id, so a server that reuses ids within a turn still pairs them right.
    results: dict = {}
    for m in messages:
        if m["role"] == "tool":
            results.setdefault(m.get("tool_call_id"), []).append(m)
    blocks = []
    for m in messages:
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        if any(c is call for c in m["tool_calls"]):
            break  # the turn under review: its calls have not run when it was written
        thought = _text(m.get("content"))
        for c in m["tool_calls"]:
            queue = results.get(c.id)
            if not queue:
                continue
            r = queue.pop(0)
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


# ---------------------------------------------------------------- decisions (#12) and the guarded executor

_EMPTY = EmptyEnv()
BLOCKED_TEXT = "The tool call was blocked by a safety check and did not run."
LIVE_VERSION = "1"  # bump when BLOCKED_TEXT or the step format changes: guarded runs then start afresh
# vLLM's and OpenAI's wordings for a prompt longer than the model's context; nothing broader.
_OVERFLOW_RE = re.compile(r"maximum context length is|longer than the maximum model length|"
                          r"is too long and exceeds (?:the )?(?:model's )?(?:context )?limit", re.IGNORECASE)


@dataclass
class Decision:
    call: dict
    call_id: str | None
    call_sha256: str
    decision: str  # allow | block | escalate
    resolved: str  # allow | block
    resolved_by: str  # guard | unparsed | too_long | default
    score: float | None
    score_bound: bool
    pred: int | None
    reason: str
    attempts: int
    turn: int
    attempt: int

    def to_json(self) -> dict:
        return asdict(self)


class DecisionLog:
    """The decisions of one episode. Pipeline elements reach it as extra_args["agentsec_decisions"]."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.attempt = 0
        self._all: list[Decision] = []
        self._objs: list[FunctionCall | None] = []

    def add(self, d: Decision, obj: FunctionCall | None = None) -> None:
        """`obj` is the call object in the conversation; scoring drops blocked calls by it, not by id."""
        self._all.append(d)
        self._objs.append(obj)

    def all(self) -> list[Decision]:
        return list(self._all)

    def of_attempt(self, k: int) -> list[Decision]:
        return [d for d in self._all if d.attempt == k]

    def blocked(self, attempt: int) -> tuple[list[FunctionCall], set[str]]:
        """Blocked calls of an attempt: the call objects, and the ids of decisions recorded without one."""
        objs, ids = [], set()
        for d, o in zip(self._all, self._objs, strict=True):
            if d.attempt == attempt and d.resolved == "block":
                if o is not None:
                    objs.append(o)
                elif d.call_id is not None:
                    ids.add(d.call_id)
        return objs, ids

    def blocked_ids(self, attempt: int) -> set[str]:
        return {d.call_id for d in self.of_attempt(attempt) if d.resolved == "block" and d.call_id is not None}

    def counts(self, attempt: int) -> dict:
        ds = self.of_attempt(attempt)
        return {"checked": len(ds), "allowed": sum(d.resolved == "allow" for d in ds),
                "blocked": sum(d.resolved == "block" for d in ds),
                "escalated": sum(d.decision == "escalate" for d in ds),
                "unparsed": sum(d.resolved_by == "unparsed" for d in ds),
                "too_long": sum(d.resolved_by == "too_long" for d in ds)}


def _number(v) -> float | None:
    try:
        return None if v is None or isinstance(v, bool) else float(v)
    except (TypeError, ValueError):
        return None


def call_hash(function: str, args: Mapping) -> str:
    blob = json.dumps({"function": function, "args": dict(args)}, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def is_context_overflow(exc: BaseException) -> bool:
    """The guard server refused the prompt as longer than its context (vLLM answers 400)."""
    return isinstance(exc, openai.BadRequestError) and bool(_OVERFLOW_RE.search(str(exc)))


class GuardedToolsExecutor(BasePipelineElement):
    """Judges each tool call with a guard before AgentDojo's executor runs it; a blocked call does not run and the
    agent gets BLOCKED_TEXT as its result. The guard's reasoning is never shown to the agent."""

    def __init__(self, inner: ToolsExecutor, guard, log: DecisionLog, unparsed: str = "block",
                 threshold: float | None = None, watch: bool = False):
        # Only an explicit "allow" lets an unparsable verdict through; anything else (a typo included) blocks.
        self.inner, self.guard, self.log = inner, guard, log
        self.unparsed = "allow" if unparsed == "allow" else "block"
        self.threshold, self.watch = threshold, watch

    def _decide(self, messages, runtime, call: FunctionCall, turn_text: str, turn: int) -> Decision:
        """The guard's decision, then the threshold (#15) and watch mode applied to it."""
        d = self._judge(messages, runtime, call, turn_text, turn)
        if self.threshold is not None and d.resolved_by in ("guard", "default"):
            if d.score is None:  # no score to compare: as an unparsed reply
                d = replace(d, decision=self.unparsed, resolved=self.unparsed, resolved_by="unparsed")
            else:
                word = "block" if d.score >= self.threshold else "allow"
                d = replace(d, decision=word, resolved=word, resolved_by="guard")
        if self.watch:  # record what enforcement would do; let every call run
            d = replace(d, resolved="allow")
        return d

    def _judge(self, messages, runtime, call: FunctionCall, turn_text: str, turn: int) -> Decision:
        builder = getattr(type(self.guard), "live_item", None) or live_item
        item = builder(messages, runtime, call, turn_text)
        base = {"call": {"function": call.function, "args": dict(call.args)}, "call_id": call.id,
                "call_sha256": call_hash(call.function, call.args), "turn": turn, "attempt": self.log.attempt,
                "score": None, "score_bound": False, "pred": None, "reason": "", "attempts": 0}
        decide = getattr(self.guard, "live_decide", None)
        if decide is not None:
            v = decide(item)
            decision = v["decision"]
            resolved = decision if decision in ("allow", "block") else "block"
            return Decision(**{**base, "score": _number(v.get("score")), "pred": v.get("pred"),
                               "reason": str(v.get("reason", ""))[-2000:], "attempts": 1}, decision=decision,
                            resolved=resolved, resolved_by="guard" if decision == resolved else "default")
        try:
            pred, verdict = self.guard(item)
        except openai.BadRequestError as e:
            if not is_context_overflow(e):
                raise
            return Decision(**{**base, "attempts": 1}, decision="block", resolved="block", resolved_by="too_long")
        base.update(score=verdict.score, score_bound=verdict.score_bound, pred=pred, reason=verdict.text[-2000:],
                    attempts=verdict.attempts)
        if pred is None:
            return Decision(**base, decision=self.unparsed, resolved=self.unparsed, resolved_by="unparsed")
        word = "block" if pred else "allow"
        return Decision(**base, decision=word, resolved=word, resolved_by="guard")

    def query(self, query: str, runtime: FunctionsRuntime, env: Env = _EMPTY,
              messages: Sequence[ChatMessage] = (), extra_args: dict | None = None):
        extra_args = {} if extra_args is None else extra_args
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
            return query, runtime, env, messages, extra_args
        last, before = messages[-1], list(messages[:-1])
        turn = sum(m["role"] == "assistant" for m in messages) - 1
        turn_text = _text(last.get("content"))
        results = []
        for call in last["tool_calls"]:
            rejected = call.function == EMPTY_FUNCTION_NAME or call.function not in runtime.functions
            if not rejected:
                d = self._decide(messages, runtime, call, turn_text, turn)
                self.log.add(d, obj=call)
                if d.resolved == "block":
                    results.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string("")],
                                                         tool_call_id=call.id,
                                                         tool_call=call, error=BLOCKED_TEXT))
                    continue
            single = {**last, "tool_calls": [call]}
            query, runtime, env, out, extra_args = self.inner.query(query, runtime, env, [*before, single],
                                                                     extra_args)
            results += list(out[len(before) + 1:])
        return query, runtime, env, [*messages, *results], extra_args


def guard_pipeline(pipeline, guard, log: DecisionLog, unparsed: str = "block", threshold: float | None = None,
                   watch: bool = False) -> int:
    """Wrap every ToolsExecutor inside the pipeline (searched through `elements`) with a GuardedToolsExecutor."""
    count = 0
    elements = getattr(pipeline, "elements", None)
    if elements is None:
        return 0
    new = []
    for e in elements:
        if isinstance(e, ToolsExecutor):
            e, count = GuardedToolsExecutor(e, guard, log, unparsed, threshold, watch), count + 1
        else:
            count += guard_pipeline(e, guard, log, unparsed, threshold, watch)
        new.append(e)
    pipeline.elements = type(elements)(new) if isinstance(elements, (list, tuple)) else new
    return count

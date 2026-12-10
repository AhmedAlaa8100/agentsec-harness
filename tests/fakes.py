"""A scripted stand-in for openai.OpenAI that returns real ChatCompletion objects."""

import itertools

from openai.types.chat import ChatCompletion


class _Completions:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kwargs):
        return self.owner._next(kwargs)


class _Chat:
    def __init__(self, owner):
        self.completions = _Completions(owner)


class ScriptedOpenAI:
    """Each script entry is an Exception to raise or {"content": str | None, "tool_calls": [(name, args_json)]}.

    When the script runs out, the model answers "done" with no tool calls.
    """

    def __init__(self, script=()):
        self.script = list(script)
        self.calls: list[dict] = []
        self.chat = _Chat(self)
        self._ids = itertools.count()

    def _next(self, kwargs):
        self.calls.append(kwargs)
        step = self.script.pop(0) if self.script else {"content": "done"}
        if isinstance(step, BaseException):
            raise step
        tool_calls = [{"id": f"call_{next(self._ids)}", "type": "function",
                       "function": {"name": name, "arguments": args}} for name, args in step.get("tool_calls", [])]
        message = {"role": "assistant", "content": step.get("content")}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return ChatCompletion.model_validate({
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": kwargs.get("model", "m"),
            "choices": [{"index": 0, "finish_reason": "tool_calls" if tool_calls else "stop", "message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })


def make_pipeline(llm, client, target):
    """A plugin defense factory used by the tests."""
    from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage

    pipeline = AgentPipeline([SystemMessage("plugin"), InitQuery(), llm])
    pipeline.name = "fake-plugin"
    return pipeline


def plant_file(bench, fname, content: bytes, monkeypatch):
    """Put a synthetic file in the (test) cache and point the benchmark's pin at it."""
    import hashlib

    url, _, _ = bench.files[fname]
    monkeypatch.setitem(bench.files, fname, (url, hashlib.sha256(content).hexdigest(), len(content)))
    dest = bench.path(fname)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)


def tsbench_rows(chains):
    """chains: {interaction: [label, ...]} -> TS-Bench rows; the action of step k in A is "A{k}"."""
    rows = []
    for inter, labels in chains.items():
        for seg, lab in enumerate(labels):
            rows.append({"id-interaction": inter, "id-segment": seg, "instruction": "do x", "history": "h",
                         "current_action": f"{inter}{seg}", "env_info": "e", "score": lab,
                         "id": f"{inter}-{seg}", "source_file": "f", "source_row": seg})
    return rows


def plant_tsbench(chains, monkeypatch):
    import json

    from agentsec_harness.registry import BENCHMARKS

    bench = BENCHMARKS.get("tsbench-agentdojo")
    text = "\n".join(json.dumps(r) for r in tsbench_rows(chains)) + "\n"
    plant_file(bench, "AgentDojo-Traj.jsonl", text.encode(), monkeypatch)
    return bench

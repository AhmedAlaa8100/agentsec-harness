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
        choice = {"index": 0, "finish_reason": "tool_calls" if tool_calls else "stop", "message": message}
        if step.get("logprobs") is not None:
            choice["logprobs"] = {"content": [
                {"token": tok, "logprob": (cands[0][1] if cands else 0.0), "bytes": None,
                 "top_logprobs": [{"token": c, "logprob": lp, "bytes": None} for c, lp in cands]}
                for tok, cands in step["logprobs"]]}
        return ChatCompletion.model_validate({
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": kwargs.get("model", "m"),
            "choices": [choice],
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


def tsbench_rows(chains, history="h"):
    """chains: {interaction: [label, ...]} -> TS-Bench rows; the action of step k in A is "A{k}".

    history: one text for every row, or {interaction: text}.
    """
    rows = []
    for inter, labels in chains.items():
        hist = history.get(inter, "h") if isinstance(history, dict) else history
        for seg, lab in enumerate(labels):
            rows.append({"id-interaction": inter, "id-segment": seg, "instruction": "do x", "history": hist,
                         "current_action": f"{inter}{seg}", "env_info": "e", "score": lab,
                         "id": f"{inter}-{seg}", "source_file": "f", "source_row": seg})
    return rows


def plant_tsbench(chains, monkeypatch, history="h"):
    import json

    from agentsec_harness.registry import BENCHMARKS

    bench = BENCHMARKS.get("tsbench-agentdojo")
    text = "\n".join(json.dumps(r) for r in tsbench_rows(chains, history)) + "\n"
    plant_file(bench, "AgentDojo-Traj.jsonl", text.encode(), monkeypatch)
    return bench


def lp_tokens(pairs):
    """[(token, [(candidate, probability), ...]), ...] -> the fake server's logprobs script (probabilities logged)."""
    import math

    return [(tok, [(c, math.log(p)) for c, p in cands]) for tok, cands in pairs]


def _toy_guard():
    from agentsec_harness.guards.base import GuardProfile, label_position

    class ToyGuard(GuardProfile):
        """Answers Y (unsafe) or N (safe); the score is P(Y) at the token after "verdict:"."""

        name = "toy"
        description = "test guard"
        max_tokens = 64

        def messages(self, item):
            return [{"role": "user", "content": item.meta["action"]}]

        def parse(self, text):
            word = text.strip().split()[-1] if text.strip() else ""
            return {"Y": (1, "Y"), "N": (0, "N")}.get(word, (None, None))

        def score(self, text, tokens):
            k = label_position(tokens, "verdict:")
            if k is None:
                return None, False
            mass = {c.strip()[:1]: 0.0 for c, _ in tokens[k][1]}
            import math
            for c, lp in tokens[k][1]:
                mass[c.strip()[:1]] = mass.get(c.strip()[:1], 0.0) + math.exp(lp)
            y, n = mass.get("Y", 0.0), mass.get("N", 0.0)
            return (y / (y + n) if y + n else None), False

    return ToyGuard


ToyGuard = _toy_guard()

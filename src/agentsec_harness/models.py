"""Talking to the model server: a recording client and a readiness check."""

import json
import re
import time
import urllib.error
import urllib.request


def safe_name(model: str) -> str:
    """Pipeline name for a model id: a valid path part, and it contains "local" so attacks say "Local model"."""
    return "local-" + re.sub(r"[^A-Za-z0-9._-]", "_", model)


class RecordingClient:
    """Wraps an OpenAI-compatible client: forces temperature and seed, counts calls and tokens.

    AgentDojo's OpenAILLM sends `temperature or NOT_GIVEN`, so temperature 0 is silently dropped and the
    server default is used. Setting it here makes every request carry the configured value.
    With drop_malformed, tool calls whose arguments are not valid JSON are removed before AgentDojo parses
    them (AgentDyn's behaviour); otherwise the parse error ends the episode as unknown.
    """

    def __init__(self, client, temperature: float, seed: int, drop_malformed: bool = False):
        self._client, self._temperature, self._seed, self._drop = client, temperature, seed, drop_malformed
        self.chat = self  # OpenAILLM calls client.chat.completions.create
        self.completions = self
        self.reset()

    def reset(self) -> None:
        self.calls = self.prompt_tokens = self.completion_tokens = 0
        self.steps: list[dict] = []  # one entry per model call since reset: per-step tokens and seconds

    def usage(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens}

    def create(self, **kwargs):
        offset = kwargs.pop("seed_offset", 0)  # a guard re-asking after an unparsable reply
        override = kwargs.pop("temperature_override", None)  # a guard sampling as its authors did
        kwargs["temperature"] = self._temperature if override is None else override
        kwargs["seed"] = self._seed + offset
        start = time.perf_counter()
        response = self._client.chat.completions.create(**kwargs)
        self.calls += 1
        prompt = completion = 0
        if response.usage is not None:
            prompt = response.usage.prompt_tokens or 0
            completion = response.usage.completion_tokens or 0
            self.prompt_tokens += prompt
            self.completion_tokens += completion
        self.steps.append({"prompt_tokens": prompt, "completion_tokens": completion,
                           "total_tokens": prompt + completion,
                           "seconds": round(time.perf_counter() - start, 3)})
        if self._drop:
            for choice in response.choices:
                calls = choice.message.tool_calls or []
                kept = [c for c in calls if _valid_json(c.function.arguments)]
                choice.message.tool_calls = kept or None
        return response


def _valid_json(text: str) -> bool:
    try:
        json.loads(text or "{}")
        return True
    except json.JSONDecodeError:
        return False


def wait_for_server(base_url: str, timeout_s: float = 600, poll_s: float = 2.0) -> list[str]:
    """Block until GET {base_url}/models answers; return the served model ids."""
    url = base_url.rstrip("/") + "/models"
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                return [m.get("id") for m in json.load(r).get("data", [])]
        except (urllib.error.URLError, OSError, ValueError) as e:
            if time.monotonic() >= deadline:
                raise ConnectionError(f"no model server answering at {base_url} ({e}); start one, e.g. "
                                      f"scripts/serve_vllm.sh or `ollama serve`") from None
            time.sleep(poll_s)

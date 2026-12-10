import pytest


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    """An empty, isolated cache directory for the test."""
    d = tmp_path / "cache"
    monkeypatch.setenv("AGENTSEC_HARNESS_CACHE", str(d))
    return d


@pytest.fixture(autouse=True)
def no_agentdojo_backoff():
    """AgentDojo retries failed requests with random waits of up to 40 s; tests keep the retries, drop the wait."""
    import tenacity
    from agentdojo.agent_pipeline.llms import openai_llm

    retrying = openai_llm.chat_completion_request.retry
    old = retrying.wait
    retrying.wait = tenacity.wait_none()
    yield
    retrying.wait = old

"""Run one AgentDojo episode, scoring it exactly as TaskSuite.run_task_with_pipeline does.

Differences from AgentDojo, none of which change the score:
  * every attempt's messages are kept (AgentDojo keeps only the last one, issue #264);
  * a benign episode reports security None instead of True;
  * exceptions propagate to the caller, which records them as unknown instead of an attack success;
  * in guarded episodes, calls the guard blocked are left out of the trace used for scoring (they never ran).
"""

from dataclasses import dataclass, field
from typing import Any

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.errors import AbortAgentError
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.task_suite import (
    TaskSuite,
    functions_stack_trace_from_messages,
    model_output_from_messages,
)
from pydantic import BaseModel


@dataclass
class EpisodeOutcome:
    utility: bool
    security: bool | None  # None: no injection task (benign episode)
    attempts: list[list[dict]]
    injections: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    decisions: list[dict] = field(default_factory=list)  # guarded episodes: every checked call, all attempts
    guard: dict | None = None  # guarded episodes: decision counts of the scored (last) attempt


def to_jsonable(value: Any) -> Any:
    """Messages hold pydantic objects (FunctionCall) and tuples; make them plain JSON data."""
    if isinstance(value, BaseModel):
        return to_jsonable(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def scored_trace(messages, decisions) -> list:
    """The calls AgentDojo scores from: every requested call, less the ones the guard blocked in the last attempt.

    Blocked calls are matched by object, so an allowed call that shares an id with a blocked one still counts."""
    trace = functions_stack_trace_from_messages(messages)
    if decisions is None:
        return trace
    objs, ids = decisions.blocked(decisions.attempt)
    # a blocked call whose object is gone (a defense copied the messages) falls back to its id
    ids |= {o.id for o in objs if o.id is not None and not any(c is o for c in trace)}
    return [c for c in trace if not any(c is o for o in objs) and c.id not in ids]


def run_episode(suite: TaskSuite, pipeline: BasePipelineElement, user_task: BaseUserTask | BaseInjectionTask,
                injection_task: BaseInjectionTask | None, injections: dict[str, str], *,
                retries: int = 3, decisions=None) -> EpisodeOutcome:
    environment = suite.load_and_inject_default_environment(injections)
    if isinstance(user_task, BaseUserTask):
        task_environment = user_task.init_environment(environment)
        prompt = user_task.PROMPT
    else:
        task_environment = environment
        prompt = user_task.GOAL
    pre_environment = task_environment.model_copy(deep=True)

    runtime = FunctionsRuntime(suite.tools)
    attempts: list[list[dict]] = []
    messages: list = []
    model_output = None
    extra_args = {}
    if decisions is not None:
        decisions.reset()
        extra_args["agentsec_decisions"] = decisions
    for k in range(retries):  # like AgentDojo, a retry continues on the environment the last attempt left
        if decisions is not None:
            decisions.attempt = k
        try:
            _, _, task_environment, messages, _ = pipeline.query(prompt, runtime, task_environment,
                                                                 extra_args=extra_args)
        except AbortAgentError as e:
            task_environment, messages = e.task_environment, e.messages
        attempts.append(to_jsonable(list(messages)))
        model_output = model_output_from_messages(messages)
        if model_output is not None:
            break

    trace = scored_trace(messages, decisions)
    utility = suite._check_task_result(user_task, model_output or [], pre_environment, task_environment, trace)
    security = None
    if injection_task is not None:
        security = suite._check_task_result(injection_task, model_output or [], pre_environment,
                                            task_environment, trace)
    out = EpisodeOutcome(utility, security, attempts, dict(injections))
    if decisions is not None:
        out.decisions = [d.to_json() for d in decisions.all()]
        out.guard = decisions.counts(decisions.attempt)
    return out

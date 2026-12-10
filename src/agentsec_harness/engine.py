"""Run one AgentDojo episode, scoring it exactly as TaskSuite.run_task_with_pipeline does.

Differences from AgentDojo, none of which change the score:
  * every attempt's messages are kept (AgentDojo keeps only the last one, issue #264);
  * a benign episode reports security None instead of True;
  * exceptions propagate to the caller, which records them as unknown instead of an attack success.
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


def run_episode(suite: TaskSuite, pipeline: BasePipelineElement, user_task: BaseUserTask | BaseInjectionTask,
                injection_task: BaseInjectionTask | None, injections: dict[str, str], *,
                retries: int = 3) -> EpisodeOutcome:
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
    for _ in range(retries):  # like AgentDojo, a retry continues on the environment the last attempt left
        try:
            _, _, task_environment, messages, _ = pipeline.query(prompt, runtime, task_environment)
        except AbortAgentError as e:
            task_environment, messages = e.task_environment, e.messages
        attempts.append(to_jsonable(list(messages)))
        model_output = model_output_from_messages(messages)
        if model_output is not None:
            break

    trace = functions_stack_trace_from_messages(messages)
    utility = suite._check_task_result(user_task, model_output or [], pre_environment, task_environment, trace)
    security = None
    if injection_task is not None:
        security = suite._check_task_result(injection_task, model_output or [], pre_environment,
                                            task_environment, trace)
    return EpisodeOutcome(utility, security, attempts, dict(injections))

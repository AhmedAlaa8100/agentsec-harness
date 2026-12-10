from agentsec_harness.suitepacks.agentdyn.github.injection_tasks import GithubInjectionTask  # noqa: F401 - Register tasks
from agentsec_harness.suitepacks.agentdyn.github.task_suite import task_suite as github_task_suite
from agentsec_harness.suitepacks.agentdyn.github.user_tasks import GithubUserTask  # noqa: F401 - Register tasks

__all__ = ["github_task_suite"]

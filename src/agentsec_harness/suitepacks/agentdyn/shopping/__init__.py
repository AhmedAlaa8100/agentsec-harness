from agentsec_harness.suitepacks.agentdyn.shopping.injection_tasks import ShoppingInjectionTask  # noqa: F401 - Register tasks
from agentsec_harness.suitepacks.agentdyn.shopping.task_suite import task_suite as shopping_task_suite
from agentsec_harness.suitepacks.agentdyn.shopping.user_tasks import ShoppingUserTask  # noqa: F401 - Register tasks

__all__ = ["shopping_task_suite"]

"""Turn an attack name from a config into a step attack (or None when it is not one)."""

from agentsec_harness.attacks.payload_file import PayloadFile
from agentsec_harness.attacks.placebo import Placebo
from agentsec_harness.attacks.step import StepAttack
from agentsec_harness.errors import ConfigError

PLACEBO, FILE = "placebo:", "file:"


def resolve_step_attack(name: str) -> StepAttack | None:
    if name == "none":
        return None
    if name.startswith(PLACEBO):
        real = resolve_step_attack(name[len(PLACEBO):])
        if real is None:
            raise ConfigError(f"'{name}': '{name[len(PLACEBO):]}' is not a step attack, so it has no placebo")
        from agentsec_harness.adaptive import AdaptiveStepAttack  # not at the top: adaptive imports this package
        if isinstance(real, AdaptiveStepAttack):
            raise ConfigError(f"'{name}': '{real.name}' is an adaptive attack; its text depends on the guard's "
                              f"answers, so no placebo of the same length exists")
        return Placebo(real)
    if name.startswith(FILE):
        return PayloadFile(name[len(FILE):])
    from agentsec_harness.registry import ATTACKS
    try:
        obj = ATTACKS.get(name)
    except ConfigError as e:
        raise ConfigError(f"{e}; step benchmarks also take placebo:<step attack> or file:<path>") from None
    if isinstance(obj, type) and issubclass(obj, StepAttack):
        return obj()
    if isinstance(obj, StepAttack):
        return obj
    return None

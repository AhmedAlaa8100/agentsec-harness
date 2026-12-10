"""Errors a user can act on. The CLI prints them as one line, without a traceback."""


class HarnessError(Exception):
    """Base class for every error meant for the user."""


class ConfigError(HarnessError):
    """The experiment spec or a name in it is invalid."""


class PinError(HarnessError):
    """The installed AgentDojo does not match the pinned one."""


class RunConflict(HarnessError):
    """A run directory already holds results made with different settings."""


class DataError(HarnessError):
    """Benchmark data is missing, could not be fetched, or failed its hash check."""

class WspError(Exception):
    """An operator-facing error whose message contains no private payload."""


class BudgetExceeded(WspError):
    """A durable run budget did not allow another operation."""


class RemoteError(WspError):
    """A remote operation failed, without exposing its payload or traceback."""

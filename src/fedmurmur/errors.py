"""Everything that can go wrong, as one small family of exceptions."""


class MurmurError(Exception):
    """Base class of all errors raised by this package."""


class PolicyViolation(MurmurError):
    """An agent refused a request because its privacy policy forbids it."""


class SecurityError(MurmurError):
    """A message was forged, altered, replayed or inconsistent."""


class ProtocolAborted(MurmurError):
    """Too few agents remained to finish securely. Nothing was disclosed."""


class BudgetExhausted(MurmurError):
    """The next release would exceed the privacy budget."""


class GroupTooSmall(PolicyViolation, ProtocolAborted):
    """An agent refused to join a sum because too few others would hide its value."""


class Unreachable(MurmurError):
    """The agent is offline."""

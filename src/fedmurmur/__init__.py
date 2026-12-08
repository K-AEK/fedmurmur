"""FedMurmur: federated learning where agents enforce their own privacy."""

from . import models, robust
from .agent import Agent, Context
from .errors import (
    BudgetExhausted,
    GroupTooSmall,
    MurmurError,
    PolicyViolation,
    ProtocolAborted,
    SecurityError,
)
from .federation import Cohort, Federation, Placed
from .learning import DASA, FedAvg, PrivateFedAvg, Result, Robust, Strategy, fit, local_sgd
from .network import Faults
from .policy import Policy, Reveal
from .privacy import Budget, Gaussian

__all__ = [
    "DASA",
    "Agent",
    "Budget",
    "BudgetExhausted",
    "Cohort",
    "Context",
    "Faults",
    "FedAvg",
    "Federation",
    "Gaussian",
    "GroupTooSmall",
    "MurmurError",
    "Placed",
    "Policy",
    "PolicyViolation",
    "PrivateFedAvg",
    "ProtocolAborted",
    "Result",
    "Reveal",
    "Robust",
    "SecurityError",
    "Strategy",
    "fit",
    "local_sgd",
    "models",
    "robust",
]

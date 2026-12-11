"""Agent state types used by the simulation core."""

from dataclasses import dataclass
from enum import Enum

Action = tuple[float, float]
Position = tuple[float, float]


class AgentRole(Enum):
    """Roles supported by the baseline simulation."""

    PREDATOR = "predator"
    PREY = "prey"


@dataclass(frozen=True)
class AgentState:
    """Immutable snapshot of an agent in the simulation."""

    identifier: str
    role: AgentRole
    position: Position
    active: bool = True

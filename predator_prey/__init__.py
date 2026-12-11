"""Core simulation package for the asymmetric predator-prey project."""

from .simulation import (
    CaptureEvent,
    Simulation,
    SimulationResult,
    TerminationReason,
)
from .simulation.agents import Action, AgentRole, AgentState
from .simulation.config import ArenaConfig, InitializationConfig, SimulationConfig
from .simulation.initialization import generate_initial_agents, generate_initial_state

__all__ = [
    "Action",
    "AgentRole",
    "AgentState",
    "ArenaConfig",
    "CaptureEvent",
    "InitializationConfig",
    "Simulation",
    "SimulationConfig",
    "SimulationResult",
    "TerminationReason",
    "generate_initial_agents",
    "generate_initial_state",
]

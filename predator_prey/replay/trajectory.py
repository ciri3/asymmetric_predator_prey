"""Explicit, headless recording of complete episode trajectories."""

from collections.abc import Mapping
from dataclasses import dataclass

from ..simulation.agents import AgentState, Position
from ..simulation.config import ArenaConfig, SimulationConfig
from ..simulation.controllers import Controller
from ..simulation.episode import step_episode
from ..simulation.simulator import Simulation, SimulationResult


@dataclass(frozen=True)
class EpisodeTrajectory:
    """Complete episode snapshots indexed by simulation step, starting at zero."""

    frames: tuple[tuple[AgentState, ...], ...]
    arena_config: ArenaConfig
    simulation_config: SimulationConfig
    result: SimulationResult
    obstacles: tuple[Position, ...] = ()


def record_episode(
    simulation: Simulation, controllers: Mapping[str, Controller]
) -> EpisodeTrajectory:
    """Run a fresh simulation to completion and retain every agent snapshot."""
    if simulation.step_count != 0:
        raise ValueError("trajectory recording requires a simulation at step zero")

    frames = [simulation.agents]
    while not simulation.is_finished:
        step_episode(simulation, controllers)
        frames.append(simulation.agents)

    return EpisodeTrajectory(
        frames=tuple(frames),
        arena_config=simulation.arena_config,
        simulation_config=simulation.simulation_config,
        result=simulation.result(),
        obstacles=simulation.obstacles,
    )

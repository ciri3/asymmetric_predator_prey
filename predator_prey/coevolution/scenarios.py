"""Generate immutable initial scenarios shared by a generation's matchups."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import TYPE_CHECKING

from ..simulation.agents import AgentState, Position
from ..simulation.initialization import generate_initial_state

if TYPE_CHECKING:
    from .config import CoevolutionConfig


@dataclass(frozen=True, slots=True)
class Scenario:
    """Initial agents and obstacle centers with an identifier within a generation."""

    identifier: int
    seed: int
    initial_agents: tuple[AgentState, ...]
    obstacles: tuple[Position, ...] = ()


def generate_scenarios(config: CoevolutionConfig, rng: Random) -> tuple[Scenario, ...]:
    """Generate the full set of common scenarios using the experiment's scenario RNG."""
    if not isinstance(rng, Random):
        raise TypeError("rng must be a random.Random instance")

    scenarios = []
    for identifier in range(config.scenarios_per_matchup):
        seed = rng.getrandbits(64)
        initial_agents, obstacles = generate_initial_state(
            config.arena, config.initialization, seed=seed
        )
        scenarios.append(Scenario(identifier, seed, initial_agents, obstacles))
    return tuple(scenarios)

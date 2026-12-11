"""Connect the predator and prey populations to the existing GP operators."""

import random
from collections.abc import Mapping

from deap import gp

from ..gp.config import GPConfig
from ..gp.individual import Individual
from ..gp.operators import initialize_population, reproduce_population
from ..gp.primitives import build_primitive_set
from ..simulation.agents import AgentRole
from .config import CoevolutionConfig


def _population_settings(
    config: CoevolutionConfig,
) -> tuple[tuple[AgentRole, int, GPConfig], ...]:
    return (
        (AgentRole.PREDATOR, config.predator_population_size, config.predator_gp),
        (AgentRole.PREY, config.prey_population_size, config.prey_gp),
    )


def initialize_populations(
    config: CoevolutionConfig,
) -> tuple[dict[AgentRole, list[Individual]], dict[AgentRole, gp.PrimitiveSet]]:
    """Return the initial lists and their reusable primitive sets, keyed by role."""
    populations = {}
    primitive_sets = {}
    for role, size, gp_config in _population_settings(config):
        pset = build_primitive_set(
            role,
            config.initialization.predator_count,
            config.initialization.prey_count,
            gp_config,
            obstacle_count=config.arena.obstacle_count,
        )
        populations[role] = initialize_population(size, pset, gp_config)
        primitive_sets[role] = pset
    return populations, primitive_sets


def reproduce_populations(
    config: CoevolutionConfig,
    populations: Mapping[AgentRole, list[Individual]],
    primitive_sets: Mapping[AgentRole, gp.PrimitiveSet],
) -> dict[AgentRole, list[Individual]]:
    """Build both successors from evaluated populations and their original sets."""
    settings = _population_settings(config)
    for role, expected_size, _ in settings:
        actual_size = len(populations[role])
        if actual_size != expected_size:
            raise ValueError(
                f"{role.value} population must contain {expected_size} individuals, "
                f"got {actual_size}"
            )

    state = random.getstate()
    try:
        return {
            role: reproduce_population(
                populations[role], primitive_sets[role], gp_config
            )
            for role, _, gp_config in settings
        }
    except Exception:
        # A failed second reproduction must not consume the first one's draws.
        random.setstate(state)
        raise

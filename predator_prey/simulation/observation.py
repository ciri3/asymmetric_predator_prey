"""Stateless observation encoding for simulation snapshots."""

import math
from collections.abc import Sequence

from .agents import AgentRole, AgentState, Position
from .config import ArenaConfig, _validate_obstacle_count, _validate_positive_integer

__all__ = ["build_observation", "observation_size"]


def build_observation(
    observer_id: str,
    agents: Sequence[AgentState],
    arena_config: ArenaConfig,
    *,
    obstacles: Sequence[Position] = (),
) -> tuple[float, ...]:
    """Encode the current snapshot for one active observer.

    Pass the complete episode snapshot, including captured prey, to preserve
    the initial observation capacity. With Simulation, pass simulation.agents
    and simulation.obstacles.
    The states and arena must satisfy the simulation invariants.

    The result contains distance-ordered predator triples and prey quadruples,
    left, right, bottom, and top clearances, then distance-ordered obstacle triples.
    Equal distances retain input order. Raise ValueError if the observer is
    missing or inactive.
    """
    observer = next(
        (agent for agent in agents if agent.identifier == observer_id), None
    )
    if observer is None:
        raise ValueError(f"observer {observer_id!r} was not found")
    if not observer.active:
        raise ValueError(f"observer {observer_id!r} is inactive")

    n_predators = sum(agent.role is AgentRole.PREDATOR for agent in agents)
    n_prey_slots = len(agents) - n_predators - (observer.role is AgentRole.PREY)
    x, y = map(float, observer.position)
    predators: list[tuple[float, float, float]] = []
    prey: list[tuple[float, float, float]] = []

    for agent in agents:
        if agent.identifier == observer_id or not agent.active:
            continue
        dx = float(agent.position[0]) - x
        dy = float(agent.position[1]) - y
        slot = (dx, dy, math.hypot(dx, dy))
        group = predators if agent.role is AgentRole.PREDATOR else prey
        group.append(slot)

    predators.sort(key=lambda slot: slot[2])
    prey.sort(key=lambda slot: slot[2])

    values: list[float] = []
    for slot in predators:
        values.extend(slot)
    for slot in prey:
        values.extend((*slot, 1.0))

    radius = arena_config.agent_radius
    side = arena_config.arena_side
    lower_bound = float(radius)
    upper_bound = float(side - radius)
    missing_prey = n_prey_slots - len(prey)
    if missing_prey:
        max_distance = math.sqrt(2.0) * float(side - 2 * radius)
        values.extend((0.0, 0.0, max_distance, 0.0) * missing_prey)

    values.extend((x - lower_bound, upper_bound - x, y - lower_bound, upper_bound - y))
    if obstacles:
        obstacle_slots = []
        for obstacle_x, obstacle_y in obstacles:
            dx = obstacle_x - x
            dy = obstacle_y - y
            distance = math.hypot(dx, dy) - radius - arena_config.obstacle_radius
            obstacle_slots.append((dx, dy, distance))
        obstacle_slots.sort(key=lambda slot: slot[2])
        for slot in obstacle_slots:
            values.extend(slot)
    return tuple(values)


def observation_size(
    role: AgentRole, n_predators: int, n_prey: int, *, obstacle_count: int = 0
) -> int:
    """Return the input count for an observer role and scenario counts.

    Raise TypeError for an invalid role or a non-integer count, including
    booleans. Agent counts must be positive and the obstacle count non-negative.
    """
    if not isinstance(role, AgentRole):
        raise TypeError("role must be an AgentRole")
    _validate_positive_integer("n_predators", n_predators)
    _validate_positive_integer("n_prey", n_prey)
    _validate_obstacle_count(obstacle_count)

    if role is AgentRole.PREDATOR:
        return 3 * (n_predators - 1) + 4 * n_prey + 4 + 3 * obstacle_count
    return 3 * n_predators + 4 * (n_prey - 1) + 4 + 3 * obstacle_count

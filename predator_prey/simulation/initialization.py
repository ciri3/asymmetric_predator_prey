"""Initial-state validation and reproducible scenario generation."""

import math
import random
from collections.abc import Sequence
from numbers import Real

from .agents import AgentRole, AgentState, Position
from .config import ArenaConfig, InitializationConfig


class _InvalidInitialState(ValueError):
    """A candidate violates intrinsic or generation-specific constraints."""


def validate_initial_state(
    initial_agents: Sequence[AgentState],
    arena_config: ArenaConfig,
    *,
    obstacles: Sequence[Position] = (),
) -> None:
    """Validate intrinsic initial-state requirements, excluding spawn preferences."""

    if not isinstance(arena_config, ArenaConfig):
        raise TypeError("arena_config must be an ArenaConfig")
    if (
        isinstance(initial_agents, (str, bytes))
        or not isinstance(initial_agents, Sequence)
    ):
        raise TypeError("initial_agents must be a sequence of AgentState values")
    if not initial_agents:
        raise _InvalidInitialState(
            "initial_agents must contain at least one predator and one prey"
        )
    if any(not isinstance(agent, AgentState) for agent in initial_agents):
        raise TypeError("initial_agents must contain AgentState values")

    _validate_obstacles(obstacles, arena_config)
    _validate_agents(initial_agents, arena_config, obstacles)


def _validate_obstacles(
    obstacles: Sequence[Position], arena_config: ArenaConfig
) -> None:
    if not isinstance(obstacles, Sequence) or isinstance(obstacles, (str, bytes)):
        raise TypeError("obstacles must be a sequence of centers")
    if len(obstacles) != arena_config.obstacle_count:
        raise ValueError("obstacles must match the configured obstacle_count")
    radius = arena_config.obstacle_radius
    upper_bound = arena_config.arena_side - radius
    for index, center in enumerate(obstacles):
        if not isinstance(center, tuple) or len(center) != 2:
            raise TypeError(
                "obstacle centers must be tuples containing two coordinates"
            )
        for coordinate in center:
            if not isinstance(coordinate, Real) or isinstance(coordinate, bool):
                raise TypeError("obstacle coordinates must be real numbers")
            if (
                not math.isfinite(float(coordinate))
                or not radius <= coordinate <= upper_bound
            ):
                raise _InvalidInitialState(
                    "obstacles must be entirely inside the arena"
                )
        if any(math.dist(center, other) < 2 * radius for other in obstacles[:index]):
            raise _InvalidInitialState("obstacles must not overlap")


def _validate_agents(
    initial_agents: Sequence[AgentState],
    arena_config: ArenaConfig,
    obstacles: Sequence[Position],
) -> None:
    identifiers: list[str] = []
    predators: list[AgentState] = []
    prey: list[AgentState] = []

    for agent in initial_agents:
        if not isinstance(agent.identifier, str):
            raise TypeError("agent identifiers must be strings")
        if not agent.identifier:
            raise _InvalidInitialState("agent identifiers must not be empty")
        identifiers.append(agent.identifier)

        if not isinstance(agent.role, AgentRole):
            raise TypeError(f"agent {agent.identifier} has an invalid role")
        if agent.role is AgentRole.PREDATOR:
            predators.append(agent)
        else:
            prey.append(agent)

        if not isinstance(agent.active, bool):
            raise TypeError("agent activity state must be a boolean")
        if not agent.active:
            raise _InvalidInitialState("all agents must be active at initialization")

        if not isinstance(agent.position, tuple) or len(agent.position) != 2:
            raise TypeError("agent positions must be tuples containing two coordinates")
        for coordinate in agent.position:
            if (
                not isinstance(coordinate, Real)
                or isinstance(coordinate, bool)
            ):
                raise TypeError("agent coordinates must be real numbers")
            if not math.isfinite(float(coordinate)):
                raise _InvalidInitialState("agent coordinates must be finite")
            if not (
                arena_config.agent_radius
                <= coordinate
                <= arena_config.arena_side - arena_config.agent_radius
            ):
                raise _InvalidInitialState("agents must be entirely inside the arena")

    if len(set(identifiers)) != len(identifiers):
        raise _InvalidInitialState("initial agent identifiers must be unique")
    if not predators or not prey:
        raise _InvalidInitialState(
            "initial_agents must contain at least one predator and one prey"
        )

    for index, first in enumerate(initial_agents):
        for second in initial_agents[index + 1 :]:
            distance = math.dist(first.position, second.position)
            if first.role is second.role:
                if distance < 2 * arena_config.agent_radius:
                    raise _InvalidInitialState("same-role agents must not overlap")
            elif distance <= 2 * arena_config.agent_radius:
                raise _InvalidInitialState(
                    "predator-prey pairs must not initially be in contact"
                )

    if obstacles:
        clearance = arena_config.agent_radius + arena_config.obstacle_radius
        if any(
            math.dist(agent.position, center) < clearance
            for agent in initial_agents
            for center in obstacles
        ):
            raise _InvalidInitialState("agents must not initially overlap obstacles")


def _validate_generation_constraints(
    initial_agents: Sequence[AgentState],
    initialization_config: InitializationConfig,
) -> None:
    predator_count = sum(
        agent.role is AgentRole.PREDATOR for agent in initial_agents
    )
    prey_count = sum(agent.role is AgentRole.PREY for agent in initial_agents)
    if (
        predator_count != initialization_config.predator_count
        or prey_count != initialization_config.prey_count
    ):
        raise _InvalidInitialState(
            "candidate does not match the configured predator and prey counts"
        )

    predators = [
        agent for agent in initial_agents if agent.role is AgentRole.PREDATOR
    ]
    prey = [agent for agent in initial_agents if agent.role is AgentRole.PREY]
    for predator in predators:
        for prey_agent in prey:
            if (
                math.dist(predator.position, prey_agent.position)
                < initialization_config.minimum_spawn_distance
            ):
                raise _InvalidInitialState(
                    "candidate violates minimum_spawn_distance"
                )


def _sample_candidate(
    rng: random.Random,
    arena_config: ArenaConfig,
    initialization_config: InitializationConfig,
) -> tuple[AgentState, ...]:
    lower_bound = arena_config.agent_radius
    upper_bound = arena_config.arena_side - arena_config.agent_radius
    candidate: list[AgentState] = []

    for role, count in (
        (AgentRole.PREDATOR, initialization_config.predator_count),
        (AgentRole.PREY, initialization_config.prey_count),
    ):
        for index in range(count):
            position: Position = (
                rng.uniform(lower_bound, upper_bound),
                rng.uniform(lower_bound, upper_bound),
            )
            candidate.append(
                AgentState(
                    identifier=f"{role.value}-{index}",
                    role=role,
                    position=position,
                )
            )

    return tuple(candidate)


def generate_initial_agents(
    arena_config: ArenaConfig,
    initialization_config: InitializationConfig,
    *,
    seed: int,
    obstacles: Sequence[Position] = (),
) -> tuple[AgentState, ...]:
    """Generate agents with bounded global rejection for the supplied layout."""

    if not isinstance(arena_config, ArenaConfig):
        raise TypeError("arena_config must be an ArenaConfig")
    if not isinstance(initialization_config, InitializationConfig):
        raise TypeError("initialization_config must be an InitializationConfig")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    _validate_obstacles(obstacles, arena_config)
    rng = random.Random(seed)
    attempts = initialization_config.max_spawn_attempts
    for _ in range(attempts):
        candidate = _sample_candidate(rng, arena_config, initialization_config)
        try:
            _validate_agents(candidate, arena_config, obstacles)
            _validate_generation_constraints(candidate, initialization_config)
        except _InvalidInitialState:
            continue
        return candidate

    raise RuntimeError(
        "unable to generate a valid initial state after "
        f"{attempts} complete attempts"
    )


def generate_initial_state(
    arena_config: ArenaConfig,
    initialization_config: InitializationConfig,
    *,
    seed: int,
) -> tuple[tuple[AgentState, ...], tuple[Position, ...]]:
    """Generate the agents and obstacle centers shared by a seeded scenario."""
    if not isinstance(arena_config, ArenaConfig):
        raise TypeError("arena_config must be an ArenaConfig")
    if not isinstance(initialization_config, InitializationConfig):
        raise TypeError("initialization_config must be an InitializationConfig")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    obstacles = ()
    agent_seed = seed
    if arena_config.obstacle_count:
        scenario_rng = random.Random(f"obstacle-scenario:{seed}")
        obstacles = _generate_obstacles(
            arena_config,
            initialization_config.max_spawn_attempts,
            random.Random(scenario_rng.getrandbits(64)),
        )
        agent_seed = scenario_rng.getrandbits(64)
    agents = generate_initial_agents(
        arena_config, initialization_config, seed=agent_seed, obstacles=obstacles
    )
    return agents, obstacles


def _generate_obstacles(
    arena_config: ArenaConfig, attempts: int, rng: random.Random
) -> tuple[Position, ...]:
    radius = arena_config.obstacle_radius
    wall_clearance = 4 * arena_config.agent_radius
    lower_bound = radius + wall_clearance
    upper_bound = arena_config.arena_side - lower_bound
    if lower_bound >= upper_bound:
        raise ValueError("arena cannot provide the required obstacle-wall clearance")

    centers: list[Position] = []
    for _ in range(attempts):
        center = (
            rng.uniform(lower_bound, upper_bound),
            rng.uniform(lower_bound, upper_bound),
        )
        if any(
            min(coordinate, arena_config.arena_side - coordinate) - radius
            <= wall_clearance
            for coordinate in center
        ):
            continue
        if any(math.dist(center, other) < 2 * radius for other in centers):
            continue
        centers.append(center)
        if len(centers) == arena_config.obstacle_count:
            return tuple(centers)
    raise RuntimeError(f"unable to place all obstacles after {attempts} attempts")

"""Validated configuration types for the simulation core."""

import math
from dataclasses import dataclass


def _validate_positive_finite(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number")
    if not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"{name} must be finite and greater than zero")


def _validate_positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")


def _validate_obstacle_count(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("obstacle_count must be an integer")
    if value < 0:
        raise ValueError("obstacle_count must be non-negative")


@dataclass(frozen=True)
class ArenaConfig:
    """Geometry of the square arena, its agents, and its static obstacles."""

    arena_side: float = 1.0
    agent_radius: float = 0.02
    obstacle_count: int = 0
    obstacle_radius: float = 0.08

    def __post_init__(self) -> None:
        _validate_positive_finite("arena_side", self.arena_side)
        _validate_positive_finite("agent_radius", self.agent_radius)
        if 2 * self.agent_radius > self.arena_side:
            raise ValueError("agent_radius must allow an agent inside the arena")
        _validate_obstacle_count(self.obstacle_count)
        _validate_positive_finite("obstacle_radius", self.obstacle_radius)


@dataclass(frozen=True)
class SimulationConfig:
    """Maximum displacements per step and episode step limit."""

    predator_max_speed: float = 0.010
    prey_max_speed: float = 0.012
    timeout_steps: int = 300

    def __post_init__(self) -> None:
        _validate_positive_finite("predator_max_speed", self.predator_max_speed)
        _validate_positive_finite("prey_max_speed", self.prey_max_speed)
        _validate_positive_integer("timeout_steps", self.timeout_steps)


@dataclass(frozen=True)
class InitializationConfig:
    """Counts and bounded-sampling constraints for initial scenarios."""

    predator_count: int = 3
    prey_count: int = 1
    minimum_spawn_distance: float = 0.15
    max_spawn_attempts: int = 10_000

    def __post_init__(self) -> None:
        _validate_positive_integer("predator_count", self.predator_count)
        _validate_positive_integer("prey_count", self.prey_count)
        _validate_positive_integer("max_spawn_attempts", self.max_spawn_attempts)

        if (
            not isinstance(self.minimum_spawn_distance, (int, float))
            or isinstance(self.minimum_spawn_distance, bool)
        ):
            raise TypeError("minimum_spawn_distance must be a real number")
        if (
            not math.isfinite(float(self.minimum_spawn_distance))
            or self.minimum_spawn_distance < 0
        ):
            raise ValueError("minimum_spawn_distance must be finite and non-negative")

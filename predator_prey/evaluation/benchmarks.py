"""Manual opponents for external fitness on encoded observations."""

import math
from enum import Enum
from random import Random

from ..simulation.agents import Action, AgentRole, AgentState
from ..simulation.config import _validate_obstacle_count, _validate_positive_integer
from ..simulation.controllers import (
    Controller,
    HeuristicPredatorController,
    RandomController,
    heuristic_prey_controller,
)

_RESULTANT_TOLERANCE = 1e-12


class Benchmark(str, Enum):
    RANDOM = "random"
    SIMPLE_HEURISTIC = "simple_heuristic"
    ADVANCED_HEURISTIC = "advanced_heuristic"


def _repulsion(distance: float, radius: float, strength: float) -> float:
    return strength * (1.0 - distance / radius) ** 2 if distance < radius else 0.0


def _repel_predators(
    observation: tuple[float, ...], slots: int, radius: float, strength: float
) -> Action:
    x = y = 0.0
    for offset in range(0, 3 * slots, 3):
        dx, dy, distance = observation[offset : offset + 3]
        if 0.0 < distance < radius:
            intensity = _repulsion(distance, radius, strength)
            x -= (dx / distance) * intensity
            y -= (dy / distance) * intensity
    return (x, y)


def _repel_boundaries(
    observation: tuple[float, ...], obstacle_count: int, radius: float, strength: float
) -> Action:
    # The inward normal of each wall is defined even at contact.
    wall_end = len(observation) - 3 * obstacle_count
    left, right, bottom, top = observation[wall_end - 4 : wall_end]
    x = _repulsion(left, radius, strength) - _repulsion(right, radius, strength)
    y = _repulsion(bottom, radius, strength) - _repulsion(top, radius, strength)
    for offset in range(wall_end, len(observation), 3):
        dx, dy, distance = observation[offset : offset + 3]
        if distance >= radius:
            break  # Obstacle slots are sorted by distance.
        center_distance = math.hypot(dx, dy)
        if center_distance > 0.0:
            intensity = _repulsion(distance, radius, strength)
            x -= (dx / center_distance) * intensity
            y -= (dy / center_distance) * intensity
    return (x, y)


def _normalize(x: float, y: float) -> Action:
    magnitude = math.hypot(x, y)
    if magnitude <= _RESULTANT_TOLERANCE:
        return (0.0, 0.0)
    return (x / magnitude, y / magnitude)


class AdvancedPreyController:
    """Flee predators, walls, and obstacles using repulsive potential fields."""

    def __init__(self, n_predators: int, *, obstacle_count: int = 0) -> None:
        _validate_positive_integer("n_predators", n_predators)
        _validate_obstacle_count(obstacle_count)
        self._predator_slots = n_predators
        self._obstacle_count = obstacle_count

    def __call__(self, observation: tuple[float, ...]) -> Action:
        x, y = _repel_predators(observation, self._predator_slots, 1.50, 1.00)
        boundary_x, boundary_y = _repel_boundaries(
            observation, self._obstacle_count, 0.15, 0.50
        )
        return _normalize(x + boundary_x, y + boundary_y)


class AdvancedPredatorController:
    """Pursue the nearest prey while avoiding teammates, walls, and obstacles."""

    def __init__(self, n_predators: int, *, obstacle_count: int = 0) -> None:
        self._attraction = HeuristicPredatorController(n_predators)
        _validate_obstacle_count(obstacle_count)
        self._predator_slots = n_predators - 1
        self._obstacle_count = obstacle_count

    def __call__(self, observation: tuple[float, ...]) -> Action:
        toward_x, toward_y = self._attraction(observation)
        x, y = _repel_predators(observation, self._predator_slots, 0.20, 0.50)
        boundary_x, boundary_y = _repel_boundaries(
            observation, self._obstacle_count, 0.10, 0.25
        )
        return _normalize(toward_x + x + boundary_x, toward_y + y + boundary_y)


def heuristic_controller(
    benchmark: Benchmark, role: AgentRole, n_predators: int, *, obstacle_count: int = 0
) -> Controller:
    if benchmark is Benchmark.SIMPLE_HEURISTIC:
        return (
            HeuristicPredatorController(n_predators)
            if role is AgentRole.PREDATOR
            else heuristic_prey_controller
        )
    if benchmark is Benchmark.ADVANCED_HEURISTIC:
        return (
            AdvancedPredatorController(n_predators, obstacle_count=obstacle_count)
            if role is AgentRole.PREDATOR
            else AdvancedPreyController(n_predators, obstacle_count=obstacle_count)
        )
    raise ValueError("heuristic controller requires a heuristic benchmark")


def random_controller(scenario_seed: int, agent: AgentState) -> RandomController:
    """Start the same local stream whenever this agent and scenario are replayed."""
    seed = Random(f"external-random:{scenario_seed}:{agent.identifier}").getrandbits(64)
    return RandomController(seed)

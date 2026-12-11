"""Baseline policies for encoded predator-prey observations."""

import math
import random
from collections.abc import Callable

from .agents import Action
from .config import _validate_positive_integer

Controller = Callable[[tuple[float, ...]], Action]


def static_controller(observation: tuple[float, ...]) -> Action:
    """Keep the agent stationary."""
    return (0.0, 0.0)


class RandomController:
    """Sample a new unit direction from an instance-local random stream."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def __call__(self, observation: tuple[float, ...]) -> Action:
        angle = self._rng.uniform(0.0, math.tau)
        return (math.cos(angle), math.sin(angle))


class HeuristicPredatorController:
    """Pursue the nearest active prey in a compatible predator observation."""

    def __init__(self, n_predators: int) -> None:
        _validate_positive_integer("n_predators", n_predators)
        self._prey_offset = 3 * (n_predators - 1)

    def __call__(self, observation: tuple[float, ...]) -> Action:
        offset = self._prey_offset
        dx, dy, distance, presence = observation[offset : offset + 4]
        if presence == 0.0 or distance == 0.0:
            return (0.0, 0.0)
        return (dx / distance, dy / distance)


def heuristic_prey_controller(observation: tuple[float, ...]) -> Action:
    """Flee directly from the nearest predator in a prey observation."""
    dx, dy, distance = observation[:3]
    if distance == 0.0:
        return (0.0, 0.0)
    return (-dx / distance, -dy / distance)

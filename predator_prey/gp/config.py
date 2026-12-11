"""Validated hyperparameters for genetic programming and constant optimization."""

import math
from dataclasses import dataclass
from typing import Literal

from ..simulation.config import _validate_positive_integer


def _validate_nonnegative_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _validate_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        finite = math.isfinite(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not finite:
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class GPConfig:
    """Tree size, variation, selection, and ephemeral constant settings."""

    initial_min_height: int = 1
    initial_max_height: int = 3
    subtree_min_height: int = 0
    subtree_max_height: int = 2
    max_height: int = 6
    max_nodes: int = 64
    tournament_size: int = 3
    crossover_probability: float = 1.0
    mutation_probability: float = 0.30
    elite_count: int = 2
    subtree_mutation_weight: float = 0.30
    node_replacement_weight: float = 0.20
    shrink_mutation_weight: float = 0.15
    insert_mutation_weight: float = 0.10
    erc_uniform_weight: float = 0.10
    erc_gaussian_weight: float = 0.15
    erc_lower: float = -math.pi
    erc_upper: float = math.pi
    erc_gaussian_stddev: float = 0.1

    def __post_init__(self) -> None:
        for name in (
            "initial_min_height",
            "initial_max_height",
            "subtree_min_height",
            "subtree_max_height",
            "max_height",
            "elite_count",
        ):
            _validate_nonnegative_integer(name, getattr(self, name))
        _validate_positive_integer("max_nodes", self.max_nodes)
        _validate_positive_integer("tournament_size", self.tournament_size)

        if self.initial_min_height > self.initial_max_height:
            raise ValueError("initial_min_height must be at most initial_max_height")
        if self.subtree_min_height > self.subtree_max_height:
            raise ValueError("subtree_min_height must be at most subtree_max_height")
        if self.initial_max_height > self.max_height:
            raise ValueError("initial_max_height must be at most max_height")

        # A full tree can use the ternary conditional at every internal node.
        maximum_nodes = 1
        for _ in range(self.initial_max_height):
            maximum_nodes = 1 + 3 * maximum_nodes
            if maximum_nodes > self.max_nodes:
                raise ValueError("the largest initial tree would exceed max_nodes")

        for name in ("crossover_probability", "mutation_probability"):
            probability = getattr(self, name)
            _validate_finite(name, probability)
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be between zero and one")

        for name in (
            "subtree_mutation_weight",
            "node_replacement_weight",
            "shrink_mutation_weight",
            "insert_mutation_weight",
            "erc_uniform_weight",
            "erc_gaussian_weight",
        ):
            weight = getattr(self, name)
            _validate_finite(name, weight)
            if weight < 0.0:
                raise ValueError(f"{name} must be non-negative")

        _validate_finite("erc_lower", self.erc_lower)
        _validate_finite("erc_upper", self.erc_upper)
        if self.erc_lower >= self.erc_upper:
            raise ValueError("erc_lower must be less than erc_upper")
        _validate_finite("erc_gaussian_stddev", self.erc_gaussian_stddev)
        if self.erc_gaussian_stddev <= 0.0:
            raise ValueError("erc_gaussian_stddev must be greater than zero")


def _offspring_count(
    size: int, config: GPConfig, *, name: str = "population size"
) -> int:
    _validate_positive_integer(name, size)
    if config.elite_count > size - 2:
        raise ValueError(f"{name} must allow at least two non-elite offspring")
    return size - config.elite_count


@dataclass(frozen=True)
class ConstantOptimizationConfig:
    """Per-individual numerical optimization settings."""

    enabled: bool = True
    method: Literal["Nelder-Mead", "Powell"] = "Nelder-Mead"
    max_evaluations: int = 20

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a boolean")
        if not isinstance(self.method, str):
            raise TypeError("method must be a string")
        if self.method not in ("Nelder-Mead", "Powell"):
            raise ValueError("method must be 'Nelder-Mead' or 'Powell'")
        _validate_positive_integer("max_evaluations", self.max_evaluations)

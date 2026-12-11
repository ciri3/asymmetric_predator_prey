"""Validated coevolution settings and experiment-level random streams."""

import hashlib
import math
import random
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

from ..gp.config import (
    ConstantOptimizationConfig,
    GPConfig,
    _offspring_count,
    _validate_finite,
    _validate_nonnegative_integer,
)
from ..simulation.config import (
    ArenaConfig,
    InitializationConfig,
    SimulationConfig,
    _validate_positive_integer,
)


@dataclass(frozen=True)
class MatchmakingConfig:
    """Choose which share of possible matchups to evaluate per generation."""

    strategy: Literal["full_round_robin", "balanced_random_sampling"] = (
        "full_round_robin"
    )
    sampling_fraction: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.strategy, str):
            raise TypeError("strategy must be a string")
        if self.strategy not in ("full_round_robin", "balanced_random_sampling"):
            raise ValueError(
                "strategy must be 'full_round_robin' or 'balanced_random_sampling'"
            )
        _validate_finite("sampling_fraction", self.sampling_fraction)
        if not 0 < self.sampling_fraction <= 1:
            raise ValueError("sampling_fraction must be greater than 0 and at most 1")

    def matchup_budget(
        self, predator_population_size: int, prey_population_size: int
    ) -> int:
        """Return the number of matchups per generation, rounding sampling up."""
        _validate_positive_integer("predator_population_size", predator_population_size)
        _validate_positive_integer("prey_population_size", prey_population_size)
        full_budget = predator_population_size * prey_population_size
        if self.strategy == "full_round_robin":
            return full_budget

        # Use the fraction's decimal representation to keep integral products exact.
        budget = math.ceil(full_budget * Fraction(str(self.sampling_fraction)))
        minimum_budget = max(predator_population_size, prey_population_size)
        if budget < minimum_budget:
            raise ValueError(
                f"sampling_fraction must allow at least {minimum_budget} matchups "
                f"to cover both populations, but allows {budget}"
            )
        return budget


@dataclass(frozen=True)
class ConstantOptimizationScheduleConfig:
    """Set cadence and selection counts for ERC optimization in each role."""

    frequency: int = 5
    top_candidates: int = 3
    random_candidates: int = 2
    top_opponents: int = 1
    random_opponents: int = 4
    optimizer: ConstantOptimizationConfig = field(
        default_factory=ConstantOptimizationConfig
    )

    def __post_init__(self) -> None:
        if not isinstance(self.optimizer, ConstantOptimizationConfig):
            raise TypeError("optimizer must be a ConstantOptimizationConfig")
        for name in (
            "frequency",
            "top_candidates",
            "random_candidates",
            "top_opponents",
            "random_opponents",
        ):
            _validate_nonnegative_integer(name, getattr(self, name))

        if self.optimizer.enabled:
            if self.frequency == 0:
                raise ValueError(
                    "frequency must be positive when optimization is enabled"
                )
            if self.top_candidates + self.random_candidates == 0:
                raise ValueError(
                    "at least one candidate slot is required when optimization is enabled"
                )
            if self.top_opponents + self.random_opponents == 0:
                raise ValueError(
                    "at least one panel opponent slot is required when optimization is enabled"
                )

    def is_due(self, generation: int) -> bool:
        """Return whether optimization is scheduled at this generation index."""
        _validate_nonnegative_integer("generation", generation)
        return (
            self.optimizer.enabled
            and generation > 0
            and generation % self.frequency == 0
        )


def _validate_master_seed(master_seed: int) -> None:
    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise TypeError("master_seed must be an integer")


@dataclass(frozen=True)
class CoevolutionConfig:
    """Configure an experiment with generation indices from 0 to generations - 1."""

    predator_population_size: int = 50
    prey_population_size: int = 50
    generations: int = 100
    scenarios_per_matchup: int = 3
    master_seed: int = 0
    workers: int = 4
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    initialization: InitializationConfig = field(default_factory=InitializationConfig)
    predator_gp: GPConfig = field(default_factory=GPConfig)
    prey_gp: GPConfig = field(default_factory=GPConfig)
    matchmaking: MatchmakingConfig = field(default_factory=MatchmakingConfig)
    constant_optimization_schedule: ConstantOptimizationScheduleConfig = field(
        default_factory=ConstantOptimizationScheduleConfig
    )

    def __post_init__(self) -> None:
        for name in ("generations", "scenarios_per_matchup", "workers"):
            _validate_positive_integer(name, getattr(self, name))
        _validate_master_seed(self.master_seed)
        for name, config_type in (
            ("arena", ArenaConfig),
            ("simulation", SimulationConfig),
            ("initialization", InitializationConfig),
            ("predator_gp", GPConfig),
            ("prey_gp", GPConfig),
            ("matchmaking", MatchmakingConfig),
            ("constant_optimization_schedule", ConstantOptimizationScheduleConfig),
        ):
            if not isinstance(getattr(self, name), config_type):
                raise TypeError(f"{name} must be a {config_type.__name__}")

        _offspring_count(
            self.predator_population_size,
            self.predator_gp,
            name="predator_population_size",
        )
        _offspring_count(
            self.prey_population_size, self.prey_gp, name="prey_population_size"
        )

        self.matchmaking.matchup_budget(
            self.predator_population_size, self.prey_population_size
        )

    @property
    def matchup_budget(self) -> int:
        """Return the matchup budget for this experiment's population sizes."""
        return self.matchmaking.matchup_budget(
            self.predator_population_size, self.prey_population_size
        )


@dataclass(frozen=True)
class ExperimentRandomStreams:
    """Local generators whose state advances independently throughout an experiment."""

    matchmaking: random.Random
    scenarios: random.Random
    constant_optimization: random.Random
    external_evaluation: random.Random


def initialize_random_streams(master_seed: int) -> ExperimentRandomStreams:
    """Seed Python's global GP stream and create the local streams once per experiment."""
    _validate_master_seed(master_seed)

    def derive_seed(name: str) -> int:
        payload = f"predator-prey:{master_seed:x}:{name}".encode("ascii")
        return int.from_bytes(hashlib.sha256(payload).digest(), "big")

    random.seed(derive_seed("evolution"))
    return ExperimentRandomStreams(
        matchmaking=random.Random(derive_seed("matchmaking")),
        scenarios=random.Random(derive_seed("scenarios")),
        constant_optimization=random.Random(derive_seed("constant_optimization")),
        external_evaluation=random.Random(derive_seed("external_evaluation")),
    )

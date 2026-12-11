"""Fixed scenario banks for independent APP-01 evaluations."""

from dataclasses import dataclass, replace
from random import Random
from typing import Literal

from ..coevolution.config import CoevolutionConfig
from ..coevolution.scenarios import Scenario, generate_scenarios
from ..simulation.config import _validate_positive_integer


@dataclass(frozen=True)
class EvaluationSettings:
    scenarios: int = 20
    seed: int = 42

    def __post_init__(self) -> None:
        _validate_positive_integer("scenarios", self.scenarios)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")


def scenario_bank(
    config: CoevolutionConfig,
    settings: EvaluationSettings,
    purpose: Literal["external_fitness", "cross_generational"],
) -> tuple[Scenario, ...]:
    if config.initialization.prey_count != 1:
        raise ValueError("APP-01 evaluation requires exactly one prey")
    # Separate the banks even when the user gives both evaluations the same seed.
    rng = Random(f"{purpose}:{settings.seed}")
    return generate_scenarios(
        replace(config, scenarios_per_matchup=settings.scenarios), rng
    )

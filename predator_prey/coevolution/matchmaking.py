"""Plan competitive matchups between predator and prey population indices."""

from dataclasses import dataclass
from itertools import product
from random import Random

from ..simulation.config import _validate_positive_integer
from .config import MatchmakingConfig


@dataclass(frozen=True, slots=True)
class Matchup:
    """The zero-based indices of the two individuals in a competitive matchup."""

    predator_index: int
    prey_index: int


def full_round_robin(
    predator_population_size: int, prey_population_size: int
) -> tuple[Matchup, ...]:
    """Return all pairs in predator-first, ascending index order."""
    _validate_positive_integer("predator_population_size", predator_population_size)
    _validate_positive_integer("prey_population_size", prey_population_size)
    return tuple(
        Matchup(predator_index, prey_index)
        for predator_index, prey_index in product(
            range(predator_population_size), range(prey_population_size)
        )
    )


def _draw_prey(available: list[int], count: int, rng: Random) -> list[int]:
    """Draw and remove prey uniformly without replacement."""
    selected = []
    for _ in range(count):
        index = rng.randrange(len(available))
        selected.append(available[index])
        available[index] = available[-1]
        available.pop()
    return selected


def balanced_random_sampling(
    predator_population_size: int,
    prey_population_size: int,
    config: MatchmakingConfig,
    rng: Random,
) -> tuple[Matchup, ...]:
    """Allocate balanced predator quotas and fill them in randomized rounds of prey."""
    if config.strategy != "balanced_random_sampling":
        raise ValueError("balanced random sampling requires the corresponding strategy")
    if not isinstance(rng, Random):
        raise TypeError("rng must be a random.Random instance")
    budget = config.matchup_budget(predator_population_size, prey_population_size)

    predators = list(range(predator_population_size))
    rng.shuffle(predators)
    available = list(range(prey_population_size))
    used = []
    base_quota, extra = divmod(budget, predator_population_size)
    matchups = []
    for rank, predator_index in enumerate(predators):
        quota = base_quota + (rank < extra)
        first = _draw_prey(available, min(quota, len(available)), rng)
        if len(first) == quota:
            used.extend(first)
            opponents = first
        else:
            # The next round starts with prey used by earlier predators. Return
            # this predator's first draws to the pool after filling its quota.
            second = _draw_prey(used, quota - len(first), rng)
            available, used = used, second
            available.extend(first)
            opponents = first + second
        matchups.extend(Matchup(predator_index, prey_index) for prey_index in opponents)
    return tuple(matchups)


def schedule_matchups(
    predator_population_size: int,
    prey_population_size: int,
    config: MatchmakingConfig,
    rng: Random | None = None,
) -> tuple[Matchup, ...]:
    """Build the calendar using the strategy selected in the configuration."""
    if config.strategy == "full_round_robin":
        return full_round_robin(predator_population_size, prey_population_size)
    if rng is None:
        raise TypeError("balanced random sampling requires a matchmaking rng")
    return balanced_random_sampling(
        predator_population_size, prey_population_size, config, rng
    )

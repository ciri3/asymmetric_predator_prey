"""Optimize ERCs against frozen opponents and synchronize the generation's results."""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from random import Random
from time import perf_counter

from deap import gp

from ..gp.config import ConstantOptimizationConfig
from ..gp.constant_optimization import ConstantOptimizationResult, optimize_constants
from ..gp.individual import Individual
from ..simulation.agents import AgentRole
from .config import ConstantOptimizationScheduleConfig
from .evaluation import (
    CompetitiveEvaluator,
    EpisodeEvaluation,
    EpisodeKey,
    genotype_version,
)
from .matchmaking import Matchup
from .scenarios import Scenario

_Populations = dict[AgentRole, list[Individual]]
_Versions = dict[AgentRole, list[str]]


@dataclass(frozen=True, slots=True)
class ERCOptimizationStats:
    """Work and fitness changes from one generation's optimization phase."""

    selected_candidates: int = 0
    local_gains: tuple[float, ...] = ()
    verification_gains: tuple[float, ...] = ()
    objective_probes: int = 0
    additional_episodes: int = 0
    additional_simulated_steps: int = 0
    reused_episodes: int = 0
    elapsed_seconds: float = 0.0
    scheduled: bool = False

    @property
    def optimizations(self) -> int:
        return len(self.local_gains)

    @property
    def local_improvements(self) -> int:
        return sum(gain > 0.0 for gain in self.local_gains)

    @property
    def competitive_verifications(self) -> int:
        return len(self.verification_gains)

    @property
    def accepted_changes(self) -> int:
        return sum(gain > 0.0 for gain in self.verification_gains)


@dataclass(frozen=True, slots=True)
class ERCOptimizationOutcome:
    """Populations and synchronized competitive episodes ready for aggregation."""

    populations: _Populations
    episodes: dict[EpisodeKey, EpisodeEvaluation]
    stats: ERCOptimizationStats


def _select_indices(
    population: Sequence[Individual],
    eligible: Iterable[int],
    top_count: int,
    random_count: int,
    rng: Random,
) -> tuple[int, ...]:
    ranked = sorted(
        eligible, key=lambda index: (-population[index].fitness.values[0], index)
    )
    remaining = ranked[top_count:]
    additional = rng.sample(remaining, min(random_count, len(remaining)))
    return (*ranked[:top_count], *additional)


def _erc_candidates(population: Sequence[Individual]) -> Iterable[int]:
    return (
        index
        for index, individual in enumerate(population)
        if any(isinstance(type(node), gp.MetaEphemeral) for node in individual)
    )


@dataclass(slots=True)
class _GenerationEpisodes:
    """Resolve episode keys against this generation's fixed scenarios."""

    generation: int
    scenarios: tuple[Scenario, ...]
    evaluator: CompetitiveEvaluator
    cache: dict[EpisodeKey, EpisodeEvaluation]
    additional_episodes: int = 0
    additional_simulated_steps: int = 0
    reused_episodes: int = 0

    def resolve(
        self,
        populations: _Populations,
        versions: _Versions,
        calendar: Sequence[Matchup],
        transient: frozenset[tuple[AgentRole, int]],
    ) -> dict[EpisodeKey, EpisodeEvaluation]:
        requested = []
        missing: dict[tuple[Scenario, ...], list[Matchup]] = {}
        for matchup in calendar:
            predator, prey = matchup.predator_index, matchup.prey_index
            context = (
                self.generation,
                predator,
                versions[AgentRole.PREDATOR][predator],
                prey,
                versions[AgentRole.PREY][prey],
            )
            absent = []
            for scenario in self.scenarios:
                key = (*context, scenario.identifier)
                requested.append(key)
                if key in self.cache:
                    self.reused_episodes += 1
                else:
                    absent.append(scenario)
            if absent:
                missing.setdefault(tuple(absent), []).append(matchup)

        # A matchup batch only needs the scenarios missing for all its pairs.
        for scenarios, matchups in missing.items():
            evaluated = self.evaluator.evaluate(
                self.generation,
                populations,
                matchups,
                scenarios,
                transient_controllers=transient,
            )
            self.additional_episodes += len(evaluated)
            self.additional_simulated_steps += sum(
                episode.executed_steps for episode in evaluated.values()
            )
            self.cache.update(evaluated)
        return {key: self.cache[key] for key in requested}


def _mean_fitness(
    episodes: Mapping[EpisodeKey, EpisodeEvaluation], role: AgentRole
) -> float:
    if role is AgentRole.PREDATOR:
        scores = (episode.predator_fitness for episode in episodes.values())
    else:
        scores = (episode.prey_fitness for episode in episodes.values())
    return math.fsum(scores) / len(episodes)


def _optimize_candidate(
    populations: _Populations,
    versions: _Versions,
    role: AgentRole,
    index: int,
    panel: Sequence[int],
    calendar: Sequence[Matchup],
    episodes: _GenerationEpisodes,
    config: ConstantOptimizationConfig,
) -> tuple[ConstantOptimizationResult, float | None]:
    original = populations[role][index]
    trial_populations = {**populations, role: populations[role].copy()}
    trial_versions = {**versions, role: versions[role].copy()}
    if role is AgentRole.PREDATOR:
        panel_matchups = tuple(Matchup(index, opponent) for opponent in panel)
    else:
        panel_matchups = tuple(Matchup(opponent, index) for opponent in panel)

    def score(individual: Individual, matchups: Sequence[Matchup]) -> float:
        version = genotype_version(individual)
        trial_populations[role][index] = individual
        trial_versions[role][index] = version
        transient = (
            frozenset({(role, index)})
            if version != versions[role][index]
            else frozenset()
        )
        return _mean_fitness(
            episodes.resolve(trial_populations, trial_versions, matchups, transient),
            role,
        )

    result = optimize_constants(
        original, lambda candidate: score(candidate, panel_matchups), config
    )
    if result.improvement is None or result.improvement <= 0.0:
        return result, None

    if role is AgentRole.PREDATOR:
        verification = tuple(
            matchup for matchup in calendar if matchup.predator_index == index
        )
    else:
        verification = tuple(
            matchup for matchup in calendar if matchup.prey_index == index
        )
    return result, score(result.candidate, verification) - original.fitness.values[0]


def _synchronize(
    populations: _Populations,
    versions: _Versions,
    replacements: Mapping[tuple[AgentRole, int], Individual],
    calendar: Sequence[Matchup],
    episodes: _GenerationEpisodes,
) -> tuple[_Populations, dict[EpisodeKey, EpisodeEvaluation]]:
    updated = {role: individuals.copy() for role, individuals in populations.items()}
    updated_versions = {
        role: fingerprints.copy() for role, fingerprints in versions.items()
    }
    for (role, index), candidate in replacements.items():
        updated[role][index] = candidate
        updated_versions[role][index] = genotype_version(candidate)
    return updated, episodes.resolve(
        updated, updated_versions, calendar, frozenset(replacements)
    )


def optimize_generation_constants(
    generation: int,
    populations: _Populations,
    calendar: Sequence[Matchup],
    scenarios: Sequence[Scenario],
    ordinary_episodes: dict[EpisodeKey, EpisodeEvaluation],
    schedule: ConstantOptimizationScheduleConfig,
    rng: Random,
    evaluator: CompetitiveEvaluator,
) -> ERCOptimizationOutcome:
    """Verify substitutions against the original generation, then apply them together."""
    if not schedule.is_due(generation):
        return ERCOptimizationOutcome(
            populations, ordinary_episodes, ERCOptimizationStats()
        )
    started = perf_counter()
    selected = {
        role: _select_indices(
            populations[role],
            _erc_candidates(populations[role]),
            schedule.top_candidates,
            schedule.random_candidates,
            rng,
        )
        for role in AgentRole
    }
    if not any(selected.values()):
        return ERCOptimizationOutcome(
            populations,
            ordinary_episodes,
            ERCOptimizationStats(
                elapsed_seconds=perf_counter() - started, scheduled=True
            ),
        )

    versions = {
        role: [genotype_version(individual) for individual in population]
        for role, population in populations.items()
    }
    episodes = _GenerationEpisodes(
        generation, tuple(scenarios), evaluator, ordinary_episodes.copy()
    )
    replacements = {}
    local_gains = []
    verification_gains = []
    objective_probes = 0
    for role, indices in selected.items():
        if not indices:
            continue
        opposing_role = (
            AgentRole.PREY if role is AgentRole.PREDATOR else AgentRole.PREDATOR
        )
        opponents = populations[opposing_role]
        panel = _select_indices(
            opponents,
            range(len(opponents)),
            schedule.top_opponents,
            schedule.random_opponents,
            rng,
        )
        for index in indices:
            result, verified_gain = _optimize_candidate(
                populations,
                versions,
                role,
                index,
                panel,
                calendar,
                episodes,
                schedule.optimizer,
            )
            objective_probes += result.objective_probes
            if result.improvement is None:
                raise RuntimeError("an eligible ERC candidate was not optimized")
            local_gains.append(result.improvement)
            if verified_gain is not None:
                verification_gains.append(verified_gain)
                if verified_gain > 0.0:
                    replacements[role, index] = result.candidate

    if replacements:
        populations, ordinary_episodes = _synchronize(
            populations, versions, replacements, calendar, episodes
        )
    return ERCOptimizationOutcome(
        populations,
        ordinary_episodes,
        ERCOptimizationStats(
            selected_candidates=sum(map(len, selected.values())),
            local_gains=tuple(local_gains),
            verification_gains=tuple(verification_gains),
            objective_probes=objective_probes,
            additional_episodes=episodes.additional_episodes,
            additional_simulated_steps=episodes.additional_simulated_steps,
            reused_episodes=episodes.reused_episodes,
            elapsed_seconds=perf_counter() - started,
            scheduled=True,
        ),
    )

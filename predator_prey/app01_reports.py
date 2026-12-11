"""Read APP-01 reports and preserve their historical GP champions."""

import json
import re
from math import isfinite
from pathlib import Path
from typing import TypedDict

from deap import gp

from .coevolution.config import (
    CoevolutionConfig,
    ConstantOptimizationScheduleConfig,
    MatchmakingConfig,
)
from .gp.config import ConstantOptimizationConfig, GPConfig
from .gp.individual import Individual
from .gp.primitives import build_primitive_set
from .simulation.agents import AgentRole
from .simulation.config import ArenaConfig, InitializationConfig, SimulationConfig


class _ChampionData(TypedDict):
    expression: str
    nodes: list[str | float]
    fitness: float


def champion_data(individual: Individual) -> _ChampionData:
    nodes: list[str | float] = []
    for node in individual:
        if isinstance(type(node), gp.MetaEphemeral):
            nodes.append(node.value)
        elif isinstance(node, gp.Terminal):
            nodes.append(node.format())
        else:
            nodes.append(node.name)
    return {
        "expression": str(individual),
        "nodes": nodes,
        "fitness": individual.fitness.values[0],
    }


def _restore_champion(data: _ChampionData, pset: gp.PrimitiveSet) -> Individual:
    individual = Individual(())
    remaining = 1
    for token in data["nodes"]:
        if isinstance(token, str):
            node = pset.mapping[token]
            if not isinstance(node, (gp.Primitive, gp.Terminal)):
                raise TypeError(
                    f"Champion node {token!r} must name a primitive or terminal"
                )
        elif isinstance(token, float) and isfinite(token):
            # Restore the saved ERC without drawing from the GP random stream.
            erc = pset.mapping["erc"]
            node = erc.__new__(erc)
            node.value = token
        else:
            raise ValueError(f"Invalid champion ERC {token!r}")
        if remaining == 0:
            raise ValueError("Champion contains nodes beyond the end of its tree")
        remaining += node.arity - 1
        individual.append(node)

    if remaining:
        raise ValueError("Champion tree is incomplete")
    if not isfinite(data["fitness"]):
        raise ValueError("Champion fitness must be finite")
    individual.fitness.values = (data["fitness"],)
    return individual


def available_generations(output: Path) -> list[int]:
    """List the generation indices with saved reports in numeric order."""
    generations = []
    for path in output.iterdir():
        match = re.fullmatch(r"G(0|[1-9][0-9]*)\.json", path.name)
        if match and path.is_file():
            generations.append(int(match[1]))
    return sorted(generations)


def _load_run(output: Path) -> tuple[CoevolutionConfig, int]:
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    data = run["config"]
    schedule = data["constant_optimization_schedule"]
    schedule["optimizer"] = ConstantOptimizationConfig(**schedule["optimizer"])
    data["constant_optimization_schedule"] = ConstantOptimizationScheduleConfig(
        **schedule
    )
    data["arena"] = ArenaConfig(**data["arena"])
    data["simulation"] = SimulationConfig(**data["simulation"])
    data["initialization"] = InitializationConfig(**data["initialization"])
    data["predator_gp"] = GPConfig(**data["predator_gp"])
    data["prey_gp"] = GPConfig(**data["prey_gp"])
    data["matchmaking"] = MatchmakingConfig(**data["matchmaking"])
    return CoevolutionConfig(**data), run["replay_seed"]


def load_run_config(output: Path) -> CoevolutionConfig:
    """Restore the effective training configuration saved in run.json."""
    config, _ = _load_run(output)
    return config


def load_champions(
    output: Path, generation: int, config: CoevolutionConfig
) -> dict[AgentRole, tuple[Individual, gp.PrimitiveSet]]:
    """Restore both champion trees with their role-specific primitive sets."""
    if not 0 <= generation < config.generations:
        raise ValueError(f"Generation must be between 0 and {config.generations - 1}")
    report = json.loads((output / f"G{generation}.json").read_text(encoding="utf-8"))
    champions = {}
    for role, gp_config in (
        (AgentRole.PREDATOR, config.predator_gp),
        (AgentRole.PREY, config.prey_gp),
    ):
        pset = build_primitive_set(
            role,
            config.initialization.predator_count,
            config.initialization.prey_count,
            gp_config,
            obstacle_count=config.arena.obstacle_count,
        )
        champions[role] = _restore_champion(report["champions"][role.value], pset), pset
    return champions

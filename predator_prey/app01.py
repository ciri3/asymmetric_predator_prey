"""Train APP-01 and evaluate or replay its saved generation champions."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from .app01_reports import _load_run, champion_data, load_champions, load_run_config
from .coevolution.config import (
    CoevolutionConfig,
    ConstantOptimizationScheduleConfig,
    MatchmakingConfig,
)
from .coevolution.engine import CoevolutionEngine
from .coevolution.statistics import GenerationStatistics, RunResult
from .evaluation.cross_generational import cross_evaluate
from .evaluation.external import evaluate_saved_champions, external_evaluator
from .evaluation.heatmap import render_heatmap
from .evaluation.settings import EvaluationSettings
from .fitness import individual_prey_fitness, predator_fitness
from .gp.config import ConstantOptimizationConfig, GPConfig
from .gp.controller import compile_controller
from .gp.individual import Individual
from .replay.trajectory import EpisodeTrajectory, record_episode
from .simulation.agents import AgentRole
from .simulation.config import ArenaConfig, InitializationConfig, SimulationConfig
from .simulation.initialization import generate_initial_state
from .simulation.simulator import Simulation

REPLAY_SEED = 1
_DEFAULT_ERC_SCHEDULE = ConstantOptimizationScheduleConfig()
_DEFAULT_EVALUATION = EvaluationSettings()
_DEFAULT_GP = GPConfig()
_DEFAULT_ARENA = ArenaConfig()
_DEFAULT_SIMULATION = SimulationConfig()


def _write_json(path: Path, data: dict[str, object]) -> None:
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary_path.replace(path)


def train(
    output: Path,
    *,
    smoke: bool = False,
    predators: int = 3,
    predator_population: int | None = None,
    prey_population: int | None = None,
    generations: int | None = None,
    scenarios: int = 3,
    seed: int = 0,
    workers: int = 4,
    arena: ArenaConfig = _DEFAULT_ARENA,
    simulation: SimulationConfig = _DEFAULT_SIMULATION,
    predator_gp: GPConfig = _DEFAULT_GP,
    prey_gp: GPConfig = _DEFAULT_GP,
    constant_optimization_schedule: ConstantOptimizationScheduleConfig = _DEFAULT_ERC_SCHEDULE,
    external_enabled: bool = True,
    external_settings: EvaluationSettings = _DEFAULT_EVALUATION,
    show_diversity: bool = False,
) -> RunResult:
    """Train APP-01 and save each completed generation in a new directory."""
    default_population = 4 if smoke else 50
    default_generations = 6 if smoke else 100
    config = CoevolutionConfig(
        predator_population_size=(
            default_population if predator_population is None else predator_population
        ),
        prey_population_size=(
            default_population if prey_population is None else prey_population
        ),
        generations=default_generations if generations is None else generations,
        scenarios_per_matchup=scenarios,
        master_seed=seed,
        workers=workers,
        arena=arena,
        simulation=simulation,
        predator_gp=predator_gp,
        prey_gp=prey_gp,
        initialization=InitializationConfig(predator_count=predators, prey_count=1),
        matchmaking=MatchmakingConfig(strategy="full_round_robin"),
        constant_optimization_schedule=constant_optimization_schedule,
    )

    output.mkdir(parents=True, exist_ok=False)
    _write_json(
        output / "run.json",
        {
            "experiment": "APP-01",
            "replay_seed": REPLAY_SEED,
            "fitness": {"predator": "F01", "prey": "F02"},
            "config": asdict(config),
            "external_fitness": {
                "enabled": external_enabled,
                **asdict(external_settings),
            },
        },
    )
    print(f"APP-01 | {config.generations} generations | saving to {output}", flush=True)
    started = perf_counter()

    def save_generation(
        stats: GenerationStatistics, champions: dict[AgentRole, Individual]
    ) -> None:
        report: dict[str, object] = {
            "statistics": asdict(stats),
            "champions": {
                role.value: champion_data(tree) for role, tree in champions.items()
            },
        }
        scores = evaluate(champions) if evaluate is not None else None
        if scores is not None:
            report["external_fitness"] = scores
        _write_json(output / f"G{stats.generation}.json", report)
        elapsed = perf_counter() - started
        progress = [f"G{stats.generation}/{config.generations - 1}"]
        for role, population in (("predator", stats.predators), ("prey", stats.prey)):
            metrics = [
                f"best: {population.best_fitness:.4f}",
                f"mean: {population.mean_fitness:.4f}",
            ]
            if scores is not None:
                metrics.append(f"external: {scores[role]['mean']:.4f}")
            if show_diversity:
                metrics.append(f"diversity: {population.genotypic_diversity:.0%}")
            progress.append(f"{role.title()} [{', '.join(metrics)}]")
        progress.append(f"elapsed: {elapsed:.1f}s")
        print(" | ".join(progress), flush=True)

    engine = CoevolutionEngine(
        config,
        predator_fitness=predator_fitness,
        prey_fitness=partial(individual_prey_fitness, prey_id="prey-0"),
    )
    with (
        external_evaluator(config, external_settings)
        if external_enabled
        else nullcontext()
    ) as evaluate:
        return engine.run(on_generation=save_generation)


def record_champion_match(
    output: Path,
    generation: int,
    *,
    seed: int | None = None,
    max_steps: int | None = None,
) -> EpisodeTrajectory:
    """Record a saved champion matchup with optional seed and step limit overrides."""
    config, replay_seed = _load_run(output)
    simulation_config = config.simulation
    if max_steps is not None:
        simulation_config = replace(simulation_config, timeout_steps=max_steps)
    champions = load_champions(output, generation, config)
    agents, obstacles = generate_initial_state(
        config.arena, config.initialization, seed=replay_seed if seed is None else seed
    )
    policies = {
        role: compile_controller(individual, pset)
        for role, (individual, pset) in champions.items()
    }
    controllers = {agent.identifier: policies[agent.role] for agent in agents}
    return record_episode(
        Simulation(config.arena, simulation_config, agents, obstacles=obstacles),
        controllers,
    )


def _evaluate_offline(
    output: Path,
    settings: EvaluationSettings,
    workers: int | None,
    *,
    stride: int | None,
) -> Path:
    config = load_run_config(output)
    if workers is not None:
        config = replace(config, workers=workers)
    report_settings = {**asdict(settings), "workers": config.workers}
    if stride is None:
        scores = evaluate_saved_champions(output, config, settings)
        destination = Path(
            mkdtemp(prefix=f"external-fitness-seed-{settings.seed}-", dir=output)
        )
        _write_json(
            destination / "external_fitness.json",
            {"settings": report_settings, "external_fitness": scores},
        )
    else:
        result = cross_evaluate(output, config, settings, stride=stride)
        destination = Path(
            mkdtemp(prefix=f"cross-generational-seed-{settings.seed}-", dir=output)
        )
        _write_json(
            destination / "matrix.json",
            {"settings": {**report_settings, "stride": stride}, **asdict(result)},
        )
        render_heatmap(result, destination / "heatmap.png")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train and save APP-01 champions")
    training.add_argument("output", type=Path, help="New directory for the run")
    training.add_argument(
        "--smoke",
        action="store_true",
        help="Default to 4 individuals per role and 6 generations",
    )
    training.add_argument(
        "--predators", type=int, default=3, help="Predators (default: 3)"
    )
    training.add_argument(
        "--predator-population", type=int, help="Predator GP individuals (default: 50)"
    )
    training.add_argument(
        "--prey-population", type=int, help="Prey GP individuals (default: 50)"
    )
    training.add_argument("--generations", type=int, help="Generations (default: 100)")
    training.add_argument(
        "--scenarios", type=int, default=3, help="Scenarios per matchup (default: 3)"
    )
    training.add_argument(
        "--seed", type=int, default=0, help="Master seed (default: 0)"
    )
    training.add_argument("--workers", type=int, default=4, help="Workers (default: 4)")
    training.add_argument(
        "--show-diversity",
        action="store_true",
        help="Show genotypic diversity in the terminal progress",
    )
    physical = training.add_argument_group("arena and movement")
    physical.add_argument(
        "--obstacle-count",
        type=int,
        default=_DEFAULT_ARENA.obstacle_count,
        help="Static circular obstacles (default: %(default)s)",
    )
    physical.add_argument(
        "--obstacle-radius",
        type=float,
        default=_DEFAULT_ARENA.obstacle_radius,
        help="Radius of each obstacle (default: %(default)s)",
    )
    physical.add_argument(
        "--agent-radius",
        type=float,
        default=_DEFAULT_ARENA.agent_radius,
        help="Radius of each agent (default: %(default)s)",
    )
    physical.add_argument(
        "--predator-speed",
        type=float,
        default=_DEFAULT_SIMULATION.predator_max_speed,
        help="Maximum predator displacement per step (default: %(default)s)",
    )
    physical.add_argument(
        "--prey-speed",
        type=float,
        default=_DEFAULT_SIMULATION.prey_max_speed,
        help="Maximum prey displacement per step (default: %(default)s)",
    )
    physical.add_argument(
        "--max-steps",
        type=int,
        default=_DEFAULT_SIMULATION.timeout_steps,
        help="Maximum steps per episode (default: %(default)s)",
    )
    evolution = training.add_argument_group("population evolution")
    for role in ("predator", "prey"):
        evolution.add_argument(
            f"--{role}-mutation-probability",
            type=float,
            default=_DEFAULT_GP.mutation_probability,
            help=f"{role.title()} mutation probability per child (default: %(default)s)",
        )
        evolution.add_argument(
            f"--{role}-crossover-probability",
            type=float,
            default=_DEFAULT_GP.crossover_probability,
            help=f"{role.title()} crossover probability per pair (default: %(default)s)",
        )
        evolution.add_argument(
            f"--{role}-tournament-size",
            type=int,
            default=_DEFAULT_GP.tournament_size,
            help=f"{role.title()} tournament size (default: %(default)s)",
        )
        evolution.add_argument(
            f"--{role}-elites",
            type=int,
            default=_DEFAULT_GP.elite_count,
            help=f"{role.title()} elite count (default: %(default)s)",
        )
    external = training.add_argument_group("external fitness")
    external.add_argument(
        "--no-external",
        dest="external_enabled",
        action="store_false",
        help="Disable external fitness for generation champions",
    )
    external.add_argument(
        "--external-scenarios",
        type=int,
        default=_DEFAULT_EVALUATION.scenarios,
        help="Scenarios per benchmark (default: %(default)s)",
    )
    external.add_argument(
        "--external-seed",
        type=int,
        default=_DEFAULT_EVALUATION.seed,
        help="External evaluation seed (default: %(default)s)",
    )
    erc = training.add_argument_group("local ERC refinement")
    erc.add_argument(
        "--no-erc",
        dest="erc_enabled",
        action="store_false",
        help="Disable local ERC refinement",
    )
    erc.add_argument(
        "--erc-frequency",
        type=int,
        default=_DEFAULT_ERC_SCHEDULE.frequency,
        help="Generations between refinement phases (default: %(default)s)",
    )
    erc.add_argument(
        "--erc-top-candidates",
        type=int,
        default=_DEFAULT_ERC_SCHEDULE.top_candidates,
        help="Top-ranked ERC candidates per role (default: %(default)s)",
    )
    erc.add_argument(
        "--erc-random-candidates",
        type=int,
        default=_DEFAULT_ERC_SCHEDULE.random_candidates,
        help="Random ERC candidates per role (default: %(default)s)",
    )
    erc.add_argument(
        "--erc-top-opponents",
        type=int,
        default=_DEFAULT_ERC_SCHEDULE.top_opponents,
        help="Top-ranked opponents per local panel (default: %(default)s)",
    )
    erc.add_argument(
        "--erc-random-opponents",
        type=int,
        default=_DEFAULT_ERC_SCHEDULE.random_opponents,
        help="Random opponents per local panel (default: %(default)s)",
    )
    erc.add_argument(
        "--erc-max-evaluations",
        type=int,
        default=_DEFAULT_ERC_SCHEDULE.optimizer.max_evaluations,
        help="Objective evaluations per ERC candidate (default: %(default)s)",
    )
    replay = commands.add_parser("replay", help="Play saved champion matchups")
    replay.add_argument("output", type=Path, help="Directory of the saved run")
    replay.add_argument("generations", type=int, nargs="+", help="Generation indices")
    replay.add_argument(
        "--seed", type=int, help="Override the saved replay seed (default: 1)"
    )
    replay.add_argument(
        "--max-steps",
        type=int,
        help="Maximum steps per episode (default: saved run setting)",
    )
    evaluation = commands.add_parser(
        "evaluate", help="Score champions against fixed benchmarks"
    )
    cross = commands.add_parser(
        "cross-evaluate", help="Score historical champions against each other"
    )
    for command in (evaluation, cross):
        command.add_argument("output", type=Path, help="Directory of the saved run")
        command.add_argument(
            "--scenarios",
            type=int,
            default=_DEFAULT_EVALUATION.scenarios,
            help="Scenarios per matchup (default: %(default)s)",
        )
        command.add_argument(
            "--seed",
            type=int,
            default=_DEFAULT_EVALUATION.seed,
            help="Evaluation seed (default: %(default)s)",
        )
        command.add_argument(
            "--workers", type=int, help="Workers (default: saved run setting)"
        )
    cross.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Take every Nth saved generation, always including the last (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.command == "train":
        train(
            args.output,
            smoke=args.smoke,
            predators=args.predators,
            predator_population=args.predator_population,
            prey_population=args.prey_population,
            generations=args.generations,
            scenarios=args.scenarios,
            seed=args.seed,
            workers=args.workers,
            arena=ArenaConfig(
                agent_radius=args.agent_radius,
                obstacle_count=args.obstacle_count,
                obstacle_radius=args.obstacle_radius,
            ),
            simulation=SimulationConfig(
                predator_max_speed=args.predator_speed,
                prey_max_speed=args.prey_speed,
                timeout_steps=args.max_steps,
            ),
            predator_gp=GPConfig(
                mutation_probability=args.predator_mutation_probability,
                crossover_probability=args.predator_crossover_probability,
                tournament_size=args.predator_tournament_size,
                elite_count=args.predator_elites,
            ),
            prey_gp=GPConfig(
                mutation_probability=args.prey_mutation_probability,
                crossover_probability=args.prey_crossover_probability,
                tournament_size=args.prey_tournament_size,
                elite_count=args.prey_elites,
            ),
            show_diversity=args.show_diversity,
            external_enabled=args.external_enabled,
            external_settings=EvaluationSettings(
                args.external_scenarios, args.external_seed
            ),
            constant_optimization_schedule=ConstantOptimizationScheduleConfig(
                frequency=args.erc_frequency,
                top_candidates=args.erc_top_candidates,
                random_candidates=args.erc_random_candidates,
                top_opponents=args.erc_top_opponents,
                random_opponents=args.erc_random_opponents,
                optimizer=ConstantOptimizationConfig(
                    enabled=args.erc_enabled, max_evaluations=args.erc_max_evaluations
                ),
            ),
        )
    elif args.command == "replay":
        from .replay.viewer import play_replay

        for generation in args.generations:
            print(f"APP-01 | replaying G{generation}", flush=True)
            play_replay(
                record_champion_match(
                    args.output, generation, seed=args.seed, max_steps=args.max_steps
                )
            )
    else:
        destination = _evaluate_offline(
            args.output,
            EvaluationSettings(args.scenarios, args.seed),
            args.workers,
            stride=args.stride if args.command == "cross-evaluate" else None,
        )
        print(f"APP-01 | saved evaluation to {destination}", flush=True)


if __name__ == "__main__":
    main()

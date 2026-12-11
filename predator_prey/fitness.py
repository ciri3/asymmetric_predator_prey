"""Survival-based fitness for completed predator-prey episodes."""

from .simulation.simulator import SimulationResult


def individual_prey_fitness(
    result: SimulationResult, max_steps: int, prey_id: str
) -> float:
    """Return one prey's survival steps divided by the configured timeout (F02)."""
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    survival_steps = result.survival_steps[prey_id]
    if not 0 <= survival_steps <= max_steps:
        raise ValueError(
            f"survival steps for prey {prey_id!r} must be between 0 and {max_steps}"
        )
    return survival_steps / max_steps


def collective_prey_fitness(result: SimulationResult, max_steps: int) -> float:
    """Return the mean individual fitness across all initial prey (F03)."""
    if not result.survival_steps:
        raise ValueError("collective prey fitness requires at least one prey")

    return sum(
        individual_prey_fitness(result, max_steps, prey_id)
        for prey_id in result.survival_steps
    ) / len(result.survival_steps)


def predator_fitness(result: SimulationResult, max_steps: int) -> float:
    """Return one minus the collective prey fitness (F01)."""
    return 1.0 - collective_prey_fitness(result, max_steps)

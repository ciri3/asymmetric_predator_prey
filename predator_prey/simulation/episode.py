"""Connect observations and controllers to the passive simulation."""

from collections.abc import Mapping

from .agents import Action
from .controllers import Controller
from .observation import build_observation
from .simulator import Simulation, SimulationResult


def step_episode(simulation: Simulation, controllers: Mapping[str, Controller]) -> None:
    """Collect actions from a common snapshot and advance the simulation once.

    Captured prey remain in the snapshot so observations retain their dimensions.
    If a controller raises, the simulation does not advance and earlier calls
    may already have changed controller state.
    """
    agents = simulation.agents
    actions: dict[str, Action] = {}
    for agent in agents:
        if agent.active:
            observation = build_observation(
                agent.identifier,
                agents,
                simulation.arena_config,
                obstacles=simulation.obstacles,
            )
            actions[agent.identifier] = controllers[agent.identifier](observation)
    simulation.step(actions)


def run_episode(
    simulation: Simulation, controllers: Mapping[str, Controller]
) -> SimulationResult:
    """Run from the current state until termination and return the result."""
    while not simulation.is_finished:
        step_episode(simulation, controllers)
    return simulation.result()

"""Passive, headless predator-prey simulation."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from typing import Final

from .agents import Action, AgentRole, AgentState, Position
from .config import ArenaConfig, SimulationConfig
from .initialization import validate_initial_state


class TerminationReason(Enum):
    """Reason why a simulation stopped."""

    ALL_PREY_CAPTURED = "all_prey_captured"
    TIMEOUT = "timeout"


@dataclass(frozen=True)
class CaptureEvent:
    """A prey capture recorded at the end of a simulation step."""

    prey_id: str
    capture_step: int


@dataclass(frozen=True)
class SimulationResult:
    """Minimal outcome of a completed simulation."""

    executed_steps: int
    termination_reason: TerminationReason
    capture_events: tuple[CaptureEvent, ...]
    survival_steps: dict[str, int]


class Simulation:
    """Run a simulation using actions supplied by an external caller."""

    _POSITION_DIMENSIONS: Final[int] = 2

    def __init__(
        self,
        arena_config: ArenaConfig,
        simulation_config: SimulationConfig,
        initial_agents: Sequence[AgentState],
        *,
        obstacles: Sequence[Position] = (),
    ) -> None:
        if not isinstance(simulation_config, SimulationConfig):
            raise TypeError("simulation_config must be a SimulationConfig")
        validate_initial_state(initial_agents, arena_config, obstacles=obstacles)
        agents = tuple(initial_agents)
        self.arena_config = arena_config
        self.simulation_config = simulation_config
        self.obstacles = tuple(obstacles)
        self._obstacle_clearance = (
            arena_config.agent_radius + arena_config.obstacle_radius
        )
        self._agents = {agent.identifier: agent for agent in agents}
        self._initial_prey_ids = tuple(
            agent.identifier for agent in agents if agent.role is AgentRole.PREY
        )
        self._survival_steps: dict[str, int] = {}
        self._capture_events: list[CaptureEvent] = []
        self.step_count = 0
        self._termination_reason: TerminationReason | None = None

    @property
    def agents(self) -> tuple[AgentState, ...]:
        """Return the current state in stable identifier order."""

        return tuple(self._agents[identifier] for identifier in sorted(self._agents))

    @property
    def active_agents(self) -> tuple[AgentState, ...]:
        """Return currently active agents in stable identifier order."""

        return tuple(agent for agent in self.agents if agent.active)

    @property
    def is_finished(self) -> bool:
        """Whether the simulation reached a termination condition."""

        return self._termination_reason is not None

    def step(self, actions: Mapping[str, Sequence[Real]]) -> None:
        """Advance one simulation step using externally computed actions."""

        if self.is_finished:
            raise RuntimeError("cannot step a completed simulation")
        self._validate_actions(actions)

        next_agents: dict[str, AgentState] = {}
        for agent in self.active_agents:
            action = self._normalise_action(actions[agent.identifier])
            speed = (
                self.simulation_config.predator_max_speed
                if agent.role is AgentRole.PREDATOR
                else self.simulation_config.prey_max_speed
            )
            requested = self._move(agent.position, action, speed)
            next_position = self._clamp_position(requested)
            if self.obstacles:
                next_position = self._resolve_obstacle_collision(
                    agent.position, requested, next_position
                )
            next_agents[agent.identifier] = AgentState(
                identifier=agent.identifier,
                role=agent.role,
                position=next_position,
            )

        self._agents.update(next_agents)
        self.step_count += 1
        self._detect_captures()
        if not any(
            agent.role is AgentRole.PREY and agent.active for agent in self._agents.values()
        ):
            self._termination_reason = TerminationReason.ALL_PREY_CAPTURED
        elif self.step_count >= self.simulation_config.timeout_steps:
            self._termination_reason = TerminationReason.TIMEOUT
            self._survival_steps.update(
                {
                    prey_id: self.simulation_config.timeout_steps
                    for prey_id in self._initial_prey_ids
                    if prey_id not in self._survival_steps
                }
            )

    def result(self) -> SimulationResult:
        """Return the result of a completed simulation."""

        if not self.is_finished:
            raise RuntimeError("simulation has not terminated")
        return SimulationResult(
            executed_steps=self.step_count,
            termination_reason=self._termination_reason,
            capture_events=tuple(self._capture_events),
            survival_steps=dict(self._survival_steps),
        )

    def _validate_actions(self, actions: Mapping[str, Sequence[Real]]) -> None:
        if not isinstance(actions, Mapping):
            raise TypeError("actions must be a mapping from agent identifiers to pairs")
        active_ids = {agent.identifier for agent in self.active_agents}
        if set(actions) != active_ids:
            raise ValueError("actions must contain exactly the active agent identifiers")
        for identifier, action in actions.items():
            if (
                isinstance(action, (str, bytes))
                or not isinstance(action, Sequence)
                or len(action) != self._POSITION_DIMENSIONS
            ):
                raise TypeError(f"action for {identifier} must contain exactly two values")
            if any(
                not isinstance(component, Real) or isinstance(component, bool)
                for component in action
            ):
                raise TypeError(f"action for {identifier} must contain real values")

    @staticmethod
    def _normalise_action(action: Sequence[Real]) -> Action:
        values = (float(action[0]), float(action[1]))
        if any(math.isnan(value) for value in values):
            return (0.0, 0.0)
        x_is_infinite = math.isinf(values[0])
        y_is_infinite = math.isinf(values[1])
        if x_is_infinite and y_is_infinite:
            diagonal = 1.0 / math.sqrt(2.0)
            return (
                math.copysign(diagonal, values[0]),
                math.copysign(diagonal, values[1]),
            )
        if x_is_infinite:
            return (math.copysign(1.0, values[0]), 0.0)
        if y_is_infinite:
            return (0.0, math.copysign(1.0, values[1]))
        return values

    @staticmethod
    def _move(position: Position, action: Action, max_speed: float) -> Position:
        ux, uy = action
        maximum_component = max(abs(ux), abs(uy))
        if maximum_component > 1.0:
            ux /= maximum_component
            uy /= maximum_component
        norm = math.hypot(ux, uy)
        scale = max_speed / max(1.0, norm)
        return (
            position[0] + ux * scale,
            position[1] + uy * scale,
        )

    def _clamp_position(self, position: Position) -> Position:
        minimum = self.arena_config.agent_radius
        maximum = self.arena_config.arena_side - self.arena_config.agent_radius
        return (
            min(max(position[0], minimum), maximum),
            min(max(position[1], minimum), maximum),
        )

    def _resolve_obstacle_collision(
        self, position: Position, requested: Position, candidate: Position
    ) -> Position:
        for center in self.obstacles:
            if math.dist(candidate, center) < self._obstacle_clearance:
                return self._slide_along_obstacle(position, requested, center)
        return candidate

    def _slide_along_obstacle(
        self, position: Position, requested: Position, center: Position
    ) -> Position:
        # The tangent at the initial radial direction is defined even if the
        # requested endpoint coincides with the obstacle center.
        normal_x = position[0] - center[0]
        normal_y = position[1] - center[1]
        distance = math.hypot(normal_x, normal_y)
        tangent_x = -normal_y / distance
        tangent_y = normal_x / distance
        along = (requested[0] - position[0]) * tangent_x + (
            requested[1] - position[1]
        ) * tangent_y
        corrected = (
            position[0] + along * tangent_x,
            position[1] + along * tangent_y,
        )
        minimum = self.arena_config.agent_radius
        maximum = self.arena_config.arena_side - minimum
        x, y = corrected
        if not (minimum <= x <= maximum and minimum <= y <= maximum):
            return position
        if any(
            math.dist(corrected, other) < self._obstacle_clearance
            for other in self.obstacles
        ):
            return position
        return corrected

    def _detect_captures(self) -> None:
        predators = [
            agent for agent in self._agents.values() if agent.role is AgentRole.PREDATOR
        ]
        for prey in tuple(self._agents.values()):
            if prey.role is not AgentRole.PREY or not prey.active:
                continue
            if any(
                math.dist(predator.position, prey.position)
                <= 2 * self.arena_config.agent_radius
                for predator in predators
            ):
                self._capture_events.append(CaptureEvent(prey.identifier, self.step_count))
                self._survival_steps[prey.identifier] = self.step_count
                self._agents[prey.identifier] = AgentState(
                    identifier=prey.identifier,
                    role=prey.role,
                    position=prey.position,
                    active=False,
                )

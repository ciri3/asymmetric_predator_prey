"""Keyboard-controlled Pygame replay of an already recorded episode."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from ..fitness import collective_prey_fitness, predator_fitness
from ..simulation.agents import AgentRole, AgentState, Position
from .trajectory import EpisodeTrajectory

if TYPE_CHECKING:
    import pygame

__all__ = ["play_replay"]

_MIN_SPEED = 5
_MAX_SPEED = 40
_INITIAL_SPEED = 20
_SPEED_INCREMENT = 5
_MAX_FPS = 60
_TRAIL_STEPS = 20
_MILLISECONDS_PER_SECOND = 1000

_WINDOW_SIZE = (960, 640)
_MARGIN = 24
_HUD_WIDTH = 296
_BACKGROUND = (21, 28, 38)
_ARENA = (32, 43, 56)
_BORDER = (119, 137, 156)
_TEXT = (233, 239, 246)
_PREDATOR = (255, 157, 111)
_PREY = (107, 223, 201)
_CAPTURED = (174, 174, 174)
_OBSTACLE = (128, 128, 128)


def _arena_viewport(window_size: tuple[int, int]) -> tuple[int, int, int]:
    """Return the left and top pixel coordinates and the arena side in pixels."""
    width, height = window_size
    side = min(width - _HUD_WIDTH - 3 * _MARGIN, height - 2 * _MARGIN)
    return (_MARGIN, (height - side) // 2, side)


def _screen_position(
    position: Position, arena_side: float, viewport: tuple[int, int, int]
) -> tuple[int, int]:
    left, top, side = viewport
    x, y = position
    return (
        round(left + x / arena_side * side),
        round(top + (1 - y / arena_side) * side),
    )


def _agent_color(agent: AgentState) -> tuple[int, int, int]:
    if not agent.active:
        return _CAPTURED
    return _PREDATOR if agent.role is AgentRole.PREDATOR else _PREY


class ReplayViewer:
    """Internal viewer with playback state and no live simulation references."""

    def __init__(self, trajectory: EpisodeTrajectory) -> None:
        self._trajectory = trajectory
        self._last_frame = len(trajectory.frames) - 1
        self._frame_index = 0
        self._speed = _INITIAL_SPEED
        self._playing = False
        self._step_progress = 0
        self._show_trails = False

        timeout = trajectory.simulation_config.timeout_steps
        self._predator_fitness = predator_fitness(trajectory.result, timeout)
        self._prey_fitness = collective_prey_fitness(trajectory.result, timeout)

    @property
    def _frame(self) -> tuple[AgentState, ...]:
        return self._trajectory.frames[self._frame_index]

    def _pause(self) -> None:
        self._playing = False
        self._step_progress = 0

    def _toggle_playback(self) -> None:
        if self._playing:
            self._pause()
        else:
            self._playing = self._frame_index < self._last_frame

    def _seek(self, index: int) -> None:
        self._frame_index = min(max(index, 0), self._last_frame)
        self._pause()

    def _step_frame(self, direction: int) -> None:
        self._seek(self._frame_index + direction)

    def _adjust_speed(self, direction: int) -> None:
        speed = self._speed + direction * _SPEED_INCREMENT
        self._speed = min(max(speed, _MIN_SPEED), _MAX_SPEED)

    def _advance_playback(self, elapsed_ms: int) -> None:
        if not self._playing:
            return
        # Keep fractions of a step across renders using integer milliseconds.
        steps, self._step_progress = divmod(
            self._step_progress + elapsed_ms * self._speed, _MILLISECONDS_PER_SECOND
        )
        self._frame_index = min(self._frame_index + steps, self._last_frame)
        if self._frame_index == self._last_frame:
            self._pause()

    def _toggle_trails(self) -> None:
        self._show_trails = not self._show_trails

    def _recent_frames(self) -> tuple[tuple[AgentState, ...], ...]:
        start = max(0, self._frame_index - _TRAIL_STEPS)
        return self._trajectory.frames[start : self._frame_index + 1]

    def _hud_lines(self) -> tuple[tuple[str, tuple[int, int, int]], ...]:
        prey = [agent for agent in self._frame if agent.role is AgentRole.PREY]
        predators = len(self._frame) - len(prey)
        active_prey = sum(agent.active for agent in prey)
        status = "Playing" if self._playing else "Paused"
        trails = "on" if self._show_trails else "off"
        return (
            (f"Step {self._frame_index} / {self._last_frame}", _TEXT),
            (f"{status}  |  {self._speed} steps/s", _TEXT),
            ("", _TEXT),
            (f"Predators  {predators}", _PREDATOR),
            (f"Active prey  {active_prey} / {len(prey)}", _PREY),
            (f"Captured prey  {len(prey) - active_prey}", _CAPTURED),
            ("", _TEXT),
            ("Final episode fitness", _TEXT),
            (f"Predator  {self._predator_fitness:.3f}", _PREDATOR),
            (f"Collective prey  {self._prey_fitness:.3f}", _PREY),
            ("", _TEXT),
            ("Space   Play / pause", _TEXT),
            ("Left / Right   Step backward / forward", _TEXT),
            ("R   Restart", _TEXT),
            ("Up / Down   Change speed", _TEXT),
            (f"T   Toggle recent paths ({trails})", _TEXT),
            ("Esc   Close", _TEXT),
        )

    def _render(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        from pygame import draw

        left, top, side = viewport = _arena_viewport(screen.get_size())
        arena_config = self._trajectory.arena_config
        arena_side = arena_config.arena_side
        radius = max(1, round(arena_config.agent_radius / arena_side * side))
        bounds = (left, top, side, side)
        screen.fill(_BACKGROUND)
        draw.rect(screen, _ARENA, bounds)
        draw.rect(screen, _BORDER, bounds, width=1)

        if self._trajectory.obstacles:
            obstacle_radius = max(
                1, round(arena_config.obstacle_radius / arena_side * side)
            )
            for center in self._trajectory.obstacles:
                draw.circle(
                    screen,
                    _OBSTACLE,
                    _screen_position(center, arena_side, viewport),
                    obstacle_radius,
                )

        if self._show_trails:
            # Complete frames keep the same identifier order, including captures.
            for history in zip(*self._recent_frames(), strict=True):
                if len(history) > 1:
                    points = [
                        _screen_position(agent.position, arena_side, viewport)
                        for agent in history
                    ]
                    draw.lines(screen, _agent_color(history[-1]), False, points)

        # Draw captured outlines last so overlapping predators and captures show.
        for agent in sorted(self._frame, key=lambda agent: not agent.active):
            draw.circle(
                screen,
                _agent_color(agent),
                _screen_position(agent.position, arena_side, viewport),
                radius,
                width=0 if agent.active else min(2, radius),
            )

        hud_x = left + side + _MARGIN
        for row, (label, color) in enumerate(self._hud_lines()):
            if label:
                screen.blit(font.render(label, True, color), (hud_x, top + row * 26))

    def run(self) -> None:
        try:
            import pygame
        except ModuleNotFoundError as error:
            if error.name != "pygame":
                raise
            raise ModuleNotFoundError(
                "Pygame is required for replay. Install the visualization extra "
                "with 'uv sync --locked --extra visualization'.",
                name="pygame",
            ) from error

        try:
            pygame.display.init()
            pygame.font.init()
            screen = pygame.display.set_mode(_WINDOW_SIZE)
            pygame.display.set_caption("Asymmetric Predator–Prey Replay")
            font = pygame.font.Font(None, 24)
            clock = pygame.time.Clock()
            controls = {
                pygame.K_SPACE: self._toggle_playback,
                pygame.K_RIGHT: partial(self._step_frame, 1),
                pygame.K_LEFT: partial(self._step_frame, -1),
                pygame.K_r: partial(self._seek, 0),
                pygame.K_UP: partial(self._adjust_speed, 1),
                pygame.K_DOWN: partial(self._adjust_speed, -1),
                pygame.K_t: self._toggle_trails,
            }

            while True:
                self._advance_playback(clock.tick(_MAX_FPS))
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            return
                        action = controls.get(event.key)
                        if action is not None:
                            action()
                self._render(screen, font)
                pygame.display.flip()
        finally:
            pygame.font.quit()
            pygame.display.quit()


def play_replay(trajectory: EpisodeTrajectory) -> None:
    """Open a replay window and block until it is closed."""
    ReplayViewer(trajectory).run()

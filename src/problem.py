"""Formal AI search problem formulation for single-student evacuation."""

from __future__ import annotations

from src.config import DIRECTIONS
from src.environment import BuildingEnvironment, Position


class EvacuationProblem:
    """Formal search problem for navigating a student from a start cell to any exit.

    Formal Components:
        1. State Space: (row, col) grid cell coordinates of a student.
        2. Initial State: Starting (row, col) position of the student or group.
        3. Actions & Transition Model: Deterministic orthogonal moves
           (UP, DOWN, LEFT, RIGHT) into passable cells.
        4. Goal Test: Returns True when the state is an exit cell (E).
        5. Path Cost: Sum of step costs along a path (3 for danger cells
           orthogonally adjacent to fire, 1 for normal cells and exits).
    """

    def __init__(
        self,
        env: BuildingEnvironment,
        initial_state: Position,
        fires: set[Position] | None = None,
    ) -> None:
        """Initialize an evacuation search problem.

        Args:
            env: The building environment instance.
            initial_state: Starting (row, col) grid position.
            fires: Optional fire-cell snapshot to use instead of env.fires.
        """
        self.env: BuildingEnvironment = env
        self.initial_state: Position = initial_state
        self.fires: set[Position] = set(env.fires if fires is None else fires)
        self._direction_map: dict[str, tuple[int, int]] = {
            name: (dr, dc) for name, dr, dc in DIRECTIONS
        }

    def actions(self, state: Position) -> list[tuple[str, Position]]:
        """Return valid (action_name, next_state) pairs in deterministic DIRECTIONS order."""
        r, c = state
        valid_actions: list[tuple[str, Position]] = []
        for action_name, dr, dc in DIRECTIONS:
            next_state = (r + dr, c + dc)
            if self.env.is_passable(next_state, self.fires):
                valid_actions.append((action_name, next_state))
        return valid_actions

    def result(self, state: Position, action: str) -> Position:
        """Return the resulting state after applying an orthogonal action."""
        if action not in self._direction_map:
            raise ValueError(f"Unknown action: {action!r}")

        dr, dc = self._direction_map[action]
        next_state = (state[0] + dr, state[1] + dc)
        if not self.env.is_passable(next_state, self.fires):
            raise ValueError(
                f"Action {action!r} from {state} leads to impassable cell {next_state}."
            )
        return next_state

    def is_goal(self, state: Position) -> bool:
        """Return True if the given state is an exit cell."""
        return self.env.is_exit(state)

    def step_cost(self, state: Position, action: str, next_state: Position) -> int:
        """Return the cost of moving from state to next_state via action."""
        del state, action  # Cost depends only on hazard adjacency of the entered cell.
        return self.env.get_step_cost(next_state, self.fires)

    def path_cost(self, path: list[Position]) -> int:
        """Return the total cost of traversing a sequence of states (0 if len <= 1)."""
        if len(path) <= 1:
            return 0
        return sum(self.env.get_step_cost(pos, self.fires) for pos in path[1:])

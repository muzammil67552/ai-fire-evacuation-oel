"""Environment model for the 10x15 university ground-floor fire evacuation grid."""

from __future__ import annotations

import random
from typing import Any

from src.config import (
    DANGER_MOVE_COST,
    DIRECTIONS,
    EXIT,
    FIRE,
    FIRE_SPREAD_INTERVAL,
    NORMAL_MOVE_COST,
    RAW_MAP,
    WALL,
)

Position = tuple[int, int]


class BuildingEnvironment:
    """Represents the building grid, exits, walls, fire locations, and student groups."""

    def __init__(self, map_lines: list[str] | None = None) -> None:
        """Initialize the building environment from a raw ASCII map.

        Args:
            map_lines: Optional list of equal-length map strings. Defaults to RAW_MAP.
        """
        lines = list(map_lines) if map_lines is not None else list(RAW_MAP)
        if not lines:
            raise ValueError("Map lines cannot be empty.")

        self._map_lines: list[str] = lines
        self.rows: int = len(lines)
        self.cols: int = len(lines[0])

        self.walls: set[Position] = set()
        exits_found: list[Position] = []
        initial_fires_found: set[Position] = set()
        groups_found: list[tuple[Position, int]] = []

        for r, line in enumerate(lines):
            if len(line) != self.cols:
                raise ValueError(
                    f"Inconsistent row length at row {r}: expected {self.cols}, got {len(line)}."
                )
            for c, ch in enumerate(line):
                pos = (r, c)
                if ch == WALL:
                    self.walls.add(pos)
                elif ch == EXIT:
                    exits_found.append(pos)
                elif ch == FIRE:
                    initial_fires_found.add(pos)
                elif ch.isdigit() and int(ch) > 0:
                    groups_found.append((pos, int(ch)))

        exits_found.sort()
        self.exits: list[Position] = exits_found
        self.exit_set: set[Position] = set(exits_found)

        self.initial_fires: frozenset[Position] = frozenset(initial_fires_found)
        self.fires: set[Position] = set(initial_fires_found)

        groups_found.sort(key=lambda item: item[0])
        self.student_groups: list[dict[str, Any]] = [
            {
                "group_id": f"G{idx}",
                "start": pos,
                "count": count,
            }
            for idx, (pos, count) in enumerate(groups_found, start=1)
        ]

    @property
    def total_students(self) -> int:
        """Return the total number of trapped students across all groups."""
        return sum(int(group["count"]) for group in self.student_groups)

    def clone(self) -> BuildingEnvironment:
        """Return an independent copy of the building environment."""
        cloned = BuildingEnvironment(self._map_lines)
        cloned.fires = set(self.fires)
        return cloned

    def reset_fires(self) -> None:
        """Reset active fire positions back to the initial fire state."""
        self.fires = set(self.initial_fires)

    def in_bounds(self, pos: Position) -> bool:
        """Return True if pos lies within the grid boundaries."""
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_exit(self, pos: Position) -> bool:
        """Return True if pos is an exit cell."""
        return pos in self.exit_set

    def is_passable(
        self,
        pos: Position,
        fires: set[Position] | frozenset[Position] | None = None,
    ) -> bool:
        """Return True if pos is in bounds, not a wall, and not on fire."""
        active_fires = self.fires if fires is None else fires
        return self.in_bounds(pos) and pos not in self.walls and pos not in active_fires

    def is_danger_cell(
        self,
        pos: Position,
        fires: set[Position] | frozenset[Position] | None = None,
    ) -> bool:
        """Return True if pos is a passable non-exit cell orthogonally adjacent to fire."""
        active_fires = self.fires if fires is None else fires
        if not self.is_passable(pos, active_fires) or self.is_exit(pos):
            return False

        r, c = pos
        for _, dr, dc in DIRECTIONS:
            neighbor = (r + dr, c + dc)
            if neighbor in active_fires:
                return True
        return False

    def get_danger_cells(
        self,
        fires: set[Position] | frozenset[Position] | None = None,
    ) -> set[Position]:
        """Return the set of all currently dangerous passable non-exit cells."""
        active_fires = self.fires if fires is None else fires
        danger: set[Position] = set()
        for r in range(self.rows):
            for c in range(self.cols):
                pos = (r, c)
                if self.is_danger_cell(pos, active_fires):
                    danger.add(pos)
        return danger

    def get_step_cost(
        self,
        next_pos: Position,
        fires: set[Position] | frozenset[Position] | None = None,
    ) -> int:
        """Return movement cost for entering next_pos (3 if danger cell, else 1)."""
        if self.is_danger_cell(next_pos, fires):
            return DANGER_MOVE_COST
        return NORMAL_MOVE_COST

    def spread_fire_once(
        self,
        fires: set[Position] | frozenset[Position] | None = None,
    ) -> set[Position]:
        """Return a new fire set expanded orthogonally to adjacent passable non-exit cells."""
        current_fires = set(self.fires if fires is None else fires)
        new_fires = set(current_fires)

        for r, c in current_fires:
            for _, dr, dc in DIRECTIONS:
                neighbor = (r + dr, c + dc)
                if self.is_passable(neighbor, current_fires) and not self.is_exit(neighbor):
                    new_fires.add(neighbor)

        return new_fires

    def generate_random_fires(
        self,
        count: int = 3,
        rng: random.Random | None = None,
    ) -> set[Position]:
        """Pick random passable floor cells excluding walls, exits, and student starts."""
        student_starts = {group["start"] for group in self.student_groups}
        candidates = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.walls
            and (r, c) not in self.exit_set
            and (r, c) not in student_starts
        ]
        if not candidates or count <= 0:
            return set()
        generator = rng if rng is not None else random.Random()
        return set(generator.sample(candidates, min(count, len(candidates))))

    def spread_fire_stochastic(
        self,
        fires: set[Position] | frozenset[Position] | None = None,
        spread_prob: float = 0.55,
        min_new_cells: int = 2,
        rng: random.Random | None = None,
    ) -> set[Position]:
        """Expand fire probabilistically to adjacent passable non-exit cells."""
        current_fires = set(self.fires if fires is None else fires)
        candidates_set: set[Position] = set()

        for r, c in current_fires:
            for _, dr, dc in DIRECTIONS:
                neighbor = (r + dr, c + dc)
                if self.is_passable(neighbor, current_fires) and not self.is_exit(neighbor):
                    candidates_set.add(neighbor)

        candidates = sorted(candidates_set)
        if not candidates:
            return current_fires

        generator = rng if rng is not None else random.Random()
        ignited = {cell for cell in candidates if generator.random() < spread_prob}

        target_min = min(min_new_cells, len(candidates))
        if len(ignited) < target_min:
            remaining = [cell for cell in candidates if cell not in ignited]
            ignited.update(generator.sample(remaining, target_min - len(ignited)))

        return current_fires | ignited

    def get_fires_at_time(self, time_step: int) -> set[Position]:
        """Compute the active fire set at a given non-negative discrete time step."""
        if time_step < 0:
            raise ValueError("time_step must be non-negative.")

        spreads = time_step // FIRE_SPREAD_INTERVAL
        active_fires: set[Position] = set(self.initial_fires)
        for _ in range(spreads):
            active_fires = self.spread_fire_once(active_fires)
        return active_fires

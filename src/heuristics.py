"""Admissible heuristic functions for building fire evacuation search."""

from __future__ import annotations

import math
from typing import Callable, Iterable

from src.environment import Position

HeuristicFn = Callable[[Position, Iterable[Position]], float]


def zero_heuristic(state: Position, exits: Iterable[Position]) -> float:
    """Return 0.0 for all states (baseline heuristic equivalent to Uniform Cost Search)."""
    del state, exits
    return 0.0


def manhattan_heuristic(state: Position, exits: Iterable[Position]) -> float:
    """Return the minimum Manhattan distance from state to any exit cell.

    Admissibility & Consistency:
        - Students move orthogonally (no diagonals), so reaching an exit at
          (er, ec) from (r, c) requires at least |r - er| + |c - ec| steps.
        - Every step costs at least 1 (NORMAL_MOVE_COST = 1, while danger cells
          cost 3 >= 1). Therefore, h_manhattan(n) <= h*(n) never overestimates
          the true minimum remaining cost (admissible).
        - For any orthogonal step n -> n', Manhattan distance changes by at
          most 1, and step cost is at least 1, so h(n) <= cost(n, n') + h(n')
          (consistent).
    """
    r, c = state
    return float(
        min((abs(r - er) + abs(c - ec) for er, ec in exits), default=0)
    )


def euclidean_heuristic(state: Position, exits: Iterable[Position]) -> float:
    """Return the minimum Euclidean distance from state to any exit cell.

    Admissibility:
        - Straight-line distance never exceeds orthogonal grid distance
          (euclidean <= manhattan <= h*(n)), and every step costs at least 1,
          so Euclidean distance is admissible for comparative evaluation against
          Manhattan distance.
    """
    r, c = state
    return min(
        (math.hypot(r - er, c - ec) for er, ec in exits),
        default=0.0,
    )


HEURISTICS: dict[str, HeuristicFn] = {
    "zero": zero_heuristic,
    "manhattan": manhattan_heuristic,
    "euclidean": euclidean_heuristic,
}


def get_heuristic(name: str) -> HeuristicFn:
    """Look up a registered heuristic function by name."""
    key = name.strip().lower()
    if key not in HEURISTICS:
        available = ", ".join(sorted(HEURISTICS))
        raise ValueError(f"Unknown heuristic {name!r}. Available: {available}")
    return HEURISTICS[key]

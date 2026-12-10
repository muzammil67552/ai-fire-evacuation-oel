"""Core graph-search algorithms (BFS, UCS, A*) for single-student evacuation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import itertools
import time

from src.environment import Position
from src.heuristics import HeuristicFn, get_heuristic, zero_heuristic
from src.problem import EvacuationProblem


@dataclass
class SearchResult:
    """Structured outcome and performance metrics from a single search run."""

    algorithm: str
    found: bool
    path: list[Position]
    actions: list[str]
    steps: int
    path_cost: int
    danger_cells_entered: int
    exit_reached: Position | None
    nodes_expanded: int
    execution_time_ms: float


def _reconstruct_path(
    parent: dict[Position, tuple[Position, str]],
    initial_state: Position,
    goal_state: Position,
) -> tuple[list[Position], list[str]]:
    """Reconstruct ordered state path and action sequence from parent pointers."""
    path: list[Position] = [goal_state]
    actions: list[str] = []
    current = goal_state

    while current != initial_state:
        prev_state, action = parent[current]
        path.append(prev_state)
        actions.append(action)
        current = prev_state

    path.reverse()
    actions.reverse()
    return path, actions


def _reconstruct_result(
    algorithm: str,
    problem: EvacuationProblem,
    path: list[Position],
    actions: list[str],
    nodes_expanded: int,
    start_time: float,
    found: bool = True,
) -> SearchResult:
    """Build a uniform SearchResult object from a search outcome."""
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    if not found or not path:
        return SearchResult(
            algorithm=algorithm,
            found=False,
            path=[],
            actions=[],
            steps=0,
            path_cost=0,
            danger_cells_entered=0,
            exit_reached=None,
            nodes_expanded=nodes_expanded,
            execution_time_ms=elapsed_ms,
        )

    danger_entered = sum(
        1
        for cell in path[1:]
        if problem.env.is_danger_cell(cell, problem.fires)
    )
    return SearchResult(
        algorithm=algorithm,
        found=True,
        path=path,
        actions=actions,
        steps=max(0, len(path) - 1),
        path_cost=problem.path_cost(path),
        danger_cells_entered=danger_entered,
        exit_reached=path[-1],
        nodes_expanded=nodes_expanded,
        execution_time_ms=elapsed_ms,
    )


def bfs(problem: EvacuationProblem) -> SearchResult:
    """Run Breadth-First Search optimizing unweighted step count."""
    start_time = time.perf_counter()
    start = problem.initial_state

    if problem.is_goal(start):
        return _reconstruct_result("BFS", problem, [start], [], 0, start_time)

    frontier: deque[Position] = deque([start])
    visited: set[Position] = {start}
    parent: dict[Position, tuple[Position, str]] = {}
    nodes_expanded = 0

    while frontier:
        state = frontier.popleft()
        if problem.is_goal(state):
            path, actions = _reconstruct_path(parent, start, state)
            return _reconstruct_result(
                "BFS", problem, path, actions, nodes_expanded, start_time
            )

        nodes_expanded += 1
        for action, next_state in problem.actions(state):
            if next_state not in visited:
                visited.add(next_state)
                parent[next_state] = (state, action)
                frontier.append(next_state)

    return _reconstruct_result(
        "BFS", problem, [], [], nodes_expanded, start_time, found=False
    )


def _best_first_search(
    problem: EvacuationProblem,
    algorithm_label: str,
    heuristic_fn: HeuristicFn,
) -> SearchResult:
    """Run priority-queue graph search ordered by f(n) = g(n) + h(n)."""
    start_time = time.perf_counter()
    start = problem.initial_state

    if problem.is_goal(start):
        return _reconstruct_result(
            algorithm_label, problem, [start], [], 0, start_time
        )

    tie_breaker = itertools.count()
    exits = problem.env.exits
    start_h = heuristic_fn(start, exits)

    frontier: list[tuple[float, int, int, Position]] = [
        (start_h, 0, next(tie_breaker), start)
    ]
    best_g: dict[Position, int] = {start: 0}
    closed: set[Position] = set()
    parent: dict[Position, tuple[Position, str]] = {}
    nodes_expanded = 0

    while frontier:
        _, g_cost, _, state = heapq.heappop(frontier)
        if state in closed:
            continue

        if problem.is_goal(state):
            path, actions = _reconstruct_path(parent, start, state)
            return _reconstruct_result(
                algorithm_label, problem, path, actions, nodes_expanded, start_time
            )

        closed.add(state)
        nodes_expanded += 1

        for action, next_state in problem.actions(state):
            if next_state in closed:
                continue
            new_g = g_cost + problem.step_cost(state, action, next_state)
            if new_g < best_g.get(next_state, float("inf")):
                best_g[next_state] = new_g
                parent[next_state] = (state, action)
                f_cost = new_g + heuristic_fn(next_state, exits)
                heapq.heappush(
                    frontier, (f_cost, new_g, next(tie_breaker), next_state)
                )

    return _reconstruct_result(
        algorithm_label, problem, [], [], nodes_expanded, start_time, found=False
    )


def ucs(problem: EvacuationProblem) -> SearchResult:
    """Run Uniform Cost Search minimizing total path cost."""
    return _best_first_search(problem, "UCS", zero_heuristic)


def astar(
    problem: EvacuationProblem,
    heuristic_name: str = "manhattan",
) -> SearchResult:
    """Run A* Search minimizing f(n) = g(n) + h(n) with the named heuristic."""
    key = heuristic_name.strip().lower()
    heuristic_fn = get_heuristic(key)
    label_map = {
        "manhattan": "A* (Manhattan)",
        "euclidean": "A* (Euclidean)",
        "zero": "A* (Zero)",
    }
    label = label_map.get(key, f"A* ({key.capitalize()})")
    return _best_first_search(problem, label, heuristic_fn)


def run_search(
    problem: EvacuationProblem,
    method: str = "astar_manhattan",
) -> SearchResult:
    """Dispatch a search run by method key ('bfs', 'ucs', 'astar_manhattan', 'astar_euclidean')."""
    key = method.strip().lower()
    if key == "bfs":
        return bfs(problem)
    if key == "ucs":
        return ucs(problem)
    if key == "astar_manhattan":
        return astar(problem, heuristic_name="manhattan")
    if key == "astar_euclidean":
        return astar(problem, heuristic_name="euclidean")

    raise ValueError(
        f"Unknown search method {method!r}. "
        "Supported methods: 'bfs', 'ucs', 'astar_manhattan', 'astar_euclidean'."
    )

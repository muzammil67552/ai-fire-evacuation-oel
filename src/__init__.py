"""Core package for the AI-Based Building Fire Evacuation Planner."""

from __future__ import annotations

import importlib
from typing import Any

from src.algorithms import SearchResult, astar, bfs, run_search, ucs
from src.config import RAW_MAP
from src.environment import BuildingEnvironment
from src.heuristics import euclidean_heuristic, manhattan_heuristic
from src.planner import (
    EvacuationPlanner,
    EvacuationSummary,
    GroupPlanResult,
    TimeStepSnapshot,
)
from src.problem import EvacuationProblem

_VISUALIZER_EXPORTS: set[str] = {
    "render_ascii_group_path",
    "render_ascii_combined_paths",
    "format_group_table",
    "format_comparison_table",
    "export_benchmarks_csv",
    "plot_initial_floor_map",
    "plot_escape_paths_map",
    "plot_algorithm_comparison",
    "plot_spreading_fire_timeline",
    "plot_stress_replan_comparison",
}

__all__ = [
    "RAW_MAP",
    "BuildingEnvironment",
    "EvacuationProblem",
    "SearchResult",
    "bfs",
    "ucs",
    "astar",
    "run_search",
    "manhattan_heuristic",
    "euclidean_heuristic",
    "GroupPlanResult",
    "TimeStepSnapshot",
    "EvacuationSummary",
    "EvacuationPlanner",
    "render_ascii_group_path",
    "render_ascii_combined_paths",
    "format_group_table",
    "format_comparison_table",
    "export_benchmarks_csv",
    "plot_initial_floor_map",
    "plot_escape_paths_map",
    "plot_algorithm_comparison",
    "plot_spreading_fire_timeline",
    "plot_stress_replan_comparison",
]


def __getattr__(name: str) -> Any:
    """Lazily import visualization helpers so lightweight GUI builds avoid matplotlib."""
    if name in _VISUALIZER_EXPORTS:
        visualizer = importlib.import_module("src.visualizer")
        return getattr(visualizer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

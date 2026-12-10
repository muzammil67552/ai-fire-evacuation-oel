"""CLI entry point for the AI-Based Building Fire Evacuation Planner."""

from __future__ import annotations

from src.environment import BuildingEnvironment
from src.planner import EvacuationPlanner
from src.visualizer import (
    export_benchmarks_csv,
    format_comparison_table,
    format_group_table,
    plot_algorithm_comparison,
    plot_escape_paths_map,
    plot_initial_floor_map,
    plot_spreading_fire_timeline,
    plot_stress_replan_comparison,
    render_ascii_combined_paths,
    render_ascii_group_path,
)

STRESS_CORRIDOR_MAP: list[str] = [
    "###############",
    "#.............#",
    "#.###########.#",
    "#.............#",
    "#...FFF.......#",
    "#.5........E..#",
    "#.............#",
    "#.............#",
    "#.............#",
    "###############",
]


def _print_problem_formulation(env: BuildingEnvironment) -> None:
    """Print the formal AI search problem formulation summary."""
    print("=" * 80)
    print("AI-BASED BUILDING FIRE EVACUATION PLANNER (LAB SESSION 06 — OEL)")
    print("=" * 80)
    print("Formal AI Search Problem Formulation:")
    print(f"  1. State Space     : (row, col) on {env.rows}x{env.cols} grid")
    print(f"  2. Initial State   : 5 student groups totaling {env.total_students} students")
    print("  3. Actions & Model : Orthogonal moves (UP, DOWN, LEFT, RIGHT) into passable cells")
    print(f"  4. Goal Test       : Reach any Exit cell E {env.exits}")
    print("  5. Path Cost       : 1 per normal/exit cell; 3 per danger cell adjacent to Fire (F)")
    print("  6. Open-Ended Ext. : Spreading Fire every 3 steps (t = 3, 6, 9, ...) + Re-Planning")
    print("=" * 80)


def main() -> None:
    """Execute full static benchmark, spreading-fire simulation, stress test, and exports."""
    env = BuildingEnvironment()
    planner = EvacuationPlanner(env)

    _print_problem_formulation(env)

    # 1. Static Search Benchmark on Official OEL.pdf Map
    static_summaries = planner.compare_static_methods()
    astar_summary = next(
        s for s in static_summaries if s.algorithm == "A* (Manhattan)"
    )

    print("\n--- OFFICIAL OEL.PDF MAP: A* (MANHATTAN) INDIVIDUAL GROUP PATHS ---")
    for group_res in astar_summary.group_results:
        print()
        print(render_ascii_group_path(env, group_res))

    print("\n--- OFFICIAL OEL.PDF MAP: COMBINED ESCAPE OVERVIEW ---")
    print(render_ascii_combined_paths(env, astar_summary))

    print("\n--- PER-GROUP EVACUATION BREAKDOWN (A* MANHATTAN, 15 STUDENTS) ---")
    print(format_group_table(astar_summary))

    print()
    print(
        format_comparison_table(
            static_summaries,
            title="PRIMARY RESULTS — STATIC ALGORITHM COMPARISON (OFFICIAL OEL.PDF MAP)",
        )
    )

    # 2. Open-Ended Extension: Spreading Fire Simulation on Official OEL.pdf Map
    spreading_methods = ["bfs", "ucs", "astar_manhattan", "astar_euclidean"]
    spreading_summaries = [
        planner.plan_spreading_fire(method=m) for m in spreading_methods
    ]
    spreading_astar = next(
        s for s in spreading_summaries if s.algorithm == "A* (Manhattan)"
    )

    print("\n--- SPREADING-FIRE SIMULATION LOG (A* MANHATTAN, OFFICIAL MAP) ---")
    for snap in spreading_astar.timeline:
        spread_note = " [FIRE SPREAD]" if snap.fire_spread_occurred else ""
        replan_note = (
            f" | Replanned: {', '.join(snap.replanned_groups)}"
            if snap.replanned_groups
            else ""
        )
        print(
            f"  t={snap.time_step:02d}{spread_note}: "
            f"Fires={len(snap.fires):2d}, Danger={len(snap.danger_cells):2d}, "
            f"EscapedGroups={sorted(snap.escaped_groups)}{replan_note}"
        )

    print()
    print(
        format_comparison_table(
            spreading_summaries,
            title="OPEN-ENDED EXTENSION — SPREADING FIRE COMPARISON (OFFICIAL OEL.PDF MAP)",
        )
    )

    # 3. Supplementary Fire-Corridor Stress & Dynamic Re-Planning Verification
    stress_env = BuildingEnvironment(map_lines=STRESS_CORRIDOR_MAP)
    stress_planner = EvacuationPlanner(stress_env)
    stress_static = stress_planner.compare_static_methods()
    stress_spreading_astar = stress_planner.plan_spreading_fire(method="astar_manhattan")

    print()
    print(
        format_comparison_table(
            [*stress_static, stress_spreading_astar],
            title="SUPPLEMENTARY VERIFICATION — FIRE-CORRIDOR STRESS & DYNAMIC RE-PLANNING",
        )
    )

    # 4. Export CSV Logs
    all_summaries = [*static_summaries, *spreading_summaries, *stress_static, stress_spreading_astar]
    scenario_map: dict[int, str] = {}
    idx = 0
    for _ in static_summaries:
        scenario_map[idx] = "Official_OEL_Static"
        idx += 1
    for _ in spreading_summaries:
        scenario_map[idx] = "Official_OEL_SpreadingFire"
        idx += 1
    for _ in stress_static:
        scenario_map[idx] = "Stress_Corridor_Static"
        idx += 1
    scenario_map[idx] = "Stress_Corridor_SpreadingFire"

    csv_path = export_benchmarks_csv(all_summaries, scenario_label_map=scenario_map)

    # 5. Generate Publication-Quality Matplotlib Figures
    stress_bfs = next(s for s in stress_static if s.algorithm == "BFS")
    stress_astar = next(s for s in stress_static if s.algorithm == "A* (Manhattan)")

    fig_paths = [
        plot_initial_floor_map(env),
        plot_escape_paths_map(env, astar_summary),
        plot_algorithm_comparison(static_summaries, stress_summaries=stress_static),
        plot_spreading_fire_timeline(env, spreading_astar),
        plot_stress_replan_comparison(
            stress_env, stress_bfs, stress_astar, stress_spreading_astar
        ),
    ]

    print("\n--- EXPORTED ARTIFACTS ---")
    print(f"  CSV Summary   : {csv_path}")
    print("  CSV Per-Group : outputs/logs/per_group_results.csv")
    for p in fig_paths:
        print(f"  Figure Saved  : {p}")


if __name__ == "__main__":
    main()

"""Console ASCII renderers, CSV benchmark exporters, and Matplotlib visualizations."""

from __future__ import annotations

import csv
import os
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch, Rectangle

from src.environment import BuildingEnvironment, Position
from src.planner import EvacuationSummary, GroupPlanResult, TimeStepSnapshot

_ARROW_MAP: dict[tuple[int, int], str] = {
    (-1, 0): "^",
    (1, 0): "v",
    (0, -1): "<",
    (0, 1): ">",
}

_GROUP_COLORS: list[str] = [
    "#1d4ed8",  # Blue
    "#7c3aed",  # Violet
    "#0f766e",  # Teal
    "#db2777",  # Pink
    "#0284c7",  # Sky
]


def _ensure_parent_dir(file_path: str) -> None:
    """Create parent directories for file_path if they do not exist."""
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def render_ascii_group_path(
    env: BuildingEnvironment,
    group_result: GroupPlanResult,
    fires: set[Position] | None = None,
) -> str:
    """Render a 10x15 ASCII map showing a single group's escape path and hazards."""
    active_fires = set(env.initial_fires) if fires is None else set(fires)
    danger_cells = env.get_danger_cells(active_fires)

    grid: list[list[str]] = [["." for _ in range(env.cols)] for _ in range(env.rows)]
    for r, c in env.walls:
        grid[r][c] = "#"
    for r, c in danger_cells:
        grid[r][c] = "!"
    for r, c in active_fires:
        grid[r][c] = "F"
    for r, c in env.exits:
        grid[r][c] = "E"

    path = group_result.path
    for idx in range(len(path) - 1):
        r, c = path[idx]
        nr, nc = path[idx + 1]
        if idx == 0 and not env.is_exit((r, c)):
            grid[r][c] = "S"
        elif not env.is_exit((r, c)):
            grid[r][c] = _ARROW_MAP.get((nr - r, nc - c), "*")

    if not path:
        sr, sc = group_result.start
        grid[sr][sc] = "S"

    col_header = "    " + " ".join(f"{c:2d}" for c in range(env.cols))
    lines = [
        f"[{group_result.group_id}] Start={group_result.start} | "
        f"Students={group_result.student_count} | "
        f"Exit={group_result.exit_reached} | "
        f"Steps={group_result.escape_time} | "
        f"UnitCost={group_result.unit_path_cost}",
        col_header,
    ]
    for r in range(env.rows):
        row_str = " ".join(f" {grid[r][c]}" for c in range(env.cols))
        lines.append(f"r{r:02d} {row_str}")
    return "\n".join(lines)


def render_ascii_combined_paths(
    env: BuildingEnvironment,
    summary: EvacuationSummary,
) -> str:
    """Render a combined 10x15 ASCII overview map of all group escape trajectories."""
    active_fires = set(env.initial_fires)
    danger_cells = env.get_danger_cells(active_fires)

    grid: list[list[str]] = [["." for _ in range(env.cols)] for _ in range(env.rows)]
    for r, c in env.walls:
        grid[r][c] = "#"
    for r, c in danger_cells:
        grid[r][c] = "!"
    for r, c in active_fires:
        grid[r][c] = "F"

    for group_res in summary.group_results:
        for pos in group_res.path[1:-1]:
            r, c = pos
            if not env.is_exit(pos) and pos not in active_fires:
                grid[r][c] = "*"

    for group_res in summary.group_results:
        sr, sc = group_res.start
        grid[sr][sc] = str(group_res.student_count)

    for r, c in env.exits:
        grid[r][c] = "E"

    col_header = "    " + " ".join(f"{c:2d}" for c in range(env.cols))
    lines = [
        f"Combined Escape Paths ({summary.algorithm} | Mode: {summary.mode})",
        col_header,
    ]
    for r in range(env.rows):
        row_str = " ".join(f" {grid[r][c]}" for c in range(env.cols))
        lines.append(f"r{r:02d} {row_str}")
    lines.append(
        "Legend: #=Wall  .=Free  F=Fire  !=Danger(cost=3)  E=Exit  1-5=Students  *=Path"
    )
    return "\n".join(lines)


def _format_ascii_table(headers: list[str], rows: list[list[str]]) -> str:
    """Format a clean fixed-width ASCII table."""
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, val in enumerate(row):
            widths[idx] = max(widths[idx], len(val))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    body_lines = [
        "| " + " | ".join(val.ljust(widths[i]) for i, val in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([sep, header_line, sep, *body_lines, sep])


def format_group_table(summary: EvacuationSummary) -> str:
    """Format per-group evacuation metrics into a readable ASCII table."""
    headers = [
        "Group",
        "Start",
        "Students",
        "Exit",
        "Steps (Time)",
        "Unit Cost",
        "Weighted Cost",
        "Danger Entries",
        "Nodes Expanded",
        "Replans",
        "Path",
    ]
    rows: list[list[str]] = []
    for g in summary.group_results:
        path_preview = " -> ".join(f"({r},{c})" for r, c in g.path) if g.path else "TRAPPED"
        rows.append(
            [
                g.group_id,
                str(g.start),
                str(g.student_count),
                str(g.exit_reached) if g.exit_reached else "NONE",
                str(g.escape_time),
                str(g.unit_path_cost),
                str(g.weighted_group_cost),
                str(g.danger_cells_entered),
                str(g.nodes_expanded),
                str(g.replan_count),
                path_preview,
            ]
        )
    return _format_ascii_table(headers, rows)


def format_comparison_table(
    summaries: list[EvacuationSummary],
    title: str = "Algorithm Comparison",
) -> str:
    """Format a side-by-side comparison table across EvacuationSummary runs."""
    student_counts = {s.total_students for s in summaries}
    cost_header = (
        f"Total Cost ({next(iter(student_counts))} Students)"
        if len(student_counts) == 1
        else "Total Cost (Weighted)"
    )
    headers = [
        "Mode",
        "Algorithm",
        "Escaped",
        cost_header,
        "Unweighted Cost",
        "Last Escape Time",
        "Danger Entries",
        "Nodes Expanded",
        "Replans",
        "Exec Time (ms)",
    ]
    rows: list[list[str]] = []
    for s in summaries:
        rows.append(
            [
                s.mode,
                s.algorithm,
                f"{s.students_escaped}/{s.total_students}",
                str(s.total_evacuation_cost),
                str(s.unweighted_sum_path_cost),
                str(s.last_escape_time),
                str(s.total_danger_entries_weighted),
                str(s.total_nodes_expanded),
                str(s.total_replans),
                f"{s.total_execution_time_ms:.3f}",
            ]
        )
    return f"{title}\n{_format_ascii_table(headers, rows)}"


def export_benchmarks_csv(
    summaries: list[EvacuationSummary],
    scenario_label_map: dict[int, str] | None = None,
    output_path: str = "outputs/logs/benchmark_results.csv",
) -> str:
    """Export summary benchmarks and per-group route details to CSV files."""
    _ensure_parent_dir(output_path)

    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scenario",
                "mode",
                "algorithm",
                "total_students",
                "students_escaped",
                "students_trapped",
                "total_evacuation_cost",
                "unweighted_sum_path_cost",
                "last_escape_time",
                "total_danger_entries_weighted",
                "total_nodes_expanded",
                "total_replans",
                "total_execution_time_ms",
            ]
        )
        for idx, s in enumerate(summaries):
            scenario = (
                scenario_label_map.get(idx, f"Scenario_{idx + 1}")
                if scenario_label_map is not None
                else "Primary_OEL_Map"
            )
            writer.writerow(
                [
                    scenario,
                    s.mode,
                    s.algorithm,
                    s.total_students,
                    s.students_escaped,
                    s.students_trapped,
                    s.total_evacuation_cost,
                    s.unweighted_sum_path_cost,
                    s.last_escape_time,
                    s.total_danger_entries_weighted,
                    s.total_nodes_expanded,
                    s.total_replans,
                    f"{s.total_execution_time_ms:.4f}",
                ]
            )

    per_group_path = os.path.join(
        os.path.dirname(output_path) or ".", "per_group_results.csv"
    )
    _ensure_parent_dir(per_group_path)
    with open(per_group_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scenario",
                "mode",
                "algorithm",
                "group_id",
                "start",
                "student_count",
                "escaped",
                "exit_reached",
                "escape_time",
                "unit_path_cost",
                "weighted_group_cost",
                "danger_cells_entered",
                "nodes_expanded",
                "replan_count",
                "execution_time_ms",
                "actions",
                "path",
            ]
        )
        for idx, s in enumerate(summaries):
            scenario = (
                scenario_label_map.get(idx, f"Scenario_{idx + 1}")
                if scenario_label_map is not None
                else "Primary_OEL_Map"
            )
            for g in s.group_results:
                writer.writerow(
                    [
                        scenario,
                        s.mode,
                        s.algorithm,
                        g.group_id,
                        str(g.start),
                        g.student_count,
                        g.escaped,
                        str(g.exit_reached),
                        g.escape_time,
                        g.unit_path_cost,
                        g.weighted_group_cost,
                        g.danger_cells_entered,
                        g.nodes_expanded,
                        g.replan_count,
                        f"{g.execution_time_ms:.4f}",
                        " ".join(g.actions),
                        " -> ".join(str(p) for p in g.path),
                    ]
                )

    return output_path


def _draw_base_grid(
    ax: plt.Axes,
    env: BuildingEnvironment,
    fires: set[Position],
    danger_cells: set[Position],
    show_labels: bool = True,
) -> None:
    """Draw walls, free cells, danger zones, fire cells, and exits on a Matplotlib Axes."""
    for r in range(env.rows):
        for c in range(env.cols):
            pos = (r, c)
            if pos in env.walls:
                facecolor = "#1f2937"
            elif pos in fires:
                facecolor = "#dc2626"
            elif pos in env.exit_set:
                facecolor = "#10b981"
            elif pos in danger_cells:
                facecolor = "#fb923c"
            else:
                facecolor = "#ffffff"

            ax.add_patch(
                Rectangle(
                    (c - 0.5, r - 0.5),
                    1.0,
                    1.0,
                    facecolor=facecolor,
                    edgecolor="#cbd5e1",
                    linewidth=0.8,
                )
            )
            if show_labels:
                if pos in fires:
                    ax.text(
                        c,
                        r,
                        "F",
                        ha="center",
                        va="center",
                        color="white",
                        fontweight="bold",
                        fontsize=10,
                    )
                elif pos in env.exit_set:
                    ax.text(
                        c,
                        r,
                        "E",
                        ha="center",
                        va="center",
                        color="white",
                        fontweight="bold",
                        fontsize=10,
                    )
                elif pos in danger_cells:
                    ax.text(
                        c,
                        r,
                        "!",
                        ha="center",
                        va="center",
                        color="#7c2d12",
                        fontweight="bold",
                        fontsize=9,
                    )

    ax.set_xlim(-0.5, env.cols - 0.5)
    ax.set_ylim(env.rows - 0.5, -0.5)
    ax.set_xticks(range(env.cols))
    ax.set_yticks(range(env.rows))
    ax.set_aspect("equal")
    ax.tick_params(labelsize=8)


def _legend_patches() -> list[Patch]:
    """Return standard legend patches for the building evacuation map."""
    return [
        Patch(facecolor="#1f2937", edgecolor="#cbd5e1", label="Wall (#)"),
        Patch(facecolor="#ffffff", edgecolor="#cbd5e1", label="Free (.)"),
        Patch(facecolor="#dc2626", edgecolor="#cbd5e1", label="Fire (F)"),
        Patch(facecolor="#fb923c", edgecolor="#cbd5e1", label="Danger (cost=3)"),
        Patch(facecolor="#10b981", edgecolor="#cbd5e1", label="Exit (E)"),
        Patch(facecolor="#2563eb", edgecolor="#1e3a8a", label="Student Group"),
    ]


def plot_initial_floor_map(
    env: BuildingEnvironment,
    output_path: str = "outputs/figures/floor_map_initial.png",
) -> str:
    """Plot and save the initial 10x15 building floor map with fire, danger, exits, and students."""
    _ensure_parent_dir(output_path)
    fires = set(env.initial_fires)
    danger_cells = env.get_danger_cells(fires)

    fig, ax = plt.subplots(figsize=(11, 7))
    _draw_base_grid(ax, env, fires, danger_cells, show_labels=True)

    for group in env.student_groups:
        r, c = group["start"]
        count = int(group["count"])
        gid = str(group["group_id"])
        ax.add_patch(Circle((c, r), radius=0.34, facecolor="#2563eb", edgecolor="#1e3a8a", zorder=4))
        ax.text(
            c,
            r,
            f"{count}",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=9,
            zorder=5,
        )
        ax.text(
            c,
            r - 0.42,
            gid,
            ha="center",
            va="bottom",
            color="#1e3a8a",
            fontweight="bold",
            fontsize=7.5,
            zorder=5,
        )

    ax.set_title(
        f"Initial Building Floor Plan ({env.rows}x{env.cols}) — {env.total_students} Trapped Students",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.legend(
        handles=_legend_patches(),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=6,
        frameon=True,
        fontsize=8.5,
    )
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_group_trajectories(
    ax: plt.Axes,
    summary: EvacuationSummary,
) -> None:
    """Draw colored escape trajectories and start markers for all groups on an Axes."""
    for idx, g in enumerate(summary.group_results):
        color = _GROUP_COLORS[idx % len(_GROUP_COLORS)]
        sr, sc = g.start
        ax.add_patch(Circle((sc, sr), radius=0.32, facecolor=color, edgecolor="white", zorder=5))
        ax.text(
            sc,
            sr,
            f"{g.student_count}",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=8.5,
            zorder=6,
        )
        if len(g.path) >= 2:
            xs = [pos[1] for pos in g.path]
            ys = [pos[0] for pos in g.path]
            ax.plot(
                xs,
                ys,
                color=color,
                linewidth=2.4,
                alpha=0.9,
                zorder=4,
                label=f"{g.group_id} (n={g.student_count}, cost={g.unit_path_cost})",
            )
            ax.annotate(
                "",
                xy=(xs[-1], ys[-1]),
                xytext=(xs[-2], ys[-2]),
                arrowprops={"arrowstyle": "->", "color": color, "lw": 2.2},
                zorder=6,
            )


def plot_escape_paths_map(
    env: BuildingEnvironment,
    summary: EvacuationSummary,
    output_path: str = "outputs/figures/escape_paths_astar.png",
) -> str:
    """Plot and save the 10x15 map overlaid with all 5 student group escape routes."""
    _ensure_parent_dir(output_path)
    fires = set(env.initial_fires)
    danger_cells = env.get_danger_cells(fires)

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    _draw_base_grid(ax, env, fires, danger_cells, show_labels=True)
    _plot_group_trajectories(ax, summary)

    ax.set_title(
        f"Optimal Escape Paths — {summary.algorithm}\n"
        f"Total Cost ({summary.total_students} Students): {summary.total_evacuation_cost} | "
        f"Last Escape Time: t={summary.last_escape_time} | "
        f"Nodes Expanded: {summary.total_nodes_expanded}",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=3,
        frameon=True,
        fontsize=8.5,
    )
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _annotate_bars(ax: plt.Axes, bars: Iterable[Rectangle], fmt: str = "{:.0f}") -> None:
    """Place numeric labels above bar chart rectangles."""
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )


def plot_algorithm_comparison(
    static_summaries: list[EvacuationSummary],
    stress_summaries: list[EvacuationSummary] | None = None,
    output_path: str = "outputs/figures/algorithm_metrics_chart.png",
) -> str:
    """Plot 3-panel bar charts comparing Nodes Expanded, Total Cost, and Execution Time."""
    _ensure_parent_dir(output_path)
    labels = [s.algorithm for s in static_summaries]
    x = list(range(len(labels)))
    bar_colors = ["#64748b", "#0ea5e9", "#10b981", "#8b5cf6"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    # Panel 1: Nodes Expanded
    nodes = [s.total_nodes_expanded for s in static_summaries]
    bars_nodes = axes[0].bar(x, nodes, color=bar_colors[: len(x)], width=0.58)
    _annotate_bars(axes[0], bars_nodes, "{:.0f}")
    axes[0].set_title("Nodes Expanded (Official OEL Map)", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Total Nodes Expanded")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 2: Total Weighted Cost (Official vs Stress if available)
    if stress_summaries and len(stress_summaries) == len(static_summaries):
        width = 0.36
        off_costs = [s.total_evacuation_cost for s in static_summaries]
        str_costs = [s.total_evacuation_cost for s in stress_summaries]
        b1 = axes[1].bar(
            [i - width / 2 for i in x],
            off_costs,
            width=width,
            label="Official OEL Map",
            color="#3b82f6",
        )
        b2 = axes[1].bar(
            [i + width / 2 for i in x],
            str_costs,
            width=width,
            label="Fire-Corridor Stress",
            color="#f97316",
        )
        _annotate_bars(axes[1], b1, "{:.0f}")
        _annotate_bars(axes[1], b2, "{:.0f}")
        axes[1].legend(fontsize=8)
        axes[1].set_title("Total Weighted Cost (Official vs Stress)", fontweight="bold")
    else:
        costs = [s.total_evacuation_cost for s in static_summaries]
        b_cost = axes[1].bar(x, costs, color=bar_colors[: len(x)], width=0.58)
        _annotate_bars(axes[1], b_cost, "{:.0f}")
        axes[1].set_title("Total Weighted Evacuation Cost", fontweight="bold")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Weighted Cost")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 3: Execution Time (ms)
    times = [s.total_execution_time_ms for s in static_summaries]
    bars_time = axes[2].bar(x, times, color=bar_colors[: len(x)], width=0.58)
    _annotate_bars(axes[2], bars_time, "{:.2f}")
    axes[2].set_title("Total Execution Time (ms)", fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    axes[2].set_ylabel("Milliseconds")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        "Search Algorithm Benchmark: BFS vs UCS vs A* (Manhattan & Euclidean)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_spreading_fire_timeline(
    env: BuildingEnvironment,
    spreading_summary: EvacuationSummary,
    output_path: str = "outputs/figures/spreading_fire_timeline.png",
) -> str:
    """Plot a 2x2 grid of spreading-fire simulation snapshots at key time steps."""
    _ensure_parent_dir(output_path)
    timeline: list[TimeStepSnapshot] = spreading_summary.timeline
    if not timeline:
        raise ValueError("Cannot plot spreading-fire timeline with an empty timeline.")

    max_idx = len(timeline) - 1
    target_steps = [0, min(3, max_idx), min(6, max_idx), max_idx]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))
    axes_flat = axes.ravel()

    for panel_idx, step_idx in enumerate(target_steps):
        ax = axes_flat[panel_idx]
        snap = timeline[step_idx]
        _draw_base_grid(ax, env, snap.fires, snap.danger_cells, show_labels=True)

        for g_idx, g in enumerate(spreading_summary.group_results):
            pos = snap.group_positions[g.group_id]
            color = _GROUP_COLORS[g_idx % len(_GROUP_COLORS)]
            if g.group_id in snap.escaped_groups:
                marker_color = "#059669"
            elif g.group_id in snap.trapped_groups:
                marker_color = "#991b1b"
            else:
                marker_color = color

            ax.add_patch(
                Circle((pos[1], pos[0]), radius=0.30, facecolor=marker_color, edgecolor="white", zorder=5)
            )
            ax.text(
                pos[1],
                pos[0],
                str(g.student_count),
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                fontsize=8,
                zorder=6,
            )

        escaped_students = sum(
            g.student_count
            for g in spreading_summary.group_results
            if g.group_id in snap.escaped_groups
        )
        spread_tag = " [FIRE SPREAD]" if snap.fire_spread_occurred else ""
        ax.set_title(
            f"t = {snap.time_step}{spread_tag} | Fires: {len(snap.fires)} | "
            f"Escaped: {escaped_students}/{spreading_summary.total_students}",
            fontsize=10,
            fontweight="bold",
        )

    fig.suptitle(
        f"Spreading-Fire Evacuation Timeline ({spreading_summary.algorithm})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.legend(
        handles=_legend_patches(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=6,
        frameon=True,
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_stress_replan_comparison(
    stress_env: BuildingEnvironment,
    bfs_summary: EvacuationSummary,
    astar_summary: EvacuationSummary,
    spreading_stress: EvacuationSummary,
    output_path: str = "outputs/figures/fire_corridor_stress_analysis.png",
) -> str:
    """Plot 1x3 visual comparison of BFS danger-crossing, A* detour, and dynamic replanning."""
    _ensure_parent_dir(output_path)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    panels = [
        (
            axes[0],
            set(stress_env.initial_fires),
            bfs_summary,
            f"1. BFS (Unweighted)\nCost={bfs_summary.total_evacuation_cost}, "
            f"Danger Entries={bfs_summary.total_danger_entries_weighted}",
        ),
        (
            axes[1],
            set(stress_env.initial_fires),
            astar_summary,
            f"2. A* Manhattan (Safe Detour)\nCost={astar_summary.total_evacuation_cost}, "
            f"Danger Entries={astar_summary.total_danger_entries_weighted}",
        ),
        (
            axes[2],
            (
                set(spreading_stress.timeline[-1].fires)
                if spreading_stress.timeline
                else set(stress_env.initial_fires)
            ),
            spreading_stress,
            f"3. Spreading Fire + Dynamic Re-Plan\nCost={spreading_stress.total_evacuation_cost}, "
            f"Replans={spreading_stress.total_replans}",
        ),
    ]

    for ax, fires, summary, title in panels:
        danger_cells = stress_env.get_danger_cells(fires)
        _draw_base_grid(ax, stress_env, fires, danger_cells, show_labels=True)
        _plot_group_trajectories(ax, summary)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Column", fontsize=8.5)

    axes[0].set_ylabel("Row", fontsize=8.5)
    fig.suptitle(
        "Fire-Corridor Stress Analysis: Danger-Zone Avoidance & Dynamic Re-Planning",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path

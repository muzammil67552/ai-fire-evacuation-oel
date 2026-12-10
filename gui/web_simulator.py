"""Streamlit interactive web dashboard for the AI Building Fire Evacuation Planner."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import random
import sys
import time

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch, Rectangle
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import STRESS_CORRIDOR_MAP
from src.config import FIRE_SPREAD_INTERVAL
from src.environment import BuildingEnvironment, Position
from src.planner import EvacuationPlanner, EvacuationSummary, TimeStepSnapshot

_ALGO_MAP: dict[str, str] = {
    "A* (Manhattan)": "astar_manhattan",
    "A* (Euclidean)": "astar_euclidean",
    "UCS": "ucs",
    "BFS": "bfs",
}

_GROUP_COLORS: list[str] = [
    "#2563eb",
    "#7c3aed",
    "#0f766e",
    "#db2777",
    "#0284c7",
]


def _render_step_figure(
    env: BuildingEnvironment,
    summary: EvacuationSummary,
    snap: TimeStepSnapshot,
    show_paths: bool = True,
) -> plt.Figure:
    """Create a Matplotlib figure representing the building grid at a given snapshot."""
    fig, ax = plt.subplots(figsize=(10.5, 6.5))

    for r in range(env.rows):
        for c in range(env.cols):
            pos = (r, c)
            if pos in env.walls:
                facecolor = "#1e293b"
            elif pos in snap.fires:
                facecolor = "#ef4444"
            elif pos in env.exit_set:
                facecolor = "#10b981"
            elif pos in snap.danger_cells:
                facecolor = "#fdba74"
            else:
                facecolor = "#f8fafc"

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
            if pos in snap.fires:
                ax.text(c, r, "F", ha="center", va="center", color="white", fontweight="bold")
            elif pos in env.exit_set:
                ax.text(c, r, "E", ha="center", va="center", color="white", fontweight="bold")
            elif pos in snap.danger_cells:
                ax.text(c, r, "!", ha="center", va="center", color="#7c2d12", fontweight="bold")

    if show_paths:
        for idx, g in enumerate(summary.group_results):
            if len(g.path) < 2:
                continue
            color = _GROUP_COLORS[idx % len(_GROUP_COLORS)]
            xs = [p[1] for p in g.path]
            ys = [p[0] for p in g.path]
            ax.plot(xs, ys, color=color, linewidth=2.2, linestyle="--", alpha=0.85, zorder=4)

    occupancy: dict[Position, list[int]] = defaultdict(list)
    for idx, g in enumerate(summary.group_results):
        occupancy[snap.group_positions[g.group_id]].append(idx)

    offsets = [(-0.18, -0.18), (0.18, -0.18), (-0.18, 0.18), (0.18, 0.18), (0.0, 0.0)]
    for pos, indices in occupancy.items():
        multi = len(indices) > 1
        radius = 0.22 if multi else 0.32
        for slot, idx in enumerate(indices):
            g = summary.group_results[idx]
            dx, dy = offsets[slot % len(offsets)] if multi else (0.0, 0.0)
            cx, cy = pos[1] + dx, pos[0] + dy
            color = _GROUP_COLORS[idx % len(_GROUP_COLORS)]
            edge = "#059669" if g.group_id in snap.escaped_groups else "#ffffff"
            ax.add_patch(
                Circle((cx, cy), radius=radius, facecolor=color, edgecolor=edge, linewidth=1.8, zorder=5)
            )
            ax.text(
                cx,
                cy,
                f"{g.group_id}({g.student_count})",
                ha="center",
                va="center",
                color="white",
                fontsize=6.5 if multi else 7.5,
                fontweight="bold",
                zorder=6,
            )

    ax.set_xlim(-0.5, env.cols - 0.5)
    ax.set_ylim(env.rows - 0.5, -0.5)
    ax.set_xticks(range(env.cols))
    ax.set_yticks(range(env.rows))
    ax.set_aspect("equal")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title(
        f"{summary.algorithm} ({summary.mode}) — Time Step t = {snap.time_step}",
        fontweight="bold",
    )
    legend_handles = [
        Patch(facecolor="#1e293b", label="Wall (#)"),
        Patch(facecolor="#f8fafc", edgecolor="#cbd5e1", label="Free (.)"),
        Patch(facecolor="#ef4444", label="Fire (F)"),
        Patch(facecolor="#fdba74", label="Danger (cost=3)"),
        Patch(facecolor="#10b981", label="Exit (E)"),
        Patch(facecolor="#2563eb", label="Student Group"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=6,
        fontsize=8,
    )
    fig.tight_layout()
    return fig


def _render_benchmark_charts(summaries: list[EvacuationSummary]) -> plt.Figure:
    """Create a 2x2 Matplotlib comparison chart for all 4 search algorithms."""
    labels = [s.algorithm for s in summaries]
    x = list(range(len(labels)))
    colors = ["#64748b", "#0ea5e9", "#10b981", "#8b5cf6"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    panels = [
        (axes[0, 0], [s.total_nodes_expanded for s in summaries], "Nodes Expanded", "{:.0f}"),
        (axes[0, 1], [s.total_evacuation_cost for s in summaries], "Total Weighted Cost", "{:.0f}"),
        (axes[1, 0], [s.total_danger_entries_weighted for s in summaries], "Weighted Danger Entries", "{:.0f}"),
        (axes[1, 1], [s.total_execution_time_ms for s in summaries], "Execution Time (ms)", "{:.2f}"),
    ]

    for ax, values, title, fmt in panels:
        bars = ax.bar(x, values, color=colors[: len(x)], width=0.55)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                fmt.format(h),
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    return fig


def main() -> None:
    """Run the Streamlit web simulator dashboard."""
    st.set_page_config(
        page_title="AI Building Fire Evacuation Simulator",
        layout="wide",
    )
    st.title("AI-Based Building Fire Evacuation Planner & Simulator")
    st.caption("Lab Session 06 — Open-Ended Lab | BFS, UCS, A* & Spreading-Fire Re-Planning")

    with st.sidebar:
        st.header("Simulation Controls")
        map_choice = st.selectbox(
            "Map Preset",
            [
                "Official OEL.pdf Map (10x15)",
                "Fire-Corridor Stress & Re-Plan Map (10x15)",
            ],
        )
        mode_choice = st.radio(
            "Environment Mode",
            [
                "Spreading Fire - Exact OEL (Every 3 Steps)",
                "Spreading Fire - Dynamic Random Spread (Every 3 Steps)",
                "Static Fire",
            ],
        )
        algo_choice = st.selectbox(
            "Search Algorithm",
            list(_ALGO_MAP.keys()),
        )
        show_paths = st.checkbox("Show Planned Escape Trajectories", value=True)

    env = (
        BuildingEnvironment(map_lines=STRESS_CORRIDOR_MAP)
        if "Stress" in map_choice
        else BuildingEnvironment()
    )

    if st.session_state.get("active_map_choice") != map_choice:
        st.session_state.active_map_choice = map_choice
        st.session_state.custom_fires = None
    if "custom_fires" not in st.session_state:
        st.session_state.custom_fires = None
    if "spread_seed" not in st.session_state:
        st.session_state.spread_seed = 42

    with st.sidebar:
        st.divider()
        st.subheader("Dynamic Fire Controls")
        if st.button("Randomize Fire Outbreak", use_container_width=True):
            st.session_state.custom_fires = env.generate_random_fires(count=3)
            st.session_state.spread_seed = random.randint(1, 999999)
            st.session_state.sim_step = 0
            st.rerun()
        if st.button("New Random Spread Seed", use_container_width=True):
            st.session_state.spread_seed = random.randint(1, 999999)
            st.session_state.sim_step = 0
            st.rerun()
        if st.button("Reset Default Fires", use_container_width=True):
            st.session_state.custom_fires = None
            st.session_state.sim_step = 0
            st.rerun()

    planner = EvacuationPlanner(env)
    method_key = _ALGO_MAP[algo_choice]
    active_fires = st.session_state.custom_fires
    is_stochastic = "Dynamic Random" in mode_choice

    if mode_choice == "Static Fire":
        summary = planner.plan_static(method=method_key, initial_fires=active_fires)
    else:
        summary = planner.plan_spreading_fire(
            method=method_key,
            spread_interval=FIRE_SPREAD_INTERVAL,
            initial_fires=active_fires,
            stochastic_spread=is_stochastic,
            seed=st.session_state.spread_seed if is_stochastic else None,
        )

    max_step = max(0, len(summary.timeline) - 1)
    if "sim_step" not in st.session_state:
        st.session_state.sim_step = 0
    if st.session_state.sim_step > max_step:
        st.session_state.sim_step = max_step
    if "auto_play" not in st.session_state:
        st.session_state.auto_play = False

    with st.sidebar:
        st.divider()
        selected_step = st.slider(
            "Time Step (t)",
            min_value=0,
            max_value=max_step,
            value=st.session_state.sim_step,
            step=1,
        )
        st.session_state.sim_step = selected_step

        col_a, col_b = st.columns(2)
        if col_a.button("Auto-Play", use_container_width=True):
            st.session_state.auto_play = True
        if col_b.button("Reset (t=0)", use_container_width=True):
            st.session_state.auto_play = False
            st.session_state.sim_step = 0
            st.rerun()

    tab1, tab2, tab3 = st.tabs(
        [
            "Live Step-by-Step Grid Simulator",
            "Algorithm Benchmark Comparison",
            "Formal AI Problem Formulation & Escape Paths",
        ]
    )

    with tab1:
        snap = summary.timeline[st.session_state.sim_step]
        escaped_now = sum(
            g.student_count
            for g in summary.group_results
            if g.group_id in snap.escaped_groups
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Escaped", f"{escaped_now} / {summary.total_students}")
        k2.metric("Total Weighted Cost", summary.total_evacuation_cost)
        k3.metric("Last Escape Time", f"t = {summary.last_escape_time}")
        k4.metric("Nodes Expanded", summary.total_nodes_expanded)
        k5.metric("Dynamic Re-Plans", summary.total_replans)

        if snap.fire_spread_occurred:
            st.warning(
                f"Time Step t={snap.time_step}: FIRE SPREAD occurred! "
                f"Active fire cells = {len(snap.fires)}, Danger cells = {len(snap.danger_cells)}."
            )
        if snap.replanned_groups:
            st.info(
                f"Dynamic Re-Planning triggered for group(s): {', '.join(snap.replanned_groups)}"
            )

        fig = _render_step_figure(env, summary, snap, show_paths=show_paths)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with tab2:
        methods = ["bfs", "ucs", "astar_manhattan", "astar_euclidean"]
        if mode_choice == "Static Fire":
            bench_summaries = [
                planner.plan_static(method=m, initial_fires=active_fires)
                for m in methods
            ]
        else:
            bench_summaries = [
                planner.plan_spreading_fire(
                    method=m,
                    spread_interval=FIRE_SPREAD_INTERVAL,
                    initial_fires=active_fires,
                    stochastic_spread=is_stochastic,
                    seed=st.session_state.spread_seed if is_stochastic else None,
                )
                for m in methods
            ]

        rows = [
            {
                "Algorithm": s.algorithm,
                "Mode": s.mode,
                "Escaped": f"{s.students_escaped}/{s.total_students}",
                "Total Weighted Cost": s.total_evacuation_cost,
                "Unweighted Cost": s.unweighted_sum_path_cost,
                "Last Escape Time": s.last_escape_time,
                "Danger Entries (Weighted)": s.total_danger_entries_weighted,
                "Nodes Expanded": s.total_nodes_expanded,
                "Replans": s.total_replans,
                "Exec Time (ms)": round(s.total_execution_time_ms, 3),
            }
            for s in bench_summaries
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

        bench_fig = _render_benchmark_charts(bench_summaries)
        st.pyplot(bench_fig, use_container_width=True)
        plt.close(bench_fig)

    with tab3:
        st.subheader("Formal AI Search Problem Formulation")
        st.markdown(
            f"""
            - **State Space:** `(row, col)` cell coordinates on the `{env.rows} x {env.cols}` building grid.
            - **Initial State:** Starting coordinates of each student group (`{env.total_students}` students total across `{len(env.student_groups)}` groups).
            - **Actions & Transition Model:** Deterministic orthogonal moves (`UP`, `DOWN`, `LEFT`, `RIGHT`) into passable non-wall, non-fire cells.
            - **Goal Test:** `True` when a student reaches any Exit cell `E` (`{env.exits}`).
            - **Path Cost:** `1` for normal passable cells and exits; `3` for danger cells orthogonally adjacent to active fire (`F`).
            - **Heuristics (Admissible & Consistent):**
              - *Manhattan Distance*: `min(|r - er| + |c - ec|)` never overestimates because orthogonal movement requires at least that many steps and every step costs at least `1`.
              - *Euclidean Distance*: `min(hypot(r - er, c - ec)) <= Manhattan <= h*(n)` is also admissible.
            """
        )
        st.subheader(f"Per-Group Escape Paths ({summary.algorithm})")
        group_rows = [
            {
                "Group": g.group_id,
                "Start": str(g.start),
                "Students": g.student_count,
                "Escaped": g.escaped,
                "Exit Reached": str(g.exit_reached),
                "Steps": g.escape_time,
                "Unit Cost": g.unit_path_cost,
                "Weighted Cost": g.weighted_group_cost,
                "Danger Entries": g.danger_cells_entered,
                "Nodes Expanded": g.nodes_expanded,
                "Replans": g.replan_count,
                "Path": " -> ".join(str(p) for p in g.path),
            }
            for g in summary.group_results
        ]
        st.dataframe(group_rows, use_container_width=True, hide_index=True)

    if st.session_state.auto_play:
        if st.session_state.sim_step < max_step:
            time.sleep(0.6)
            st.session_state.sim_step += 1
            st.rerun()
        else:
            st.session_state.auto_play = False


if __name__ == "__main__":
    main()

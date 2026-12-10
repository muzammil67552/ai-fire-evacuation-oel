"""Native Tkinter interactive simulator for the AI Building Fire Evacuation Planner."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import random
import sys
import tkinter as tk
from tkinter import ttk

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
    "#2563eb",  # Blue
    "#7c3aed",  # Violet
    "#0f766e",  # Teal
    "#db2777",  # Pink
    "#0284c7",  # Sky
]


class EvacuationDesktopApp:
    """Interactive Tkinter GUI for step-by-step evacuation playback and telemetry."""

    CELL_SIZE = 48
    PAD_LEFT = 36
    PAD_TOP = 32
    PAD_RIGHT = 16
    PAD_BOTTOM = 16

    def __init__(self, root: tk.Tk) -> None:
        """Initialize the Tkinter simulator window, controls, canvas, and telemetry."""
        self.root = root
        self.root.title("AI-Based Building Fire Evacuation Simulator")
        self.root.configure(bg="#f1f5f9")

        self.map_var = tk.StringVar(value="Official OEL Map (10x15)")
        self.mode_var = tk.StringVar(value="Spreading Fire - Exact OEL (Every 3 Steps)")
        self.algo_var = tk.StringVar(value="A* (Manhattan)")
        self.show_paths_var = tk.BooleanVar(value=True)
        self.speed_var = tk.IntVar(value=600)

        self.is_playing: bool = False
        self._after_id: str | None = None
        self.current_step: int = 0
        self.custom_fires: set[Position] | None = None
        self.spread_seed: int = random.randint(1, 999999)

        self.env: BuildingEnvironment = BuildingEnvironment()
        self.summary: EvacuationSummary = EvacuationPlanner(self.env).plan_spreading_fire(
            method="astar_manhattan"
        )

        self._build_layout()
        self._recompute_simulation()

    def _build_layout(self) -> None:
        """Construct the top control bar, center grid canvas, and right telemetry panel."""
        control_frame = ttk.Frame(self.root, padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(control_frame, text="Map:").pack(side=tk.LEFT, padx=(0, 4))
        map_box = ttk.Combobox(
            control_frame,
            textvariable=self.map_var,
            values=["Official OEL Map (10x15)", "Fire-Corridor Stress Map (10x15)"],
            state="readonly",
            width=28,
        )
        map_box.pack(side=tk.LEFT, padx=(0, 10))
        map_box.bind("<<ComboboxSelected>>", lambda _e: self._on_map_changed())

        ttk.Label(control_frame, text="Mode:").pack(side=tk.LEFT, padx=(0, 4))
        mode_box = ttk.Combobox(
            control_frame,
            textvariable=self.mode_var,
            values=[
                "Static Fire",
                "Spreading Fire - Exact OEL (Every 3 Steps)",
                "Spreading Fire - Dynamic Random Spread (Every 3 Steps)",
            ],
            state="readonly",
            width=44,
        )
        mode_box.pack(side=tk.LEFT, padx=(0, 10))
        mode_box.bind("<<ComboboxSelected>>", lambda _e: self._recompute_simulation())

        ttk.Label(control_frame, text="Algorithm:").pack(side=tk.LEFT, padx=(0, 4))
        algo_box = ttk.Combobox(
            control_frame,
            textvariable=self.algo_var,
            values=list(_ALGO_MAP.keys()),
            state="readonly",
            width=16,
        )
        algo_box.pack(side=tk.LEFT, padx=(0, 10))
        algo_box.bind("<<ComboboxSelected>>", lambda _e: self._recompute_simulation())

        ttk.Checkbutton(
            control_frame,
            text="Show Planned Escape Trajectories",
            variable=self.show_paths_var,
            command=self._render_current_step,
        ).pack(side=tk.LEFT, padx=(6, 0))

        # Playback bar
        playback_frame = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        playback_frame.pack(side=tk.TOP, fill=tk.X)

        self.play_btn = ttk.Button(
            playback_frame, text="Play", width=10, command=self._toggle_play
        )
        self.play_btn.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            playback_frame, text="Step -1 (Prev)", command=self._step_prev
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            playback_frame, text="Step +1 (Next)", command=self._step_next
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            playback_frame, text="Reset (t=0)", command=self._reset_sim
        ).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(playback_frame, text="Speed (ms):").pack(side=tk.LEFT, padx=(0, 4))
        speed_scale = tk.Scale(
            playback_frame,
            from_=200,
            to=1200,
            resolution=50,
            orient=tk.HORIZONTAL,
            variable=self.speed_var,
            length=160,
            bg="#f1f5f9",
            highlightthickness=0,
        )
        speed_scale.pack(side=tk.LEFT)

        # Fire & Spread interactive controls
        fire_bar = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        fire_bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(
            fire_bar,
            text="Randomize Fire Outbreak",
            command=self._randomize_fires,
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            fire_bar,
            text="New Random Spread Pattern",
            command=self._new_spread_pattern,
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            fire_bar,
            text="Reset Default OEL Fires",
            command=self._reset_default_fires,
        ).pack(side=tk.LEFT)

        # Main body: Canvas (left/center) + Telemetry (right)
        body_frame = ttk.Frame(self.root, padding=(10, 4, 10, 10))
        body_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left_col = ttk.Frame(body_frame)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 12))

        canvas_width = self.PAD_LEFT + 15 * self.CELL_SIZE + self.PAD_RIGHT
        canvas_height = self.PAD_TOP + 10 * self.CELL_SIZE + self.PAD_BOTTOM
        self.canvas = tk.Canvas(
            left_col,
            width=canvas_width,
            height=canvas_height,
            bg="#ffffff",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
        )
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=False)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        ttk.Label(
            left_col,
            text="Tip: Click any free cell on the grid to add/remove Fire (F) and watch AI re-plan live!",
            foreground="#475569",
            font=("TkDefaultFont", 9, "italic"),
        ).pack(side=tk.TOP, anchor=tk.W, pady=(6, 0))

        sidebar = ttk.Frame(body_frame, width=380)
        sidebar.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.step_label = ttk.Label(
            sidebar, text="Time Step: t = 0 / 0", font=("TkDefaultFont", 13, "bold")
        )
        self.step_label.pack(anchor=tk.W, pady=(0, 4))

        self.alert_label = tk.Label(
            sidebar,
            text="",
            bg="#f1f5f9",
            fg="#b91c1c",
            font=("TkDefaultFont", 10, "bold"),
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        )
        self.alert_label.pack(fill=tk.X, pady=(0, 8))

        # Metrics Grid
        metrics_frame = ttk.LabelFrame(sidebar, text="Live Evacuation Telemetry", padding=8)
        metrics_frame.pack(fill=tk.X, pady=(0, 10))

        self.metric_labels: dict[str, ttk.Label] = {}
        metric_keys = [
            ("escaped", "Students Escaped:"),
            ("cost", "Total Weighted Cost:"),
            ("escape_time", "Last Escape Time:"),
            ("nodes", "Total Nodes Expanded:"),
            ("replans", "Dynamic Re-Plans:"),
            ("exec_ms", "Execution Time (ms):"),
        ]
        for row_idx, (key, caption) in enumerate(metric_keys):
            ttk.Label(metrics_frame, text=caption).grid(
                row=row_idx, column=0, sticky=tk.W, pady=2, padx=(0, 8)
            )
            val_lbl = ttk.Label(
                metrics_frame, text="-", font=("TkDefaultFont", 10, "bold")
            )
            val_lbl.grid(row=row_idx, column=1, sticky=tk.W, pady=2)
            self.metric_labels[key] = val_lbl

        # Per-group table
        group_frame = ttk.LabelFrame(sidebar, text="Per-Group Status", padding=6)
        group_frame.pack(fill=tk.BOTH, expand=True)

        columns = ("group", "start", "n", "exit", "unit", "wcost", "status")
        self.group_tree = ttk.Treeview(
            group_frame, columns=columns, show="headings", height=6
        )
        headings = {
            "group": ("Grp", 42),
            "start": ("Start", 56),
            "n": ("N", 28),
            "exit": ("Exit", 56),
            "unit": ("Unit", 42),
            "wcost": ("W.Cost", 54),
            "status": ("Status", 76),
        }
        for col, (text, width) in headings.items():
            self.group_tree.heading(col, text=text)
            self.group_tree.column(col, width=width, anchor=tk.CENTER)
        self.group_tree.pack(fill=tk.BOTH, expand=True)

    def _on_map_changed(self) -> None:
        """Reset custom fires when switching between map presets."""
        self.custom_fires = None
        self._recompute_simulation()

    def _randomize_fires(self) -> None:
        """Generate 3 random initial fire locations and a fresh spread seed."""
        self.custom_fires = self.env.generate_random_fires(count=3)
        self.spread_seed = random.randint(1, 999999)
        self._recompute_simulation()

    def _new_spread_pattern(self) -> None:
        """Generate a new stochastic fire-spread seed and switch to dynamic spread mode."""
        self.spread_seed = random.randint(1, 999999)
        self.mode_var.set("Spreading Fire - Dynamic Random Spread (Every 3 Steps)")
        self._recompute_simulation()

    def _reset_default_fires(self) -> None:
        """Restore the exact default initial fires for the active map."""
        self.custom_fires = None
        self._recompute_simulation()

    def _on_canvas_click(self, event: tk.Event) -> None:
        """Toggle Fire (F) on clicked free non-wall, non-exit, non-student-start cell."""
        col = int((event.x - self.PAD_LEFT) // self.CELL_SIZE)
        row = int((event.y - self.PAD_TOP) // self.CELL_SIZE)
        pos = (row, col)
        student_starts = {g["start"] for g in self.env.student_groups}

        if (
            not self.env.in_bounds(pos)
            or pos in self.env.walls
            or pos in self.env.exit_set
            or pos in student_starts
        ):
            return

        active = (
            set(self.env.initial_fires)
            if self.custom_fires is None
            else set(self.custom_fires)
        )
        if pos in active:
            active.remove(pos)
        else:
            active.add(pos)
        self.custom_fires = active
        self._recompute_simulation()

    def _recompute_simulation(self) -> None:
        """Rebuild environment and run the selected planner mode & algorithm."""
        self._stop_playback()

        if "Stress" in self.map_var.get():
            self.env = BuildingEnvironment(map_lines=STRESS_CORRIDOR_MAP)
        else:
            self.env = BuildingEnvironment()

        planner = EvacuationPlanner(self.env)
        method_key = _ALGO_MAP[self.algo_var.get()]
        mode = self.mode_var.get()

        if mode == "Static Fire":
            self.summary = planner.plan_static(
                method=method_key,
                initial_fires=self.custom_fires,
            )
        elif "Dynamic Random" in mode:
            self.summary = planner.plan_spreading_fire(
                method=method_key,
                spread_interval=FIRE_SPREAD_INTERVAL,
                initial_fires=self.custom_fires,
                stochastic_spread=True,
                seed=self.spread_seed,
            )
        else:
            self.summary = planner.plan_spreading_fire(
                method=method_key,
                spread_interval=FIRE_SPREAD_INTERVAL,
                initial_fires=self.custom_fires,
                stochastic_spread=False,
            )

        self.current_step = 0
        self._render_current_step()

    def _render_current_step(self) -> None:
        """Render the grid canvas and telemetry sidebar for self.current_step."""
        timeline = self.summary.timeline
        if not timeline:
            return

        max_idx = len(timeline) - 1
        self.current_step = max(0, min(self.current_step, max_idx))
        snap: TimeStepSnapshot = timeline[self.current_step]

        self.canvas.delete("all")
        self._draw_grid(snap)
        if self.show_paths_var.get():
            self._draw_planned_trajectories()
        self._draw_student_badges(snap)
        self._update_sidebar(snap, max_idx)

    def _cell_bounds(self, row: int, col: int) -> tuple[float, float, float, float]:
        """Return (x1, y1, x2, y2) pixel coordinates for grid cell (row, col)."""
        x1 = self.PAD_LEFT + col * self.CELL_SIZE
        y1 = self.PAD_TOP + row * self.CELL_SIZE
        return x1, y1, x1 + self.CELL_SIZE, y1 + self.CELL_SIZE

    def _cell_center(self, pos: Position) -> tuple[float, float]:
        """Return (cx, cy) pixel center for grid cell (row, col)."""
        x1, y1, x2, y2 = self._cell_bounds(pos[0], pos[1])
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def _draw_grid(self, snap: TimeStepSnapshot) -> None:
        """Draw row/col headers, walls, free cells, fire, danger zones, and exits."""
        for c in range(self.env.cols):
            cx = self.PAD_LEFT + c * self.CELL_SIZE + self.CELL_SIZE / 2.0
            self.canvas.create_text(
                cx, 16, text=str(c), fill="#475569", font=("TkDefaultFont", 9, "bold")
            )
        for r in range(self.env.rows):
            cy = self.PAD_TOP + r * self.CELL_SIZE + self.CELL_SIZE / 2.0
            self.canvas.create_text(
                18, cy, text=str(r), fill="#475569", font=("TkDefaultFont", 9, "bold")
            )

        for r in range(self.env.rows):
            for c in range(self.env.cols):
                pos = (r, c)
                x1, y1, x2, y2 = self._cell_bounds(r, c)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                if pos in self.env.walls:
                    fill, text, fg = "#1e293b", "", "#ffffff"
                elif pos in snap.fires:
                    fill, text, fg = "#ef4444", "F", "#ffffff"
                elif pos in self.env.exit_set:
                    fill, text, fg = "#10b981", "EXIT", "#ffffff"
                elif pos in snap.danger_cells:
                    fill, text, fg = "#fdba74", "! (3)", "#7c2d12"
                else:
                    fill, text, fg = "#f8fafc", "", "#334155"

                self.canvas.create_rectangle(
                    x1, y1, x2, y2, fill=fill, outline="#cbd5e1", width=1
                )
                if text:
                    self.canvas.create_text(
                        cx,
                        cy,
                        text=text,
                        fill=fg,
                        font=("TkDefaultFont", 9, "bold"),
                    )

    def _draw_planned_trajectories(self) -> None:
        """Overlay colored escape route lines and arrows for all student groups."""
        for idx, g in enumerate(self.summary.group_results):
            if len(g.path) < 2:
                continue
            color = _GROUP_COLORS[idx % len(_GROUP_COLORS)]
            coords: list[float] = []
            for pos in g.path:
                cx, cy = self._cell_center(pos)
                coords.extend([cx, cy])
            self.canvas.create_line(
                *coords,
                fill=color,
                width=2.5,
                dash=(4, 2),
                arrow=tk.LAST,
            )

    def _draw_student_badges(self, snap: TimeStepSnapshot) -> None:
        """Draw student group circular badges, offsetting cleanly if groups overlap."""
        cell_occupancy: dict[Position, list[int]] = defaultdict(list)
        for idx, g in enumerate(self.summary.group_results):
            pos = snap.group_positions[g.group_id]
            cell_occupancy[pos].append(idx)

        offsets = [(-10, -10), (10, -10), (-10, 10), (10, 10), (0, 0)]
        for pos, group_indices in cell_occupancy.items():
            base_cx, base_cy = self._cell_center(pos)
            multi = len(group_indices) > 1
            radius = 13 if multi else 17

            for slot, idx in enumerate(group_indices):
                g = self.summary.group_results[idx]
                dx, dy = offsets[slot % len(offsets)] if multi else (0, 0)
                cx, cy = base_cx + dx, base_cy + dy
                color = _GROUP_COLORS[idx % len(_GROUP_COLORS)]
                outline = "#059669" if g.group_id in snap.escaped_groups else "#ffffff"

                self.canvas.create_oval(
                    cx - radius,
                    cy - radius,
                    cx + radius,
                    cy + radius,
                    fill=color,
                    outline=outline,
                    width=2,
                )
                self.canvas.create_text(
                    cx,
                    cy,
                    text=f"{g.group_id}({g.student_count})",
                    fill="#ffffff",
                    font=("TkDefaultFont", 7 if multi else 8, "bold"),
                )

    def _update_sidebar(self, snap: TimeStepSnapshot, max_idx: int) -> None:
        """Update time-step header, alert banners, telemetry metrics, and group table."""
        self.step_label.config(text=f"Time Step: t = {snap.time_step} / {max_idx}")

        alerts: list[str] = []
        if snap.fire_spread_occurred:
            alerts.append("FIRE SPREAD! Active fire expanded to adjacent cells.")
        if snap.replanned_groups:
            alerts.append(f"DYNAMIC RE-PLAN: {', '.join(snap.replanned_groups)}")
        self.alert_label.config(text="\n".join(alerts))

        escaped_now = sum(
            g.student_count
            for g in self.summary.group_results
            if g.group_id in snap.escaped_groups
        )
        trapped_now = sum(
            g.student_count
            for g in self.summary.group_results
            if g.group_id in snap.trapped_groups
        )
        escaped_text = f"{escaped_now} / {self.summary.total_students}"
        if trapped_now > 0:
            escaped_text += f" (Trapped: {trapped_now})"

        self.metric_labels["escaped"].config(text=escaped_text)
        self.metric_labels["cost"].config(text=str(self.summary.total_evacuation_cost))
        self.metric_labels["escape_time"].config(text=f"t = {self.summary.last_escape_time}")
        self.metric_labels["nodes"].config(text=str(self.summary.total_nodes_expanded))
        self.metric_labels["replans"].config(text=str(self.summary.total_replans))
        self.metric_labels["exec_ms"].config(
            text=f"{self.summary.total_execution_time_ms:.3f}"
        )

        for item in self.group_tree.get_children():
            self.group_tree.delete(item)

        for g in self.summary.group_results:
            if g.group_id in snap.escaped_groups:
                status = "SAFE"
            elif g.group_id in snap.trapped_groups:
                status = "TRAPPED"
            else:
                status = "Moving"

            self.group_tree.insert(
                "",
                tk.END,
                values=(
                    g.group_id,
                    str(g.start),
                    g.student_count,
                    str(g.exit_reached) if g.exit_reached else "-",
                    g.unit_path_cost,
                    g.weighted_group_cost,
                    status,
                ),
            )

    def _toggle_play(self) -> None:
        """Start or pause animated playback."""
        if self.is_playing:
            self._stop_playback()
        else:
            if self.current_step >= len(self.summary.timeline) - 1:
                self.current_step = 0
            self.is_playing = True
            self.play_btn.config(text="Pause")
            self._schedule_next_frame()

    def _stop_playback(self) -> None:
        """Stop animated playback and cancel any pending timer."""
        self.is_playing = False
        self.play_btn.config(text="Play")
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None

    def _schedule_next_frame(self) -> None:
        """Advance playback by one step after speed_var milliseconds."""
        if not self.is_playing:
            return
        if self.current_step < len(self.summary.timeline) - 1:
            self.current_step += 1
            self._render_current_step()
            self._after_id = self.root.after(
                int(self.speed_var.get()), self._schedule_next_frame
            )
        else:
            self._stop_playback()

    def _step_prev(self) -> None:
        """Step backward one time step."""
        self._stop_playback()
        if self.current_step > 0:
            self.current_step -= 1
            self._render_current_step()

    def _step_next(self) -> None:
        """Step forward one time step."""
        self._stop_playback()
        if self.current_step < len(self.summary.timeline) - 1:
            self.current_step += 1
            self._render_current_step()

    def _reset_sim(self) -> None:
        """Reset playback to t = 0."""
        self._stop_playback()
        self.current_step = 0
        self._render_current_step()


def run_desktop_gui() -> None:
    """Launch the Tkinter interactive building fire evacuation simulator."""
    root = tk.Tk()
    EvacuationDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    run_desktop_gui()

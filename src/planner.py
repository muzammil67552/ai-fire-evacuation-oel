"""Multi-student static evacuation planner and dynamic spreading-fire re-planner."""

from __future__ import annotations

from dataclasses import dataclass, field
import random

from src.algorithms import SearchResult, run_search
from src.config import DIRECTIONS, FIRE_SPREAD_INTERVAL
from src.environment import BuildingEnvironment, Position
from src.problem import EvacuationProblem


@dataclass
class GroupPlanResult:
    """Evacuation outcome and metrics for a single trapped student group."""

    group_id: str
    start: Position
    student_count: int
    algorithm: str
    escaped: bool
    exit_reached: Position | None
    path: list[Position]
    actions: list[str]
    escape_time: int
    unit_path_cost: int
    weighted_group_cost: int
    danger_cells_entered: int
    nodes_expanded: int
    execution_time_ms: float
    replan_count: int = 0


@dataclass
class TimeStepSnapshot:
    """Grid and group state snapshot at a single discrete simulation time step."""

    time_step: int
    fires: set[Position]
    danger_cells: set[Position]
    group_positions: dict[str, Position]
    escaped_groups: set[str]
    trapped_groups: set[str]
    fire_spread_occurred: bool
    replanned_groups: list[str] = field(default_factory=list)


@dataclass
class EvacuationSummary:
    """Aggregated evacuation performance and timeline across all student groups."""

    mode: str
    algorithm: str
    total_students: int
    students_escaped: int
    students_trapped: int
    total_evacuation_cost: int
    unweighted_sum_path_cost: int
    last_escape_time: int
    total_danger_entries_weighted: int
    total_nodes_expanded: int
    total_execution_time_ms: float
    total_replans: int
    group_results: list[GroupPlanResult]
    timeline: list[TimeStepSnapshot]


@dataclass
class _ActiveGroupState:
    """Mutable simulation state for one student group during dynamic planning."""

    group_id: str
    start: Position
    student_count: int
    current_pos: Position
    remaining_path: list[Position] = field(default_factory=list)
    taken_path: list[Position] = field(default_factory=list)
    taken_actions: list[str] = field(default_factory=list)
    unit_path_cost: int = 0
    danger_cells_entered: int = 0
    nodes_expanded: int = 0
    execution_time_ms: float = 0.0
    replan_count: int = 0
    escaped: bool = False
    trapped: bool = False
    escape_time: int = 0


def _infer_action(prev_pos: Position, next_pos: Position) -> str:
    """Infer the orthogonal action name for a single-step transition."""
    dr = next_pos[0] - prev_pos[0]
    dc = next_pos[1] - prev_pos[1]
    for action_name, step_r, step_c in DIRECTIONS:
        if (dr, dc) == (step_r, step_c):
            return action_name
    raise ValueError(f"Invalid single-step transition from {prev_pos} to {next_pos}.")


def _summarize_plan(
    mode: str,
    algorithm: str,
    total_students: int,
    group_results: list[GroupPlanResult],
    timeline: list[TimeStepSnapshot],
) -> EvacuationSummary:
    """Aggregate group-level results into an EvacuationSummary."""
    escaped_results = [g for g in group_results if g.escaped]
    students_escaped = sum(g.student_count for g in escaped_results)
    students_trapped = total_students - students_escaped

    return EvacuationSummary(
        mode=mode,
        algorithm=algorithm,
        total_students=total_students,
        students_escaped=students_escaped,
        students_trapped=students_trapped,
        total_evacuation_cost=sum(g.weighted_group_cost for g in escaped_results),
        unweighted_sum_path_cost=sum(g.unit_path_cost for g in escaped_results),
        last_escape_time=max((g.escape_time for g in escaped_results), default=0),
        total_danger_entries_weighted=sum(
            g.danger_cells_entered * g.student_count for g in escaped_results
        ),
        total_nodes_expanded=sum(g.nodes_expanded for g in group_results),
        total_execution_time_ms=sum(g.execution_time_ms for g in group_results),
        total_replans=sum(g.replan_count for g in group_results),
        group_results=group_results,
        timeline=timeline,
    )


class EvacuationPlanner:
    """Plans and simulates multi-student evacuations in static and spreading-fire modes."""

    def __init__(self, env: BuildingEnvironment) -> None:
        """Initialize the planner with a BuildingEnvironment instance."""
        self.env: BuildingEnvironment = env

    def plan_static(
        self,
        method: str = "astar_manhattan",
        initial_fires: set[Position] | None = None,
    ) -> EvacuationSummary:
        """Plan evacuation routes for all groups under static fire conditions."""
        static_fires = (
            set(self.env.initial_fires)
            if initial_fires is None
            else set(initial_fires)
        )
        danger_cells = self.env.get_danger_cells(static_fires)
        group_results: list[GroupPlanResult] = []
        algorithm_label = method

        for group in self.env.student_groups:
            start: Position = group["start"]
            count: int = int(group["count"])
            group_id: str = str(group["group_id"])

            problem = EvacuationProblem(self.env, start, static_fires)
            search_res: SearchResult = run_search(problem, method=method)
            algorithm_label = search_res.algorithm

            group_results.append(
                GroupPlanResult(
                    group_id=group_id,
                    start=start,
                    student_count=count,
                    algorithm=search_res.algorithm,
                    escaped=search_res.found,
                    exit_reached=search_res.exit_reached,
                    path=list(search_res.path),
                    actions=list(search_res.actions),
                    escape_time=search_res.steps,
                    unit_path_cost=search_res.path_cost,
                    weighted_group_cost=(
                        search_res.path_cost * count if search_res.found else 0
                    ),
                    danger_cells_entered=search_res.danger_cells_entered,
                    nodes_expanded=search_res.nodes_expanded,
                    execution_time_ms=search_res.execution_time_ms,
                    replan_count=0,
                )
            )

        max_time = max(
            (g.escape_time for g in group_results if g.escaped),
            default=0,
        )
        timeline: list[TimeStepSnapshot] = []
        for t in range(max_time + 1):
            group_positions: dict[str, Position] = {}
            escaped_groups: set[str] = set()
            trapped_groups: set[str] = set()

            for g in group_results:
                if not g.escaped:
                    group_positions[g.group_id] = g.start
                    trapped_groups.add(g.group_id)
                elif t >= g.escape_time:
                    group_positions[g.group_id] = g.path[-1]
                    escaped_groups.add(g.group_id)
                else:
                    group_positions[g.group_id] = g.path[t]

            timeline.append(
                TimeStepSnapshot(
                    time_step=t,
                    fires=set(static_fires),
                    danger_cells=set(danger_cells),
                    group_positions=group_positions,
                    escaped_groups=escaped_groups,
                    trapped_groups=trapped_groups,
                    fire_spread_occurred=False,
                    replanned_groups=[],
                )
            )

        return _summarize_plan(
            mode="static",
            algorithm=algorithm_label,
            total_students=self.env.total_students,
            group_results=group_results,
            timeline=timeline,
        )

    def compare_static_methods(
        self,
        methods: list[str] | None = None,
    ) -> list[EvacuationSummary]:
        """Benchmark multiple search methods on the current environment in static mode."""
        target_methods = (
            list(methods)
            if methods is not None
            else ["bfs", "ucs", "astar_manhattan", "astar_euclidean"]
        )
        return [self.plan_static(method=m) for m in target_methods]

    @staticmethod
    def compare_on_custom_map(
        map_lines: list[str],
        methods: list[str] | None = None,
    ) -> list[EvacuationSummary]:
        """Benchmark static search methods on a custom ASCII map without mutating the main map."""
        custom_env = BuildingEnvironment(map_lines=map_lines)
        return EvacuationPlanner(custom_env).compare_static_methods(methods=methods)

    def plan_spreading_fire(
        self,
        method: str = "astar_manhattan",
        spread_interval: int = FIRE_SPREAD_INTERVAL,
        max_steps: int = 100,
        initial_fires: set[Position] | None = None,
        stochastic_spread: bool = False,
        seed: int | None = None,
    ) -> EvacuationSummary:
        """Simulate evacuation with periodic fire spread and dynamic re-planning.

        Discrete-Time Semantics:
            1. At t = 0, compute an initial path for each group against initial fires.
            2. At each step t = 1, 2, ..., active groups validate their remaining path
               against current fires (re-planning if blocked), then advance 1 cell.
            3. After movement on steps where t % spread_interval == 0, fire expands
               (deterministically to all adjacent passable non-exit cells, or
               stochastically when stochastic_spread=True). Any active group whose
               remaining path now intersects a fire cell or newly created danger
               cell immediately re-plans from its current cell.
        """
        current_fires: set[Position] = (
            set(self.env.initial_fires)
            if initial_fires is None
            else set(initial_fires)
        )
        rng = random.Random(seed) if stochastic_spread else None
        danger_cells: set[Position] = self.env.get_danger_cells(current_fires)
        algorithm_label = method

        states: list[_ActiveGroupState] = []
        for group in self.env.student_groups:
            start: Position = group["start"]
            count: int = int(group["count"])
            group_id: str = str(group["group_id"])

            res = run_search(
                EvacuationProblem(self.env, start, current_fires),
                method=method,
            )
            algorithm_label = res.algorithm

            state = _ActiveGroupState(
                group_id=group_id,
                start=start,
                student_count=count,
                current_pos=start,
                taken_path=[start],
                nodes_expanded=res.nodes_expanded,
                execution_time_ms=res.execution_time_ms,
            )
            if self.env.is_exit(start):
                state.escaped = True
                state.escape_time = 0
            elif not res.found:
                state.trapped = True
            else:
                state.remaining_path = list(res.path[1:])
            states.append(state)

        timeline: list[TimeStepSnapshot] = [
            self._build_snapshot(
                time_step=0,
                fires=current_fires,
                danger_cells=danger_cells,
                states=states,
                fire_spread_occurred=False,
                replanned_groups=[],
            )
        ]

        for t in range(1, max_steps + 1):
            if all(st.escaped or st.trapped for st in states):
                break

            replanned_groups: list[str] = []

            for st in states:
                if st.escaped or st.trapped:
                    continue

                if st.current_pos in current_fires:
                    st.trapped = True
                    continue

                if not st.remaining_path or any(
                    cell in current_fires for cell in st.remaining_path
                ):
                    if not self._replan_group(st, current_fires, method):
                        continue
                    replanned_groups.append(st.group_id)

                next_pos = st.remaining_path.pop(0)
                action = _infer_action(st.current_pos, next_pos)
                step_cost = self.env.get_step_cost(next_pos, current_fires)
                if self.env.is_danger_cell(next_pos, current_fires):
                    st.danger_cells_entered += 1

                st.unit_path_cost += step_cost
                st.taken_path.append(next_pos)
                st.taken_actions.append(action)
                st.current_pos = next_pos

                if self.env.is_exit(next_pos):
                    st.escaped = True
                    st.escape_time = t

            fire_spread_occurred = False
            if spread_interval > 0 and t % spread_interval == 0:
                if stochastic_spread:
                    current_fires = self.env.spread_fire_stochastic(current_fires, rng=rng)
                else:
                    current_fires = self.env.spread_fire_once(current_fires)
                fire_spread_occurred = True
                danger_cells = self.env.get_danger_cells(current_fires)

                for st in states:
                    if st.escaped or st.trapped:
                        continue
                    if st.current_pos in current_fires:
                        st.trapped = True
                        continue

                    path_compromised = (
                        not st.remaining_path
                        or any(cell in current_fires for cell in st.remaining_path)
                        or any(cell in danger_cells for cell in st.remaining_path)
                    )
                    if path_compromised:
                        self._replan_group(st, current_fires, method)
                        if st.group_id not in replanned_groups:
                            replanned_groups.append(st.group_id)
            else:
                danger_cells = self.env.get_danger_cells(current_fires)

            timeline.append(
                self._build_snapshot(
                    time_step=t,
                    fires=current_fires,
                    danger_cells=danger_cells,
                    states=states,
                    fire_spread_occurred=fire_spread_occurred,
                    replanned_groups=replanned_groups,
                )
            )

        group_results = [
            GroupPlanResult(
                group_id=st.group_id,
                start=st.start,
                student_count=st.student_count,
                algorithm=algorithm_label,
                escaped=st.escaped,
                exit_reached=st.current_pos if st.escaped else None,
                path=list(st.taken_path),
                actions=list(st.taken_actions),
                escape_time=st.escape_time if st.escaped else 0,
                unit_path_cost=st.unit_path_cost if st.escaped else 0,
                weighted_group_cost=(
                    st.unit_path_cost * st.student_count if st.escaped else 0
                ),
                danger_cells_entered=st.danger_cells_entered if st.escaped else 0,
                nodes_expanded=st.nodes_expanded,
                execution_time_ms=st.execution_time_ms,
                replan_count=st.replan_count,
            )
            for st in states
        ]

        return _summarize_plan(
            mode="spreading_fire",
            algorithm=algorithm_label,
            total_students=self.env.total_students,
            group_results=group_results,
            timeline=timeline,
        )

    def _replan_group(
        self,
        state: _ActiveGroupState,
        current_fires: set[Position],
        method: str,
    ) -> bool:
        """Re-run search from the group's current position; returns False if trapped."""
        res = run_search(
            EvacuationProblem(self.env, state.current_pos, current_fires),
            method=method,
        )
        state.replan_count += 1
        state.nodes_expanded += res.nodes_expanded
        state.execution_time_ms += res.execution_time_ms

        if not res.found or len(res.path) < 2:
            state.trapped = True
            state.remaining_path = []
            return False

        state.remaining_path = list(res.path[1:])
        return True

    @staticmethod
    def _build_snapshot(
        time_step: int,
        fires: set[Position],
        danger_cells: set[Position],
        states: list[_ActiveGroupState],
        fire_spread_occurred: bool,
        replanned_groups: list[str],
    ) -> TimeStepSnapshot:
        """Create an immutable-style TimeStepSnapshot for the given simulation step."""
        return TimeStepSnapshot(
            time_step=time_step,
            fires=set(fires),
            danger_cells=set(danger_cells),
            group_positions={st.group_id: st.current_pos for st in states},
            escaped_groups={st.group_id for st in states if st.escaped},
            trapped_groups={st.group_id for st in states if st.trapped},
            fire_spread_occurred=fire_spread_occurred,
            replanned_groups=list(replanned_groups),
        )

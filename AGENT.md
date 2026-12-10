# AGENT.md — AI-Based Building Fire Evacuation Planner

## Project Title
AI-Based Building Fire Evacuation Planner (Lab Session 06 — Open-Ended Lab)

## Project Scope & Environment Rules
- **Grid Map**: 10 x 15 university ground-floor map (`#` = Wall, `.` = Free cell, `F` = Fire, `E` = Exit, digits `1`–`5` = number of trapped students at that cell, totaling 15 students across 5 locations).
- **Movement**: Students move 1 cell per time step orthogonally (`UP`, `DOWN`, `LEFT`, `RIGHT` — no diagonals).
- **Obstacles**: Students cannot enter walls (`#`) or fire cells (`F`).
- **Danger Rule**: Any passable free cell orthogonally adjacent to a fire cell (`F`) is dangerous; moving into it costs `3` instead of `1`. Normal cells (and exits `E`) cost `1`.
- **Goal Condition**: A student is safe immediately upon reaching any exit (`E`).
- **Selected Open-Ended Extension — Spreading Fire**: Every 3 time steps (`t = 3, 6, 9, ...`), fire spreads simultaneously to all orthogonally adjacent passable non-exit cells.

## Confirmed Tech Stack
- Python 3.10+
- Standard Library: `heapq`, `collections.deque`, `dataclasses`, `time`, `math`, `csv`
- Third-Party Libraries: `matplotlib`, `tkinter`, `streamlit`, `python-docx`, `python-pptx`

## Connected Phase Roadmap
- **Phase 1**: `AGENT.md`, `requirements.txt`, `src/__init__.py`, `src/config.py`, `src/environment.py`, `src/problem.py`
- **Phase 2**: `src/heuristics.py`, `src/algorithms.py` (BFS, UCS, A* with Manhattan & Euclidean heuristics)
- **Phase 3**: `src/planner.py` (Multi-Student Static Planner + Dynamic Spreading-Fire Re-Planner)
- **Phase 4**: `src/visualizer.py`, `main.py` (Console ASCII maps, comparison tables, CSV export, Matplotlib plots)
- **Phase 5**: `gui/__init__.py`, `gui/desktop_gui.py`, `gui/web_simulator.py`, `README.md` (Interactive Simulators)

## Strict Agent Workflow Rule
- **NEVER** self-test, execute code, or run terminal commands after writing files.
- After completing the requested phase files, **ONLY** output `"Done"` and list the created/updated file paths. Wait for manual user test confirmation before starting the next phase.

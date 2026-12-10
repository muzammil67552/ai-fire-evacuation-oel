# AI-Based Building Fire Evacuation Planner

**Lab Session 06 — Open-Ended Lab (OEL)**

An AI search and dynamic re-planning system that computes optimal, hazard-aware evacuation routes for trapped students on a 10 × 15 university ground-floor map.

---

## Project Overview & Problem Formulation

- **Grid Environment (10 × 15):**
  - `#` : Wall (impassable)
  - `.` : Free walkable floor cell (`cost = 1`)
  - `F` : Active fire cell (impassable)
  - `!` : Danger zone — any passable non-exit cell orthogonally adjacent to fire (`cost = 3`)
  - `E` : Building exit (goal state, `cost = 1`)
  - `1`–`5` : Trapped student groups totaling **15 students** across **5 locations** (`G1`–`G5`)
- **Formal AI Search Components:**
  - **State Space:** `(row, col)` cell position on the grid
  - **Initial State:** Starting `(row, col)` of each student group
  - **Actions & Transition Model:** Orthogonal moves (`UP`, `DOWN`, `LEFT`, `RIGHT`) into passable cells
  - **Goal Test:** Reaching any exit cell `E`
  - **Path Cost:** `1` per normal/exit cell, `3` per danger cell adjacent to fire
- **Implemented Algorithms:**
  - Breadth-First Search (**BFS**)
  - Uniform Cost Search (**UCS**)
  - A\* Search with **Manhattan** and **Euclidean** admissible heuristics
- **Open-Ended Extension — Spreading Fire:**
  - Every `3` time steps (`t = 3, 6, 9, ...`), fire expands simultaneously to all orthogonally adjacent passable non-exit cells, triggering dynamic path validation and re-planning when routes are blocked or enter newly formed danger zones.

---

## Project Folder Structure

```text
ai-fire-evacuation-oel/
├── AGENT.md                  # Project scope, rules, and phase roadmap
├── README.md                 # Setup and execution instructions
├── requirements.txt          # Python package dependencies
├── main.py                   # CLI runner, benchmarks, CSV logs, and Matplotlib figures
├── src/
│   ├── __init__.py
│   ├── config.py             # Map layout, symbols, move costs, directions
│   ├── environment.py        # BuildingEnvironment & spreading-fire mechanics
│   ├── problem.py            # Formal EvacuationProblem formulation
│   ├── heuristics.py         # Zero, Manhattan, and Euclidean heuristics
│   ├── algorithms.py         # BFS, UCS, and A* graph search implementations
│   ├── planner.py            # Multi-student static & dynamic spreading-fire planner
│   └── visualizer.py         # ASCII maps, tables, CSV exporter, and Matplotlib plots
└── gui/
    ├── __init__.py
    ├── desktop_gui.py        # Native Tkinter interactive step-by-step simulator
    └── web_simulator.py      # Streamlit web dashboard simulator
```

---

## Setup Instructions

Create and activate a Python 3.10+ virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## How to Run

1. **CLI Benchmarks, ASCII Maps, CSV Logs & Matplotlib Figures:**
   ```bash
   python main.py
   ```
   Generates CSV logs in `outputs/logs/` and publication-quality PNG figures in `outputs/figures/`.

2. **Native Desktop Simulator GUI (Tkinter):**
   ```bash
   python gui/desktop_gui.py
   ```

3. **Browser Web Simulator Dashboard (Streamlit):**
   ```bash
   streamlit run gui/web_simulator.py
   ```

---

## Standalone Executable (`.exe` & Linux Binary)

You can run the Desktop Tkinter Simulator as a standalone executable without installing Python or project dependencies:

1. **Download from GitHub Actions / Releases:**
   - Open the repository's **Actions** tab (or **Releases** page for tagged `v*` builds) and download:
     - **Windows:** `FireEvacuationSimulator-Windows-EXE` (`FireEvacuationSimulator.exe`)
     - **Linux (x64):** `FireEvacuationSimulator-Linux-x64` (`FireEvacuationSimulator` — run `chmod +x FireEvacuationSimulator` before launching)

2. **Build Locally:**
   ```bash
   pip install pyinstaller
   python build_executable.py
   ```
   The standalone binary is output to `dist/FireEvacuationSimulator.exe` (Windows) or `dist/FireEvacuationSimulator` (Linux).

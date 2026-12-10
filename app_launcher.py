"""Frozen executable entry point for the Tkinter Fire Evacuation Simulator."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

_STRESS_CORRIDOR_MAP: list[str] = [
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


def _configure_runtime_paths() -> None:
    """Ensure project root or PyInstaller bundle directory is on sys.path."""
    if getattr(sys, "frozen", False):
        base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    else:
        base_dir = Path(__file__).resolve().parent

    base_str = str(base_dir)
    if base_str not in sys.path:
        sys.path.insert(0, base_str)

    # In minimal frozen GUI builds where matplotlib is excluded, provide
    # STRESS_CORRIDOR_MAP without triggering main.py -> src.visualizer.
    if importlib.util.find_spec("matplotlib") is None and "main" not in sys.modules:
        stub_main = types.ModuleType("main")
        stub_main.STRESS_CORRIDOR_MAP = list(_STRESS_CORRIDOR_MAP)  # type: ignore[attr-defined]
        sys.modules["main"] = stub_main


def main() -> None:
    """Launch the desktop GUI and report startup errors cleanly in windowed mode."""
    _configure_runtime_paths()
    try:
        from gui.desktop_gui import run_desktop_gui

        run_desktop_gui()
    except Exception as exc:
        try:
            import tkinter as tk
            from tkinter import messagebox

            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(
                "Fire Evacuation Simulator — Startup Error",
                f"Unable to start the simulator:\n\n{exc}",
            )
            root.destroy()
        except Exception:
            print(f"Startup Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

"""Cross-platform PyInstaller build script for FireEvacuationSimulator."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

EXCLUDED_MODULES: list[str] = [
    "matplotlib",
    "streamlit",
    "numpy",
    "pandas",
    "PIL",
    "docx",
    "pptx",
]


def build() -> Path:
    """Build a standalone single-file GUI executable using PyInstaller."""
    project_root = Path(__file__).resolve().parent
    launcher = project_root / "app_launcher.py"

    cmd: list[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onefile",
        "--windowed",
        "--clean",
        "--noconfirm",
        "--name",
        "FireEvacuationSimulator",
        "--paths",
        str(project_root),
    ]

    for mod in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", mod])

    cmd.append(str(launcher))

    subprocess.run(cmd, cwd=project_root, check=True)

    exe_name = (
        "FireEvacuationSimulator.exe"
        if os.name == "nt" or sys.platform.startswith("win")
        else "FireEvacuationSimulator"
    )
    output_path = project_root / "dist" / exe_name
    print(f"Build complete: {output_path}")
    return output_path


if __name__ == "__main__":
    build()

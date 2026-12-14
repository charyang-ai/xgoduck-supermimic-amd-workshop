"""Shared path/environment locator so EVERY notebook cell can run standalone in any order."""
from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

GROUP_NAMES = {
    "stand": "Stand in place",
    "+vx": "Walk forward",
    "-vx": "Walk backward",
    "+vy": "Sidestep left",
    "-vy": "Sidestep right",
    "+yaw": "Turn left in place",
    "-yaw": "Turn right in place",
    "arc": "Forward-left arc",
}


def init_workshop() -> Path:
    cwd = Path.cwd().resolve()
    candidates = [cwd, cwd / "supermimic-walk" / "workshop", *cwd.parents]
    root = next((p for p in candidates if (p / "scripts" / "supermimic_walk_lib.py").is_file()), cwd)
    os.chdir(root)
    for rel in (
        root / "scripts",
        root / "vendor" / "xgoduck_rl" / "src",
        root / "vendor" / "xgoduck_rl" / "vendor" / "bam",
    ):
        if rel.is_dir() and str(rel) not in sys.path:
            sys.path.insert(0, str(rel))
    if platform.system() == "Linux" and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "osmesa")
    return root


def find_latest_train_run(root: Path) -> Path | None:
    runs_dir = root / "runs"
    if not runs_dir.is_dir():
        return None
    matches = [
        p
        for p in (*runs_dir.glob("train_*"), *runs_dir.glob("phase1_*"))
        if p.is_dir() and ((p / "FINISHED.json").is_file() or (p / "progress.jsonl").is_file())
    ]
    if not matches:
        return None
    return sorted(matches, key=lambda p: p.stat().st_mtime)[-1]


find_latest_phase1_run = find_latest_train_run

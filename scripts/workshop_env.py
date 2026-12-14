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


REFERENCE_RUN = "reference_1g8c_8192_1200"


def reference_run(root: Path) -> Path | None:
    p = root / "runs" / REFERENCE_RUN
    return p if p.is_dir() else None


def find_latest_train_run(root: Path, finished_only: bool = True, fallback_to_reference: bool = True) -> Path | None:
    """Return the newest attendee run under runs/train_*; fall back to the bundled reference run.

    With finished_only=True, only runs that wrote FINISHED.json count, so an interrupted run is never
    mistaken for a finished one.
    """
    runs_dir = root / "runs"
    matches = []
    if runs_dir.is_dir():
        for p in runs_dir.glob("train_*"):
            done = (p / "FINISHED.json").is_file()
            if p.is_dir() and (done or (not finished_only and (p / "progress.jsonl").is_file())):
                matches.append(p)
    if matches:
        return sorted(matches, key=lambda p: p.stat().st_mtime)[-1]
    ref = reference_run(root) if fallback_to_reference else None
    if ref is not None:
        print(f"[note] No finished training run of your own found; using the bundled reference run runs/{REFERENCE_RUN}.")
    return ref


find_latest_phase1_run = find_latest_train_run

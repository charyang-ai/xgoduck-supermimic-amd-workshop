"""Classroom training wrapper for XgoDuck SuperMimic Workshop on AMD ROCm.

Why this wrapper exists (following AMD's official `microduck_rl_tutorial/scripts/run_train.sh` pattern):
1. Ensures ROCm + Warp environment variables (`LD_PRELOAD` for `libamdhip64.so`, `XGO_HIP_GRAPHS=0`,
   `WARP_CACHE_PATH`) are set automatically for subprocess launches from Jupyter kernels.
2. Writes the complete raw output to `<run_dir>/train.log` while printing clean, throttled
   progress lines in the Jupyter Notebook cell every `--report-every` iterations.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

WORKSHOP_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = WORKSHOP_ROOT / "scripts" / "train_supermimic_walk.py"

IT_RE = re.compile(r"\[SuperMimicWalk it\s+(\d+)/(\d+)\]")


def build_rocm_env(gpu_id: str = "0") -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("HIP_VISIBLE_DEVICES", gpu_id)
    env.setdefault("CUDA_VISIBLE_DEVICES", gpu_id)
    env.setdefault("XGO_HIP_GRAPHS", "0")
    rocm_lib = Path("/opt/rocm/lib/libamdhip64.so")
    if rocm_lib.is_file():
        cur_preload = env.get("LD_PRELOAD", "")
        if str(rocm_lib) not in cur_preload:
            env["LD_PRELOAD"] = f"{rocm_lib}:{cur_preload}".rstrip(":")
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        if "/opt/rocm/lib" not in cur_ld:
            env["LD_LIBRARY_PATH"] = f"/opt/rocm/lib:{cur_ld}".rstrip(":")
    env.setdefault("WARP_CACHE_PATH", str(WORKSHOP_ROOT / ".warp-cache"))
    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0", help="Single AMD GPU index to use (default: 0)")
    ap.add_argument("--report-every", type=int, default=50, help="Print status every N iterations (0 = print all)")
    ap.add_argument("--raw", action="store_true", help="Stream unfiltered raw output (used for Smoke Test)")
    args, forward_args = ap.parse_known_args()
    if forward_args and forward_args[0] == "--":
        forward_args = forward_args[1:]

    run_dir = None
    for i, tok in enumerate(forward_args):
        if tok == "--run-dir" and i + 1 < len(forward_args):
            run_dir = Path(forward_args[i + 1])
            break
    if run_dir is None:
        raise ValueError("Please pass --run-dir <path> to run_workshop_train.py")

    # Fresh classroom run: clear stale progress.jsonl so plots reflect only this run
    run_dir.mkdir(parents=True, exist_ok=True)
    if "--resume" not in forward_args:
        prog = run_dir / "progress.jsonl"
        if prog.exists():
            prog.unlink()

    log_path = run_dir / "train.log"
    env = build_rocm_env(args.gpu)
    cmd = [sys.executable, "-u", str(TRAIN_SCRIPT), *forward_args]

    try:
        rel_log = log_path.resolve().relative_to(WORKSHOP_ROOT.resolve())
        rel_run = run_dir.resolve().relative_to(WORKSHOP_ROOT.resolve())
    except ValueError:
        rel_log, rel_run = log_path, run_dir

    if not args.raw:
        print("=== XgoDuck SuperMimic single-GPU training (classroom throttled-log mode) ===", flush=True)
        print(f"Full log saved to : {rel_log}", flush=True)
        print(f"Progress interval : one summary line every {args.report_every} iterations\n", flush=True)

    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_f.write(line)
            log_f.flush()
            if args.raw:
                # Filter verbose Warp JIT cache paths & third-party warnings so Smoke Test stays readable and path-clean
                if any(
                    skip in line
                    for skip in (
                        "load on device",
                        "Kernel cache:",
                        "/warp-cache",
                        "CUDA version <",
                        "graph capture may be unreliable",
                        "conditional graph nodes",
                        "Model.opt.graph_conditional",
                        "warp_util.check_toolkit_driver",
                        "UserWarning:",
                        "DeprecationWarning:",
                        "torch.onnx.export(",
                        "self._add_actuators()",
                    )
                ):
                    continue
                sys.stdout.write(line)
                sys.stdout.flush()
                continue

            m = IT_RE.search(line)
            if m:
                it = int(m.group(1))
                total = int(m.group(2))
                if it == 1 or it == total or args.report_every <= 1 or (it % args.report_every == 0):
                    sys.stdout.write(line)
                    sys.stdout.flush()
            elif line.startswith("SUPERMIMIC_WALK_FINISHED") or "Traceback" in line or "Error:" in line:
                sys.stdout.write(line)
                sys.stdout.flush()

        rc = proc.wait()

    if rc != 0:
        print(f"\n[ERROR] Training process exited with code {rc}. Last 25 log lines:", flush=True)
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        print("\n".join(tail), flush=True)
    elif not args.raw:
        print(f"\n=== Training complete! Output directory: {rel_run} ===", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

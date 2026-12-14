"""Background training, live progress, evaluation dashboard, and leaderboard helpers for the workshop notebook.

Training runs as a separate process so the Jupyter kernel stays free: attendees can keep reading,
re-run the progress cell at any time, and the instructor can teach while the GPU works.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from workshop_env import GROUP_NAMES, REFERENCE_RUN, reference_run

EXPERIMENTS = {
    "baseline": ([], "Default configuration"),
    "no_hw_dr": (["--no-hw-dr"], "Hardware domain randomization off during training"),
    "horizon10": (["--horizon", "10"], "SHAC unroll horizon 10 steps (0.20 s) instead of 20"),
    "no_switch": (["--switch-prob", "0"], "No online gait switching during training"),
}

BASE_ARGS = [
    "--num-envs", "8192",
    "--budget-s", "3600",
    "--wm-only-iters", "120",
    "--collect-steps", "1",
    "--buffer-steps", "200",
    "--wm-batch", "4096",
    "--wm-batches", "4",
    "--pi-batch", "8192",
    "--lr", "4e-4",
    "--cores", "0-7",
    "--save-every", "200",
]

_ACTIVE: dict = {}


# ---------------------------------------------------------------- training process

def launch_training(root: Path, iterations: int = 1200, experiment: str = "baseline", predictions: dict | None = None, gpu: str = "0"):
    """Start training in the background and return (process, run_dir) immediately.

    `predictions` are stored in launch.json so later cells can compare them with the measured results.
    """
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment '{experiment}'. Choose from: {', '.join(EXPERIMENTS)}")
    proc = _ACTIVE.get("proc")
    if proc is not None and proc.poll() is None:
        raise RuntimeError(f"A training run is already in progress: {_ACTIVE['run_dir']}. Wait for it to finish first.")

    stamp = datetime.now().strftime("%m%d-%H%M%S")
    run_dir = root / "runs" / f"train_{experiment}_{iterations}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    extra, desc = EXPERIMENTS[experiment]
    train_args = [
        "--clips", str(root / "motions" / "clips.txt"),
        "--iterations", str(iterations),
        *BASE_ARGS, *extra,
        "--run-dir", str(run_dir),
    ]
    cmd = [sys.executable, str(root / "scripts" / "run_workshop_train.py"), "--gpu", gpu, "--report-every", "50", "--", *train_args]
    (run_dir / "launch.json").write_text(
        json.dumps({"experiment": experiment, "description": desc, "iterations": iterations,
                    "started": datetime.now().isoformat(timespec="seconds"),
                    "predictions": predictions or {}, "cmd": cmd}, indent=2),
        encoding="utf-8",
    )
    console = open(run_dir / "console.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=console, stderr=subprocess.STDOUT, cwd=root)
    _ACTIVE.update(proc=proc, run_dir=run_dir, started=time.time())
    return proc, run_dir


def stop_training():
    """Terminate the background run started from this kernel (checkpoints already saved are kept)."""
    proc = _ACTIVE.get("proc")
    if proc is None or proc.poll() is not None:
        print("No training process from this kernel is running.")
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    print(f"Stopped training in {_ACTIVE['run_dir']}")


def training_running() -> bool:
    proc = _ACTIVE.get("proc")
    return proc is not None and proc.poll() is None


def read_progress(run_dir: Path) -> list[dict]:
    p = run_dir / "progress.jsonl"
    if not p.is_file():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_state(run_dir: Path) -> str:
    if (run_dir / "FINISHED.json").is_file():
        return "finished"
    proc = _ACTIVE.get("proc")
    if proc is not None and _ACTIVE.get("run_dir") == run_dir:
        return "running" if proc.poll() is None else f"failed (exit code {proc.returncode})"
    return "unknown (started in another kernel session)"


def _planned_iters(run_dir: Path) -> int | None:
    for name in ("launch.json", "setup.json"):
        p = run_dir / name
        if p.is_file():
            return int(json.loads(p.read_text(encoding="utf-8"))["iterations"])
    return None


def status_line(run_dir: Path) -> str:
    rows = read_progress(run_dir)
    total = _planned_iters(run_dir)
    state = run_state(run_dir)
    if not rows:
        return f"`{run_dir.name}` · state: **{state}** · waiting for the first progress record (environment start-up)"
    last = rows[-1]
    it, el = int(last["it"]), float(last["elapsed_s"])
    eta = ""
    if total and it < total and state == "running":
        eta = f" · about **{(total - it) / max(it / el, 1e-6) / 60:.1f} min** remaining"
    return (f"`{run_dir.name}` · state: **{state}** · iteration **{it} / {total or '?'}** · "
            f"elapsed **{el / 60:.1f} min**{eta}")


# ---------------------------------------------------------------- plots

PANELS = [
    ("wm_loss", "(1) World-model loss (lower = more accurate)", "wm_loss", "#1f77b4"),
    ("imag_surv", "(2) 20-step imagined survival (closer to 1 = more stable)", "survival", "#2ca02c"),
    ("real_rew", "(3) Real-environment imitation reward (higher = better)", "real_rew", "#e6550d"),
    ("real_mpjpe_deg", "(4) Online joint error MPJPE, with exploration noise (lower = better)", "MPJPE (deg)", "#756bb1"),
]


def plot_curves(run_dir: Path | None, ref_dir: Path | None, title: str, wm_warmup: int = 120):
    """Four-panel curves against wall-clock minutes, with the reference run dashed for comparison."""
    import matplotlib.pyplot as plt

    rows = read_progress(run_dir) if run_dir is not None else []
    ref = read_progress(ref_dir) if ref_dir is not None and ref_dir != run_dir else []
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.0))
    for ax, (key, ttl, ylabel, color) in zip(axes.flat, PANELS):
        if ref:
            ax.plot([r["elapsed_s"] / 60 for r in ref], [r[key] for r in ref], color="#9e9e9e",
                    linestyle="--", linewidth=1.6, label="Reference run (W7900D, 1200 it)")
        if rows:
            ax.plot([r["elapsed_s"] / 60 for r in rows], [r[key] for r in rows], color=color, linewidth=2.2,
                    label=f"{run_dir.name} ({int(rows[-1]['it'])} it)")
            warm = next((r["elapsed_s"] / 60 for r in rows if r["it"] >= wm_warmup), None)
            if warm is not None:
                ax.axvline(warm, color="#636363", linestyle=":", alpha=0.8, label=f"Iteration {wm_warmup}: SHAC on")
        ax.set_title(ttl, fontsize=10.5)
        ax.set_xlabel("Wall-clock time (min)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    plt.suptitle(title, fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()


def show_progress(root: Path):
    """Snapshot of the current (or latest) attendee run against the reference run. Safe to re-run any time."""
    from IPython.display import Markdown, display
    from workshop_env import find_latest_train_run

    run_dir = _ACTIVE.get("run_dir") or find_latest_train_run(root, finished_only=False, fallback_to_reference=False)
    ref = reference_run(root)
    if run_dir is None:
        display(Markdown("No training run of yours yet; showing the **reference run** only. Launch training above, then re-run this cell."))
        plot_curves(ref, None, f"Reference run · runs/{REFERENCE_RUN}")
        return
    display(Markdown(status_line(run_dir)))
    plot_curves(run_dir, ref, f"Live training progress · {run_dir.name}")


def wait_for_training(root: Path, poll_s: float = 30.0, stale_s: float = 600.0):
    """Block until the active run finishes, refreshing the progress view every poll_s seconds."""
    from IPython.display import Markdown, clear_output, display
    from workshop_env import find_latest_train_run

    run_dir = _ACTIVE.get("run_dir") or find_latest_train_run(root, finished_only=False, fallback_to_reference=False)
    if run_dir is None:
        raise RuntimeError("No training run found. Run the launch cell first.")
    ref = reference_run(root)
    while True:
        state = run_state(run_dir)
        clear_output(wait=True)
        display(Markdown(status_line(run_dir)))
        plot_curves(run_dir, ref, f"Live training progress · {run_dir.name}")
        if state == "finished":
            display(Markdown(f"**Training complete.** Output directory: `runs/{run_dir.name}`"))
            return run_dir
        log = run_dir / "train.log"
        stale = state.startswith("unknown") and log.is_file() and time.time() - log.stat().st_mtime > stale_s
        if state.startswith("failed") or stale:
            src = run_dir / "console.log" if (run_dir / "console.log").is_file() else log
            tail = src.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            why = state if not stale else f"log not updated for {stale_s / 60:.0f} min (process probably stopped)"
            raise RuntimeError(f"Training {why}. Last log lines:\n" + "\n".join(tail))
        time.sleep(poll_s)


# ---------------------------------------------------------------- evaluation dashboard

def _load_manifest(root: Path) -> dict:
    return json.loads((root / "motions" / "manifest.json").read_text(encoding="utf-8"))


def _cmd_axes(cmd) -> list[int]:
    return [k for k in range(3) if abs(cmd[k]) > 1e-6]


def eval_dashboard(root: Path, run_dir: Path):
    """Evaluation table (with speed relative to the reference clip), bar charts, and data-driven reading notes."""
    import matplotlib.pyplot as plt
    from IPython.display import Markdown, display

    ev = json.loads((run_dir / "eval_rt_hw.json").read_text(encoding="utf-8"))
    clips = _load_manifest(root)["clips"]
    groups = list(ev["groups"])
    tot_falls = sum(ev["groups"][g]["falls"] for g in groups)
    tot_envs = sum(ev["groups"][g]["envs"] for g in groups)
    axis_name = ("vx", "vy", "ωz")

    lines = [
        f"#### Closed-loop evaluation · `{run_dir.name}`",
        f"- **20 s survival from standstill:** `{tot_envs - tot_falls} / {tot_envs}` (**`{100 * (tot_envs - tot_falls) / tot_envs:.1f}%`**)",
        f"- **Mean 14-joint imitation error (MPJPE):** **`{ev['overall_mpjpe_deg']:.2f}°`**\n",
        "Speed is compared with the **reference clip's own measured speed**, not only the command: the policy imitates the reference motion, "
        "so the reference speed is what it can be expected to reach.\n",
        "| Gait | Command | Reference clip speed | Policy speed | Policy / reference | Falls | MPJPE |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    ratios = {}
    for g in groups:
        e, c = ev["groups"][g], clips[g]
        if g == "stand":
            lines.append(f"| **{GROUP_NAMES.get(g, g)}** | `(0, 0, 0)` | — | — | — | `{e['falls']} / {e['envs']}` | `{ev['mimic_groups'][g]['mpjpe_deg']:.2f}°` |")
            continue
        axes_k = _cmd_axes(c["cmd"])
        units = ["rad/s" if k == 2 else "m/s" for k in axes_k]
        ref_v = [c["mean_v"][k] for k in axes_k]
        pol_v = [e["mean_v"][k] for k in axes_k]
        r = [p / q if abs(q) > 1e-6 else float("nan") for p, q in zip(pol_v, ref_v)]
        ratios[g] = r[0]
        cmd_s = "<br>".join(f"`{axis_name[k]} {c['cmd'][k]:+.2f}`" for k in axes_k)
        ref_s = "<br>".join(f"`{v:+.2f} {u}`" for v, u in zip(ref_v, units))
        pol_s = "<br>".join(f"`{v:+.2f} {u}`" for v, u in zip(pol_v, units))
        rat_s = "<br>".join(f"`{100 * x:.0f}%`" for x in r)
        lines.append(
            f"| **{GROUP_NAMES.get(g, g)}** | {cmd_s} | {ref_s} | {pol_s} | {rat_s} | "
            f"`{e['falls']} / {e['envs']}` | `{ev['mimic_groups'][g]['mpjpe_deg']:.2f}°` |"
        )
    display(Markdown("\n".join(lines)))

    labels = [GROUP_NAMES.get(g, g).replace(" in place", "") for g in groups]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6))
    falls = [ev["groups"][g]["falls"] for g in groups]
    axes[0].bar(labels, falls, color=["#d62728" if f else "#2ca02c" for f in falls])
    axes[0].set_title("Falls per gait (out of 32 randomized robots)")
    axes[0].set_ylim(0, max(4, max(falls) + 1))
    mp = [ev["mimic_groups"][g]["mpjpe_deg"] for g in groups]
    axes[1].bar(labels, mp, color="#756bb1")
    axes[1].axhline(ev["overall_mpjpe_deg"], color="#636363", linestyle=":", label=f"overall {ev['overall_mpjpe_deg']:.2f}°")
    axes[1].set_title("Joint imitation error MPJPE per gait (deg)")
    axes[1].legend(fontsize=8.5)
    for ax in axes:
        ax.tick_params(axis="x", rotation=30, labelsize=9)
        ax.grid(alpha=0.25, axis="y")
    plt.tight_layout()
    plt.show()

    notes = ["#### What to look for in this run"]
    moving = [g for g in groups if g != "stand"]
    worst = max(moving, key=lambda g: ev["mimic_groups"][g]["mpjpe_deg"])
    best = min(moving, key=lambda g: ev["mimic_groups"][g]["mpjpe_deg"])
    notes.append(f"- **Imitation accuracy (moving gaits):** best on *{GROUP_NAMES[best]}* (`{ev['mimic_groups'][best]['mpjpe_deg']:.2f}°`), "
                 f"worst on *{GROUP_NAMES[worst]}* (`{ev['mimic_groups'][worst]['mpjpe_deg']:.2f}°`).")
    fall_groups = [g for g in groups if ev["groups"][g]["falls"]]
    notes.append("- **Falls:** " + ("none in any gait." if not fall_groups else
                 ", ".join(f"*{GROUP_NAMES[g]}* {ev['groups'][g]['falls']}" for g in fall_groups) +
                 ". Check in the replay whether these happen at start-up or mid-gait."))
    if ratios:
        notes.append("- **Speed vs. reference:** " + ", ".join(f"*{GROUP_NAMES[g]}* {100 * r:.0f}%" for g, r in ratios.items()) + ".")
    side = [g for g in ("+vy", "-vy") if g in clips]
    if side:
        notes.append(f"- **Why sidesteps look slow:** the sidestep reference clips themselves only move about "
                     f"`{abs(clips[side[0]]['mean_v'][1]):.2f} m/s` against a `0.20 m/s` command, so a policy that imitates them closely "
                     "barely moves sideways. Improving this needs better sidestep reference motions, not more training.")
    if "+vx" in clips and "+vx" in ev["groups"]:
        notes.append(f"- **Forward walking below the 0.30 m/s command:** the forward reference clip itself only reaches "
                     f"`{clips['+vx']['mean_v'][0]:.2f} m/s`, and the policy reaches `{ev['groups']['+vx']['mean_v'][0]:.2f} m/s` "
                     "with the α=0.45 action filter and dropped control ticks switched on. Ask: is the remaining gap tracking error or filtering?")
    display(Markdown("\n".join(notes)))


# ---------------------------------------------------------------- predictions and leaderboard

def compare_predictions(run_dir: Path, predictions: dict | None = None):
    """Compare predictions (default: those saved in launch.json at launch time) with the measured results."""
    from IPython.display import Markdown, display

    if predictions is None:
        launch = run_dir / "launch.json"
        predictions = json.loads(launch.read_text(encoding="utf-8")).get("predictions", {}) if launch.is_file() else {}
    if not (run_dir / "eval_rt_hw.json").is_file():
        display(Markdown(f"`{run_dir.name}` has no evaluation yet. Run the closed-loop evaluation cell first."))
        return
    ev = json.loads((run_dir / "eval_rt_hw.json").read_text(encoding="utf-8"))
    fin = json.loads((run_dir / "FINISHED.json").read_text(encoding="utf-8"))
    rows = read_progress(run_dir)
    tot = sum(g["envs"] for g in ev["groups"].values())
    falls = sum(g["falls"] for g in ev["groups"].values())
    at500 = next((r["real_mpjpe_deg"] for r in rows if r["it"] >= 500), None)
    actual = {
        "survival_pct": 100 * (tot - falls) / tot,
        "mpjpe_deg": ev["overall_mpjpe_deg"],
        "online_mpjpe_at_500": at500,
        "train_minutes": fin["train_elapsed_s"] / 60,
    }
    lines = ["| Quantity | Your prediction | Actual |", "|---|---:|---:|"]
    for k, v in actual.items():
        p = predictions.get(k)
        lines.append(f"| `{k}` | {'—' if p is None else p} | {'—' if v is None else f'{v:.2f}'} |")
    head = "#### Your predictions vs. this run"
    if not any(v is not None for v in predictions.values()):
        head += f"\n\n*No predictions were recorded for `{run_dir.name}`; fill in `PREDICTIONS` in the launch cell next time.*"
    display(Markdown(head + "\n\n" + "\n".join(lines)))


def leaderboard(root: Path):
    """Compare every evaluated run on this machine (plus the reference run) in one table."""
    from IPython.display import Markdown, display

    runs = sorted((root / "runs").glob("train_*")) + ([reference_run(root)] if reference_run(root) else [])
    lines = ["| Run | Experiment | Iterations | Train time | Survival | MPJPE |", "|---|---|---:|---:|---:|---:|"]
    n = 0
    for r in runs:
        if not (r / "eval_rt_hw.json").is_file() or not (r / "FINISHED.json").is_file():
            continue
        ev = json.loads((r / "eval_rt_hw.json").read_text(encoding="utf-8"))
        fin = json.loads((r / "FINISHED.json").read_text(encoding="utf-8"))
        launch = json.loads((r / "launch.json").read_text(encoding="utf-8")) if (r / "launch.json").is_file() else {}
        exp = launch.get("experiment", "reference" if r.name == REFERENCE_RUN else "?")
        tot = sum(g["envs"] for g in ev["groups"].values())
        falls = sum(g["falls"] for g in ev["groups"].values())
        lines.append(f"| `{r.name}` | {exp} | {fin['last_iteration']} | {fin['train_elapsed_s'] / 60:.1f} min | "
                     f"{100 * (tot - falls) / tot:.1f}% | {ev['overall_mpjpe_deg']:.2f}° |")
        n += 1
    display(Markdown(f"#### Leaderboard ({n} evaluated run{'s' if n != 1 else ''})\n\n" + "\n".join(lines)))

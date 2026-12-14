"""Record a 52-second uninterrupted multi-clip rollout of the SuperMimic XgoDuck Walk policy.

Follows the exact same 52-second 13-segment SCHEDULE as official-50min/scripts/record_rollout_mjlab.py,
switching seamlessly between the 8 reference motion clips on the fly without resetting the robot, under
runtime-matched official physics (BAM + +-1.5 deg backlash + 23 deg home + alpha=0.45 EMA + missed periods + hw-DR).

Writes an .npz directly compatible with motrixsim-walk/video/render_rollout.py AND saves the matched
reference clip joint trajectory for side-by-side / ghost comparison.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import os
sys.path.insert(0, str(Path(__file__).resolve().parent))
if os.environ.get("XGODUCK_RL_ROOT"):
    sys.path.insert(0, os.environ["XGODUCK_RL_ROOT"])

import numpy as np
import torch

import deploy_overlay
from eval_supermimic_walk import OnnxSuperMimicActor
from supermimic_walk_lib import (
    HIST_H,
    ManagerBasedRlEnv,
    MotionLib,
    OBS_FRAME_DIM,
    OBS_HIST_DIM,
    SuperMimicPolicy,
    TASK,
    load_env_cfg,
)

SCHEDULE_FULL = (
    (3, (0.0, 0.0, 0.0), "stand"),
    (6, (0.3, 0.0, 0.0), "+vx"),
    (2, (0.0, 0.0, 0.0), "stand"),
    (6, (-0.3, 0.0, 0.0), "-vx"),
    (2, (0.0, 0.0, 0.0), "stand"),
    (5, (0.0, 0.0, 1.0), "+yaw"),
    (5, (0.0, 0.0, -1.0), "-yaw"),
    (2, (0.0, 0.0, 0.0), "stand"),
    (8, (0.3, 0.0, 0.5), "arc"),
    (2, (0.0, 0.0, 0.0), "stand"),
    (4, (0.0, 0.2, 0.0), "+vy"),
    (4, (0.0, -0.2, 0.0), "-vy"),
    (3, (0.0, 0.0, 0.0), "stand"),
)

SCHEDULE_CLASSROOM = (
    (2, (0.0, 0.0, 0.0), "stand"),
    (5, (0.3, 0.0, 0.0), "+vx"),
    (4, (0.0, 0.0, 1.0), "+yaw"),
    (4, (0.0, 0.0, -1.0), "-yaw"),
    (4, (-0.3, 0.0, 0.0), "-vx"),
    (5, (0.3, 0.0, 0.5), "arc"),
)
SCHEDULE = SCHEDULE_FULL
GAIT_CMD = {name: cmd for _, cmd, name in SCHEDULE_FULL}


def parse_custom_schedule(spec: str):
    """Parse 'stand:2,+vx:5,+yaw:4' into ((2, cmd, 'stand'), (5, cmd, '+vx'), ...)."""
    sched = []
    for item in spec.split(","):
        name, _, secs = item.strip().partition(":")
        if name not in GAIT_CMD:
            raise SystemExit(f"Unknown gait '{name}'. Choose from: {', '.join(GAIT_CMD)}")
        sched.append((float(secs or 4), GAIT_CMD[name], name))
    return tuple(sched)


def wxyz_to_xyzw(q: torch.Tensor) -> torch.Tensor:
    return q[..., [1, 2, 3, 0]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", help="SuperMimic model_XXXX.pt or .onnx")
    p.add_argument("--clips", required=True)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--stage", type=int, default=1500)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--runtime", action="store_true")
    p.add_argument("--hw-dr", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--meta", default="{}")
    p.add_argument("--schedule", choices=["classroom", "full", "custom"], default="classroom")
    p.add_argument("--custom", default="", help="With --schedule custom: comma-separated gait:seconds, e.g. stand:2,+vx:5,+yaw:4")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda:0"
    n = args.envs

    mlib = MotionLib(args.clips, device=device)
    group_to_clip_idx = {g: i for i, g in enumerate(mlib.clip_groups)}

    if args.schedule == "custom":
        sched = parse_custom_schedule(args.custom)
    else:
        sched = SCHEDULE_CLASSROOM if args.schedule == "classroom" else SCHEDULE_FULL
    steps = [int(round(s / 0.02)) for s, _, _ in sched]
    segment = np.repeat(np.arange(len(sched)), steps)

    env_cfg = load_env_cfg(TASK, play=True)
    env_cfg.scene.num_envs = n
    env_cfg.seed = args.seed
    env_cfg.episode_length_s = len(segment) * 0.02 + 10.0
    for name in ("twist", "head_pose", "body_pose"):
        env_cfg.commands[name].resampling_time_range = (1e6, 1e6)
    env_cfg.commands["body_pose"].ranges = ((0.0, 0.0),) * 6
    env_cfg.curriculum.pop("body_pose_range", None)

    if args.runtime:
        deploy_overlay.set_home(env_cfg, deploy_overlay.RUNTIME_HOME_DEG)
    if args.hw_dr:
        deploy_overlay.hardware_dr(env_cfg)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    if args.runtime:
        deploy_overlay.RuntimeActionPath(
            env,
            alpha_range=(deploy_overlay.RUNTIME_ACTION_ALPHA, deploy_overlay.RUNTIME_ACTION_ALPHA),
            miss_range=(deploy_overlay.MEASURED_MISS_P, deploy_overlay.MEASURED_MISS_P),
        )

    if args.checkpoint.endswith(".onnx"):
        actor_fn = OnnxSuperMimicActor(args.checkpoint)
        it = -1
    else:
        ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
        pol = SuperMimicPolicy().to(device)
        pol.load_state_dict(ck["pol"])
        pol.eval()
        actor_fn = pol
        it = int(ck.get("iter", -1))

    env.common_step_counter = args.stage * 24 + 1
    obs_dict, _ = env.reset()
    robot = env.scene["robot"]
    feet = env.scene.sensors["feet_ground_contact"]
    joint_names = [j.split("/")[-1] for j in robot.joint_names]
    body_names = [b.split("/")[-1] for b in robot.body_names]

    obs48 = obs_dict["actor"][:, :OBS_FRAME_DIM]
    obs_hist = obs48.unsqueeze(1).repeat(1, HIST_H, 1)

    rec = {k: [] for k in ("dof_pos", "link_pose", "vel", "cmd", "fell", "contacts", "ref_servo_q", "ref_root_pos", "ref_root_quat")}
    prev_seg = -1
    seg_t = 0

    with torch.inference_mode():
        for t in range(len(segment)):
            seg_id = int(segment[t])
            if seg_id != prev_seg:
                prev_seg = seg_id
                seg_t = 0
            else:
                seg_t += 1

            _, cmd_tuple, gname = sched[seg_id]
            c_idx = group_to_clip_idx[gname]
            c_start = mlib.clip_starts[c_idx]
            c_end = mlib.clip_ends[c_idx] - 1
            # For switched segments after t=0, skip initial 25-frame rest transient on moving clips or start at c_start+20
            offset = 0 if (t == 0 or gname == "stand") else 25
            f_idx = min(c_start + offset + seg_t, c_end)
            f_t = torch.full((n,), f_idx, dtype=torch.long, device=device)

            goal = mlib.goals[f_t]
            act = actor_fn(obs_hist.reshape(n, OBS_HIST_DIM), goal)
            obs_dict, _, terminated, time_outs, _ = env.step(act)

            obs48_nxt = obs_dict["actor"][:, :OBS_FRAME_DIM]
            obs_hist = torch.cat((obs_hist[:, 1:], obs48_nxt.unsqueeze(1)), dim=1)

            d = robot.data
            base = torch.cat((d.root_link_pos_w - env.scene.env_origins, wxyz_to_xyzw(d.root_link_quat_w)), dim=1)
            rec["dof_pos"].append(torch.cat((base, d.joint_pos), dim=1).float().cpu().numpy())
            body_pos_loc = d.body_link_pos_w - env.scene.env_origins.unsqueeze(1)
            rec["link_pose"].append(
                torch.cat((body_pos_loc, wxyz_to_xyzw(d.body_link_quat_w)), dim=-1).float().cpu().numpy()
            )
            rec["vel"].append(
                torch.cat((d.root_link_lin_vel_b[:, :2], d.root_link_ang_vel_b[:, 2:3]), dim=1).float().cpu().numpy()
            )
            rec["cmd"].append(np.repeat(np.array(cmd_tuple, np.float32)[None], n, axis=0))
            rec["fell"].append((terminated & ~time_outs).cpu().numpy())
            rec["contacts"].append((feet.data.found.reshape(n, 2, -1) > 0).any(dim=-1).cpu().numpy())
            f_ref_nxt = min(f_idx + 1, c_end)
            rec["ref_servo_q"].append(mlib.q[f_ref_nxt].float().cpu().numpy())
            rec["ref_root_pos"].append(mlib.p[f_ref_nxt].float().cpu().numpy())
            rec["ref_root_quat"].append(mlib.quat[f_ref_nxt].float().cpu().numpy())

    ref_keys = {"ref_servo_q", "ref_root_pos", "ref_root_quat"}
    arrays = {k: np.stack(v, axis=1) if k not in ref_keys else np.stack(v, axis=0) for k, v in rec.items()}
    meta = {
        "engine": "mjwarp",
        "checkpoint": args.checkpoint,
        "iteration": it,
        "stage": args.stage,
        "seed": args.seed,
        "ctrl_dt": 0.02,
        "schedule": sched,
        "base_quat": "xyzw",
    }
    meta.update(json.loads(args.meta))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        **arrays,
        segment=segment,
        joint_names=np.array(joint_names),
        joint_dof_pos_indices=np.arange(7, 7 + len(joint_names)),
        link_names=np.array(body_names),
        meta=json.dumps(meta),
    )
    falls = arrays["fell"].sum(axis=1)
    print(f"{Path(args.checkpoint).name} (it {it}): {len(segment)} steps x {n} envs, falls per env {falls.tolist()}")
    for g, (s, c, name) in enumerate(sched):
        m = segment == g
        warm = m & (np.arange(len(segment)) >= np.argmax(m) + min(50, int(m.sum()) // 2))
        mv = arrays["vel"][:, warm].mean(axis=(0, 1))
        cmd_s = "(" + ", ".join(f"{v:+.1f}" for v in c) + ")"
        print(f"  {name:6s} cmd {cmd_s:>18s}  measured vx {mv[0]:+.2f}  vy {mv[1]:+.2f}  wz {mv[2]:+.2f}")
    env.close()


if __name__ == "__main__":
    main()

"""Closed-loop 20-second 8-group evaluation of a SuperMimic XgoDuck Walk policy (.pt or .onnx).

Matches eval_walk_mjlab.py / walk_protocol.py conditions 1-for-1:
- Official Mjlab-Velocity-Flat-XgoDuck play cfg (DR on, observation corruption on, COM stage 1500, no pushes)
- Standard standing reset at t=0 (NOT mid-clip RSI reset): tests genuine closed-loop stand->walk startup + 20s gait
- --runtime: 23 deg home + alpha=0.45 EMA action filter + 11% missed periods (or --miss-p 0.28 for stress)
- --wide-dr / --hw-dr: widened & targeted hardware domain randomization
- Reports BOTH walk_protocol Tally (falls, velocity tracking, tilt, foot contacts) AND SuperMimic MPJPE (deg).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import os
sys.path.insert(0, str(Path(__file__).resolve().parent))
if os.environ.get("XGODUCK_RL_ROOT"):
    sys.path.insert(0, os.environ["XGODUCK_RL_ROOT"])

import numpy as np
import onnxruntime as ort
import torch

import deploy_overlay
from walk_protocol import GROUPS, WARMUP, Tally
from supermimic_walk_lib import (
    HIST_H,
    MotionLib,
    OBS_FRAME_DIM,
    OBS_HIST_DIM,
    SuperMimicPolicy,
    TASK,
    ManagerBasedRlEnv,
    load_env_cfg,
)


class OnnxSuperMimicActor:
    def __init__(self, onnx_path: str):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

    def __call__(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        out = self.sess.run(
            ["actions"],
            {
                "obs_hist": obs_hist.detach().cpu().numpy().astype(np.float32),
                "goal": goal.detach().cpu().numpy().astype(np.float32),
            },
        )[0]
        return torch.from_numpy(out).to(obs_hist.device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", help="SuperMimic model_XXXX.pt or .onnx")
    p.add_argument("--clips", required=True, help="Path to clips.txt")
    p.add_argument("--per-group", type=int, default=32)
    p.add_argument("--stage", type=int, default=1500)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="")
    p.add_argument("--runtime", action="store_true")
    p.add_argument("--home-deg", type=float, default=deploy_overlay.RUNTIME_HOME_DEG)
    p.add_argument("--alpha", type=float, default=deploy_overlay.RUNTIME_ACTION_ALPHA)
    p.add_argument("--miss-p", type=float, default=deploy_overlay.MEASURED_MISS_P)
    p.add_argument("--wide-dr", action="store_true")
    p.add_argument("--hw-dr", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda:0"

    mlib = MotionLib(args.clips, device=device)
    assert mlib.num_clips == len(GROUPS), f"Expected {len(GROUPS)} clips, got {mlib.num_clips}"

    tally = Tally(args.per_group)
    n = len(tally.cmd)

    env_cfg = load_env_cfg(TASK, play=True)
    env_cfg.scene.num_envs = n
    env_cfg.seed = args.seed
    for name in ("twist", "head_pose", "body_pose"):
        env_cfg.commands[name].resampling_time_range = (1e6, 1e6)
    env_cfg.commands["body_pose"].ranges = ((0.0, 0.0),) * 6
    env_cfg.curriculum.pop("body_pose_range", None)
    assert "push_robot" not in env_cfg.events

    overlay = {}
    if args.runtime:
        overlay["home_deg"] = deploy_overlay.set_home(env_cfg, args.home_deg)
    if args.wide_dr:
        overlay["dr"] = deploy_overlay.widen_dr(env_cfg)
    if args.hw_dr:
        overlay["hw_dr"] = deploy_overlay.hardware_dr(env_cfg)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    action_path = None
    if args.runtime:
        action_path = deploy_overlay.RuntimeActionPath(
            env, alpha_range=(args.alpha, args.alpha), miss_range=(args.miss_p, args.miss_p)
        )
        overlay.update(action_alpha=args.alpha, miss_p=args.miss_p)

    if args.checkpoint.endswith(".onnx"):
        actor_fn = OnnxSuperMimicActor(args.checkpoint)
        it = -1
    else:
        from supermimic_walk_lib import SuperMimicExport
        ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
        pol = SuperMimicPolicy().to(device)
        pol.load_state_dict(ck["pol"])
        pol.eval()
        # Use exact float32 SuperMimicExport on GPU so .pt eval matches float32 ONNX bit-for-bit
        actor_fn = SuperMimicExport(pol).to(device).eval()
        it = int(ck.get("iter", -1))

    env.common_step_counter = args.stage * 24 + 1
    obs_dict, _ = env.reset()

    robot = env.scene["robot"]
    servo_ids, _ = robot.find_joints(r"^(?!passive_).*")
    passive_ids, _ = robot.find_joints(r"^passive_.*")
    servo_ids_t = torch.tensor(servo_ids, dtype=torch.long, device=device)
    passive_ids_t = torch.tensor(passive_ids, dtype=torch.long, device=device)
    feet = env.scene.sensors["feet_ground_contact"]
    contacts_prev = np.zeros((n, 2), bool)

    # Map each env index to its group's reference clip start index
    clip_starts_per_env = torch.tensor(
        np.repeat(np.array(mlib.clip_starts, dtype=np.int64), args.per_group),
        dtype=torch.long,
        device=device,
    )
    clip_ends_per_env = torch.tensor(
        np.repeat(np.array([e - 1 for e in mlib.clip_ends], dtype=np.int64), args.per_group),
        dtype=torch.long,
        device=device,
    )

    obs48 = obs_dict["actor"][:, :OBS_FRAME_DIM]
    obs_hist = obs48.unsqueeze(1).repeat(1, HIST_H, 1)

    mpjpe_sum = np.zeros(n, dtype=np.float64)
    mpjpe_cnt = np.zeros(n, dtype=np.float64)
    arate_sum = np.zeros(n, dtype=np.float64)
    prev_act_np = np.zeros((n, 14), dtype=np.float32)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for t in range(env.max_episode_length):
            f_t = torch.minimum(clip_starts_per_env + t, clip_ends_per_env)
            goal = mlib.goals[f_t]
            act = actor_fn(obs_hist.reshape(n, OBS_HIST_DIM), goal)
            obs_dict, _, terminated, time_outs, _ = env.step(act)

            obs48_nxt = obs_dict["actor"][:, :OBS_FRAME_DIM]
            obs_hist = torch.cat((obs_hist[:, 1:], obs48_nxt.unsqueeze(1)), dim=1)

            fell_np = (terminated & ~time_outs).cpu().numpy()
            done_np = (terminated | time_outs).cpu().numpy()
            v = torch.cat((robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:3]), dim=1)
            contacts = (feet.data.found.reshape(n, 2, -1) > 0).any(dim=-1).cpu().numpy()

            # Compute output-shaft joint MPJPE vs reference frame f_t+1 before Tally marks fallen
            alive_before = tally.alive.copy()
            tally.add(
                t,
                fell_np,
                done_np,
                v.cpu().numpy(),
                robot.data.projected_gravity_b.cpu().numpy(),
                contacts,
                contacts_prev,
            )
            contacts_prev = contacts

            ok = alive_before & ~fell_np & ~done_np
            if t >= WARMUP and ok.any():
                f_ref = torch.minimum(f_t + 1, clip_ends_per_env)
                q_out = robot.data.joint_pos[:, servo_ids_t] + robot.data.joint_pos[:, passive_ids_t]
                q_err_deg = ((q_out - mlib.q[f_ref]).abs().mean(dim=-1) * (180.0 / math.pi)).cpu().numpy()
                act_np = act.cpu().numpy()
                da_rms = np.linalg.norm(act_np - prev_act_np, axis=1) / math.sqrt(14)
                mpjpe_sum += q_err_deg * ok
                arate_sum += da_rms * ok
                mpjpe_cnt += ok
            prev_act_np = act.cpu().numpy()

    wall = time.perf_counter() - t0
    if action_path is not None:
        overlay["observed_miss_rate"] = action_path.misses / max(1, action_path.steps)

    # Compute SuperMimic imitation summary per group
    mimic_groups = {}
    k = args.per_group
    for g, (gname, _) in enumerate(GROUPS):
        s = slice(g * k, (g + 1) * k)
        c_sum = max(mpjpe_cnt[s].sum(), 1.0)
        mimic_groups[gname] = {
            "mpjpe_deg": round(float(mpjpe_sum[s].sum() / c_sum), 3),
            "action_rate_rms": round(float(arate_sum[s].sum() / c_sum), 4),
        }
    overall_mpjpe = round(float(mpjpe_sum.sum() / max(mpjpe_cnt.sum(), 1.0)), 3)
    overall_arate = round(float(arate_sum.sum() / max(mpjpe_cnt.sum(), 1.0)), 4)

    label = " runtime-matched" if args.runtime else ""
    label += " wide-DR" if args.wide_dr else ""
    label += " hw-DR" if args.hw_dr else ""
    meta = {
        "engine": "mjwarp-supermimic",
        "checkpoint": args.checkpoint,
        "iteration": it,
        "stage": args.stage,
        "seed": args.seed,
        "eval_wall_s": round(wall, 2),
        "overlay": overlay,
        "overall_mpjpe_deg": overall_mpjpe,
        "overall_action_rate_rms": overall_arate,
        "mimic_groups": mimic_groups,
    }
    passed = tally.report(
        f"SuperMimic{label} {Path(args.checkpoint).name} (it {it}), {n} envs, MPJPE={overall_mpjpe:.2f}deg, ActRate={overall_arate:.4f}, {wall:.1f}s",
        args.out,
        meta,
    )
    print("MPJPE per group (deg):", " | ".join(f"{k}:{v['mpjpe_deg']:.2f}°" for k, v in mimic_groups.items()))
    print("WALKS" if passed else "NOT YET")
    env.close()


if __name__ == "__main__":
    main()

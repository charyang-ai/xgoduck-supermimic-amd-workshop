"""Shared SuperMimic WorldModel + Official Mjlab-Velocity-Flat-XgoDuck Environment Wrapper (14-DoF Biped).

Key properties:
1. Genuine official physics rollout: wraps ManagerBasedRlEnv('Mjlab-Velocity-Flat-XgoDuck') with
   HLS1910 BAM servo dynamics, +-1.5 deg gear backlash, and deploy_overlay (23 deg runtime home pose,
   alpha=0.45 EMA action filter, missed control periods, widened DR + targeted hardware DR).
2. Auto-reset disabled on ManagerBasedRlEnv (cfg.auto_reset = False) so post-step terminal states S_{t+1}
   are captured cleanly into the WorldModel ReplayBuffer before Reference State Initialization (RSI).
3. SE(2)-equivariant Differentiable WorldModel(inv(S_t), filt_t, filt_{t-1}, xi_norm) -> S_{t+1},
   differentiating directly through the analytic runtime EMA action filter filt_t = alpha * filt_{t-1} + (1 - alpha) * a_t.
4. Deployable sensor-only SuperMimicPolicy(obs_hist[4x48], goal[10x37]) -> raw_action[14]: requires ONLY
   onboard 6-axis IMU + 14 servo encoders + reference clip frame table (zero mocap / magnetometer / odometry).
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import os
_SCRIPTS_DIR = Path(__file__).resolve().parent
_WORKSHOP_ROOT = _SCRIPTS_DIR.parent
for _p in (
    _SCRIPTS_DIR,
    _WORKSHOP_ROOT / "vendor" / "xgoduck_rl" / "src",
    _WORKSHOP_ROOT / "vendor" / "xgoduck_rl" / "vendor" / "bam",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
if os.environ.get("XGODUCK_RL_ROOT"):
    sys.path.insert(0, os.environ["XGODUCK_RL_ROOT"])

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp
import warp._src.context as warp_context
import mujoco_warp as mjwarp

if not hasattr(wp, "context"):
    wp.context = warp_context
_put_model = mjwarp.put_model


def _put_model_hip(*args, **kwargs):
    model = _put_model(*args, **kwargs)
    model.opt.graph_conditional = False
    return model


mjwarp.put_model = _put_model_hip

import mjlab.tasks  # noqa: E402,F401
import mjlab_microduck  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.sim.sim import Simulation  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

import deploy_overlay  # noqa: E402

Simulation._should_use_cuda_graph = lambda self: False

TASK = "Mjlab-Velocity-Flat-XgoDuck"
NUM_J = 14
ACTION_SCALE = 1.0  # Official XgoDuck walk JointPositionActionCfg uses scale=1.0

# State S = (p[3], R[3,3], v[3], w[3], q[14], qd[14]) -> flat dim 46
STATE_DIM = 3 + 9 + 3 + 3 + NUM_J + NUM_J  # 46
INV_DIM = 1 + 6 + 3 + 3 + NUM_J + NUM_J    # 41
XI_DIM = 10                                 # alpha(1), miss_p(1), trunk_ipos(3), subtree_mass(1), foot_fric(1), armature(1), kp_scale(1), fric_scale(1)
WM_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J      # 40

HIST_H = 4
OBS_FRAME_DIM = 3 + 3 + NUM_J + NUM_J + NUM_J  # 48: [wb(3), pg(3), q_rel(14), qd(14), prev_raw_act(14)]
OBS_HIST_DIM = HIST_H * OBS_FRAME_DIM          # 192

GOAL_K = 10
GOAL_STRIDE = 2                                # 10 frames * 2 * 0.02s = 0.40s future window
GOAL_FRAME_DIM = NUM_J + NUM_J + 3 + 3 + 3     # 37: [q_rel_ref(14), qd_ref(14), vb_ref(3), wb_ref(3), pg_ref(3)]
GOAL_FLAT_DIM = GOAL_K * GOAL_FRAME_DIM        # 370

AMP_DTYPE: torch.dtype | None = torch.bfloat16


def wm_err_floor(device: str | torch.device) -> torch.Tensor:
    # Calibrated by Bryson's Rule (~1/4 of p95 20ms step delta on official BAM+backlash reference clips)
    return torch.cat(
        (
            torch.full((3,), 2.0e-3),       # dp_loc (m)
            torch.full((3,), 1.2e-2),       # dtheta (rad)
            torch.full((3,), 2.0e-2),       # dv (m/s)
            torch.full((3,), 1.5e-1),       # dw (rad/s)
            torch.full((NUM_J,), 2.0e-2),   # dq (rad)
            torch.full((NUM_J,), 5.0e-1),   # dqd (rad/s; passive backlash hinges chatter +-2 rad/s)
        )
    ).to(device)


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    w, x, y, z = q.unbind(-1)
    tx, ty, tz = 2.0 * x, 2.0 * y, 2.0 * z
    twx, twy, twz = tx * w, ty * w, tz * w
    txx, txy, txz = tx * x, ty * x, tz * x
    tyy, tyz, tzz = ty * y, tz * y, tz * z
    return torch.stack(
        (
            1.0 - (tyy + tzz), txy - twz, txz + twy,
            txy + twz, 1.0 - (txx + tzz), tyz - twx,
            txz - twy, tyz + twx, 1.0 - (txx + tyy),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def mat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrix [..., 3, 3] to unit quaternion wxyz [..., 4]."""
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    tr = m00 + m11 + m22
    w = torch.sqrt(torch.clamp(tr + 1.0, min=1e-8)) * 0.5
    x = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=1e-8)) * 0.5
    y = torch.sqrt(torch.clamp(1.0 - m00 + m11 - m22, min=1e-8)) * 0.5
    z = torch.sqrt(torch.clamp(1.0 - m00 - m11 + m22, min=1e-8)) * 0.5
    x = torch.copysign(x, m21 - m12)
    y = torch.copysign(y, m02 - m20)
    z = torch.copysign(z, m10 - m01)
    q = torch.stack((w, x, y, z), dim=-1)
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def yaw_mat(R: torch.Tensor) -> torch.Tensor:
    yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    c, s = torch.cos(yaw), torch.sin(yaw)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, o), dim=-1).reshape(*R.shape[:-2], 3, 3)


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    theta = w.norm(dim=-1, keepdim=True)
    small = theta < 1e-4
    t2 = theta * theta
    A = torch.where(small, 1.0 - t2 / 6.0, torch.sin(theta) / theta.clamp(min=1e-8))
    B = torch.where(small, 0.5 - t2 / 24.0, (1.0 - torch.cos(theta)) / t2.clamp(min=1e-8))
    wx, wy, wz = w.unbind(-1)
    z = torch.zeros_like(wx)
    K = torch.stack((z, -wz, wy, wz, z, -wx, -wy, wx, z), dim=-1).reshape(*w.shape[:-1], 3, 3)
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    return I + A.unsqueeze(-1) * K + B.unsqueeze(-1) * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    tr = (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0) * 0.5
    cos_t = tr.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta = torch.acos(cos_t)
    small = theta < 1e-3
    scale = torch.where(small, 0.5 + theta * theta / 12.0, theta / (2.0 * torch.sin(theta).clamp(min=1e-6)))
    v = torch.stack(
        (R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]),
        dim=-1,
    )
    return scale.unsqueeze(-1) * v


def projected_gravity(R: torch.Tensor) -> torch.Tensor:
    # Gravity in world frame is [0, 0, -1], so R^T @ [0, 0, -1] = -R[:, 2, :]
    return -R[..., 2, :]


def flatten_state(S: tuple[torch.Tensor, ...]) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, R.reshape(*p.shape[:-1], 9), v, w, q, qd), dim=-1)


def unflatten_state(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    p, r9, v, w, q, qd = x.split((3, 9, 3, 3, NUM_J, NUM_J), dim=-1)
    return p, r9.reshape(*x.shape[:-1], 3, 3), v, w, q, qd


def invariant_features(S: tuple[torch.Tensor, ...]) -> torch.Tensor:
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    R_loc = H.transpose(-1, -2) @ R
    R6 = R_loc[..., :2].reshape(*p.shape[:-1], 6)
    Rt = R.transpose(-1, -2)
    vb = (Rt @ v.unsqueeze(-1)).squeeze(-1)
    wb = (Rt @ w.unsqueeze(-1)).squeeze(-1)
    return torch.cat((p[..., 2:3], R6, vb, wb, q, qd), dim=-1)


def obs_frame(
    S: tuple[torch.Tensor, ...],
    prev_raw_act: torch.Tensor,
    default_q: torch.Tensor,
    enc_bias: torch.Tensor | None = None,
    imu_rot: torch.Tensor | None = None,
    add_noise: bool = False,
) -> torch.Tensor:
    _, R, _, w, q, qd = S
    wb = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
    pg = projected_gravity(R)
    if imu_rot is not None:
        wb = (imu_rot @ wb.unsqueeze(-1)).squeeze(-1)
        pg = (imu_rot @ pg.unsqueeze(-1)).squeeze(-1)
    q_rel = (q + enc_bias - default_q) if enc_bias is not None else (q - default_q)
    if add_noise:
        # Matches official Microduck velocity uniform sensor corruption magnitudes
        wb = wb + torch.empty_like(wb).uniform_(-0.15, 0.15)
        pg = pg + torch.empty_like(pg).uniform_(-0.04, 0.04)
        q_rel = q_rel + torch.empty_like(q_rel).uniform_(-0.015, 0.015)
        qd = qd + torch.empty_like(qd).uniform_(-0.50, 0.50)
    return torch.cat((wb, pg, q_rel, qd, prev_raw_act), dim=-1)


class RunningNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        xf = x.detach().float().reshape(-1, x.shape[-1])
        if xf.shape[0] < 2:
            return
        b_mean = xf.mean(0)
        b_var = xf.var(0, unbiased=False)
        b_cnt = float(xf.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        self.mean.copy_(self.mean + delta * (b_cnt / tot))
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        m2 = m_a + m_b + (delta * delta) * (self.count * b_cnt / tot)
        self.var.copy_((m2 / tot).clamp(min=1e-6))
        self.count.copy_(tot)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std()).clamp(-10.0, 10.0)

    def unnorm(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.std() + self.mean


def mlp(in_dim: int, hidden: list[int], out_dim: int, act=nn.SiLU, layer_norm: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden:
        layers.append(nn.Linear(cur, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is not None and x.is_cuda:
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
            return net(x).float()
    return net(x)


class WorldModel(nn.Module):
    """SE(2)-equivariant Differentiable WorldModel over (inv(S), filt_t, filt_{t-1}, xi_norm)."""

    def __init__(self, q_lo: torch.Tensor, q_hi: torch.Tensor, hidden=(512, 512, 512)):
        super().__init__()
        in_dim = INV_DIM + NUM_J + NUM_J + XI_DIM
        self.in_norm = RunningNorm(in_dim)
        self.out_norm = RunningNorm(WM_OUT)
        self.xi_norm = RunningNorm(XI_DIM)
        self.register_buffer("q_lo", q_lo.clone().float())
        self.register_buffer("q_hi", q_hi.clone().float())
        self.net = mlp(in_dim, list(hidden), WM_OUT, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def state_error(S_pred: tuple[torch.Tensor, ...], S_true: tuple[torch.Tensor, ...]) -> torch.Tensor:
        pp, Rp, vp, wp_, qp, qdp = S_pred
        pt, Rt, vt, wt, qt, qdt = S_true
        Ht = yaw_mat(Rt).transpose(-1, -2)
        Rtt = Rt.transpose(-1, -2)
        ep = (Ht @ (pp - pt).unsqueeze(-1)).squeeze(-1)
        er = so3_log(Rtt @ Rp)
        ev = (Ht @ (vp - vt).unsqueeze(-1)).squeeze(-1)
        ew = (Rtt @ (wp_ - wt).unsqueeze(-1)).squeeze(-1)
        eq = qp - qt
        eqd = qdp - qdt
        return torch.cat((ep, er, ev, ew, eq, eqd), dim=-1)

    @staticmethod
    def compute_target_delta(S0: tuple[torch.Tensor, ...], S1: tuple[torch.Tensor, ...]) -> torch.Tensor:
        p0, R0, v0, w0, q0, qd0 = S0
        p1, R1, v1, w1, q1, qd1 = S1
        H0t = yaw_mat(R0).transpose(-1, -2)
        R0t = R0.transpose(-1, -2)
        dp_loc = (H0t @ (p1 - p0).unsqueeze(-1)).squeeze(-1)
        dtheta = so3_log(R0t @ R1)
        dv_loc = (H0t @ (v1 - v0).unsqueeze(-1)).squeeze(-1)
        dw_body = (R0t @ (w1 - w0).unsqueeze(-1)).squeeze(-1)
        dq = q1 - q0
        dqd = qd1 - qd0
        return torch.cat((dp_loc, dtheta, dv_loc, dw_body, dq, dqd), dim=-1)

    def step(
        self,
        S: tuple[torch.Tensor, ...],
        filt_act: torch.Tensor,
        prev_filt_act: torch.Tensor,
        xi_raw: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        p, R, v, w, q, qd = S
        xi_n = self.xi_norm(xi_raw)
        x = torch.cat((invariant_features(S), filt_act, prev_filt_act, xi_n), dim=-1)
        delta = self.out_norm.unnorm(run_mlp(self.net, self.in_norm(x)))
        dp_loc, dtheta, dv_loc, dw_body, dq, dqd = delta.split((3, 3, 3, 3, NUM_J, NUM_J), dim=-1)
        H = yaw_mat(R)
        p1 = p + (H @ dp_loc.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dtheta.clamp(-0.6, 0.6))
        v1 = (v + (H @ dv_loc.unsqueeze(-1)).squeeze(-1)).clamp(-4.0, 4.0)
        w1 = (w + (R @ dw_body.unsqueeze(-1)).squeeze(-1)).clamp(-20.0, 20.0)
        q1 = (q + dq).clamp(self.q_lo, self.q_hi)
        qd1 = (qd + dqd).clamp(-35.0, 35.0)
        return (p1, R1, v1, w1, q1, qd1)


class MotionLib:
    """Reference walking motion library recorded from official XgoDuck teacher policy."""

    def __init__(self, clips_txt: str | Path, device: str | torch.device):
        clips_txt = Path(clips_txt)
        base = clips_txt.parent
        paths = [base / line.strip() for line in clips_txt.read_text().splitlines() if line.strip()]
        assert len(paths) > 0, f"No clips in {clips_txt}"

        p_l, quat_l, v_l, w_l, vb_l, wb_l, pg_l = [], [], [], [], [], [], []
        q_l, qd_l, sp_l, bp_l, ra_l, fa_l, cmd_l = [], [], [], [], [], [], []
        self.clip_names: list[str] = []
        self.clip_groups: list[str] = []
        self.clip_starts: list[int] = []
        self.clip_ends: list[int] = []
        default_q_np = None
        cursor = 0

        for pth in paths:
            d = np.load(pth)
            T = int(d["root_pos"].shape[0])
            if default_q_np is None:
                default_q_np = d["default_q"].astype(np.float32)
            p_l.append(d["root_pos"])
            quat_l.append(d["root_quat"])
            v_l.append(d["root_lin_vel"])
            w_l.append(d["root_ang_vel"])
            vb_l.append(d["root_lin_vel_b"])
            wb_l.append(d["root_ang_vel_b"])
            pg_l.append(d["projected_gravity"])
            q_l.append(d["dof_pos"])
            qd_l.append(d["dof_vel"])
            sp_l.append(d["servo_pos"])
            bp_l.append(d["backlash_pos"])
            ra_l.append(d["raw_action"])
            fa_l.append(d["filt_action"])
            cmd = d["cmd"].astype(np.float32)
            cmd_l.append(np.repeat(cmd[None, :], T, axis=0))
            self.clip_names.append(pth.stem)
            self.clip_groups.append(str(d["group"]))
            self.clip_starts.append(cursor)
            self.clip_ends.append(cursor + T)
            cursor += T

        self.num_clips = len(paths)
        self.total_frames = cursor
        self.device = torch.device(device)
        self.default_q = torch.tensor(default_q_np, dtype=torch.float32, device=self.device)

        self.p = torch.tensor(np.concatenate(p_l, 0), dtype=torch.float32, device=self.device)
        self.quat = torch.tensor(np.concatenate(quat_l, 0), dtype=torch.float32, device=self.device)
        self.R = quat_to_mat(self.quat)
        self.v = torch.tensor(np.concatenate(v_l, 0), dtype=torch.float32, device=self.device)
        self.w = torch.tensor(np.concatenate(w_l, 0), dtype=torch.float32, device=self.device)
        self.vb = torch.tensor(np.concatenate(vb_l, 0), dtype=torch.float32, device=self.device)
        self.wb = torch.tensor(np.concatenate(wb_l, 0), dtype=torch.float32, device=self.device)
        self.pg = torch.tensor(np.concatenate(pg_l, 0), dtype=torch.float32, device=self.device)
        self.q = torch.tensor(np.concatenate(q_l, 0), dtype=torch.float32, device=self.device)
        self.qd = torch.tensor(np.concatenate(qd_l, 0), dtype=torch.float32, device=self.device)
        self.servo_pos = torch.tensor(np.concatenate(sp_l, 0), dtype=torch.float32, device=self.device)
        self.backlash_pos = torch.tensor(np.concatenate(bp_l, 0), dtype=torch.float32, device=self.device)
        self.raw_act = torch.tensor(np.concatenate(ra_l, 0), dtype=torch.float32, device=self.device)
        self.filt_act = torch.tensor(np.concatenate(fa_l, 0), dtype=torch.float32, device=self.device)
        self.cmd = torch.tensor(np.concatenate(cmd_l, 0), dtype=torch.float32, device=self.device)

        clip_start_arr = np.zeros(cursor, dtype=np.int64)
        clip_end_arr = np.zeros(cursor, dtype=np.int64)
        valid_starts = []
        startup_starts = []
        margin = GOAL_K * GOAL_STRIDE + 30
        for s, e in zip(self.clip_starts, self.clip_ends):
            clip_start_arr[s:e] = s
            clip_end_arr[s:e] = e - 1
            hi = max(s + 1, e - margin)
            valid_starts.extend(range(s, hi))
            startup_starts.extend(range(s, min(s + 50, hi)))

        self.clip_start_of = torch.tensor(clip_start_arr, dtype=torch.long, device=self.device)
        self.clip_end_of = torch.tensor(clip_end_arr, dtype=torch.long, device=self.device)
        self.valid_starts = torch.tensor(valid_starts, dtype=torch.long, device=self.device)
        self.startup_starts = torch.tensor(startup_starts, dtype=torch.long, device=self.device)

        # Precompute sensor-only future goal table [TotalFrames, GOAL_FLAT_DIM] for O(1) GPU lookup
        all_f = torch.arange(cursor, dtype=torch.long, device=self.device)
        k_offs = torch.arange(1, GOAL_K + 1, dtype=torch.long, device=self.device) * GOAL_STRIDE
        fk = torch.minimum(all_f.unsqueeze(-1) + k_offs.unsqueeze(0), self.clip_end_of.unsqueeze(-1))
        per_frame_feat = torch.cat(
            (self.q - self.default_q, self.qd, self.vb, self.wb, self.pg), dim=-1
        )  # [TotalFrames, 37]
        self.goals = per_frame_feat[fk].reshape(cursor, GOAL_FLAT_DIM).contiguous()

    def sample_rsi(self, n: int, startup_prob: float = 0.25) -> torch.Tensor:
        u = torch.rand(n, device=self.device) < startup_prob
        f_any = self.valid_starts[torch.randint(0, len(self.valid_starts), (n,), device=self.device)]
        f_st = self.startup_starts[torch.randint(0, len(self.startup_starts), (n,), device=self.device)]
        return torch.where(u, f_st, f_any)

    def get_frame_state(self, f: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (self.p[f], self.R[f], self.v[f], self.w[f], self.q[f], self.qd[f])

    def get_prev_actions(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        is_first = f <= self.clip_start_of[f]
        f_prev = (f - 1).clamp(min=0)
        z = torch.zeros(f.shape[0], NUM_J, device=self.device)
        ra = torch.where(is_first.unsqueeze(-1), z, self.raw_act[f_prev])
        fa = torch.where(is_first.unsqueeze(-1), z, self.filt_act[f_prev])
        return ra, fa


def reanchor_state_frame(S0: tuple[torch.Tensor, ...], S_ref0: tuple[torch.Tensor, ...]):
    """Compute detached horizontal SE(2) re-anchoring transform at the start of an imagination window."""
    p0, R0 = S0[0].detach(), S0[1].detach()
    pr0, Rr0 = S_ref0[0].detach(), S_ref0[1].detach()
    H_align = yaw_mat(R0) @ yaw_mat(Rr0).transpose(-1, -2)
    return p0[..., :2], pr0[..., :2], H_align


def reward_and_term(
    S: tuple[torch.Tensor, ...],
    S_ref: tuple[torch.Tensor, ...],
    a: torch.Tensor,
    a_prev: torch.Tensor,
    anch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-anchored SuperMimic tracking reward + differentiable soft termination."""
    p, R, v, w, q, qd = S
    pr, Rr, vr, wr, qr, qdr = S_ref
    p0_xy, pr0_xy, H_align = anch

    # Re-anchor reference XY displacement and yaw to window start (p0_xy, yaw(R0))
    dpr_xy = pr[..., :2] - pr0_xy
    pr_anch_xy = p0_xy + (H_align[..., :2, :2] @ dpr_xy.unsqueeze(-1)).squeeze(-1)
    Rr_anch = H_align @ Rr

    Rt, Rrt = R.transpose(-1, -2), Rr.transpose(-1, -2)
    vb = (Rt @ v.unsqueeze(-1)).squeeze(-1)
    vbr = (Rrt @ vr.unsqueeze(-1)).squeeze(-1)
    wb = (Rt @ w.unsqueeze(-1)).squeeze(-1)
    wbr = (Rrt @ wr.unsqueeze(-1)).squeeze(-1)
    pg = projected_gravity(R)

    r_z = 2.0 * torch.exp(-((p[..., 2] - pr[..., 2]) ** 2) / 0.0004) - 4.0 * F.smooth_l1_loss(
        p[..., 2], pr[..., 2], reduction="none", beta=0.01
    )
    r_xy = 1.2 * torch.exp(-((p[..., :2] - pr_anch_xy) ** 2).sum(-1) / 0.015)
    rot_err_sq = (so3_log(Rt @ Rr_anch) ** 2).sum(-1)
    r_rot = 2.6 * torch.exp(-rot_err_sq / 0.10) - 0.8 * rot_err_sq
    r_vb = 1.8 * torch.exp(-((vb - vbr) ** 2).sum(-1) / 0.08) - 1.2 * F.smooth_l1_loss(
        vb, vbr, reduction="none", beta=0.06
    ).sum(-1)
    r_wb = 1.2 * torch.exp(-((wb - wbr) ** 2).sum(-1) / 0.25) - 0.4 * F.smooth_l1_loss(
        wb, wbr, reduction="none", beta=0.15
    ).sum(-1)
    r_q = 3.5 * torch.exp(-((q - qr) ** 2).mean(-1) / 0.04) - 2.5 * F.smooth_l1_loss(
        q, qr, reduction="none", beta=0.05
    ).mean(-1)
    r_qd = 0.8 * torch.exp(-((qd - qdr) ** 2).mean(-1) / 3.0)
    r_ang_damp = -0.08 * ((wb[..., 0] - wbr[..., 0]) ** 2 + (wb[..., 1] - wbr[..., 1]) ** 2)
    r_pen = -0.15 * ((a - a_prev) ** 2).mean(-1) - 0.015 * (a ** 2).mean(-1)

    rew = 0.1 * (0.8 + r_z + r_xy + r_rot + r_vb + r_wb + r_q + r_qd + r_ang_damp + r_pen).clamp(-5.0, 15.0)
    # Reference clips stay >= 0.1304 m and pg_z <= -0.980; sharp 4.5 mm / 49 deg fall boundary gives >99% 20-step survival on-manifold
    d_z = torch.sigmoid(220.0 * (0.095 - p[..., 2]))
    d_tilt = torch.sigmoid(30.0 * (pg[..., 2] + 0.65))
    soft_d = torch.clamp(d_z + d_tilt - d_z * d_tilt, 0.0, 1.0)
    return rew, soft_d


class SuperMimicPolicy(nn.Module):
    """Goal-conditioned SuperMimic Actor: (obs_hist[192], goal[370]) -> raw_action[14]."""

    def __init__(self, z_dim: int = 64):
        super().__init__()
        self.obs_norm = RunningNorm(OBS_HIST_DIM)
        self.goal_norm = RunningNorm(GOAL_FLAT_DIM)
        self.encoder = mlp(GOAL_FLAT_DIM, [256, 128], z_dim, act=nn.SiLU, layer_norm=True)
        self.decoder = mlp(OBS_HIST_DIM + z_dim, [512, 256, 128], NUM_J, act=nn.ELU, layer_norm=True)
        nn.init.uniform_(self.decoder[-1].weight, -0.01, 0.01)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(run_mlp(self.encoder, self.goal_norm(goal)))
        return 2.0 * torch.tanh(run_mlp(self.decoder, torch.cat((self.obs_norm(obs_hist), z), dim=-1)))


class SuperMimicExport(nn.Module):
    """Self-contained float32 ONNX export wrapper baking RunningNorm statistics."""

    def __init__(self, pol: SuperMimicPolicy):
        super().__init__()
        self.register_buffer("o_mean", pol.obs_norm.mean.detach().clone().cpu().float())
        self.register_buffer("o_std", pol.obs_norm.std().detach().clone().cpu().float())
        self.register_buffer("g_mean", pol.goal_norm.mean.detach().clone().cpu().float())
        self.register_buffer("g_std", pol.goal_norm.std().detach().clone().cpu().float())
        self.encoder = copy.deepcopy(pol.encoder).cpu().float()
        self.decoder = copy.deepcopy(pol.decoder).cpu().float()

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        o_n = ((obs_hist - self.o_mean) / self.o_std).clamp(-10.0, 10.0)
        g_n = ((goal - self.g_mean) / self.g_std).clamp(-10.0, 10.0)
        z = torch.tanh(self.encoder(g_n))
        return 2.0 * torch.tanh(self.decoder(torch.cat((o_n, z), dim=-1)))


class SuperMimicCritic(nn.Module):
    """Privileged Value Critic over invariant state + previous actions + goal + DR context."""

    def __init__(self, hidden=(512, 256, 128)):
        super().__init__()
        self.in_dim = INV_DIM + NUM_J + NUM_J + GOAL_FLAT_DIM + XI_DIM
        self.norm = RunningNorm(self.in_dim)
        self.net = mlp(self.in_dim, list(hidden), 1, act=nn.ELU, layer_norm=True)

    def features(
        self,
        S: tuple[torch.Tensor, ...],
        prev_raw_act: torch.Tensor,
        prev_filt_act: torch.Tensor,
        goal: torch.Tensor,
        xi_raw: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat((invariant_features(S), prev_raw_act, prev_filt_act, goal, xi_raw), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, self.norm(x)).squeeze(-1)


class OfficialWalkSuperMimicEnv:
    """Wraps Official ManagerBasedRlEnv('Mjlab-Velocity-Flat-XgoDuck') for SuperMimic RSI + DR rollouts."""

    def __init__(
        self,
        num_envs: int,
        device: str,
        seed: int = 42,
        max_steps: int = 400,
        home_deg: float = 23.0,
        alpha_range: tuple[float, float] = (0.35, 0.55),
        miss_range: tuple[float, float] = (0.0, 0.30),
        wide_dr: bool = True,
        hw_dr: bool = True,
        play_mode: bool = False,
    ):
        self.num_envs = num_envs
        self.device = device
        self.max_steps = max_steps

        cfg = load_env_cfg(TASK, play=play_mode)
        cfg.scene.num_envs = num_envs
        cfg.seed = seed
        cfg.auto_reset = False
        cfg.episode_length_s = 1e6  # Managed explicitly by our RSI episode counter

        # Freeze unused velocity/pose commands and disable random velocity pushes during clip tracking
        for cname in ("twist", "head_pose", "body_pose"):
            if cname in cfg.commands:
                cfg.commands[cname].resampling_time_range = (1e6, 1e6)
        if "head_pose" in cfg.commands:
            cfg.commands["head_pose"].ranges = ((0.0, 0.0),) * 4
        if "body_pose" in cfg.commands:
            cfg.commands["body_pose"].ranges = ((0.0, 0.0),) * 6
        cfg.events.pop("push_robot", None)
        cfg.curriculum.clear()

        # Apply real-robot runtime pose + widened & targeted hardware DR
        deploy_overlay.set_home(cfg, home_deg)
        if wide_dr:
            deploy_overlay.widen_dr(cfg)
        if hw_dr:
            deploy_overlay.hardware_dr(cfg)
        else:
            # Ensure full-stage CoM DR if not using wide_dr
            if "randomize_com" in cfg.events:
                cfg.events["randomize_com"].params["ranges"] = (-0.015, 0.015)

        self.env = ManagerBasedRlEnv(cfg=cfg, device=device)
        self.action_path = deploy_overlay.RuntimeActionPath(
            self.env, alpha_range=alpha_range, miss_range=miss_range
        )
        self.robot = self.env.scene["robot"]
        self.origins = self.env.scene.env_origins

        servo_ids, self.joint_names = self.robot.find_joints(r"^(?!passive_).*")
        passive_ids, _ = self.robot.find_joints(r"^passive_.*")
        self.servo_ids = torch.tensor(servo_ids, dtype=torch.long, device=device)
        self.passive_ids = torch.tensor(passive_ids, dtype=torch.long, device=device)
        self.default_q = self.robot.data.default_joint_pos[0, self.servo_ids].clone()

        limits = self.robot.data.joint_pos_limits[0, self.servo_ids]
        self.q_lo = limits[:, 0].clone()
        self.q_hi = limits[:, 1].clone()

        # Indices in MJModel for privileged DR context extraction
        mj_m = self.env.sim.mj_model
        self.trunk_bid = mj_m.body("robot/trunk_base").id
        self.foot_gids = [
            mj_m.geom("robot/left_foot_collision").id,
            mj_m.geom("robot/right_foot_collision").id,
        ]
        self.servo_dof_adrs = [int(mj_m.jnt_dofadr[mj_m.joint("robot/" + n).id]) for n in self.joint_names]

        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.xi = torch.zeros(num_envs, XI_DIM, dtype=torch.float32, device=device)
        self.env.reset()
        self._refresh_xi()

    def _wp_model(self):
        for attr in ("wp_model", "model", "_wp_model"):
            m = getattr(self.env.sim, attr, None)
            if m is not None and hasattr(m, "body_ipos"):
                return m
        raise AttributeError(f"Could not find mujoco_warp Model on Simulation: {dir(self.env.sim)}")

    @torch.no_grad()
    def _refresh_xi(self, env_ids: torch.Tensor | slice = slice(None)) -> None:
        m_wp = self._wp_model()
        ipos = wp.to_torch(m_wp.body_ipos)[env_ids, self.trunk_bid, :]
        smass = wp.to_torch(m_wp.body_subtreemass)[env_ids, self.trunk_bid : self.trunk_bid + 1]
        gfric = wp.to_torch(m_wp.geom_friction)[env_ids][:, self.foot_gids, 0].mean(-1, keepdim=True)
        darm = wp.to_torch(m_wp.dof_armature)[env_ids][:, self.servo_dof_adrs].mean(-1, keepdim=True)
        act0 = self.robot.actuators[0]
        base_act = getattr(act0, "base_actuator", act0)
        n_sub = ipos.shape[0]
        kp_s = getattr(base_act, "kp_scale", torch.ones(self.num_envs, 1, device=self.device))[env_ids]
        fr_s = getattr(base_act, "friction_scale", torch.ones(self.num_envs, 1, device=self.device))[env_ids]
        if kp_s.shape[-1] > 1:
            kp_s = kp_s.mean(-1, keepdim=True)
        if fr_s.shape[-1] > 1:
            fr_s = fr_s.mean(-1, keepdim=True)
        self.xi[env_ids] = torch.cat(
            (
                self.action_path.alpha[env_ids],
                self.action_path.miss_p[env_ids],
                ipos,
                smass,
                gfric,
                darm,
                kp_s.reshape(n_sub, 1),
                fr_s.reshape(n_sub, 1),
            ),
            dim=-1,
        ).float()

    def get_encoder_bias(self) -> torch.Tensor:
        eb = getattr(self.robot.data, "encoder_bias", None)
        if eb is None:
            return torch.zeros(self.num_envs, NUM_J, device=self.device)
        return eb[:, self.servo_ids].clone()

    def get_state(self) -> tuple[torch.Tensor, ...]:
        d = self.robot.data
        p = (d.root_link_pos_w - self.origins).clone()
        R = quat_to_mat(d.root_link_quat_w)
        v = d.root_link_lin_vel_w.clone()
        w = d.root_link_ang_vel_w.clone()
        q = (d.joint_pos[:, self.servo_ids] + d.joint_pos[:, self.passive_ids]).clone()
        qd = (d.joint_vel[:, self.servo_ids] + d.joint_vel[:, self.passive_ids]).clone()
        return (p, R, v, w, q, qd)

    def get_sensor_obs48(self) -> torch.Tensor:
        return self.env.obs_buf["actor"][:, :OBS_FRAME_DIM].clone()

    @torch.no_grad()
    def reset_to_frames(self, env_ids: torch.Tensor, mlib: MotionLib, f_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        # 1. Re-sample per-episode DR events and clear actuator/manager buffers
        self.env._reset_idx(env_ids)

        # 2. Overwrite root pose & velocity to reference clip frame f_ids (+1.5 mm clearance for link DR)
        pos_w = mlib.p[f_ids] + self.origins[env_ids]
        pos_w = pos_w.clone()
        pos_w[:, 2] += 0.0015
        root_pose = torch.cat((pos_w, mlib.quat[f_ids]), dim=-1)
        root_vel = torch.cat((mlib.v[f_ids], mlib.w[f_ids]), dim=-1)
        self.robot.write_root_link_pose_to_sim(root_pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(root_vel, env_ids=env_ids)

        # 3. Overwrite servo & passive backlash joint states purely from kinematic reference dof_pos/dof_vel
        z_pass = torch.zeros_like(mlib.qd[f_ids])
        self.robot.write_joint_state_to_sim(
            mlib.q[f_ids], mlib.qd[f_ids], joint_ids=self.servo_ids, env_ids=env_ids
        )
        self.robot.write_joint_state_to_sim(
            z_pass, z_pass, joint_ids=self.passive_ids, env_ids=env_ids
        )

        # 4. Purely kinematic warm-start of action filter & previous action (no teacher actions required)
        is_first = (f_ids <= mlib.clip_start_of[f_ids]).unsqueeze(-1)
        kin_offset = torch.where(is_first, torch.zeros_like(mlib.q[f_ids]), mlib.q[f_ids] - self.default_q)
        self.action_path.filt[env_ids] = kin_offset
        am = self.env.action_manager
        am._action[env_ids] = kin_offset
        am._prev_action[env_ids] = kin_offset
        am._prev_prev_action[env_ids] = kin_offset
        for term in am._terms.values():
            term.process_actions(self.action_path.filt)

        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        self.env.sim.sense()
        self.env.obs_buf = self.env.observation_manager.compute(update_history=True)
        self.step_count[env_ids] = 0
        self._refresh_xi(env_ids)

    @torch.no_grad()
    @staticmethod
    def compute_target_delta(S0: tuple[torch.Tensor, ...], S1: tuple[torch.Tensor, ...]) -> torch.Tensor:
        p0, R0, v0, w0, q0, qd0 = S0
        p1, R1, v1, w1, q1, qd1 = S1
        H0t = yaw_mat(R0).transpose(-1, -2)
        R0t = R0.transpose(-1, -2)
        dp_loc = (H0t @ (p1 - p0).unsqueeze(-1)).squeeze(-1)
        dtheta = so3_log(R0t @ R1)
        dv_loc = (H0t @ (v1 - v0).unsqueeze(-1)).squeeze(-1)
        dw_body = (R0t @ (w1 - w0).unsqueeze(-1)).squeeze(-1)
        dq = q1 - q0
        dqd = qd1 - qd0
        return torch.cat((dp_loc, dtheta, dv_loc, dw_body, dq, dqd), dim=-1)

    def step(self, raw_action: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step BAM+backlash+EMA physics; return (S1, filt_applied, obs48, fell_or_timeout)."""
        _, _, terminated, time_outs, _ = self.env.step(raw_action)
        self.step_count += 1
        S1 = self.get_state()
        p, R, _, _, q, _ = S1
        gz = projected_gravity(R)[..., 2]
        bad = (~torch.isfinite(p).all(-1)) | (~torch.isfinite(q).all(-1))
        fell = terminated | bad | (gz > -0.50) | (p[..., 2] < 0.085)
        done = fell | time_outs | (self.step_count >= self.max_steps)
        return S1, self.action_path.filt.clone(), self.get_sensor_obs48(), done

    def close(self) -> None:
        self.env.close()

"""Walk-eval protocol shared by the MotrixSim and mjlab/MJWarp evals (numpy only).

One 20 s episode per env, pushes off, head/body commands zero, one fixed velocity command per env group.
An env counts as fallen at its first non-timeout termination; its later steps are ignored.
"""
import json
from pathlib import Path

import numpy as np

GROUPS = (("stand", (0.0, 0.0, 0.0)), ("+vx", (0.3, 0.0, 0.0)), ("-vx", (-0.3, 0.0, 0.0)),
          ("+vy", (0.0, 0.2, 0.0)), ("-vy", (0.0, -0.2, 0.0)), ("+yaw", (0.0, 0.0, 1.0)),
          ("-yaw", (0.0, 0.0, -1.0)), ("arc", (0.3, 0.0, 0.5)))
WARMUP = 50     # control steps (1 s) excluded from tracking stats
CTRL_DT = 0.02


def group_commands(k):
    """(len(GROUPS) * k, 3) twist commands, k consecutive envs per group."""
    return np.repeat(np.array([c for _, c in GROUPS], np.float32), k, axis=0)


def tolerance(c):
    """Pass band on the episode-mean velocity: 20% of the command, at least 0.05 m/s or 0.1 rad/s."""
    return (max(0.05, 0.2 * abs(c[0])), max(0.05, 0.2 * abs(c[1])), max(0.1, 0.2 * abs(c[2])))


class Tally:
    """Per-env accumulators over alive, post-warm-up control steps."""

    def __init__(self, k):
        self.k = k
        self.cmd = group_commands(k)
        n = len(self.cmd)
        self.alive = np.ones(n, bool)
        self.fell_at = np.full(n, -1)
        self.cnt = np.zeros(n)
        self.v_sum = np.zeros((n, 3))
        self.err_sum = np.zeros((n, 3))
        self.tilt_sum = np.zeros(n)
        self.tilt_max = np.zeros(n)
        self.single = np.zeros(n)
        self.touchdowns = np.zeros(n)

    def add(self, t, fell, done, v, grav, contacts, contacts_prev):
        """fell/done (n,) bool after step t; v = body (vx, vy, wz); grav = projected gravity; contacts (n, 2)."""
        self.fell_at[self.alive & fell] = t
        self.alive &= ~fell
        ok = self.alive & ~done
        if t < WARMUP or not ok.any():
            return
        tilt = np.degrees(np.arctan2(np.linalg.norm(grav[:, :2], axis=1), -grav[:, 2]))
        self.cnt += ok
        self.v_sum += v * ok[:, None]
        self.err_sum += np.abs(v - self.cmd) * ok[:, None]
        self.tilt_sum += tilt * ok
        self.tilt_max = np.where(ok, np.maximum(self.tilt_max, tilt), self.tilt_max)
        self.single += (contacts.sum(axis=1) == 1) * ok
        self.touchdowns += (contacts & ~contacts_prev).sum(axis=1) * ok

    def report(self, header, out="", meta=None):
        """Print the per-group table; write JSON to out if given; return whether every group passed."""
        k = self.k
        rows = {}
        passed = True
        for g, (name, c) in enumerate(GROUPS):
            s = slice(g * k, (g + 1) * k)
            m = max(self.cnt[s].sum(), 1.0)
            mean_v = self.v_sum[s].sum(axis=0) / m
            ok_track = all(abs(mean_v[i] - c[i]) <= tol for i, tol in enumerate(tolerance(c)))
            falls = int((self.fell_at[s] >= 0).sum())
            passed &= ok_track and falls == 0
            rows[name] = {"cmd": c, "envs": k, "falls": falls,
                          "first_fall_s": float(self.fell_at[s][self.fell_at[s] >= 0].min() * CTRL_DT) if falls else None,
                          "mean_v": mean_v.round(4).tolist(),
                          "mean_abs_err": (self.err_sum[s].sum(axis=0) / m).round(4).tolist(),
                          "tilt_mean_deg": round(float(self.tilt_sum[s].sum() / m), 2),
                          "tilt_max_deg": round(float(self.tilt_max[s].max()), 2),
                          "single_support": round(float(self.single[s].sum() / m), 3),
                          "touchdowns_per_s": round(float(self.touchdowns[s].sum() / m / CTRL_DT), 2),
                          "track_ok": ok_track}
        print(header)
        print(f"{'group':6s} {'cmd':>18s} {'falls':>5s} {'mean vx,vy,wz':>24s} {'|err|':>20s} {'tilt':>11s} {'1-sup':>5s} {'td/s':>5s}")
        for name, r in rows.items():
            print(f"{name:6s} {str(r['cmd']):>18s} {r['falls']:>2d}/{k:<2d} {str(r['mean_v']):>24s} "
                  f"{str(r['mean_abs_err']):>20s} {r['tilt_mean_deg']:5.1f}/{r['tilt_max_deg']:4.1f} "
                  f"{r['single_support']:5.2f} {r['touchdowns_per_s']:5.2f} {'ok' if r['track_ok'] else 'TRACK'}")
        if out:
            path = Path(out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({**(meta or {}), "passed": bool(passed), "groups": rows}, indent=2))
        return passed

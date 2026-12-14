"""Make the official XgoDuck walk task (Mjlab-Velocity-Flat-XgoDuck) match the Arduino runtime it is deployed on,
and widen its domain randomization. Used by train_official_budget.py --deploy and eval_walk_mjlab.py --runtime.

The runtime (LuwuDynamics/xgoduck_runtime_arduino @ 9dc3678 as installed on the duck) differs from the
official training environment in three systematic ways, all modelled here:
  1. home pose: rl_core.DEFAULT_DEG uses hip_pitch/ankle +-23 deg; the official task trains at +-22 deg.
     The walk model runs with use_model_home=False, so the runtime's 23 deg is what the policy sees.
  2. action filter: policy.py feeds the motors an EMA of the policy output, alpha 0.45
     (filt = 0.45 * filt + 0.55 * action), while the observation keeps the raw action. Not in the official env.
  3. control jitter: controller.py runs a 20 ms deadline loop and skips a period when a step overruns.
     Measured on the duck in walk mode: 5.6 missed periods/s (44.5 Hz effective), 13.8/s under extra HTTP load.
     A miss = no inference that period: the previous target is held and the next observation still shows
     the last inferred action.

Widened DR on top of the official ranges (training only, see TRAIN_DR):
  joint encoder / zero offset +-0.015 -> +-0.05 rad, resampled every episode (servo-horn re-mounts and
  manual zero calibration are off by a few degrees); firmware KP scale 0.85-1.2 (official: off);
  mass/inertia +-5% -> +-10%; BAM servo friction scale 0.9-1.3 -> 0.8-1.4.
"""
import math

import torch
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab_microduck.tasks import mdp as microduck_mdp

RUNTIME_HOME_DEG = 23.0
RUNTIME_ACTION_ALPHA = 0.45
MEASURED_MISS_P = 0.11          # 5.55 missed 20 ms periods per second in walk mode

TRAIN_DR = {
    "encoder_bias_rad": (-0.05, 0.05),
    "kp_scale": (0.85, 1.2),
    "mass_inertia_scale": (0.9, 1.1),
    "servo_friction_scale": (0.8, 1.4),
}


# Unit-to-unit hardware variation (--hw-dr): parts, mass distribution and assembly tolerances.
HEAD_BODIES = ("neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")            # 253 g of the 791 g robot
LEG_BODIES = ("yaw2roll", "hip_l", "upper_leg_left", "leg", "ankle_left",
              "bearing_roll", "hip_l_2", "upper_leg_right", "leg_2", "ankle_right")
HW_DR = {
    "head_mass_scale": (0.9, 1.1),     # speaker / camera / printed-part differences; shifts the whole-body CoM
    "leg_mass_scale": (0.9, 1.1),      # servos, printed links, screws
    "leg_com_mm": 3.0,                 # per leg link, every axis
    "link_pos_mm": 1.0,                # assembly tolerance of every leg link, every axis
    "foot_mount_deg": 1.5,             # sole roll / pitch / toe-in-out per foot
    "hip_mount_deg": 1.0,              # hip-yaw servo mount per leg
    "armature_scale": (0.8, 1.2),      # official (0.9, 1.1)
    "vin_range": (7.2, 8.2),           # battery, official (7.4, 8.0)
    "reset_lift_m": 0.002,             # start 2 mm higher so longer legs do not start inside the floor
}


def hardware_dr(cfg, hw=HW_DR):
    ev = cfg.events
    for name, bodies, key in (("randomize_head_mass", HEAD_BODIES, "head_mass_scale"),
                              ("randomize_leg_mass", LEG_BODIES, "leg_mass_scale")):
        lo, hi = hw[key]
        ev[name] = EventTermCfg(func=dr.pseudo_inertia, mode="startup",
                                params={"asset_cfg": SceneEntityCfg("robot", body_names=bodies),
                                        "alpha_range": (math.log(lo) / 2.0, math.log(hi) / 2.0)})
    r = hw["leg_com_mm"] / 1000.0
    ev["randomize_leg_com"] = EventTermCfg(func=dr.body_com_offset, mode="reset",
                                           params={"asset_cfg": SceneEntityCfg("robot", body_names=LEG_BODIES),
                                                   "operation": "add", "ranges": (-r, r)})
    r = hw["link_pos_mm"] / 1000.0
    ev["randomize_link_pos"] = EventTermCfg(func=dr.body_pos, mode="reset",
                                            params={"asset_cfg": SceneEntityCfg("robot", body_names=LEG_BODIES),
                                                    "operation": "add", "ranges": (-r, r)})
    for name, bodies, key in (("randomize_foot_mount", ("ankle_left", "ankle_right"), "foot_mount_deg"),
                              ("randomize_hip_mount", ("yaw2roll", "bearing_roll"), "hip_mount_deg")):
        a = math.radians(hw[key])
        ev[name] = EventTermCfg(func=dr.body_quat, mode="reset",
                                params={"asset_cfg": SceneEntityCfg("robot", body_names=bodies),
                                        "roll_range": (-a, a), "pitch_range": (-a, a), "yaw_range": (-a, a)})
    if "randomize_armature" in ev:
        ev["randomize_armature"].params["ranges"] = hw["armature_scale"]
    robot = cfg.scene.entities["robot"]
    for actuator in robot.articulation.actuators:
        actuator.vin_range = hw["vin_range"]
    x, y, z = robot.init_state.pos
    robot.init_state.pos = (x, y, z + hw["reset_lift_m"])
    return dict(hw)


NOMINAL_DROP = ("randomize_com", "randomize_head_com", "randomize_motor_gains", "randomize_mass_inertia",
                "randomize_joint_friction", "randomize_armature", "encoder_bias", "foot_friction")


def nominal(cfg, delay_steps=3, vin=7.8):
    """The plain CAD robot: no DR events or CoM curricula, no observation noise, fixed delay and voltage."""
    dropped = [name for name in NOMINAL_DROP if cfg.events.pop(name, None) is not None]
    for name in ("com_range", "head_com_range"):
        cfg.curriculum.pop(name, None)
    cfg.observations["actor"].enable_corruption = False
    for act in cfg.scene.entities["robot"].articulation.actuators:
        act.delay_min_lag = act.delay_max_lag = delay_steps
        act.vin_range = (vin, vin)
        if hasattr(act, "vin_drop_gain_range"):
            act.vin_drop_gain_range = (0.1, 0.1)
    return {"dropped_events": dropped, "delay_steps": delay_steps, "vin": vin}


def set_home(cfg, home_deg):
    """Set hip_pitch / ankle of the walk HOME (init state = default_joint_pos) to +-home_deg."""
    joint_pos = cfg.scene.entities["robot"].init_state.joint_pos
    changed = {}
    for pattern, value in list(joint_pos.items()):
        if ("hip_pitch" in pattern or "ankle" in pattern) and abs(value) > 0.1:
            joint_pos[pattern] = math.copysign(math.radians(home_deg), value)
            changed[pattern] = round(math.degrees(joint_pos[pattern]), 3)
    assert len(changed) == 4, changed
    return changed


def widen_dr(cfg, dr=TRAIN_DR):
    ev = cfg.events
    ev["encoder_bias"].mode = "reset"
    ev["encoder_bias"].params["bias_range"] = dr["encoder_bias_rad"]
    ev["randomize_motor_gains"] = EventTermCfg(
        func=microduck_mdp.randomize_delayed_actuator_gains,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "operation": "scale",
                "kp_range": dr["kp_scale"], "kd_range": (1.0, 1.0)},
    )
    lo, hi = dr["mass_inertia_scale"]
    ev["randomize_mass_inertia"].params["alpha_range"] = (math.log(lo) / 2.0, math.log(hi) / 2.0)
    ev["randomize_joint_friction"].params["scale_range"] = dr["servo_friction_scale"]
    return dict(dr)


class RuntimeActionPath:
    """Replaces ActionManager.process_action/reset so the env applies actions the way the runtime does."""

    def __init__(self, env, alpha_range=(RUNTIME_ACTION_ALPHA, RUNTIME_ACTION_ALPHA), miss_range=(0.0, 0.0)):
        self.am = am = env.action_manager
        n, dim = am.action.shape
        self.device = am.action.device
        self.alpha_range, self.miss_range = alpha_range, miss_range
        self.filt = torch.zeros(n, dim, device=self.device)
        self.alpha = torch.empty(n, 1, device=self.device)
        self.miss_p = torch.empty(n, 1, device=self.device)
        self.misses = 0
        self.steps = 0
        self._resample(slice(None))
        self._reset_orig = am.reset
        am.process_action = self.process_action
        am.reset = self.reset

    def _resample(self, ids):
        k = self.alpha[ids].shape[0]
        a0, a1 = self.alpha_range
        p0, p1 = self.miss_range
        self.alpha[ids] = torch.rand(k, 1, device=self.device) * (a1 - a0) + a0
        self.miss_p[ids] = torch.rand(k, 1, device=self.device) * (p1 - p0) + p0

    def reset(self, env_ids=None):
        out = self._reset_orig(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.filt[ids] = 0.0          # policy.py reset_action_filter(): filter and prev_action start at zero
        self._resample(ids)
        return out

    def process_action(self, action):
        am = self.am
        action = action.to(self.device)
        if am.total_action_dim != action.shape[1]:
            raise ValueError(f"Invalid action shape {action.shape[1]}, expected {am.total_action_dim}")
        miss = torch.rand_like(self.miss_p) < self.miss_p
        raw = torch.where(miss, am.action, action)        # a missed period has no new inference
        self.filt = torch.where(miss, self.filt, self.alpha * self.filt + (1.0 - self.alpha) * raw)
        self.misses += int(miss.sum())
        self.steps += miss.numel()
        am._prev_prev_action[:] = am._prev_action
        am._prev_action[:] = am._action
        am._action[:] = raw                               # observation / action-rate terms see the raw action
        idx = 0
        for term in am._terms.values():                   # the motors get the filtered action
            term.process_actions(self.filt[:, idx: idx + term.action_dim])
            idx += term.action_dim

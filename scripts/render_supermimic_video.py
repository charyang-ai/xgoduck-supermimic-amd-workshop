"""Render a SuperMimic recorded rollout with a side-by-side translucent cyan reference-motion ghost.

Cross-platform headless support:
- Automatically selects OSMesa on headless Linux if MUJOCO_GL is unset.
- Auto-discovers CJK fonts on Linux (Noto CJK / WenQuanYi / DroidSansFallback) and macOS (Hiragino Sans GB).
- Uses system `ffmpeg` first, falling back to `imageio_ffmpeg`.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import platform
import shutil
import subprocess
from pathlib import Path

if platform.system() == "Linux" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORKSHOP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = WORKSHOP_ROOT / "assets" / "render_model" / "scene_render.xml"
W, H = 1920, 1080
PW, PH = 960, 540

CJK_FONT_CANDIDATES = (
    os.environ.get("WORKSHOP_CJK_FONT", ""),
    str(WORKSHOP_ROOT / "assets" / "wqy-microhei.ttc"),
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
)

GROUP_TEXT = {
    "stand": "Stand",
    "+vx": "Forward",
    "-vx": "Backward",
    "+yaw": "Turn L",
    "-yaw": "Turn R",
    "arc": "Arc",
    "+vy": "Left",
    "-vy": "Right",
}
GROUP_COLOR = {
    "stand": (110, 116, 124),
    "+vx": (66, 133, 244),
    "-vx": (66, 133, 244),
    "+yaw": (52, 168, 83),
    "-yaw": (52, 168, 83),
    "arc": (156, 89, 209),
    "+vy": (230, 124, 20),
    "-vy": (230, 124, 20),
}
CREAM, GRAPHITE, ORANGE = (0.95, 0.93, 0.86, 1.0), (0.24, 0.26, 0.29, 1.0), (0.96, 0.56, 0.13, 1.0)
GHOST_CYAN, GHOST_FOOT = (0.22, 0.74, 1.00, 0.44), (0.10, 0.88, 0.96, 0.52)
CREAM_BODIES = ("trunk_base", "neck", "neck_pitch", "yaw_roll_motion", "jaw_soft")
SERVO_JOINTS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
VEL_WINDOW = 50
TL = (60, W - 60, H - 92, H - 52)
PTL = (24, PW - 24, PH - 30, PH - 18)
MEASURED, CYAN_TXT, MUTED = (255, 214, 102), (105, 215, 255), (160, 170, 180)


import re
import matplotlib

MPL_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
LATIN_REG = str(MPL_TTF_DIR / "DejaVuSans.ttf")
LATIN_BOLD = str(MPL_TTF_DIR / "DejaVuSans-Bold.ttf")
RUN_SPLIT_RE = re.compile(r"[\u2e80-\uffff]+|[^\u2e80-\uffff]+")


def _find_cjk_font() -> str:
    for p in CJK_FONT_CANDIDATES:
        if p and Path(p).is_file():
            return p
    return LATIN_REG


FONT_PATH = _find_cjk_font()


@functools.lru_cache(maxsize=None)
def font(size: int, bold: bool = False):
    if not FONT_PATH:
        return ImageFont.load_default()
    if bold and FONT_PATH.lower().endswith(".ttc"):
        try:
            return ImageFont.truetype(FONT_PATH, size, index=1)
        except OSError:
            pass
    return ImageFont.truetype(FONT_PATH, size, index=0)


@functools.lru_cache(maxsize=None)
def latin_font(size: int, bold: bool = False):
    lp = LATIN_BOLD if (bold and Path(LATIN_BOLD).is_file()) else LATIN_REG
    if Path(lp).is_file():
        return ImageFont.truetype(lp, size)
    return font(size, bold)


def _runs(text: str, size: int, bold: bool = False):
    f_cjk = font(size, bold)
    f_lat = latin_font(size, bold)
    out = []
    for seg in RUN_SPLIT_RE.findall(text):
        is_cjk = ord(seg[0]) >= 0x2E80
        out.append((seg, f_cjk if is_cjk else f_lat))
    return out


def text_len(d: ImageDraw.ImageDraw, text: str, size: int, bold: bool = False) -> float:
    return sum(d.textlength(seg, font=f) for seg, f in _runs(text, size, bold))


def draw_txt(d: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, size: int, fill, bold: bool = False) -> None:
    x, y = xy
    for seg, f in _runs(text, size, bold):
        d.text((x, y), seg, font=f, fill=fill)
        x += d.textlength(seg, font=f)


def _ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def num(v: float) -> str:
    return f"{v:+.2f}" if abs(v) >= 0.005 else "0.00"


def describe(name: str, c) -> str:
    vx, vy, wz = c
    if name == "stand":
        return "Stand"
    if name == "arc":
        return f"Arc {vx:.1f} m/s + {wz:.1f} rad/s"
    if name in ("+yaw", "-yaw"):
        return f"Turn {'left' if name == '+yaw' else 'right'} {abs(wz):.1f} rad/s"
    label = {"+vx": "Forward", "-vx": "Backward", "+vy": "Sidestep left", "-vy": "Sidestep right"}[name]
    return f"{label} {abs(vx if 'x' in name else vy):.1f} m/s"


def yaw_of_wxyz(q: np.ndarray) -> float:
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def z_rot_quat(dyaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * dyaw), 0.0, 0.0, math.sin(0.5 * dyaw)], dtype=np.float64)


def mujoco_qpos(model, dof, joint_names, dof_index):
    q = np.zeros((len(dof), model.nq))
    free = model.joint("trunk_base_freejoint").qposadr[0]
    q[:, free : free + 3] = dof[:, 0:3]
    q[:, free + 3 : free + 7] = dof[:, [6, 3, 4, 5]]
    for name, k in zip(joint_names, dof_index):
        q[:, model.joint(str(name)).qposadr[0]] = dof[:, k]
    return q


def build_ghost_qpos(model, qpos_pol, segment, ref_pos, ref_quat, ref_q, lateral_offset=-0.24):
    T = len(segment)
    qg = np.zeros((T, model.nq))
    free = model.joint("trunk_base_freejoint").qposadr[0]
    servo_adrs = [model.joint(n).qposadr[0] for n in SERVO_JOINTS]

    prev_seg = -1
    pol_xy0 = np.zeros(2)
    ref_xy0 = np.zeros(2)
    dyaw = 0.0
    q_dyaw = np.array([1.0, 0.0, 0.0, 0.0])
    lat_vec = np.array([0.0, lateral_offset])

    for t in range(T):
        seg = int(segment[t])
        if seg != prev_seg:
            prev_seg = seg
            pol_xy0 = qpos_pol[t, free : free + 2].copy()
            ref_xy0 = ref_pos[t, :2].copy()
            yaw_pol = yaw_of_wxyz(qpos_pol[t, free + 3 : free + 7])
            yaw_ref = yaw_of_wxyz(ref_quat[t])
            dyaw = yaw_pol - yaw_ref
            q_dyaw = z_rot_quat(dyaw)
            lat_vec = np.array([-math.sin(yaw_pol), math.cos(yaw_pol)]) * lateral_offset

        c, s = math.cos(dyaw), math.sin(dyaw)
        dxy = ref_pos[t, :2] - ref_xy0
        rot_dxy = np.array([c * dxy[0] - s * dxy[1], s * dxy[0] + c * dxy[1]])
        qg[t, free : free + 2] = pol_xy0 + lat_vec + rot_dxy
        qg[t, free + 2] = ref_pos[t, 2]
        qg[t, free + 3 : free + 7] = quat_mul_wxyz(q_dyaw, ref_quat[t])
        for j_idx, adr in enumerate(servo_adrs):
            qg[t, adr] = ref_q[t, j_idx]
    return qg


def compute_output_joint_angles(model, qpos_pol):
    out = np.zeros((len(qpos_pol), len(SERVO_JOINTS)))
    for j, name in enumerate(SERVO_JOINTS):
        a_main = model.joint(name).qposadr[0]
        bl_name = f"passive_{name}_backlash"
        a_bl = model.joint(bl_name).qposadr[0]
        out[:, j] = qpos_pol[:, a_main] + qpos_pol[:, a_bl]
    return out


def smooth(x, sigma):
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], axis=1)


def draw_segments(d, schedule, total_s, bar, alpha):
    x0, x1, y0, y1 = bar
    blocks, t = [], 0.0
    for seconds, _, name in schedule:
        a = x0 + (x1 - x0) * t / total_s
        b = x0 + (x1 - x0) * (t + seconds) / total_s
        d.rectangle((a + 1, y0, b - 1, y1), fill=GROUP_COLOR[name] + (alpha,))
        blocks.append((a, b, name))
        t += seconds
    return blocks


def static_layer(meta, schedule, total_s):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    title = meta.get("title", f"XgoDuck SuperMimic · 1× W7900D · trained {meta['train_min']:.1f} min")
    sub = meta.get("subtitle", "Solid: SuperMimic closed-loop policy · Cyan ghost: reference motion (24 cm offset)")
    cond = meta.get("conditions", "BAM servos · ±1.5° backlash · 23° stance · α=0.45 filter · 11% tick drops · HW DR · 1× real time")
    box_w = 24 + max(
        text_len(d, title, 36, True),
        text_len(d, sub, 23, False),
        text_len(d, cond, 19, False),
    )
    d.rounded_rectangle((32, 28, max(1060, 56 + box_w), 196), 18, fill=(10, 14, 20, 175))
    draw_txt(d, (56, 44), title, 36, (255, 255, 255), True)
    draw_txt(d, (56, 104), sub, 23, CYAN_TXT, False)
    draw_txt(d, (56, 146), cond, 19, (175, 185, 195), False)

    x0, x1, y0, y1 = TL
    d.rounded_rectangle((x0 - 12, y0 - 52, x1 + 12, y1 + 36), 16, fill=(10, 14, 20, 200))
    draw_txt(d, (x0, y0 - 44), "Continuous multi-gait switching (no robot reset, real-time closed-loop tracking)", 22, (230, 236, 242), True)
    for a, b, name in draw_segments(d, schedule, total_s, TL, 230):
        label = GROUP_TEXT[name]
        w = text_len(d, label, 20, True)
        draw_txt(d, ((a + b - w) / 2, y0 + 8), label, 20, (255, 255, 255), True)
    note = meta.get("engine_note", "Physics: MJWarp (official mjlab task) · Render: MuJoCo replay + reference ghost")
    draw_txt(d, (x0, y1 + 10), note, 18, MUTED, False)
    draw_txt(d, (x1 - text_len(d, meta["envs_note"], 18, False), y1 + 10), meta["envs_note"], 18, MUTED, False)
    return layer


def preview_layer(meta, schedule, total_s):
    layer = Image.new("RGBA", (PW, PH), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    top = meta.get("preview_top", f"1× W7900D + 8 cores · trained {meta['train_min']:.1f} min · 1× real time")
    sub = meta.get("preview_sub", "Solid: SuperMimic closed loop   Cyan ghost: reference motion")
    w = max(text_len(d, top, 16, True), text_len(d, sub, 14, False))
    d.rounded_rectangle((PW - 36 - w, 12, PW - 12, 70), 12, fill=(10, 14, 20, 180))
    draw_txt(d, (PW - 24 - text_len(d, top, 16, True), 19), top, 16, (255, 255, 255), True)
    draw_txt(d, (PW - 24 - text_len(d, sub, 14, False), 45), sub, 14, CYAN_TXT, False)
    x0, x1, y0, y1 = PTL
    d.rounded_rectangle((x0 - 12, y0 - 30, x1 + 12, y1 + 10), 12, fill=(10, 14, 20, 180))
    draw_txt(d, (x0, y0 - 25), "Multi-gait switching sequence (no reset)", 14, (220, 226, 232), False)
    draw_segments(d, schedule, total_s, PTL, 235)
    return layer


def panel(name, cmd, meas, mpjpe_deg):
    p = Image.new("RGBA", (600, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(p)
    d.rounded_rectangle((0, 0, 599, 255), 18, fill=(10, 14, 20, 175))
    d.rounded_rectangle((24, 22, 36, 70), 4, fill=GROUP_COLOR[name] + (255,))
    draw_txt(d, (52, 18), describe(name, cmd), 36, (255, 255, 255), True)
    cols = (270, 410, 560)
    for x, head in zip(cols, ("vx m/s", "vy m/s", "ωz rad/s")):
        draw_txt(d, (x - text_len(d, head, 20, False), 88), head, 20, MUTED, False)
    for y, label, v, color in ((120, "Command", cmd, (255, 255, 255)), (166, "Measured", meas, MEASURED)):
        draw_txt(d, (28, y), label, 26, color, True)
        for x, val in zip(cols, v):
            s = num(val)
            draw_txt(d, (x - text_len(d, s, 26, False), y), s, 26, color, False)
    draw_txt(d, (28, 214), f"Mean 14-joint MPJPE: {mpjpe_deg:4.2f}° (last 1 s)", 21, CYAN_TXT, True)
    return p


def preview_panel(name, cmd, meas, mpjpe_deg):
    label = describe(name, cmd)
    p = Image.new("RGBA", (380, 94), (0, 0, 0, 0))
    d = ImageDraw.Draw(p)
    d.rounded_rectangle((0, 0, 379, 93), 12, fill=(10, 14, 20, 180))
    d.rounded_rectangle((14, 13, 20, 41), 3, fill=GROUP_COLOR[name] + (255,))
    draw_txt(d, (30, 10), label, 21, (255, 255, 255), True)
    line1 = f"Measured vx {num(meas[0])}  vy {num(meas[1])}  ωz {num(meas[2])}"
    line2 = f"Joint imitation error MPJPE: {mpjpe_deg:4.2f}°"
    draw_txt(d, (14, 45), line1, 15, MEASURED, False)
    draw_txt(d, (14, 67), line2, 15, CYAN_TXT, True)
    return p


def encoder(out, width, height, fps):
    codec = (
        ["-c:v", "libsvtav1", "-crf", "30", "-preset", "6", "-f", "avif"]
        if out.endswith(".avif")
        else ["-c:v", "libx264", "-crf", "20", "-preset", "fast", "-movflags", "+faststart"]
    )
    cmd = [
        _ffmpeg_bin(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-pix_fmt", "yuv420p", *codec, out,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rollout")
    ap.add_argument("--scene", default=str(DEFAULT_SCENE))
    ap.add_argument("--env", type=int, default=0)
    ap.add_argument("--train-min", type=float, default=13.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame", type=float, default=None)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--distance", type=float, default=0.92)
    ap.add_argument("--elevation", type=float, default=-18.0)
    ap.add_argument("--view", type=float, default=42.0)
    ap.add_argument("--meta", default="{}")
    args = ap.parse_args()

    rec = np.load(args.rollout)
    meta = json.loads(str(rec["meta"]))
    meta["train_min"] = args.train_min
    meta.update(json.loads(args.meta))
    schedule = meta["schedule"]
    dt = meta["ctrl_dt"]
    e = args.env
    n_envs = len(rec["fell"])
    meta["envs_note"] = (
        f"{n_envs} HW-randomized envs, {int(rec['fell'].sum())} falls total; "
        f"showing env #{e + 1} (not cherry-picked)"
    )

    scene_path = str(Path(args.scene).resolve())
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    for g in range(model.ngeom):
        if model.geom_group[g] == 2:
            body = model.body(model.geom_bodyid[g]).name
            model.geom_rgba[g] = ORANGE if body.startswith("ankle") else CREAM if body in CREAM_BODIES else GRAPHITE

    model_ghost = mujoco.MjModel.from_xml_path(scene_path)
    data_ghost = mujoco.MjData(model_ghost)
    floor_id = model_ghost.geom("floor").id
    for g in range(model_ghost.ngeom):
        if g == floor_id:
            model_ghost.geom_rgba[g, 3] = 0.0
        elif model_ghost.geom_group[g] == 2:
            body = model_ghost.body(model_ghost.geom_bodyid[g]).name
            model_ghost.geom_rgba[g] = GHOST_FOOT if body.startswith("ankle") else GHOST_CYAN

    qpos = mujoco_qpos(model, rec["dof_pos"][e], rec["joint_names"], rec["joint_dof_pos_indices"])
    segment = rec["segment"]
    qpos_ghost = build_ghost_qpos(
        model_ghost, qpos, segment, rec["ref_root_pos"], rec["ref_root_quat"], rec["ref_servo_q"], lateral_offset=-0.24
    )
    pol_servo_q = compute_output_joint_angles(model, qpos)
    per_step_mpjpe = np.degrees(np.abs(pol_servo_q - rec["ref_servo_q"]).mean(axis=1))

    w0, x0_q, y0_q, z0_q = qpos[0, 3:7]
    heading = np.degrees(np.arctan2(2 * (w0 * z0_q + x0_q * y0_q), 1 - 2 * (y0_q * y0_q + z0_q * z0_q)))
    azimuth = heading + args.view + 180.0
    mid_xy = 0.65 * qpos[:, :2] + 0.35 * qpos_ghost[:, :2]
    path = smooth(mid_xy, sigma=0.5 / dt)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = args.distance, args.elevation, azimuth
    vopt_ghost = mujoco.MjvOption()
    vopt_ghost.geomgroup[:] = 0
    vopt_ghost.geomgroup[2] = 1
    pert_ghost = mujoco.MjvPerturb()
    cat_dyn = int(mujoco.mjtCatBit.mjCAT_DYNAMIC)

    vel = rec["vel"][e]
    cmd = rec["cmd"][e]
    total_s = len(segment) * dt
    if args.preview:
        width, height, stride, bar = PW, PH, 2, PTL
        static = preview_layer(meta, schedule, total_s)
    else:
        width, height, stride, bar = W, H, 1, TL
        static = static_layer(meta, schedule, total_s)
    x0, x1, y0, y1 = bar
    renderer = mujoco.Renderer(model, height=height, width=width)

    def render_frame(t: int):
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)
        data_ghost.qpos[:] = qpos_ghost[t]
        mujoco.mj_forward(model_ghost, data_ghost)

        cam.lookat[:] = (path[t, 0], path[t, 1], 0.11)
        renderer.update_scene(data, camera=cam)
        mujoco.mjv_addGeoms(model_ghost, data_ghost, vopt_ghost, pert_ghost, cat_dyn, renderer.scene)
        img = Image.fromarray(renderer.render()).convert("RGBA")
        img.alpha_composite(static)

        name = schedule[segment[t]][2]
        w_slice = slice(max(0, t + 1 - VEL_WINDOW), t + 1)
        meas = vel[w_slice].mean(axis=0)
        mpjpe_w = float(per_step_mpjpe[w_slice].mean())
        if args.preview:
            img.alpha_composite(preview_panel(name, cmd[t], meas, mpjpe_w), dest=(12, 12))
        else:
            img.alpha_composite(panel(name, cmd[t], meas, mpjpe_w), dest=(W - 40 - 600, 28))

        cx = round(x0 + (x1 - x0) * (t + 1) / len(segment))
        if cx < x1:
            img.alpha_composite(Image.new("RGBA", (x1 - cx, y1 - y0 + 1), (10, 14, 20, 160)), dest=(cx, y0))
        d = ImageDraw.Draw(img)
        clock = f"{(t + 1) * dt:4.1f} / {total_s:.0f} s"
        if args.preview:
            d.rectangle((cx - 1, y0 - 3, cx + 1, y1 + 3), fill=(255, 255, 255, 255))
            draw_txt(d, (x1 - text_len(d, clock, 14, False), y0 - 25), clock, 14, (220, 226, 232), False)
        else:
            d.polygon(((cx - 9, y0 - 15), (cx + 9, y0 - 15), (cx, y0 - 3)), fill=(255, 255, 255, 255))
            draw_txt(d, (x1 - text_len(d, clock, 22, True), y0 - 44), clock, 22, (230, 236, 242), True)
        return np.asarray(img.convert("RGB"))

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if args.frame is not None:
        Image.fromarray(render_frame(min(int(args.frame / dt), len(segment) - 1))).save(out_p)
        return
    fps = round(1 / dt / stride)
    proc = encoder(str(out_p), width, height, fps)
    for t in range(stride - 1, len(segment), stride):
        proc.stdin.write(render_frame(t).tobytes())
    proc.stdin.close()
    assert proc.wait() == 0, "ffmpeg failed"
    try:
        disp_out = out_p.resolve().relative_to(WORKSHOP_ROOT.resolve())
    except ValueError:
        disp_out = out_p
    print(f"wrote {disp_out}: {len(segment) // stride} frames at {fps} fps")


if __name__ == "__main__":
    main()

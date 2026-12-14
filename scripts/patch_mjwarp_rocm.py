"""Idempotent ROCm HIP compatibility patch for mujoco-warp 3.8.x.

Honors `use_textures=False` in `mujoco_warp/_src/io.py` when creating raycast-only
sensor contexts (foot height raycasts do not use RGB textures; skipping unused
HIP Texture2D uploads avoids an unsupported HIP texture call while keeping all
physics, contacts, and raycast geometry identical).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path


def patch_mjwarp() -> None:
    spec = importlib.util.find_spec("mujoco_warp")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("mujoco_warp is not installed in the active Python environment.")

    io_path = Path(list(spec.submodule_search_locations)[0]) / "_src" / "io.py"
    if not io_path.is_file():
        print(f"[patch_mjwarp_rocm] Skipped: {io_path} not found.")
        return

    old = "for i in range(mjm.ntex):\n    textures_registry.append(render_util.create_warp_texture(mjm, i))"
    new = "for i in range(mjm.ntex if use_textures else 0):\n    textures_registry.append(render_util.create_warp_texture(mjm, i))"
    txt = io_path.read_text(encoding="utf-8")
    if new in txt:
        print(f"[patch_mjwarp_rocm] Already patched: {io_path}")
        return
    if old in txt:
        io_path.write_text(txt.replace(old, new, 1), encoding="utf-8")
        print(f"[patch_mjwarp_rocm] Applied ROCm use_textures guard to {io_path}")
    else:
        print(f"[patch_mjwarp_rocm] Notice: pattern differs in {io_path}; no modification needed.")


if __name__ == "__main__":
    patch_mjwarp()

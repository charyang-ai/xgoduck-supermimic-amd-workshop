# XgoDuck SuperMimic: Bipedal Walking RL and Motion Imitation (Hands-On on a Single AMD ROCm GPU)

A self-contained hands-on project for **AMD AI DevDay / ROCm developer workshops**. With just **one ROCm-capable AMD GPU**, attendees use a single Jupyter Notebook (`xgoduck_supermimic_lab_en.ipynb`) to train, from scratch, an omnidirectional walking and turning policy for the Luwu XgoDuck (MicroDuck configuration) 14-DoF bipedal robot. They then take the freshly trained model straight through a 256-environment closed-loop robustness evaluation, a side-by-side video render against a translucent reference motion, and a deployment-grade ONNX model check.

---

## 1. Key Features and Single-GPU Results

- **Full convergence from scratch in 20 minutes on one GPU (no pretrained policy weights):** By combining a library of 8 physically consistent reference gaits, reference state initialization (RSI), an SE(2)-equivariant differentiable world model (WorldModel), and 20-step short-horizon analytic policy gradients (SHAC / BPTT), an omnidirectional gait is trained from scratch within class time without loading any pretrained walking weights.
- **High-fidelity physics aligned with the real robot runtime:** The underlying official `Mjlab-Velocity-Flat-XgoDuck` task is kept intact, including the HLS1910 BAM voltage-driven servo model and ±1.5° passive gear backlash, plus the real-robot runtime's ±23° default stance, $\alpha=0.45$ action low-pass filter, occasional dropped control ticks, and per-unit hardware tolerance domain randomization (mass, center of mass, foot mounting tilt, encoder zero offset, battery voltage, etc.).
- **Real-robot deployment contract with no external sensors:** `WorldModel` and `Critic` only assist gradient computation during training. The exported `.onnx` contains only the lightweight policy network (inputs: a 4-frame history of the onboard 6-axis IMU + 14 servo encoders `[B, 192]` and a target-gait window `[B, 370]`; output: 14 joint target-angle deltas `[B, 14]`). Single-step CPU inference takes about `0.06 ms` (only `0.3%` of the `20 ms` 50 Hz control period).
- **Fully self-contained package:** Includes the robot task package and BAM actuator source code (`vendor/xgoduck_rl`), 8 standard reference gaits (`motions/`), MuJoCo offline rendering models, and an open-source CJK/Latin font (`assets/wqy-microhei.ttc`). No private repositories or external tokens are required.

### Single-GPU Reference Results

| Metric | Measured result |
|---|---|
| Test hardware | 1× `AMD Radeon PRO W7900D` (48 GB, `gfx1100`) + 8-core CPU |
| Software stack | Ubuntu 24.04 · ROCm 7.2 · PyTorch `2.11.0+rocm7.2` · Warp `1.13.0+rocm.0` · MJWarp `3.8.1` |
| Single-GPU sweet-spot parallel config | `num_envs = 8192, collect_steps = 1, pi_batch = 8192` (peak VRAM about `15.8 GB`) |
| 1,200-iteration from-scratch training time | **19.9 minutes** (`1,196.6 s`, steady rate about `1.00 iter/s`, SHAC imagined throughput `158,606` frames/s) |
| 256 envs × 20 s closed-loop survival from standstill | **`252 / 256` (`98.4%`)**; stand, forward, backward, and turn-left-in-place all at `0 / 32` falls |
| Noise-free closed-loop mean 14-joint imitation error (`MPJPE`) | **`1.74°`** (stand `0.95°`, left/right in-place turns `1.55° ~ 1.70°`, forward/backward walking `2.05° ~ 2.15°`) |
| 52 s, 13 segments, all 8 gaits switched continuously without reset | **`0 / 8` falls** (all 8 hardware-randomized envs completed the switching sequence without a fall) |

> *Conditions and source: All metrics above were measured with the official HLS1910 BAM servos, ±1.5° backlash, 23° stance, $\alpha=0.45$ action filter, 11% dropped control ticks, observation noise, and per-unit hardware domain randomization enabled. Full evaluation data is included in `runs/train_1g8c_8192_1200/eval_rt_hw.json` and `progress.jsonl`.*

---

## 2. Hardware and System Requirements

| Item | Requirement |
|---|---|
| **AMD GPU** | **1** ROCm-capable AMD GPU, ≥ 24 GB VRAM recommended (validated on `AMD Radeon PRO W7900D` 48 GB; also compatible with `AMD Instinct™ MI300X` `gfx942`, `MI210` `gfx90a`, etc. — build Warp with the matching `HIP_ARCH`) |
| **CPU and memory** | ≥ 8-core CPU and ≥ 32 GB system RAM recommended (for the driver loop and CPU `OSMesa` offline video encoding) |
| **OS and driver** | Linux (Ubuntu 22.04 / 24.04 recommended), with the ROCm driver installed on the host and `/dev/kfd` and `/dev/dri` exposed |

---

## 3. Quick Deployment and Launch Guide

Two options are provided: **build a Docker image**, or **run a one-click install script in an existing ROCm environment**.

### Option 1: Build the standard lab image from the Dockerfile (recommended for workshop-wide distribution)

Run the following in the extracted project root (set `HIP_ARCH` to the target GPU architecture, e.g. `gfx1100` for `W7900D`, `gfx942` for `MI300X`, `gfx90a` for `MI210`):

```bash
# 1. Build the image
docker build --build-arg HIP_ARCH=gfx1100 -t xgoduck-supermimic-rocm:latest .

# 2. Start the container, mapping one AMD GPU and the JupyterLab port
docker run --rm -it --name xgoduck-supermimic-lab \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --shm-size=16g \
  -e HIP_VISIBLE_DEVICES=0 \
  -p 8888:8888 \
  xgoduck-supermimic-rocm:latest
```

After the container starts, the terminal prints an access URL with a token. Open `http://<host>:8888/lab/tree/xgoduck_supermimic_lab_en.ipynb?token=...` in a browser to begin.

### Option 2: One-click install in an existing ROCm + PyTorch environment

If you are already inside an official `rocm/pytorch` container or a Linux environment with ROCm PyTorch (Python 3.12) configured, just run the bundled install script:

```bash
# 1. Automatically install system rendering libraries, ROCm Warp, MJWarp/mjlab, the bundled xgoduck_rl task package, and HIP compatibility patches
#    (constraints pin the current ROCm PyTorch version so PyPI defaults don't overwrite it)
bash scripts/setup_rocm_env.sh

# 2. Launch JupyterLab with ROCm + Warp + OSMesa environment variables preconfigured (default listens on 127.0.0.1:8899, uses GPU 0)
JUPYTER_IP=0.0.0.0 JUPYTER_PORT=8888 HIP_VISIBLE_DEVICES=0 bash scripts/start_jupyter_lab.sh
```

If you connect to the lab machine over SSH, forward the port on your local computer and then open `http://127.0.0.1:8899/lab`:

```bash
ssh -N -L 8899:127.0.0.1:8899 <username>@<lab-machine-address>
```

---

## 4. Notebook Lab Flow and Time Budget

`xgoduck_supermimic_lab_en.ipynb` follows the official ROCm tutorial conventions: background concepts come first, and every code cell has its own environment-locating logic (it can be run in order or tested cell by cell). Reading, instruction, and execution together take about **60 minutes** (of which cumulative machine compute is about **23 minutes**):

| Section | Configuration | Measured machine time | What you do |
|---|---|---:|---|
| **1. Background (pre-reading)** | — | — | RL / MDP modeling, model-free PPO vs. SuperMimic analytic-gradient principles, real-robot alignment and hardware domain randomization |
| **2. Environment setup and self-check** | ROCm + 8-gait reference library | ~2 s | Verify HIP / GPU / `OSMesa` offline rendering; plot periodic joint waveforms for forward walking and in-place turning |
| **3. Smoke test** | `64 env × 8 iter` | ~19 s | Print the full raw log and verify the whole chain: physics sampling → 12-step world model → 20-step SHAC update → model saved to disk |
| **4. Single-GPU training from scratch** | `8192 env × 1200 iter` | **~19.9 min** | Train a control policy for all 8 gaits from scratch on one GPU (one progress line every 50 iterations; if time is tight, set `TRAIN_ITERS` to `800` for a usable policy in about 13 minutes) |
| **5. Closed-loop evaluation and replay** | `256 env × 20 s` + 52 s video | ~3 min | Run a robustness test from standstill on the freshly trained model, then render offline and play in the cell a video of the policy vs. a translucent cyan reference ghost (set `REPLAY_SCHEDULE="classroom"` for a quick 24 s highlight version) |
| **6. Convergence diagnostics, ONNX check, and quiz** | Four-panel curves + `onnxruntime` | ~3 s | Plot four-panel convergence curves for this run, verify the exported `.onnx` numerical error (`< 1e-5`) and single-step inference latency, and complete a 5-question interactive quiz |

> **Note:** The bundled `xgoduck_supermimic_lab_en.ipynb` and `runs/train_1g8c_8192_1200/` keep the outputs of one complete single-GPU run, including the embedded comparison video, so reviewers can browse all tables, curves, and videos offline without starting a GPU. When attendees run the training cell in class, new results are generated automatically.

---

## 5. Headless Command-Line Validation (for environment acceptance / CI)

Without opening a browser, you can quickly validate the environment and the full pipeline with these three commands:

```bash
# 1. 20-second quick smoke test (verifies GPU 0 physics sampling, world model, SHAC backprop, and ONNX export)
python3 scripts/run_workshop_train.py --gpu 0 --raw -- \
  --clips motions/clips.txt --num-envs 64 --iterations 8 --collect-steps 4 \
  --wm-only-iters 5 --wm-batch 64 --wm-batches 2 --pi-batch 64 \
  --log-every 1 --save-every 8 --run-dir runs/ci_smoke

# 2. Run the closed-loop evaluation (using the bundled 1200-iteration checkpoint, 256 envs × 20 s)
HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 \
LD_PRELOAD=/opt/rocm/lib/libamdhip64.so LD_LIBRARY_PATH=/opt/rocm/lib XGO_HIP_GRAPHS=0 \
python3 scripts/eval_supermimic_walk.py runs/train_1g8c_8192_1200/checkpoints/model_1200.pt \
  --clips motions/clips.txt --per-group 32 --runtime --hw-dr --out /tmp/eval_check.json

# 3. Render a single offline preview frame (verifies CPU MuJoCo OSMesa and bundled font rendering)
MUJOCO_GL=osmesa python3 scripts/render_supermimic_video.py \
  runs/train_1g8c_8192_1200/rollout_full.npz --preview --train-min 19.9 \
  --frame 10.0 --out /tmp/frame_check.png
```

---

## 6. Directory Structure

```text
xgoduck-supermimic-amd-workshop/
├── README.md                              # Project overview, environment setup, and lab guide (this document)
├── Dockerfile                             # One-click image definition based on rocm/pytorch
├── xgoduck_supermimic_lab_en.ipynb        # Main hands-on Jupyter Notebook (with pre-run output preview)
├── assets/
│   ├── gait_overview_banner.png           # Overview of 6 representative gaits (closed-loop robot vs. translucent cyan reference)
│   ├── wqy-microhei.ttc                   # Bundled open-source WenQuanYi Micro Hei CJK/Latin font (no extra font install in the container)
│   └── render_model/                      # MuJoCo offline rendering scene (scene_render.xml) and robot meshes
├── motions/                               # 8 standard 50 Hz walking reference trajectories generated on the official physics base
│   ├── 00_stand.npz … 07_arc_left.npz
│   ├── clips.txt
│   └── manifest.json
├── vendor/
│   └── xgoduck_rl/                        # Bundled XgoDuck Mjlab robot task package and BAM servo model source (Apache-2.0)
├── scripts/
│   ├── setup_rocm_env.sh                  # One-click install for ROCm dependencies, Warp build, and patches
│   ├── patch_mjwarp_rocm.py               # MJWarp 3.8.x ROCm HIP textureless ray-context compatibility patch
│   ├── start_jupyter_lab.sh               # JupyterLab launcher that injects ROCm/Warp/OSMesa environment variables
│   ├── workshop_env.py                    # Per-cell path and rendering-backend initialization for the notebook
│   ├── supermimic_walk_lib.py             # Environment wrapper, SE(2) differentiable world model, and policy/value networks
│   ├── deploy_overlay.py                  # Luwu real-robot runtime alignment and per-unit hardware domain randomization
│   ├── walk_protocol.py                   # 8 gaits × 32 envs closed-loop evaluation statistics protocol
│   ├── train_supermimic_walk.py           # SuperMimic training entry point
│   ├── run_workshop_train.py              # Classroom throttled-log and ROCm library preload wrapper
│   ├── eval_supermimic_walk.py            # 256 envs × 20 s from-standstill closed-loop evaluation script
│   ├── record_rollout_supermimic.py       # Continuous no-reset multi-gait switching rollout recorder
│   ├── render_supermimic_video.py         # Side-by-side renderer: policy robot + translucent cyan reference ghost
│   ├── plot_style.py                      # Matplotlib CJK/Latin font style configuration
│   └── supermimic_quiz.py                 # 5-question interactive classroom quiz (Jupyter widgets and CLI)
└── runs/
    └── train_1g8c_8192_1200/              # A bundled sample of one single-GPU 1200-iteration run (for offline review and quick acceptance)
        ├── checkpoints/model_1200.pt
        ├── xgoduck_walk_supermimic_latest.onnx
        ├── eval_rt_hw.json
        ├── progress.jsonl
        ├── rollout_full.npz
        ├── replay_full_540p.mp4
        ├── setup.json
        └── FINISHED.json
```

---

## 7. Key ROCm Adaptations and Open-Source Licenses

1. **HIP runtime consistency (`LD_PRELOAD`):** The training and evaluation wrappers preload `/opt/rocm/lib/libamdhip64.so` by default so that PyTorch and `ROCm/warp` share the same HIP runtime context.
2. **Eager execution and unconditional graph path:** Conditional graph nodes not yet supported by HIP are disabled automatically (`model.opt.graph_conditional = False`), while keeping exactly the same physics contact solver, iteration count, and tolerances.
3. **Textureless ray-context patch (`scripts/patch_mjwarp_rocm.py`):** The foot-height ray sensor only needs geometric intersection (`use_textures=False`), so the patch skips uploading unused visual textures; physics and sensor geometry results are unchanged.
4. **Open-source licenses and acknowledgements:**
   - The underlying bipedal task and BAM servo model are based on [`LuwuDynamics/xgoduck_rl`](https://github.com/LuwuDynamics/xgoduck_rl) and [`mjlab`](https://github.com/mujocolab/mjlab) (Apache-2.0 License; see `vendor/xgoduck_rl/LICENSE` and `vendor/xgoduck_rl/vendor/bam/LICENSE`);
   - GPU physics kernels are based on [`ROCm/warp`](https://github.com/ROCm/warp) (Apache-2.0 License);
   - The bundled font `assets/wqy-microhei.ttc` is the open-source WenQuanYi Micro Hei (Apache-2.0 / GPLv3 with font embedding exception).

"""Interactive classroom quiz bank for the XgoDuck SuperMimic Workshop.

Modeled on AMD's official `microduck_rl_tutorial/scripts/microduck_quiz.py`:
- Renders interactive radio buttons + Submit / Reset widgets inside JupyterLab when `ipywidgets` is available.
- Falls back to Markdown with collapsible answers otherwise, and supports `--cli`.

Questions are grouped into short checkpoints so they can be asked at the moment the concept is taught:
`launch(CHECKPOINT_THEORY)` while training runs, `launch(CHECKPOINT_RESULTS)` after evaluation, and so on.
"""
from __future__ import annotations

import argparse

QUESTIONS = {
    "speedup": {
        "q": "Why can SuperMimic train multi-gait walking in about 20 minutes on a single AMD Radeon PRO W7900D?",
        "options": [
            "A. Because the physics simulation was replaced with an ideal rigid body without friction or servo delay",
            "B. Because a differentiable world model + 20-step analytic gradients (SHAC/BPTT) + reference state initialization (RSI) replace pure zeroth-order trial and error",
            "C. Because the policy directly reads 3D coordinates from an external motion-capture system",
            "D. Because only standing was trained, not walking or turning",
        ],
        "answer": 1,
        "explain": "SuperMimic keeps the official HLS1910 BAM servo model, ±1.5° backlash, and real-robot domain randomization. The speed-up comes from: (1) RSI starts episodes directly from any phase of the reference gaits; (2) SHAC backpropagates first-order analytic action gradients through the differentiable world model, greatly reducing policy-gradient variance.",
    },
    "world_model": {
        "q": "What is the world model's job in SHAC policy updates?",
        "options": [
            "A. It replaces the real physics simulator for evaluation, so MJWarp is no longer needed",
            "B. It is a learned, differentiable predictor of the next state, so the policy loss can be backpropagated through 20 imagined steps to the actions",
            "C. It generates the reference gait clips the policy imitates",
            "D. It is exported to ONNX and runs on the robot next to the policy",
        ],
        "answer": 1,
        "explain": "The real physics step is not differentiated here. The world model is trained on real transitions from the replay buffer and gives smooth gradients d(next state)/d(action); SHAC chains those gradients over the imagined horizon. Real physics is still used to collect data and for closed-loop evaluation.",
    },
    "warmup": {
        "q": "In the live curves, imagined survival stays at 0 for roughly the first 120 iterations, then jumps up. Why?",
        "options": [
            "A. The robot falls immediately in every environment for the first 120 iterations",
            "B. The first 120 iterations only train the world model (`--wm-only-iters 120`); imagined SHAC rollouts and policy updates start afterwards, so there is nothing to report before that",
            "C. The GPU is still compiling kernels and no training happens at all",
            "D. It is a logging bug that can be ignored",
        ],
        "answer": 1,
        "explain": "Policy gradients through an untrained world model would point in random directions. Warming up the world model first means that once SHAC switches on (dotted line in the plots), the analytic gradients are already meaningful.",
    },
    "horizon": {
        "q": "What changes if you train with `--horizon 10` instead of the default 20?",
        "options": [
            "A. Nothing: the horizon is only used for logging",
            "B. The policy is evaluated for 10 s instead of 20 s",
            "C. Gradients are backpropagated through 10 imagined steps (0.20 s) instead of 20 (0.40 s): cheaper and less sensitive to world-model error, but the policy sees consequences of its actions over a shorter window",
            "D. The robot is trained with 10 times more environments",
        ],
        "answer": 2,
        "explain": "The horizon is the trade-off at the heart of SHAC: longer unrolls give longer-range credit assignment but compound world-model error and gradient variance; a learned critic bootstraps the value beyond the horizon. Try it as a group experiment and compare in the leaderboard.",
    },
    "hw_dr_predict": {
        "q": "Prediction: a policy is trained with `--no-hw-dr` (no mass / center-of-mass / foot-angle randomization) but evaluated with randomization on. What is the most likely outcome?",
        "options": [
            "A. Training curves look similar or even better, but evaluation on randomized hardware shows more falls and/or higher imitation error",
            "B. It fails to train at all",
            "C. It is strictly better in every evaluation, because training was easier",
            "D. The ONNX model can no longer be exported",
        ],
        "answer": 0,
        "explain": "This is the classic sim-to-real gap in miniature: without randomization the policy can overfit to one nominal robot. Compare your group's result in the leaderboard; the size of the gap is what you are measuring, so treat this as a hypothesis, not a guaranteed number.",
    },
    "sidestep": {
        "q": "Sidestep is commanded at 0.20 m/s but the policy only moves about 0.04 m/s sideways. What should you check first?",
        "options": [
            "A. Train for 10× more iterations: it is obviously undertrained",
            "B. The reference sidestep clip's own measured speed: the policy imitates the clip, and the clip itself only moves about 0.05–0.06 m/s",
            "C. Increase the action filter α",
            "D. Disable domain randomization during evaluation",
        ],
        "answer": 1,
        "explain": "The evaluation dashboard shows 'Policy / reference'. Imitation is judged against the motion being imitated; a low sidestep speed with low MPJPE means the reference motion is the bottleneck, and fixing it requires better sidestep reference clips.",
    },
    "onnx_inputs": {
        "q": "What inputs does the exported deployment model `xgoduck_walk_supermimic_latest.onnx` need at inference time?",
        "options": [
            "A. Only a 4-frame proprioceptive history from the onboard 6-axis IMU + 14 servo encoders `obs_hist [1, 192]`, plus a target-gait reference window `goal [1, 370]`",
            "B. The global body position `(x, y, z)` from external mocap cameras and foot contact-force sensors",
            "C. `WorldModel` and `Critic` must be deployed together on the microcontroller",
            "D. Only a 3D velocity vector `(vx, vy, wz)`",
        ],
        "answer": 0,
        "explain": "WorldModel and Critic only provide analytic gradients and a value baseline during training. Deployment needs just the lightweight Actor (inputs `obs_hist [1,192]` + `goal [1,370]`, output `actions [1,14]`), with no dependence on mocap, magnetometers, or global odometry.",
    },
    "metrics": {
        "q": "In the closed-loop evaluation, how should `MPJPE (deg)` and `falls` be interpreted together?",
        "options": [
            "A. A low `MPJPE` guarantees no falls, so `falls` can be ignored",
            "B. `falls=0` guarantees the robot walked in the right direction, so speed and `MPJPE` can be ignored",
            "C. Look at all of them: `falls` over 20 s across 256 randomized-hardware robots (stability), speed relative to the reference clip (tracking), and 14-joint `MPJPE` (gait imitation accuracy)",
            "D. A larger `MPJPE` means more agile motion and a better gait",
        ],
        "answer": 2,
        "explain": "`falls` tests closed-loop robustness, measured speed tests whether translation/turning targets are met, and `MPJPE` (in degrees) measures how closely the 14 servo angles follow the reference gait. All three are needed to validate a policy.",
    },
    "ghost": {
        "q": "In the replay video, what does the translucent cyan duck next to the solid cream-white duck represent?",
        "options": [
            "A. Another competing agent being trained with RL at the same time",
            "B. The reference motion generated by the official teacher policy (re-anchored with a 24 cm lateral offset at each gait switch, for visual comparison of joint phase and turning speed)",
            "C. Rendering artifacts caused by world-model prediction failures",
            "D. An idealized robot without backlash, action filtering, or physics",
        ],
        "answer": 1,
        "explain": "The translucent cyan robot is the reference motion (ghost) for the current target gait, replayed side by side with a 24 cm offset so you can visually check whether the policy's leg-lift phase, stride, and turning rate stay in sync with the reference.",
    },
}

CHECKPOINT_THEORY = ["speedup", "world_model", "warmup", "horizon"]
CHECKPOINT_PREDICT = ["hw_dr_predict"]
CHECKPOINT_RESULTS = ["sidestep", "metrics", "ghost", "onnx_inputs"]


def _select(ids):
    ids = list(QUESTIONS) if ids is None else list(ids)
    unknown = [i for i in ids if i not in QUESTIONS]
    if unknown:
        raise KeyError(f"Unknown question id(s): {unknown}. Available: {list(QUESTIONS)}")
    return [QUESTIONS[i] for i in ids]


def launch(ids=None, title: str = "Classroom quiz") -> None:
    items = _select(ids)
    try:
        import ipywidgets as widgets
        from IPython.display import Markdown, display

        radios = []
        box_items = [widgets.HTML(f"<h3>📝 {title} ({len(items)} question{'s' if len(items) > 1 else ''})</h3>"
                                  "<p>Choose your answers and click <b>Submit</b> to see the explanations:</p>")]
        for n, item in enumerate(items, 1):
            rb = widgets.RadioButtons(options=item["options"], index=None,
                                      layout=widgets.Layout(width="98%", margin="4px 0 12px 12px"))
            radios.append(rb)
            box_items.extend([widgets.HTML(f"<b>Q{n}. {item['q']}</b>"), rb])

        btn_submit = widgets.Button(description="Submit", button_style="success")
        btn_reset = widgets.Button(description="Reset", button_style="warning")
        out = widgets.Output()

        def _on_submit(_):
            with out:
                out.clear_output()
                score = 0
                lines = ["---"]
                for n, (rb, item) in enumerate(zip(radios, items), 1):
                    ok = rb.index == item["answer"]
                    score += ok
                    mark = "✅ Correct" if ok else f"❌ Incorrect (correct answer: **{item['options'][item['answer']][0]}**)"
                    lines.append(f"- **Q{n}**: {mark}  \n  *{item['explain']}*")
                lines.insert(1, f"### Score: `{score} / {len(items)}`")
                display(Markdown("\n".join(lines)))

        def _on_reset(_):
            for rb in radios:
                rb.index = None
            with out:
                out.clear_output()

        btn_submit.on_click(_on_submit)
        btn_reset.on_click(_on_reset)
        box_items.extend([widgets.HBox([btn_submit, btn_reset]), out])
        display(widgets.VBox(box_items))
    except Exception:
        from IPython.display import Markdown, display

        md = [f"### 📝 {title} ({len(items)} question{'s' if len(items) > 1 else ''})\n"]
        for n, item in enumerate(items, 1):
            md.append(f"**Q{n}. {item['q']}**\n")
            md.extend(f"- {opt}" for opt in item["options"])
            md.append(f"\n<details><summary>Click to show answer and explanation</summary>\n\n"
                      f"**Correct answer:** {item['options'][item['answer']]}\n\n{item['explain']}\n</details>\n")
        display(Markdown("\n".join(md)))


def run_cli(ids=None) -> None:
    items = _select(ids)
    score = 0
    print(f"=== XgoDuck SuperMimic Classroom Quiz ({len(items)} questions) ===\n")
    for n, item in enumerate(items, 1):
        print(f"Q{n}. {item['q']}")
        for opt in item["options"]:
            print("  " + opt)
        idx = {"A": 0, "B": 1, "C": 2, "D": 3}.get(input("Enter your choice (A/B/C/D): ").strip().upper(), -1)
        if idx == item["answer"]:
            score += 1
            print("  ✅ Correct!")
        else:
            print(f"  ❌ The correct answer is {item['options'][item['answer']][0]}")
        print(f"  Explanation: {item['explain']}\n")
    print(f"Final score: {score} / {len(items)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--ids", nargs="*", default=None, help=f"Question ids to ask (default: all). Available: {', '.join(QUESTIONS)}")
    args = ap.parse_args()
    if args.cli:
        run_cli(args.ids)
    else:
        launch(args.ids)

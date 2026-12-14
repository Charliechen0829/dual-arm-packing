"""Run one stationary-camera episode. One Station.reset (implicit at init)."""

import argparse
import hashlib
import importlib.metadata
import os
from collections import deque
import json
import math
import sys
import time
import traceback
from pathlib import Path

from control import ARMS, addressed, dispatch, controller_call


def serial(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(type(value).__name__)


def line(record):
    return json.dumps(record, default=serial, ensure_ascii=False, allow_nan=False)


def record(stream, value):
    stream.write(line(value) + "\n")
    stream.flush()


def terminal(metrics):
    return metrics["success"] or metrics.get("failure")


def target_met(call, target, state):
    if call["name"] not in ("move_to", "move_by"):
        return False
    for arm in addressed(call):
        angle = target[arm]["yaw"] - state[arm]["yaw"]
        if math.dist(target[arm]["xyz"], state[arm]["xyz"]) > 0.005 or abs(math.sin(angle)) > 0.08:
            return False
    return True


def write_provenance(root):
    base = Path(__file__).resolve().parent
    files = [
        "episode.py",
        "control.py",
        "station.py",
        "original/lift.py",
        "learning/policy.py",
        "learning/schema.py",
        "learning/cli_teacher.py",
    ]
    source = {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in files}
    versions = {}
    for pkg in ("robosuite", "mujoco", "numpy", "torch", "transformers", "peft", "pillow"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    (root / "provenance.json").write_text(
        line(
            {
                "sha256": source,
                "packages": versions,
                "python": sys.version,
                "MUJOCO_GL": os.getenv("MUJOCO_GL"),
            }
        )
        + "\n"
    )


def add_video_frame(writer, env, metrics, seed):
    from PIL import Image, ImageDraw
    import numpy as np

    image = Image.fromarray(env.video_frame())
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 47), fill="black")
    draw.text(
        (10, 5),
        f"Seed {seed}   t = {metrics['sim_time']:.2f} s   {metrics['goal']}   {metrics['stage']}/7",
        fill="white",
    )
    draw.text(
        (10, 25),
        f"Fault triggered {metrics['fault_triggered']}   impact {metrics['fault_impacted']}   recovery {metrics['fault_recovered']}",
        fill="white",
    )
    writer.append_data(np.asarray(image))


def run(args, segment=None, policy=None):
    if args.max_actions is None:
        args.max_actions = 2400 if args.method in ("baseline", "controller") else 180
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    write_provenance(root)
    start = time.monotonic()
    env = writer = None
    metrics = {}
    step = decisions = rejected = 0
    history = deque(maxlen=8)
    summary = {
        "method": args.method,
        "seed": args.seed,
        "fault": args.fault,
        "model": args.model,
        "adapter": args.adapter,
        "horizon": args.horizon,
        "max_actions": args.max_actions,
        "model_based_takeover": False,
        "decision_steps": args.decision_steps,
        "status": "setup_error",
    }
    try:
        from station import Station
        from PIL import Image

        env = Station(seed=args.seed, fault=args.fault, horizon=args.horizon)
        if policy is None and args.method not in ("baseline", "controller"):
            from learning import make_policy

            policy = make_policy(method=args.method, model=args.model, adapter=args.adapter)
            if args.method == "gpt":
                summary.update(
                    teacher_model=policy.model, transport=getattr(policy, "transport", "openai-api")
                )
        if args.video:
            import imageio.v2 as imageio

            writer = imageio.get_writer(root / "episode.mp4", fps=20, macro_block_size=1)
        if args.record_data:
            (root / "frames").mkdir()
        summary["status"] = "runtime_error"
        rgb, state = env.observe()
        metrics = env.metrics()
        if writer is not None:
            add_video_frame(writer, env, metrics, args.seed)
        with (root / "steps.jsonl").open("x") as steps, (root / "decisions.jsonl").open("x") as log:
            # 记录曾经按下的按钮，松开后仍能读取。
            button_seen = dict.fromkeys(state["buttons"], False)
            while step < args.horizon and decisions < args.max_actions and not terminal(metrics):
                actor = args.method
                if segment is not None:
                    if segment.finished(metrics):
                        break
                    actor = segment.actor(metrics, decisions)
                state = dict(state, button_history=dict(button_seen))
                if segment is not None and segment.instruction:
                    state["task"] = segment.instruction
                before = state
                frame = None
                if args.record_data:
                    frame = f"frames/{decisions:05}.png"
                    Image.fromarray(rgb).save(root / frame)
                pose = env.hold_targets()
                call = None
                error = None
                # 控制器读取仿真状态，学习模型只接收图像、传感器和历史。
                if actor == "baseline":
                    targets = env.baseline_targets()
                    call = {"name": "baseline_targets", "arguments": targets}
                else:
                    try:
                        if actor == "controller":
                            if state["vision_valid"]:
                                call = controller_call(pose, env.teacher_targets())
                            else:
                                call = {"name": "get_observation", "arguments": {}}
                        else:
                            call = policy.act(rgb, state, list(history))
                        targets = dispatch(call, pose)
                    except (ValueError, TypeError, KeyError) as exc:
                        targets = pose
                        error = str(exc)
                first = step
                decisions += 1
                rejected = rejected + 1 if error else 0
                ticks = (
                    1
                    if error
                    or actor == "baseline"
                    or (segment is not None and actor == "controller")
                    or call["name"] == "get_observation"
                    else args.decision_steps
                )
                # 一次决策可以跨多个控制步，逐步检查执行效果。
                for _ in range(min(ticks, args.horizon - step)):
                    metrics = env.step(targets)
                    step += 1
                    rgb, state = env.observe()
                    for button, value in state["buttons"].items():
                        button_seen[button] |= value
                    state = dict(state, button_history=dict(button_seen))
                    if segment is not None and segment.instruction:
                        state["task"] = segment.instruction
                    metrics = env.metrics()
                    record(
                        steps,
                        dict(
                            metrics,
                            control_step=step,
                            action=decisions,
                            actor=actor,
                            targets=targets,
                            wall_time_s=time.monotonic() - start,
                        ),
                    )
                    if writer is not None:
                        add_video_frame(writer, env, metrics, args.seed)
                    # 视觉或接触发生变化时，提前结束当前调用并重新决策。
                    if (
                        terminal(metrics)
                        or state["vision_valid"] != before["vision_valid"]
                        or any(state[a]["contact"] != before[a]["contact"] for a in ARMS)
                        or (not error and step - first >= 3 and target_met(call, targets, state))
                    ):
                        break
                feedback = {"accepted": error is None, "elapsed_steps": step - first, "observed": state}
                if error:
                    feedback["error"] = error
                elif call["name"] in ("move_to", "move_by"):
                    feedback["target_reached"] = target_met(call, targets, state)
                record(
                    log,
                    {
                        "actor": actor,
                        "image": frame,
                        "observation": before,
                        "call": call,
                        "feedback": feedback,
                        "accepted": not error,
                        "demo_approved": False,
                        "first_step": first,
                        "end_step": step,
                    },
                )
                history.append({"call": call, "feedback": feedback})
                # 连续五次无效指令后终止，保留失败记录。
                if rejected >= 5:
                    break
        reason = metrics.get("failure") or (
            "consecutive_invalid_actions"
            if rejected >= 5
            else "control_horizon"
            if step >= args.horizon
            else "action_budget"
        )
        summary.update(metrics, status="completed", failure=None if metrics["success"] else reason)
    except Exception as exc:
        summary.update(metrics)
        summary["error"] = f"{type(exc).__name__}: {exc}"
        (root / "error.txt").write_text(traceback.format_exc())
    finally:
        try:
            if writer is not None:
                writer.close()
            if env is not None:
                env.close()
        finally:
            summary.update(actions=decisions, control_steps=step, wall_time_s=time.monotonic() - start)
            if segment is not None:
                summary.update(segment.metadata(metrics, decisions))
            (root / "episode.json").write_text(line(summary) + "\n")
            print(line(summary), flush=True)
    return 0 if summary["status"] == "completed" else 2


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["baseline", "controller", "gpt", "neso", "sft"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--fault", choices=["none", "vision", "gripper"], default="none")
    p.add_argument("--model", help="Neso checkpoint or GPT model name")
    p.add_argument("--adapter", help="trained local PEFT directory")
    p.add_argument("--video", action="store_true")
    p.add_argument("--record-data", action="store_true")
    p.add_argument("--horizon", type=int, default=2400)
    p.add_argument("--max-actions", type=int)
    p.add_argument("--decision-steps", type=int, default=32)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if (
        min(args.horizon, args.max_actions if args.max_actions is not None else 1, args.decision_steps)
        < 1
    ):
        sys.exit("budgets must be positive")
    sys.exit(run(args))

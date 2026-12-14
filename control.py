"""Validate Neso commands atomically and map top-down poses to both UR5e arms."""

import math
from copy import deepcopy

ARMS = ("left", "right")
BOUNDS = ((-0.45, 0.35), (-0.5, 0.5), (0.80, 1.32))


def vector(value):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("expected a JSON array with exactly three coordinates")
    if any(type(n) not in (int, float) or not math.isfinite(n) for n in value):
        raise ValueError("coordinates must be finite JSON numbers")
    return value


def addressed(call):
    return [a for a in ARMS if any(k.startswith(a + "_") for k in call["arguments"])]


def dispatch(call, pose):
    """Move relative to the measured pose at command entry, once per command."""
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        raise ValueError("expected name and arguments")
    name, args = call["name"], call["arguments"]
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    # 先在副本上校验两臂目标，任一侧越界都不执行。
    targets = {arm: deepcopy(pose[arm]) for arm in ARMS}
    if name == "get_observation" and not args:
        return targets
    if name not in ("move_to", "move_by", "set_gripper") or not args:
        raise ValueError("invalid tool or empty arm selection")
    relative = name == "move_by"
    pos = "eef_position_delta" if relative else "eef_position"
    rot = "eef_rotation_delta_deg" if relative else "eef_rotation_deg"
    allowed = ("gripper",) if name == "set_gripper" else (pos, rot)
    if set(args) - {f"{arm}_{key}" for arm in ARMS for key in allowed}:
        raise ValueError("unexpected station argument")
    for arm in addressed(call):
        t = targets[arm]
        if name == "set_gripper":
            value = args[f"{arm}_gripper"]
            if value not in ("open", "close"):
                raise ValueError("gripper must be open or close")
            t["closed"] = value == "close"
            continue
        if f"{arm}_{pos}" in args:
            xyz = vector(args[f"{arm}_{pos}"])
            # 相对位移以调用开始时的实测位置为基准。
            dest = [v + origin for v, origin in zip(xyz, t["xyz"])] if relative else xyz[:]
            if not all(lo <= v <= hi for v, (lo, hi) in zip(dest, BOUNDS)):
                raise ValueError("target outside station workspace")
            t["xyz"] = dest
        if f"{arm}_{rot}" in args:
            roll, pitch, yaw = vector(args[f"{arm}_{rot}"])
            expected_roll = 0.0 if relative else 180.0
            if abs(abs(roll) - expected_roll) > 1e-5 or abs(pitch) > 1e-5 or abs(yaw) > 180:
                raise ValueError(
                    "station supports only top-down orientation and yaw within +/-180 degrees"
                )
            # 工具使用度，底层控制器使用弧度。
            angle = math.radians(yaw) + (t["yaw"] if relative else 0.0)
            t["yaw"] = math.atan2(math.sin(angle), math.cos(angle))
    return targets


def controller_call(pose, desired):
    # 先处理夹爪开合，再发送运动目标。
    changes = {
        arm + "_gripper": ("close" if desired[arm]["closed"] else "open")
        for arm in ARMS
        if pose[arm]["closed"] != desired[arm]["closed"]
    }
    if changes:
        return {"name": "set_gripper", "arguments": changes}
    args = {}
    for arm in ARMS:
        args[arm + "_eef_position"] = [round(float(x), 3) for x in desired[arm]["xyz"]]
        args[arm + "_eef_rotation_deg"] = [180.0, 0.0, round(2 * math.degrees(desired[arm]["yaw"])) / 2]
    return {"name": "move_to", "arguments": args}

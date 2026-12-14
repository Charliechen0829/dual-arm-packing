"""The observation-to-command contract shared by both learned policies."""

import json
import math
import re

MODEL = "molinx-ai/Neso-4B"
REVISION = "76f75446e79cadde4990f2fce670cb3d394f69b4"
HISTORY_WINDOW = 4
TASK = """Control two UR5e robots. Press enable using the left gripper. Carry the empty basket
with both handles to the loading station. Load red with left, blue with right, green with left.
Carry the basket with all three blocks to discharge, set it down, release both handles,
then press confirm using the right gripper. Confirm only after the basket is stationary.
Use exactly one tool call. Supply both arm targets in the same call for a coordinated move.
A missing arm maintains its target. EEF position means the pad midpoint in world metres.
Command orientations are fixed-axis XYZ Euler angles in DEGREES. With jaws pointing down,
the pad-closing axis is the tool X direction. Absolute rotation is [180,0,yaw].
A relative rotation is [0,0,delta_yaw] about world +Z. The same pose units apply to sensors
and tools. The RGB-D visual_xyz entries estimate cube and handle centres in world metres.
A switch cap fits between open jaws. Close the pushing hand before pressing with the pads.
The button_history latch records whether a switch has physically registered. commanded_gripper is the requested open/close state, aperture is measured in metres.
Omitted position/rotation uses the current measured pose. Move both basket handles together. Keep the grippers
closed while carrying. Opposed pad contacts and motion of a block give evidence of grasp.
Observe after a loss, locate the object again, then regrasp. Hold and reacquire a missing view.
The tabletop is at z=0.800. Enable is at (-0.18,-0.245,0.833), confirm at
(-0.18,0.245,0.833). Press vertically towards z=0.815. Loading centre is (-0.13,0),
discharge centre is (0.04,0.02). The two handle centres define the basket's current
centre and orientation. basket_center_xyz estimates the basket body centre from RGB-D; when seated
its z is near 0.870 m. Prefer this estimate. If missing during a closed two-arm grasp, estimate XY as the
mean of the two measured pad midpoints. Seated handle centres are near z=0.930 m.
A seated, released basket within 0.018 m of loading XY is ready for loading. Continue with
the first cube in red/blue/green order that is still outside. Once all three remain inside,
transfer to discharge. After seating at discharge, release both handles, press confirm, and
check its button_history latch. Use a height around 1.01 for clearance. The cubes are 0.028 m wide.
Absolute command bounds are x [-0.45,0.35], y [-0.50,0.50], z [0.80,1.32],
and command yaw [-180,180] degrees. Use observed geometry and avoid crossing the two arms."""
VECTOR = {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}}


def tool(name, description, fields):
    properties = {f"{arm}_{key}": value for arm in ("left", "right") for key, value in fields.items()}
    parameters = {"type": "object", "properties": properties, "additionalProperties": False}
    if fields:
        parameters["minProperties"] = 1
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


TOOLS = [
    tool(
        "move_to",
        "Move one or both arms to absolute world XYZ (m) and/or rotation [180,0,yaw] (deg).",
        {"eef_position": VECTOR, "eef_rotation_deg": VECTOR},
    ),
    tool(
        "move_by",
        "Displace the measured pose in world XYZ (m) and/or rotation [0,0,dyaw] (deg).",
        {"eef_position_delta": VECTOR, "eef_rotation_delta_deg": VECTOR},
    ),
    tool(
        "set_gripper",
        "Open or close one or both grippers while holding the measured pose.",
        {"gripper": {"type": "string", "enum": ["open", "close"]}},
    ),
    tool("get_observation", "Hold the robots and acquire a fresh observation.", {}),
]
NAMES = {entry["function"]["name"] for entry in TOOLS}


def rounded(value):
    # 限制历史坐标的小数位数，节省上下文。
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item) for item in value]
    return value


def policy_sensors(observation):
    """Present raw pad-center poses and actuator latches in the tool's units."""
    state = dict(observation)
    for side in ("left", "right"):
        if side not in state:
            continue
        arm = dict(state[side])
        arm["eef_position"] = arm.pop("xyz")
        # 偏航角来自实测，另外两个角由竖直抓取约束决定。
        arm["measured_yaw_deg"] = math.degrees(arm.pop("yaw"))
        arm["commanded_gripper"] = "close" if arm.pop("closed") else "open"
        state[side] = arm
    return state


def user_text(observation, history):
    # 只取最近四次决策，保留每次执行后的反馈。
    recent = []
    for turn in history[-HISTORY_WINDOW:]:
        feedback = dict(turn["feedback"])
        if "observed" in feedback:
            feedback["observed"] = policy_sensors(feedback["observed"])
        recent.append({"call": turn["call"], "feedback": feedback})
    return json.dumps(
        rounded({"recent_decisions": recent, "current_observation": policy_sensors(observation)}),
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def action_label(call):
    """Quantize tool targets below the control tolerance; preserve raw commands in logs."""
    args = {}
    for field, value in call["arguments"].items():
        if isinstance(value, list):
            digits = 2 if "rotation" in field else 4
            args[field] = [round(v, digits) for v in value]
        else:
            args[field] = value
    return {"name": call["name"], "arguments": args}


def parse_call(output):
    """Read one completed Neso function call. Do not execute fragments or extra calls."""
    text = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>|\s)+$", "", output).strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    # 允许工具调用前带说明，每轮只能执行一个完整调用。
    if text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
        raise ValueError("expected exactly one tool call")
    text = text[text.index("<tool_call>") :]
    match = re.fullmatch(r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>", text, re.S)
    if not match or match[1] not in NAMES:
        raise ValueError("expected one complete station function call")
    name, body = match.groups()
    args = {}
    remaining = body.strip()
    while remaining:
        arg = re.match(r"<parameter=([a-z_]+)>\s*(.*?)\s*</parameter>", remaining, re.S)
        if not arg or arg[1] in args:
            raise ValueError("invalid or duplicate arm parameter")
        key, value = arg.groups()
        args[key] = value if name == "set_gripper" else json.loads(value)
        remaining = remaining[arg.end() :].strip()
    return {"name": name, "arguments": args}

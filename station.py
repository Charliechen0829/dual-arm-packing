"""Dual UR5e packing station. Positions are pad midpoints in world metres.

The evaluator and model-based baseline use privileged state. observe() is the
only policy input for GPT and the learned models. Dynamics run at 20 Hz.
"""

import math
from itertools import product
import xml.etree.ElementTree as ET

import numpy as np


ARMS = ("left", "right")
COLORS = ("red", "blue", "green")
HAND_FOR = (0, 1, 0)
LOAD = np.array([-0.13, 0.0])
DISCHARGE = np.array([0.04, 0.02])
TABLE = 0.80
HALF = 0.014
Z = np.array([0.0, 0.0, 1.0])
CORNERS = np.array(list(product((-HALF, HALF), repeat=3)))
PARK = np.array([[-0.21, -0.27, 1.035], [-0.21, 0.27, 1.035]])
SWATCHES = {"red": ".98 .025 .03 1", "blue": ".035 .05 .99 1", "green": ".03 .98 .055 1"}
MARKERS = ("left_handle", "right_handle")
STEPS = ("enable", "empty_transfer", "red", "blue", "green", "full_transfer", "confirm", "complete")
CAMERA = "packing_overhead"
FRAME_SIZE = 384
RIM_HALF_SEPARATION = 0.065
RIM_SURFACE_Z = 0.072
BAR_RADIUS = 0.16
BAR_HEIGHT = 0.06


def _xyz(a):
    return " ".join(str(float(v)) for v in a)


def _scene():
    from original.lift import ProcessStation

    class PackingStation(ProcessStation):
        packing_complete = False

        def _check_success(self):
            # 奖励和终止判断共用七项目标的完成标志。
            return self.packing_complete

        def _load_model(self):
            super()._load_model()
            world = self.model.worldbody
            # 筐体用中性色，避免干扰色块定位。
            pot = world.find(f".//body[@name='{self.pot.root_body}']")
            bars = (self.pot.handle0_geoms[0], self.pot.handle1_geoms[0])
            for geom in pot.iter("geom"):
                name = geom.get("name", "")
                if name.endswith("_vis"):
                    geom.attrib.pop("material", None)
                    geom.set("rgba", ".48 .47 .45 1")
                    if name == bars[0] + "_vis":
                        geom.set("rgba", ".98 .035 .98 1")
                    if name == bars[1] + "_vis":
                        geom.set("rgba", ".035 .98 .98 1")
            # 把手被挡住时，用两侧的黄色边条估计筐的位置。
            for name, sign in (("a", -1), ("b", 1)):
                ET.SubElement(
                    pot,
                    "geom",
                    name="rim_stripe_" + name,
                    type="box",
                    pos=_xyz([sign * RIM_HALF_SEPARATION, 0, RIM_SURFACE_Z - 0.001]),
                    size=".0055 .018 .001",
                    rgba=".99 .99 .012 1",
                    group="1",
                    contype="0",
                    conaffinity="0",
                    mass="0",
                )
            # 保留原工位的两个弹簧按钮。
            for button in ("enable", "start"):
                geom = world.find(f".//geom[@name='{button}_cap']")
                parent = world.find(f".//geom[@name='{button}_cap']/..")
                ET.SubElement(
                    parent,
                    "inertial",
                    pos="0 0 0",
                    mass=".025",
                    diaginertia=".00000654 .00000654 .00001201",
                )
                geom.set("group", "1")
                if button == "start":
                    geom.set("rgba", ".94 .94 .94 1")
            ET.SubElement(
                world, "camera", name=CAMERA, pos="-.035 0 1.72", xyaxes="1 0 0 0 1 0", fovy="54"
            )
            ET.SubElement(
                world,
                "site",
                name="discharge_zone",
                type="box",
                pos=_xyz([*DISCHARGE, TABLE + 0.0004]),
                size=".084 .084 .0003",
                rgba=".70 .65 .56 .55",
                group="1",
            )
            for color, rgba in SWATCHES.items():
                body = ET.SubElement(world, "body", name=color, pos="0 0 .83")
                ET.SubElement(body, "freejoint", name=color + "_joint")
                ET.SubElement(
                    body,
                    "inertial",
                    pos="0 0 0",
                    mass=".035",
                    diaginertia=_xyz([2 * 0.035 * HALF**2 / 3] * 3),
                )
                ET.SubElement(
                    body,
                    "geom",
                    name=color + "_geom",
                    type="box",
                    size=_xyz([HALF] * 3),
                    mass=".035",
                    friction="1.1 .006 .0001",
                    condim="4",
                    rgba=rgba,
                    group="1",
                )

    return PackingStation


def sample_layout(rng, table=TABLE, pot_half_height=0.07):
    """Freejoint xyz+wxyz at reset, in the same order used by the simulator."""
    # 筐的偏航角以弧度计，位置以米计。
    theta = math.pi + rng.uniform(-0.23, 0.23)
    poses = {
        "pot": np.r_[
            np.array([-0.035, 0.065]) + rng.uniform(-0.012, 0.012, 2),
            table + pot_half_height + 0.001,
            math.cos(theta / 2),
            0.0,
            0.0,
            math.sin(theta / 2),
        ]
    }
    for color, origin in zip(COLORS, ([-0.055, -0.272], [0.016, 0.30], [-0.278, -0.16])):
        angle = rng.uniform(-0.35, 0.35)
        poses[color] = np.r_[
            np.array(origin) + rng.uniform(-0.009, 0.009, 2),
            table + HALF + 0.001,
            math.cos(angle / 2),
            0.0,
            0.0,
            math.sin(angle / 2),
        ]
    return poses


def contained(cube_center, cube_rotation, pot_center, pot_rotation, half_size, thickness):
    """Test the entire oriented solid against the six inner faces of the basket."""
    world = CORNERS @ cube_rotation.T + cube_center
    # 把方块的八个角转换到筐坐标系，逐一判断是否在筐内。
    local = (world - pot_center) @ pot_rotation
    # 碰撞求解允许 1.5 mm 的穿透误差。
    return bool(
        np.all(np.abs(local[:, :2]) <= half_size[:2] - thickness + 0.0015)
        and local[:, 2].min() >= -half_size[2] + thickness - 0.0015
        and local[:, 2].max() <= half_size[2] + 0.0015
    )


def localize(rgb, depth_m, camera_position, camera_rotation, fovy, *, return_rim=False):
    """Locate visible swatches from calibrated RGB-D pixels. No geometry IDs."""
    from scipy.ndimage import label, find_objects

    h, w = depth_m.shape
    f = h / (2 * math.tan(math.radians(fovy) / 2))
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    masks = {
        "red": (r > 65) & (r > 2.1 * g) & (r > 2.1 * b),
        "green": (g > 65) & (g > 2.1 * r) & (g > 2.1 * b),
        "blue": (b > 65) & (b > 2.1 * r) & (b > 2.1 * g),
        "left_handle": (np.minimum(r, b) > 65)
        & (np.minimum(r, b) > 2.4 * g)
        & (abs(r - b) < 0.35 * np.maximum(r, b)),
        "right_handle": (np.minimum(g, b) > 65)
        & (np.minimum(g, b) > 2.4 * r)
        & (abs(g - b) < 0.35 * np.maximum(g, b)),
    }
    if return_rim:
        masks["rim"] = (
            (np.minimum(r, g) > 80)
            & (np.minimum(r, g) > 1.75 * b)
            & (np.minimum(r, g) > 0.80 * np.maximum(r, g))
        )
    stripes = []
    positions = {}
    for name, mask in masks.items():
        regions, _ = label(mask & np.isfinite(depth_m) & (depth_m > 0))
        candidates = []
        for tag, box in enumerate(find_objects(regions), start=1):
            if box is None:
                continue
            v, u = np.nonzero(regions[box] == tag)
            # 只用色块内部的像素测深，边缘可能混入机械臂。
            min_pixels = 16 if name in COLORS else 6
            if len(u) < min_pixels or min(np.ptp(v), np.ptp(u)) < 2:
                continue
            v += box[0].start
            u += box[1].start
            z = depth_m[v, u]
            rays = np.column_stack(((u + 0.5 - w / 2) * z / f, (h / 2 - v - 0.5) * z / f, -z))
            world = rays @ camera_rotation.T + camera_position
            center = np.median(world, axis=0)
            if abs(center[0]) <= 0.38 and abs(center[1]) <= 0.39 and TABLE <= center[2] < 1.29:
                if name == "rim":
                    # 按实际宽度排除按钮和反光。
                    radius = np.linalg.norm(world - center, axis=1)
                    if 12 <= len(world) and 0.010 <= np.percentile(radius, 95) <= 0.022:
                        stripes.append(center)
                    continue
                center[2] -= HALF if name in COLORS else 0.01
                candidates.append((len(u), center.round(4).tolist()))
        if name != "rim":
            positions[name] = max(candidates, key=lambda c: c[0])[1] if candidates else None
    if not return_rim:
        return positions
    best = None
    for i, p in enumerate(stripes):
        for q in stripes[i + 1 :]:
            v = q - p
            if abs(v[2]) > 0.025:
                continue
            spacing = np.linalg.norm(v)
            error = abs(spacing - 2 * RIM_HALF_SEPARATION)
            if error < 0.009 and (best is None or error < best[0]):
                best = error, (p + q) / 2, v / spacing
    return positions, (None if best is None else best[1:])


class Station:
    def __init__(self, seed, fault="none", horizon=2400):
        if fault not in {"none", "vision", "gripper"}:
            raise ValueError(f"unknown fault {fault!r}")
        self.fault = fault
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        np.random.seed(seed)
        self.env = _scene()(
            robots=["UR5e"] * 2,
            env_configuration="parallel",
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=False,
            use_object_obs=False,
            hard_reset=False,
            control_freq=20,
            horizon=horizon,
            seed=seed,
        )
        self.env.reset()
        self.m, self.d = self.env.sim.model, self.env.sim.data
        self.table = float(self.d.site_xpos[self.env.table_top_id, 2])
        # 仅在初始时放置物体，运动期间由接触力驱动。
        layout = sample_layout(self.rng, self.table, self.env.pot.body_half_size[2])
        for name, pose in layout.items():
            joint = self.env.pot.joints[0] if name == "pot" else name + "_joint"
            self.d.set_joint_qpos(joint, pose)
        self.env.sim.forward()
        self.hands = [r.gripper["right"] for r in self.env.robots]
        self.pads = np.array(
            [
                [
                    self.m.geom_name2id(hand.important_geoms[side][0])
                    for side in ("left_fingerpad", "right_fingerpad")
                ]
                for hand in self.hands
            ]
        )
        self.ctrls = [r.part_controllers["right"] for r in self.env.robots]
        self.bars = [self.env.pot.handle0_geoms[0], self.env.pot.handle1_geoms[0]]
        self.bar_ids = [self.m.geom_name2id(bar) for bar in self.bars]
        self.blocks = [self.m.body_name2id(c) for c in COLORS]
        self.stage = self.k = self.dwell = self.drops = 0
        self.requested = [False, False]
        self._applied_action = None
        self._forced_arm = None
        self.lifted = False
        self.failure = None
        self._pending_fall = {}
        self._held_high = set()
        self._blackout_delay = int(self.rng.integers(3, 9))
        self._red_visible_at = None
        self._outage_pose = None
        self._grip_center_offset = None
        self.raw_bar_center = None
        self._outage_grip = None
        self._held_during_outage = True
        self._outage_steps = 0
        self._fault_end = None
        self._injected_on = None
        self._valid_again = False
        self._fault_stage = None
        self._regained_grip = False
        self.triggered = self.impacted = self.recovered = False
        self._carried_to_goal = False
        self._baseline_failure = None
        self._confirm_armed = False
        self._cache = None
        self._baseline = Baseline(self)
        self._teacher = Baseline(self, for_tools=True)

    def _fingers(self):
        return self.d.geom_xpos[self.pads]

    def _poses(self):
        pads = self._fingers()
        axes = pads[:, 1] - pads[:, 0]
        return pads.mean(axis=1), np.arctan2(axes[:, 1], axes[:, 0])

    def _handles(self):
        return self.d.geom_xpos[self.bar_ids].copy()

    def _pot(self):
        return self.d.site_xpos[self.env.pot_center_id].copy()

    def _pot_rot(self):
        return self.d.body_xmat[self.env.pot_body_id].reshape(3, 3)

    def _pieces(self):
        return self.d.body_xpos[self.blocks].copy()

    def _both_fingers(self, hand, geom):
        return all(
            self.env.check_contact(self.hands[hand].important_geoms[s], geom)
            for s in ("left_finger", "right_finger")
        )

    def _bar_contacts(self):
        return [self._both_fingers(i, b) for i, b in enumerate(self.bars)]

    def _inside(self):
        return [
            contained(
                self.d.body_xpos[b],
                self.d.body_xmat[b].reshape(3, 3),
                self._pot(),
                self._pot_rot(),
                self.env.pot.body_half_size,
                self.env.pot.thickness,
            )
            for b in self.blocks
        ]

    def _seated(self, xy):
        root = self.env.pot.root_body
        half_z = self.env.pot.body_half_size[2]
        return bool(
            abs(self._pot()[2] - half_z - self.table) < 0.005
            and np.linalg.norm(self._pot()[:2] - xy) < 0.020
            and self._pot_rot()[2, 2] > 0.99
            and np.linalg.norm(self.d.get_body_xvelp(root)) < 0.012
            and np.linalg.norm(self.d.get_body_xvelr(root)) < 0.12
            and self.env.check_contact(self.env.pot.contact_geoms, "table_collision")
        )

    def _released(self):
        return not any(
            self.env.check_contact(h.contact_geoms, self.env.pot.contact_geoms) for h in self.hands
        )

    def _switch(self, name):
        return float(np.asarray(self.d.get_joint_qpos(name)).item())

    def _button(self, name, arm):
        return self._switch(name) < -0.005 and self.env.check_contact(
            self.hands[arm].contact_geoms, name + "_cap"
        )

    def _is_dark(self):
        if self.fault != "vision":
            return False
        if self.triggered:
            return self.k < self._fault_end
        return (
            self.stage == 2
            and self._red_visible_at is not None
            and self.k - self._red_visible_at >= self._blackout_delay
        )

    def _read_camera(self):
        img, buf = self.env.sim.render(FRAME_SIZE, FRAME_SIZE, camera_name=CAMERA, depth=True)
        img, buf = img[::-1].copy(), buf[::-1]
        m = self.m
        near = m.vis.map.znear * m.stat.extent
        far = m.vis.map.zfar * m.stat.extent
        depth = near / (1 - buf * (1 - near / far))
        cam = m.camera_name2id(CAMERA)
        return img, localize(
            img,
            depth,
            self.d.cam_xpos[cam],
            self.d.cam_xmat[cam].reshape(3, 3),
            m.cam_fovy[cam],
            return_rim=True,
        )

    def observe(self):
        # 同一控制步重复读取时复用观测，避免重复触发故障。
        if self._cache is not None:
            return self._cache
        dark = self._is_dark()
        rim = None
        if dark:
            if not self.triggered:
                self._fault_end = self.k + int(self.rng.integers(6, 14))
                self._fault_stage = self.stage
                self._outage_pose = self._poses()[0].copy()
                self._outage_grip = list(self.requested)
            self.triggered = self.impacted = True
            # 图像和视觉估计同时失效，不能沿用上一帧坐标。
            img = np.zeros((FRAME_SIZE, FRAME_SIZE, 3), np.uint8)
            estimates = dict.fromkeys((*COLORS, *MARKERS))
        else:
            img, (estimates, rim) = self._read_camera()
            if self.fault == "vision" and estimates["red"] is not None:
                if self.stage == 2 and self._red_visible_at is None:
                    self._red_visible_at = self.k
                if self.triggered:
                    self._valid_again = True
        centers, angles = self._poses()
        pads = self._fingers()
        feedback = {
            "vision_valid": not dark,
            "visual_xyz": estimates,
            "buttons": {b: self._switch(b) < -0.005 for b in ("enable", "start")},
        }
        for i, arm in enumerate(ARMS):
            # 触觉只报告指垫是否接触，不透露物体名称。
            hand_names = set(self.hands[i].contact_geoms)
            tactile = []
            for side in ("left_finger", "right_finger"):
                names = set(self.hands[i].important_geoms[side])
                touching = False
                for c in self.d.contact[: self.d.ncon]:
                    a, b = self.m.geom_id2name(c.geom1), self.m.geom_id2name(c.geom2)
                    if (a in names and b not in hand_names) or (b in names and a not in hand_names):
                        touching = True
                        break
                tactile.append(touching)
            feedback[arm] = dict(
                xyz=centers[i].tolist(),
                yaw=float(angles[i]),
                closed=self.requested[i],
                aperture=float(np.linalg.norm(pads[i, 1] - pads[i, 0])),
                contact=all(tactile),
                pad_contacts=tactile,
            )
        # 优先由筐沿定位，双臂夹紧时也可根据指垫位置估算。
        center = None
        source = None
        self.raw_bar_center = None
        if all(estimates[m] is not None for m in MARKERS):
            self.raw_bar_center = (
                np.mean([estimates[m] for m in MARKERS], axis=0) - BAR_HEIGHT * Z
            ).tolist()
        clamped = (
            all(feedback[a]["contact"] for a in ARMS)
            and abs(np.linalg.norm(centers[1] - centers[0]) - 2 * BAR_RADIUS) < 0.035
        )
        if not clamped:
            self._grip_center_offset = None
        if not dark and rim is not None:
            top, across = rim
            lateral = np.cross(Z, across)
            lateral /= np.linalg.norm(lateral)
            if lateral[1] < 0:
                lateral *= -1
            # 用筐沿估计俯仰角，夹持时再根据两手的高度差估计横滚角。
            if clamped:
                lateral[2] = (centers[1, 2] - centers[0, 2]) / (2 * BAR_RADIUS)
                lateral /= np.linalg.norm(lateral)
            up = np.cross(across, lateral)
            up /= np.linalg.norm(up)
            if up[2] < 0:
                up *= -1
            center = top - RIM_SURFACE_Z * up
            source = "rim_rgbd"
            for i, name in enumerate(MARKERS):
                point = center + (2 * i - 1) * BAR_RADIUS * lateral + BAR_HEIGHT * up
                estimates[name] = point.round(4).tolist()
            if clamped:
                self._grip_center_offset = center - centers.mean(axis=0)
        elif not dark and clamped:
            offset = self._grip_center_offset
            center = centers.mean(axis=0) + (-BAR_HEIGHT * Z if offset is None else offset)
            source = "dual_contact"
            line = centers[1] - centers[0]
            line /= np.linalg.norm(line)
            for i, name in enumerate(MARKERS):
                estimates[name] = (
                    (center + (2 * i - 1) * BAR_RADIUS * line + BAR_HEIGHT * Z).round(4).tolist()
                )
        elif not dark and all(estimates[m] is not None for m in MARKERS):
            measured = np.array([estimates[m] for m in MARKERS])
            if abs(np.linalg.norm(measured[1] - measured[0]) - 2 * BAR_RADIUS) < 0.014:
                center = measured.mean(axis=0) - BAR_HEIGHT * Z
                source = "bar_rgbd"
        feedback["basket_center_xyz"] = None if center is None else center.round(4).tolist()
        feedback["basket_center_source"] = source
        self._cache = img, feedback
        return self._cache

    def video_frame(self):
        return self.env.sim.render(800, 480, camera_name="frontview")[::-1].copy()

    def hold_targets(self):
        centers, angles = self._poses()
        return {
            arm: dict(xyz=centers[i].tolist(), yaw=float(angles[i]), closed=self.requested[i])
            for i, arm in enumerate(ARMS)
        }

    def _force_open(self):
        if self.fault != "gripper":
            return None
        # 方块被夹离桌面、尚未移到筐上方时才注入失握。
        if not self.triggered and 2 <= self.stage <= 4:
            j = self.stage - 2
            arm = HAND_FOR[j]
            p = self._pieces()[j]
            if (
                self._both_fingers(arm, COLORS[j] + "_geom")
                and p[2] > self.table + 0.067
                and np.linalg.norm(p[:2] - self._pot()[:2]) > 0.12
            ):
                self.triggered = True
                self._injected_on = (arm, j)
                self._fault_stage = self.stage
                self._fault_end = self.k + int(self.rng.integers(8, 15))
        if self.triggered and self.k < self._fault_end:
            return self._injected_on[0]
        return None

    def step(self, targets):
        if self.stage == 7 or self.failure is not None or self.k >= self.horizon:
            raise RuntimeError("episode already terminal")
        xyz, yaw = self._poses()
        previous_dark = self.fault == "vision" and self.triggered and self.k < self._fault_end
        force_open = self._force_open()
        # 按左右臂顺序拼接动作，在同一个物理步执行。
        action = []
        for i, arm in enumerate(ARMS):
            t = targets[arm]
            dest = np.asarray(t["xyz"], dtype=float)
            if dest.shape != (3,) or not np.all(np.isfinite(dest)) or not np.isfinite(t["yaw"]):
                raise ValueError("invalid Cartesian setpoint")
            self.requested[i] = bool(t["closed"])
            heading = (float(t["yaw"]) - yaw[i] + math.pi / 2) % math.pi - math.pi / 2
            rot = np.cross(self.ctrls[i].ref_ori_mat[:, 2], -Z) + Z * heading
            action.extend(
                np.r_[
                    np.clip((dest - xyz[i]) * 19, -0.6, 0.6),
                    np.clip(rot * 1.6, -0.5, 0.5),
                    1.0 if self.requested[i] and force_open != i else -1.0,
                ]
            )
        self._applied_action = np.asarray(action, dtype=float)
        self._forced_arm = ARMS[force_open] if force_open is not None else None
        self.env.step(self._applied_action)
        self.env.sim.forward()
        self.k += 1
        if previous_dark:
            self._outage_steps += 1
            displacement = np.linalg.norm(self._poses()[0] - self._outage_pose, axis=1)
            command_shift = np.array(
                [np.linalg.norm(np.asarray(targets[a]["xyz"]) - xyz[i]) for i, a in enumerate(ARMS)]
            )
            self._held_during_outage &= bool(
                displacement.max() < 0.035
                and command_shift.max() < 0.02
                and self.requested == self._outage_grip
            )
        self._cache = None
        self._evaluate()
        self.env.packing_complete = self.stage == 7
        if self.stage < 7 and self._baseline_failure:
            self.failure = self._baseline_failure
        return self.metrics()

    def _evaluate(self):
        pieces = self._pieces()
        inside = self._inside()
        ready = False
        needed = 4
        stage = self.stage
        if stage in (0, 6):
            if stage == 0:
                ready = self._button("enable", 0)
            else:
                if self._switch("start") > -0.002:
                    self._confirm_armed = True
                # 按下确认键的这一刻，重新检查物料、筐和夹爪。
                ready = (
                    self._confirm_armed
                    and self._button("start", 1)
                    and all(inside)
                    and self._seated(DISCHARGE)
                    and self._released()
                )
        elif stage in (1, 5):
            target = LOAD if stage == 1 else DISCHARGE
            height = self._pot()[2] - self.env.pot.body_half_size[2] - self.table
            target_error = np.linalg.norm(self._pot()[:2] - target)
            cargo_ok = not any(inside) if stage == 1 else all(inside)
            if all(self._bar_contacts()) and cargo_ok:
                if height > 0.07 and target_error > 0.055:
                    self.lifted = True
                if self.lifted and height > 0.045 and target_error < 0.021:
                    self._carried_to_goal = True
            elif not self._carried_to_goal:
                # 到达前松脱，之前的抬升不再有效。
                self.lifted = False
            if target_error > 0.035:
                self._carried_to_goal = False
            ready = (
                self._carried_to_goal
                and self._seated(target)
                and self._released()
                and (not any(inside) if stage == 1 else all(inside))
            )
            needed = 12
        else:
            j = stage - 2
            geom = COLORS[j] + "_geom"
            hand = HAND_FOR[j]
            grasped = self._both_fingers(hand, geom)
            airborne = pieces[j, 2] > self.table + 0.045
            if grasped and airborne:
                self.lifted = True
                self._held_high.add(j)
                if (
                    self.fault == "gripper"
                    and self.impacted
                    and self._injected_on == (hand, j)
                    and self.k >= self._fault_end
                ):
                    self._regained_grip = True
            if j in self._held_high and not grasped:
                self._held_high.remove(j)
                if np.linalg.norm(pieces[j, :2] - self._pot()[:2]) > 0.09:
                    self._pending_fall[j] = float(pieces[j, 2])
            if j in self._pending_fall:
                if pieces[j, 2] < self._pending_fall[j] - 0.014 or self.env.check_contact(
                    geom, "table_collision"
                ):
                    self.drops += 1
                    del self._pending_fall[j]
                    if self._injected_on == (hand, j) and self.k <= self._fault_end + 12:
                        self.impacted = True
                elif grasped:
                    del self._pending_fall[j]
            ready = (
                self.lifted
                and inside[j]
                and not any(self.env.check_contact(h.contact_geoms, geom) for h in self.hands)
                and np.linalg.norm(self.d.get_body_xvelp(COLORS[j])) < 0.035
                and self._seated(LOAD)
            )
            needed = 6
        # 连续达标才切换阶段，避免碰撞瞬间被误计为成功。
        self.dwell = self.dwell + 1 if ready else 0
        if self.dwell >= needed:
            self.stage += 1
            self._carried_to_goal = False
            self.dwell = 0
            self.lifted = False
        # 完成故障所在的阶段后再判定恢复。
        if self.impacted and self.stage > self._fault_stage:
            self.recovered = (
                self._regained_grip
                if self.fault == "gripper"
                else self._valid_again and self._outage_steps > 0 and self._held_during_outage
            )
        if np.any(pieces[:, 2] < self.table - 0.10) or self._pot()[2] < self.table - 0.10:
            self.failure = "object fell off the work surface"
        if self.k >= self.horizon and self.stage < 7:
            self.failure = self.failure or "control horizon exhausted"

    def metrics(self):
        pos, _ = self._poses()
        pieces = self._pieces()
        pot = self._pot()
        if self.stage in (0, 6):
            i = int(self.stage == 6)
            err = np.linalg.norm(pos[i] - [-0.18, (-0.245, 0.245)[i], 0.815])
        elif self.stage in (1, 5):
            err = np.linalg.norm(pot[:2] - (LOAD if self.stage == 1 else DISCHARGE))
        elif self.stage in (2, 3, 4):
            err = np.linalg.norm(pieces[self.stage - 2] - pot)
        else:
            err = 0.0
        return dict(
            stage=self.stage,
            goal=STEPS[self.stage],
            stage_error=float(err),
            success=self.stage == 7,
            failure=self.failure,
            sim_time=self.k / 20,
            control_step=self.k,
            forced_open_arm=self._forced_arm,
            applied_action=None if self._applied_action is None else self._applied_action.tolist(),
            left_xyz=pos[0].tolist(),
            right_xyz=pos[1].tolist(),
            drops=self.drops,
            fault_triggered=self.triggered,
            fault_impacted=self.impacted,
            fault_recovered=self.recovered,
            fault_step_end=self._fault_end,
            outage_steps=self._outage_steps,
            outage_hold=self._held_during_outage if self._outage_steps else None,
            red_relocalized=self._valid_again,
            regained_grip=self._regained_grip,
            inside=self._inside(),
            pot_xyz=pot.tolist(),
            block_xyz=pieces.tolist(),
            raw_bar_center_xyz=self.raw_bar_center,
            handle_contacts=self._bar_contacts(),
            button_depth={b: -self._switch(b) for b in ("enable", "start")},
            subphase=self._baseline.phase
            if self._baseline.used
            else (self._teacher.phase if self._teacher.used else None),
        )

    def baseline_targets(self):
        return self._baseline.targets()

    def teacher_targets(self):
        return self._teacher.targets()

    def close(self):
        self.env.close()


class Baseline:
    """Guarded feedback controller with privileged object/contact measurements."""

    def __init__(self, station, for_tools=False):
        self.s = station
        # 一次工具调用可持续多步，每个控制周期仍单独限速。
        self.for_tools = for_tools
        self.basket_step = 0.095 if for_tools else 0.026
        self.piece_step = 0.16 if for_tools else 0.027
        self.phase = "approach"
        self.stage = -1
        self.entered = 0
        self.retries = 0
        self.used = False
        self.release_xyz = None

    def _phase(self, name):
        self.phase = name
        self.entered = self.s.k

    def _retry(self):
        # 先退到安全高度再接近，最多重试三次。
        self.retries += 1
        if self.retries > 3:
            self.s._baseline_failure = f"baseline retries exhausted during {STEPS[self.s.stage]}"
        self._phase("retreat")

    def _basket(self, xyz, heading, closed):
        s = self.s
        bar = s._handles()
        pot = s._pot()
        pos, yaw = s._poses()
        direction = bar[1] - bar[0]
        heading[:] = math.atan2(direction[1], direction[0])
        goal = LOAD if s.stage == 1 else DISCHARGE
        high = s.table + s.env.pot.body_half_size[2] + 0.125
        age = s.k - self.entered
        if self.phase == "retreat":
            xyz[:] = pos
            xyz[:, 2] = np.maximum(pos[:, 2], bar[:, 2] + 0.105)
            if min(pos[:, 2] - bar[:, 2]) > 0.08:
                self._phase("approach")
        elif self.phase == "approach":
            xyz[:] = bar + 0.105 * Z
            for i in range(2):
                if pos[i, 2] < bar[i, 2] + 0.046 and np.linalg.norm(pos[i, :2] - bar[i, :2]) > 0.045:
                    xyz[i, :2] = pos[i, :2]
            error = np.abs((heading - yaw + math.pi / 2) % math.pi - math.pi / 2)
            if np.linalg.norm(xyz - pos, axis=1).max() < 0.014 and error.max() < 0.14:
                self._phase("descend")
        elif self.phase in ("descend", "grasp"):
            xyz[:] = bar
            if self.phase == "descend" and np.linalg.norm(xyz - pos, axis=1).max() < 0.007:
                self._phase("grasp")
            closed[:] = self.phase == "grasp"
            if self.phase == "grasp" and all(s._bar_contacts()) and age >= 3:
                self.origin = pot.copy()
                self.offset = pos - pot
                self._phase("raise")
        elif self.phase in ("raise", "carry", "lower"):
            closed[:] = True
            target = np.r_[
                self.origin[:2] if self.phase == "raise" else goal,
                high if self.phase != "lower" else s.table + s.env.pot.body_half_size[2] - 0.003,
            ]
            # 两只手共享筐的平移量，避免一端先走。
            delta = np.clip(target - pot, -self.basket_step, self.basket_step)
            if self.phase == "raise":
                xyz[:] = pot + self.offset + delta
            else:
                xyz[:] = bar + delta
                ideal = np.array([[0, -1], [0, 1]]) * np.linalg.norm(direction[:2]) / 2
                xyz[:, :2] += np.clip(ideal - (bar[:, :2] - pot[:2]), -0.012, 0.012)
            if self.phase != "lower" and not all(s._bar_contacts()) and age >= 3:
                self._retry()
            elif self.phase == "raise" and pot[2] > high - 0.012:
                self._phase("carry")
            elif self.phase == "carry" and np.linalg.norm(pot[:2] - goal) < 0.012:
                self._phase("lower")
            elif (
                self.phase == "lower"
                and pot[2] - s.table - s.env.pot.body_half_size[2] < 0.004
                and np.linalg.norm(pot[:2] - goal) < 0.018
            ):
                self.release_xyz = pos.copy()
                self._phase("release")
        elif self.phase == "release":
            xyz[:] = self.release_xyz + min(0.10, max(0, age - 9) * 0.006) * Z
        if s.k - self.entered > 180 and self.phase != "retreat":
            self._retry()

    def _piece(self, xyz, heading, closed):
        s = self.s
        # j 按红、蓝、绿编号，p 表示当前方块中心。
        j = s.stage - 2
        arm = HAND_FOR[j]
        pos, _ = s._poses()
        p = s._pieces()[j]
        pot = s._pot()
        grip = s._both_fingers(arm, COLORS[j] + "_geom")
        rim = pot[2] + s.env.pot.body_half_size[2]
        # 放置点在筐的局部坐标系中定义，跟随筐一起旋转。
        slot = np.array([(-0.025, 0.027, 0)[j], (-0.023, -0.018, 0.027)[j], 0.0])
        drop = pot + s._pot_rot() @ slot
        drop[2] = rim + 0.045
        age = s.k - self.entered
        tall = max(1.015, drop[2] + 0.03)
        cube_rot = s.d.body_xmat[s.blocks[j]].reshape(3, 3)
        heading[arm] = math.atan2(cube_rot[1, 0], cube_rot[0, 0])
        if self.for_tools:
            # 方块有四种等价抓取方向，优先避开旁边的按钮。
            offsets = (heading[arm] - math.pi / 2 + math.pi / 4) % (math.pi / 2) - math.pi / 4
            heading[arm] = math.pi / 2 + offsets
        grasp_point = p + (0.004 if self.for_tools else 0.0) * Z
        if self.phase == "retreat":
            xyz[arm] = [*pos[arm, :2], tall]
            if pos[arm, 2] > tall - 0.014:
                self._phase("approach")
        elif self.phase == "approach":
            xyz[arm] = [*p[:2], tall]
            if pos[arm, 2] < rim + 0.025 and np.linalg.norm(pos[arm, :2] - p[:2]) > 0.035:
                xyz[arm, :2] = pos[arm, :2]
            if (
                np.linalg.norm(pos[arm] - xyz[arm]) < 0.012
                and np.linalg.norm(pos[arm, :2] - p[:2]) < 0.011
            ):
                self._phase("descend")
        elif self.phase in ("descend", "grasp"):
            xyz[arm] = grasp_point
            if self.phase == "descend" and np.linalg.norm(pos[arm] - grasp_point) < 0.006:
                self._phase("grasp")
            closed[arm] = self.phase == "grasp"
            if self.phase == "grasp" and grip and age >= 3:
                self.pick_xy = p[:2].copy()
                # 记下夹持偏移，移动时让方块中心对准放置点。
                self.grip_offset = pos[arm] - p
                self.carry_yaw = heading[arm]
                self._phase("raise")
        elif self.phase in ("raise", "deliver", "place"):
            heading[arm] = self.carry_yaw
            closed[arm] = True
            dst = drop.copy()
            if self.phase != "place":
                dst[2] = tall
            if self.phase == "raise":
                dst[:2] = self.pick_xy
            xyz[arm] = p + self.grip_offset + np.clip(dst - p, -self.piece_step, self.piece_step)
            if not grip and age >= 2:
                self._retry()
            elif self.phase == "raise" and p[2] > tall - 0.012:
                self._phase("deliver")
            elif self.phase == "deliver" and np.linalg.norm(p[:2] - drop[:2]) < 0.009:
                self._phase("place")
            elif self.phase == "place" and np.linalg.norm(p - drop) < 0.010:
                self.release_xyz = pos[arm].copy()
                self._phase("release")
        elif self.phase == "release":
            heading[arm] = self.carry_yaw
            xyz[arm] = self.release_xyz + min(0.080, max(0, age - 8) * 0.004) * Z
            if age > 25 and not s._inside()[j] and p[2] < s.table + 0.045:
                self._retry()
        if s.k - self.entered > 130:
            self._retry()

    def targets(self):
        s = self.s
        self.used = True
        if s.stage != self.stage:
            self.stage = s.stage
            self.retries = 0
            self._phase("approach")
        if not s.observe()[1]["vision_valid"]:
            # 黑屏期间保持当前姿态和夹爪状态。
            return s.hold_targets()
        xyz = PARK.copy()
        heading = np.full(2, math.pi / 2)
        closed = np.zeros(2, dtype=bool)
        if s.stage in (0, 6):
            arm = int(s.stage == 6)
            pos, _ = s._poses()
            xyz[arm] = [-0.18, (-0.245, 0.245)[arm], 0.815]
            if np.linalg.norm(pos[arm, :2] - xyz[arm, :2]) > 0.012:
                xyz[arm, 2] = 0.995
            closed[arm] = True
            if s.k - self.entered > 180:
                s._baseline_failure = "baseline button press timeout"
        elif s.stage in (1, 5):
            self._basket(xyz, heading, closed)
        elif s.stage in (2, 3, 4):
            self._piece(xyz, heading, closed)
        return {
            arm: dict(xyz=xyz[i].tolist(), yaw=float(heading[i]), closed=bool(closed[i]))
            for i, arm in enumerate(ARMS)
        }

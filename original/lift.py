"""Run the two UR5e arms with contact-guarded Cartesian feedback."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
import robosuite
import xml.etree.ElementTree as ET
from robosuite.environments.manipulation.two_arm_lift import TwoArmLift


class ProcessStation(TwoArmLift):
    def _load_model(self):
        super()._load_model()
        world = self.model.worldbody
        for name, y, color in [("enable", -.245, "0.9 .55 .03 1"), ("start", .245, ".1 .8 .4 1")]:
            housing = ET.SubElement(world, "body", pos=f"-.18 {y} .81")
            ET.SubElement(housing, "geom", type="cylinder", size=".043 .01", rgba=".25 .25 .25 1")
            cap = ET.SubElement(housing, "body", pos="0 0 .023")
            ET.SubElement(cap, "joint", name=name, type="slide", axis="0 0 1", range="-.012 0", stiffness="1400", damping="7")
            ET.SubElement(cap, "geom", name=name+"_cap", type="cylinder", size=".031 .008", mass=".025", rgba=color)
        ET.SubElement(world, "site", type="box", pos="-.13 0 .8003", size=".095 .092 .0003", rgba=".15 .55 .8 .65", group="1")


def trial(seed, number, writer, debug=False):
    np.random.seed(seed)
    env = ProcessStation(robots=["UR5e"] * 2, env_configuration="parallel",
                         has_renderer=False, has_offscreen_renderer=writer is not None,
                         use_camera_obs=False, control_freq=20, horizon=500, seed=seed)
    env.reset()
    m, d = env.sim.model, env.sim.data
    hands = [r.gripper["right"] for r in env.robots]
    pads = np.array([[m.geom_name2id(hand.important_geoms[key][0])
                      for key in ("left_fingerpad", "right_fingerpad")] for hand in hands])
    bars = [env.pot.handle0_geoms[0], env.pot.handle1_geoms[0]]
    ids = [m.geom_name2id(b) for b in bars]
    ctrls = [r.part_controllers["right"] for r in env.robots]
    table = float(d.site_xpos[env.table_top_id, 2])
    goal = np.array([-.13, 0.0])
    phase, age, hold = "enable", 0, 0
    rng = np.random.default_rng(seed+190)
    blackout = int(rng.integers(3,19)) if rng.random()<.5 else 0
    slip = int(rng.integers(4,15)) if rng.random()<.35 else -1
    force_open = int(rng.integers(0,2))
    events=[]
    peak, reached, carried, success = 0., False, False, False
    history = []
    for k in range(500):
        xyz = d.site_xpos[env.pot_center_id].copy()
        height = xyz[2] - env.pot.top_offset[2] - table
        error = np.linalg.norm(xyz[:2] - goal)
        peak = max(peak, height)
        handles = d.geom_xpos[ids].copy()
        fingers = d.geom_xpos[pads]
        centers = fingers.mean(axis=1)
        contacts = [all(env.check_contact(hand.important_geoms[side], bar)
                        for side in ("left_finger", "right_finger")) for hand, bar in zip(hands, bars)]
        both = all(contacts)
        lost = phase in ("raise", "orient", "carry") and not both
        up = np.array([0., 0., 1.])
        targets = handles.copy()
        closed = phase in ("close", "raise", "orient", "carry", "lower")
        push = phase in ("enable","start")
        pushing = 0 if phase=="enable" else 1
        if push:
            targets = handles + .115*up
            targets[pushing] = [-.18, [-.245,.245][pushing],.815]
            if np.linalg.norm(centers[pushing,:2]-targets[pushing,:2])>.012:
                targets[pushing,2]=.915
        elif phase == "above":
            targets += .09 * up
            if centers[0,2] < table+.105 and centers[0,1]<-.21:
                targets[0,:2]=centers[0,:2]
        elif phase in ("raise", "orient", "carry", "lower"):
            desired = origin.copy()
            if phase in ("carry", "lower"):
                desired[:2] = goal
            if phase in ("raise", "orient", "carry"):
                desired[2] += .15
            # Common translation preserves handle spacing. Bounded errors limit speed.
            targets = grip_centers + (xyz - origin) + np.clip(desired - xyz, -.028, .028)
            if phase in ("orient","carry","lower"):
                # Align the two handles with the receiving station's y-axis.
                targets = handles + np.clip(desired-xyz,-.028,.028)
                ideal = np.array([[0,-1],[0,1]]) * np.linalg.norm(handles[0,:2]-handles[1,:2])/2
                targets[:,:2] += np.clip(ideal-(handles[:,:2]-xyz[:2]),-.016,.016)
            if phase == "lower":
                targets[:, 2] -= .003
        elif phase == "release":
            targets = release_centers + up * min(.095, max(0, age-10)*.004)
        actions = []
        angle_errors = []
        for i, c in enumerate(ctrls):
            axis = fingers[i, 1] - fingers[i, 0]
            radial = handles[i] - handles[1-i]
            yaw = np.arctan2(np.cross(axis[:2], radial[:2]), np.dot(axis[:2], radial[:2]))
            yaw = (yaw + np.pi/2) % np.pi - np.pi/2
            z = c.ref_ori_mat[:, 2]
            rot = np.cross(z, -up) + up * yaw
            angle_errors.append(abs(yaw))
            actions.extend(np.r_[np.clip((targets[i]-centers[i])*19, -.6, .6),
                                 np.clip(rot*1.6, -.5, .5), 1 if closed or (push and i==pushing) else -1])
        dist = np.linalg.norm(targets-centers, axis=1).max()
        settled = np.linalg.norm(d.get_body_xvelp(env.pot.root_body)) < .012 and np.linalg.norm(d.get_body_xvelr(env.pot.root_body)) < .12
        pressed = push and d.get_joint_qpos(phase)<-.005
        ready = {"enable":pressed,"start":pressed and settled and error<.02 and abs(height)<.005,
                 "orient":both and height>.10 and abs(handles[1,0]-handles[0,0])<.018,
                 "above":dist<.015 and max(angle_errors)<.12, "descend":dist<.006,
                 "close":both, "raise":both and height>.12,
                 "carry":both and height>.10 and error<.014,
                 "lower":height<.004 and error<.02,
                 "release":abs(height)<.005 and error<.02 and settled and d.get_body_xmat(env.pot.root_body)[2,2]>.99 and not any(contacts) and min(centers[:,2]-handles[:,2])>.06}[phase]
        event=""
        if phase=="descend" and 2<=age<2+blackout:
            event="handle tracker unavailable"
            actions=np.zeros(14); actions[[6,13]]=-1
            ready=False
            if age==2: events.append([k,event])
        if phase=="carry" and slip<=age<slip+5 and slip>=0:
            event="gripper pressure loss"
            actions[force_open*7+6]=-1
            if age==slip: events.append([k,event])
        hold = hold+1 if ready else 0
        if writer is not None:
            frame = env.sim.render(800, 480, camera_name="frontview")[::-1]
            im = Image.fromarray(frame); draw = ImageDraw.Draw(im)
            draw.rectangle((8,8,465,63),fill="black")
            draw.text((16,14),f"Trial {number}   seed {seed}   {phase}   fingers on handles {contacts}",fill="white")
            draw.text((16,37),f"Pot clearance {height*100:.1f} cm   target error {error*100:.1f} cm",fill="white")
            draw.text((16,65),event or ("GRASP LOST" if lost else ""),fill="yellow",stroke_width=1,stroke_fill="black")
            writer.append_data(np.asarray(im))
        if debug and k%30==0: print(k,phase,round(dist,3),np.round(angle_errors,2),contacts,round(height,3),flush=True)
        if lost:
            phase="lost_grasp"
            break
        if phase=="descend" and blackout and age==16 and blackout>=15:
            phase="tracking_timeout"
            break
        if hold >= (12 if phase=="release" else 4):
            history.append([phase,k,round(float(height),4),round(float(error),4)])
            if phase=="close":
                origin, grip_centers = xyz.copy(), centers.copy()
            elif phase=="raise": reached=True
            elif phase=="carry": carried=True
            elif phase=="lower": release_centers=centers.copy()
            elif phase=="start":
                success=reached and carried
                break
            phase = {"enable":"above","above":"descend","descend":"close","close":"raise","raise":"orient","orient":"carry","carry":"lower","lower":"release","release":"start"}[phase]
            hold,age=0,0
        elif age>140: break
        env.step(np.array(actions))
        age+=1
    env.close()
    return dict(seed=seed,success=success,phase=phase,peak_cm=round(peak*100,2),
                final_error_cm=round(error*100,2),frames=k+1,history=history,events=events)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--trials",type=int,default=10)
    parser.add_argument("--seed",type=int,default=20261208)
    parser.add_argument("--video")
    parser.add_argument("--debug",action="store_true")
    args=parser.parse_args()
    writer=imageio.get_writer(args.video,fps=20,macro_block_size=1) if args.video else None
    results=[]
    try:
        for n in range(args.trials):
            results.append(trial(args.seed+n,n+1,writer,args.debug))
            print(json.dumps(results[-1]),flush=True)
    finally:
        if writer: writer.close()
    if args.video:
        Path(args.video).with_suffix(".json").write_text(json.dumps(results,indent=2))

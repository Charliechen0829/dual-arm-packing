"""Compare finished paired trials and cross-check them against the raw controller logs."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import math
import argparse

from evaluate import HERE, METHODS, STAGES, episode_path, summarize


def load_json(path):
    return json.loads(path.read_text())


def audit_trial(path, method, seed, fault, video=False):
    meta = load_json(path/"episode.json")
    if (meta["method"], meta["seed"], meta["fault"], meta["status"]) != (method, seed, fault, "completed"):
        raise ValueError(f"metadata mismatch at {path}")
    if meta["model_based_takeover"]:
        raise ValueError(f"policy takeover in primary panel {path}")
    steps = [json.loads(s) for s in (path/"steps.jsonl").read_text().splitlines()]
    decisions = [json.loads(s) for s in (path/"decisions.jsonl").read_text().splitlines()]
    if len(decisions) != meta["actions"] or len(steps) != meta["control_steps"] or not steps:
        raise ValueError(f"incomplete raw log at {path}")
    prev = 0
    for index,r in enumerate(steps,1):
        if (r["control_step"] != index or r["stage"] not in (prev,prev+1)
                or abs(r["sim_time"]-index/20)>1e-6 or r.get("actor",method) != method):
            raise ValueError(f"nonconsecutive or inconsistent physics at {path} step {index}")
        prev = r["stage"]
    step = 0
    invalid = 0
    for i,d in enumerate(decisions,1):
        if d["first_step"] != step or d["end_step"]<=step or d.get("actor",method)!=method:
            raise ValueError(f"discontinuous actions at {path} decision {i}")
        if any(r["action"]!=i for r in steps[step:d["end_step"]]):
            raise ValueError(f"action/control log mismatch at {path} decision {i}")
        step = d["end_step"]
        invalid += not d["accepted"]
    last = steps[-1]
    for key in ("stage","success","inside","drops","fault_triggered","fault_impacted","fault_recovered"):
        if meta[key] != last[key]:
            raise ValueError(f"stale terminal {key} at {path}")
    if step != len(steps) or (meta["stage"] == 7) != meta["success"]:
        raise ValueError(f"terminal outcome mismatch at {path}")
    if meta["success"] and (not all(last["inside"]) or any(last["handle_contacts"])
               or last["button_depth"]["start"]<.005 or math.dist(last["pot_xyz"][:2],[.04,.02])>=.02):
        raise ValueError(f"missing terminal evidence at {path}")
    if meta["fault_recovered"] and not (meta["fault_triggered"] and meta["fault_impacted"]):
        raise ValueError(f"recovery without effective fault at {path}")
    if meta["fault_recovered"] and fault=="gripper" and not (last["regained_grip"] and last["drops"]>=1):
        raise ValueError(f"missing physical regrasp at {path}")
    if meta["fault_recovered"] and fault=="vision" and not (last["red_relocalized"] and last["outage_hold"]):
        raise ValueError(f"missing blackout hold and relocalization at {path}")
    if video:
        import imageio.v2 as imageio
        with imageio.get_reader(path/"episode.mp4") as reader:
            if reader.count_frames() != len(steps)+1 or abs(reader.get_meta_data()["fps"]-20)>.01:
                raise ValueError(f"video duration mismatch at {path}")
    return dict(method=method,seed=seed,fault=fault,stage=meta["stage"],success=meta["success"],
                actions=len(decisions),invalid_calls=invalid,steps=len(steps),
                station_sha256=load_json(path/"provenance.json")["sha256"]["station.py"])


def figure(root, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig,(left,right)=plt.subplots(1,2,figsize=(11.5,4.5),layout="constrained",
                                   gridspec_kw={"width_ratios":[1.3,1]})
    labels = ["Enable","Empty basket","Red","Blue","Green","Full basket","Confirm"]
    for m,color,label in zip(METHODS, ["#166c76","#ba632f","#5545a5"],
                             ["A · Model-based","B · Neso-4B","C · LoRA"]):
        panel=[r for r in rows if r["method"]==m]
        if not all(r["status"]=="completed" for r in panel):
            continue
        reach=[sum(r["stage"]>=s for r in panel)/len(panel)*100 for s in range(1,8)]
        left.plot(range(7),reach,marker="o",color=color,label=label,lw=2)
        steps=[r["control_steps"] for r in panel]
        x=METHODS.index(m)
        right.scatter(np.linspace(x-.12,x+.12,len(steps)),steps,s=28,color=color,alpha=.75)
        right.hlines(np.median(steps),x-.25,x+.25,color=color,lw=3)
    left.set(ylim=(-5,105),ylabel="Trials reaching goal (%)",xticks=range(7),xticklabels=labels,
             title="Seven goals in order")
    left.tick_params(axis="x",rotation=30)
    left.legend(frameon=False,fontsize=9)
    right.set(ylabel="Physics control steps (20 Hz)",xticks=range(3),xticklabels=["A","B","C"],
              title="Ten paired seeds per method")
    for axis in (left,right):
        axis.grid(axis="y",alpha=.20)
    fig.savefig(root/"comparison.png",dpi=175)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--video",action="store_true")
    p.add_argument("--allow-incomplete",action="store_true")
    a=p.parse_args()
    cases=load_json(HERE/"configs/test.json")
    rows=summarize(a.root,cases,figures=True)
    finished=[r for r in rows if r["status"]=="completed"]
    if len(finished)!=len(cases)*len(METHODS) and not a.allow_incomplete:
        p.error("paired test panel incomplete")
    audit=[audit_trial(episode_path(a.root,r["method"],r["seed"]),r["method"],r["seed"],r["fault"],a.video)
           for r in finished]
    station_sha = hashlib.sha256((HERE / "station.py").read_bytes()).hexdigest()
    if any(r["station_sha256"] != station_sha for r in audit):
        raise ValueError("physical station differs from the tested source")
    panel = defaultdict(set)
    for r in audit:
        if r["method"] == "baseline":
            continue
        path = episode_path(a.root, r["method"], r["seed"])
        meta = load_json(path/"episode.json")
        provenance = load_json(path/"provenance.json")["sha256"]
        for key in ("model","max_actions","horizon","decision_steps"):
            panel[key].add(meta[key])
        for name in ("episode.py","control.py","learning/schema.py","learning/policy.py"):
            panel[name].add(provenance[name])
        if meta["method"]=="neso" and meta["adapter"] is not None:
            raise ValueError("base evaluation loaded an adapter")
        if meta["method"]=="sft" and not meta["adapter"]:
            raise ValueError("missing adapter during SFT evaluation")
    if any(len(values)!=1 for values in panel.values()):
        raise ValueError(f"paired model settings differ: {panel}")
    (a.root/"verification.json").write_text(json.dumps(audit,indent=2)+"\n")
    figure(a.root,rows)
    print(json.dumps(dict(verified=len(audit),expected=len(cases)*len(METHODS),
                          successes=Counter(r["method"] for r in audit if r["success"]))))


if __name__=="__main__":
    main()

"""Quantify contact and motion evidence from recorded episodes without re-running a policy."""
import csv
import argparse
from collections import Counter
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "configs/test.json").read_text())


def alignment(decisions, samples):
    """Measure visual alignment only during the empty-basket objective.

    For each observation use the worse of the left/right pad-to-handle distances.
    This is a sensor estimate. The physics contact counts are checked independently.
    """
    observed, closing = [], []
    for d in decisions:
        if not d["first_step"] or samples[d["first_step"] - 1]["stage"] != 1:
            continue
        obs = d["observation"]
        xyz = obs["visual_xyz"]
        if not all(xyz.get(arm+"_handle") is not None for arm in ("left","right")):
            continue
        gap = max(math.dist(obs[a]["xyz"],xyz[a+"_handle"]) for a in ("left","right"))
        observed.append(gap)
        if d["accepted"] and all(samples[d["first_step"]]["targets"][a]["closed"]
                                 for a in ("left","right")):
            closing.append(gap)
    return dict(visible_empty_handle_observations=len(observed),
                min_max_pad_handle_distance_m=min(observed,default=None),
                min_max_pad_handle_distance_closed_m=min(closing,default=None))


def behavior(path):
    outcome = json.loads((path / "episode.json").read_text())
    with (path / "decisions.jsonl").open() as stream:
        decisions = list(map(json.loads, stream))
    with (path / "steps.jsonl").open() as stream:
        samples = list(map(json.loads, stream))
    reasons = Counter(r["feedback"]["error"] for r in decisions if not r["accepted"])
    contacts = [r for r in samples if all(r["handle_contacts"])]
    travel = [r for r in contacts if r["stage"]==1 and r["pot_xyz"][2] > .94]
    return dict(method=outcome["method"],seed=outcome["seed"],fault=outcome["fault"],
                goals=outcome["stage"],stop=outcome["failure"],actions=len(decisions),
                rejected=sum(reasons.values()),outside_workspace=reasons["target outside station workspace"],
                dual_handle_steps=len(contacts), empty_lift_dual_steps=len(travel),
                any_arm_handle_steps=sum(any(r["handle_contacts"]) for r in samples),
                max_basket_center_z_m=max(r["pot_xyz"][2] for r in samples),
                min_load_xy_during_dual_lift_m=min((math.dist(r["pot_xyz"][:2],[-.13,0]) for r in travel),default=None),
                drops=outcome["drops"],recovered=outcome["fault_recovered"],
                **alignment(decisions, samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT / "runs/test")
    out = parser.parse_args().root
    rows=[]
    for method in ("baseline","neso","sft"):
        dirs=[out / method / str(seed) for seed,_ in MANIFEST]
        if not all((d/"episode.json").exists() for d in dirs):
            continue
        panel=[behavior(d) for d in dirs]
        rows.extend(panel)
        print(method, "trials with simultaneous grips",sum(r["dual_handle_steps"]>0 for r in panel),
              "with dual-arm empty lift",sum(r["empty_lift_dual_steps"]>0 for r in panel),
              "invalid",sum(r["rejected"] for r in panel),
              "out of bounds",sum(r["outside_workspace"] for r in panel),
              "calls",sum(r["actions"] for r in panel))
    if rows:
        with (out/"behavior.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()

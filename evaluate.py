"""Run the fixed paired test design and regenerate tables/figures from raw evidence."""
import argparse
from collections import Counter
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path
from collections import deque

HERE = Path(__file__).resolve().parent
METHODS = ("baseline", "neso", "sft")
STAGES = ("enable", "empty delivery", "red load", "blue load", "green load",
          "loaded delivery", "release and confirm")


def ratio(num, den):
    return num / den if den else None


def mean(rows, key):
    return statistics.mean(r[key] for r in rows) if rows else None


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def episode_path(root, method, seed):
    return root / method / str(seed)


def plot_run(path):
    from runtime.tracking import tracking
    tracking(path)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(s) for s in (path / "steps.jsonl").read_text().splitlines()]
    if not rows:
        return
    fig = plt.figure(figsize=(13, 5), layout="constrained")
    armplot = fig.add_subplot(121, projection="3d")
    for arm in ["left", "right"]:
        points = [r[f"{arm}_xyz"] for r in rows]
        armplot.plot(*zip(*points), label=arm)
    armplot.set(xlabel="World x (m)", ylabel="World y (m)", zlabel="World z (m)")
    armplot.legend()
    errplot = fig.add_subplot(122)
    for i, name in enumerate(STAGES):
        errors = [(r["sim_time"], r["stage_error"]) for r in rows if
                  r["stage"] == i and r.get("stage_error") is not None]
        if errors:
            errplot.plot(*zip(*errors), label=name)
    errplot.set(xlabel="Simulation time (s)", ylabel="Current stage error (m)")
    if errplot.get_legend_handles_labels()[0]:
        errplot.legend(fontsize="small")
    fig.savefig(path / "trajectory-errors.png", dpi=150)
    plt.close(fig)


def failure_evidence(path):
    meta = json.loads((path/"episode.json").read_text())
    history = Counter()
    invalid = Counter()
    tail = deque(maxlen=6)
    with (path/"decisions.jsonl").open() as stream:
        for raw in stream:
            row = json.loads(raw)
            call = row.get("call") or {}
            name = call.get("name","malformed")
            history[name] += 1
            if not row["accepted"]:
                invalid[row["feedback"].get("error","invalid")] += 1
            tail.append(name)
    return dict(seed=meta["seed"], fault=meta["fault"], completed_goals=meta["stage"],
                first_unfinished_goal=STAGES[meta["stage"]], termination=meta["failure"],
                final_stage_error_m=meta["stage_error"], final_basket_xyz=meta["pot_xyz"],
                final_inside=meta["inside"], last_handle_contacts=meta["handle_contacts"],
                drops=meta["drops"], impacted=meta["fault_impacted"], recovered=meta["fault_recovered"],
                tool_counts=history, invalid_action_counts=invalid, last_tools=list(tail))


def summarize(root, cases, figures=False):
    rows = []
    summary = []
    for method in METHODS:
        completed = []
        for seed, fault in cases:
            path = episode_path(root, method, seed)
            file = path / "episode.json"
            data = json.loads(file.read_text()) if file.exists() else {}
            if data and (data["method"], data["seed"], data["fault"]) != (method, seed, fault):
                raise ValueError(f"scenario mismatch at {path}")
            valid = data.get("status") == "completed"
            if valid:
                completed.append(data)
                if figures:
                    plot_run(path)
            fields = ("status","success","stage","failure","drops","fault_triggered",
                      "fault_impacted","fault_recovered","actions","control_steps",
                      "sim_time","wall_time_s","error")
            row = dict(method=method, seed=seed, fault=fault)
            row.update({k:data.get(k) for k in fields})
            row["status"] = data.get("status", "unattempted")
            rows.append(row)
        successes = sum(r["success"] for r in completed)
        item = dict(method=method, scheduled=len(cases), completed=len(completed),
                    full_task_successes=successes,
                    full_panel_success_rate=ratio(successes,len(cases)) if len(cases)==len(completed) else None)
        for i in range(1,8):
            item[f"reached_{i}_among_completed"] = ratio(sum(r["stage"] >= i for r in completed), len(completed))
        for name in ("vision", "gripper"):
            assigned = [r for r in completed if r["fault"] == name]
            triggered = [r for r in assigned if r["fault_triggered"]]
            impacted = [r for r in triggered if r["fault_impacted"]]
            recovered = [r for r in impacted if r["fault_recovered"]]
            item.update({f"{name}_assigned_completed":len(assigned), f"{name}_triggered":len(triggered),
                         f"{name}_impacted":len(impacted), f"{name}_recovered":len(recovered),
                         f"{name}_recovery_rate":ratio(len(recovered),len(impacted)),
                         f"{name}_finished_after_recovery":sum(r["success"] for r in recovered)})
        for key in ("actions","drops","sim_time","wall_time_s"):
            item[f"mean_{key}_completed"] = mean(completed, key)
        summary.append(item)
    root.mkdir(parents=True, exist_ok=True)
    write_csv(root / "trials.csv", rows)
    write_csv(root / "summary.csv", summary)
    evidence = {}
    notes = ["# Evaluation outcomes", ""]
    for method in METHODS:
        panel = [r for r in rows if r["method"] == method]
        done = [r for r in panel if r["status"] == "completed"]
        notes.extend([f"## {method}", "", f"{len(done)} of {len(panel)} fixed trials executed.", ""])
        evidence[method] = [failure_evidence(episode_path(root, method,r["seed"])) for r in done if not r["success"]]
        causes = Counter((r["stage"], r["failure"]) for r in done if not r["success"])
        for (stage,reason),count in causes.most_common():
            seeds = [str(r["seed"]) for r in done if r["stage"] == stage and r["failure"] == reason]
            notes.append(f"- {count} stopped after {stage}/7 goals during {STAGES[stage]} ({reason}). Seeds {', '.join(seeds)}.")
        for fault in ("vision","gripper"):
            for r in done:
                if r["fault"] == fault and not r["fault_triggered"]:
                    notes.append(f"- Seed {r['seed']} ended before {fault} injection.")
        if done:
            notes.append("")
    (root / "failures.json").write_text(json.dumps(evidence, indent=2) + "\n")
    (root / "outcomes.md").write_text("\n".join(notes)+"\n")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--adapter")
    p.add_argument("--model")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    cases = json.loads((HERE / "configs/test.json").read_text())
    if not args.report_only:
        for method in args.methods:
            for seed, fault in cases:
                path = episode_path(args.out, method, seed)
                if (path / "episode.json").exists():
                    continue
                command = [sys.executable, str(HERE / "episode.py"), "--out", str(path),
                           "--method", method, "--seed", str(seed), "--fault", fault]
                if args.video:
                    command.append("--video")
                if method == "sft" and args.adapter:
                    command.extend(["--adapter", args.adapter])
                if method != "baseline" and args.model:
                    command.extend(["--model", args.model])
                result = subprocess.run(command)
                if result.returncode and not (path / "episode.json").exists():
                    sys.exit(f"episode interrupted: {path}")
                if result.returncode and json.loads((path / "episode.json").read_text())["status"] == "setup_error":
                    break
    rows = summarize(args.out, cases, args.plots)
    if not args.report_only and any(r["status"] != "completed" for r in rows if r["method"] in args.methods):
        sys.exit("evaluation panel incomplete; see trials.csv")


if __name__ == "__main__":
    main()

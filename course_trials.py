"""Ten fresh, consecutive controller episodes on the same predetermined test schedule."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from evaluate import HERE, write_csv, plot_run, failure_evidence
from report_results import audit_trial


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    dest=parser.parse_args().out
    if sys.version_info[:2]!=(3,13) or version("mujoco")!="4.1.0":
        parser.error("use ./course.sh ten")
    dest.mkdir(parents=True,exist_ok=False)
    summary=[]
    verification=[]
    failures=[]
    cases=json.loads((HERE/"configs/test.json").read_text())
    for num,(seed,fault) in enumerate(cases,1):
        d=dest/str(seed)
        subprocess.run([sys.executable,"episode.py","--method","baseline","--seed",str(seed),
                       "--fault",fault,"--video","--out",str(d)],check=True)
        meta=json.loads((d/"episode.json").read_text())
        verification.append(audit_trial(d,"baseline",seed,fault,video=True))
        plot_run(d)
        if not meta["success"]:
            failures.append(failure_evidence(d))
        summary.append(dict(trial=num,**{k:meta[k] for k in ("seed","fault","success","stage","failure","drops",
                         "fault_triggered","fault_impacted","fault_recovered","actions","control_steps","sim_time","wall_time_s")}))
        write_csv(dest/"trials.csv",summary)
    result=dict(method="baseline",python=sys.version.split()[0],mujoco=version("mujoco"),robosuite=version("robosuite"),
                n=len(summary),successes=sum(s["success"] for s in summary),
                reached=[sum(s["stage"]>=i for s in summary) for i in range(1,8)])
    for fault in ("none","vision","gripper"):
        result[fault]={k:sum(s[k] for s in summary if s["fault"]==fault)
                       for k in ("success","fault_triggered","fault_impacted","fault_recovered","drops")}
    for key,content in [("summary",result),("verification",verification),("failures",failures)]:
        (dest/(key+".json")).write_text(json.dumps(content,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()

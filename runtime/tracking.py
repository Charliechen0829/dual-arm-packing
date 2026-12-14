"""Compare each measured pad midpoint to that step's issued world-coordinate setpoint."""
import csv
import json
import math
from pathlib import Path

NAMES=["Enable","Empty transfer","Red","Blue","Green","Full transfer","Confirm"]


def tracking(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series=[]
    before=0
    with (path/"tracking.csv").open("w",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["step","time_s","goal_number","left_error_mm","right_error_mm"])
        for row in map(json.loads,(path/"steps.jsonl").read_text().splitlines()):
            errors=[1000*math.dist(row[arm+"_xyz"],row["targets"][arm]["xyz"]) for arm in ("left","right")]
            series.append((row["sim_time"],before,*errors))
            writer.writerow((row["control_step"],row["sim_time"],before+1,*errors))
            before=row["stage"]
    t,stage,left,right=zip(*series)
    fig,axes=plt.subplots(2,1,figsize=(12,5.4),sharex=True,layout="constrained")
    fig.suptitle("Pad midpoint to commanded XYZ at each control step  /  seed "+str(path.name),fontsize=13)
    for ax,values,name,color in zip(axes,[left,right],["Left","Right"],["#116f72","#b95029"]):
        ax.plot(t,values,lw=1.1,color=color)
        ax.set(xlim=(0,t[-1]),ylim=(0,max(5,max(values)*1.14)),ylabel=name+" error (mm)")
        ax.grid(axis="y",alpha=.22)
        for i in range(max(stage)+1):
            start=t[stage.index(i)]-.05
            end=t[stage.index(i+1)]-.05 if i<max(stage) else t[-1]
            if i%2==0:
                ax.axvspan(start,end,color="#416582",alpha=.055)
            ax.axvline(start,color="#849899",lw=.65,alpha=.7)
            label=NAMES[i] if end-start>.1*t[-1] else str(i+1)
            if end-start>.019*t[-1]:
                ax.text((start+end)/2,.935,label,ha="center",va="center",fontsize=8,
                        transform=ax.get_xaxis_transform(),color="#435553")
    axes[1].set_xlabel("Simulation time (s)     |     Bands show the objective active before the command")
    fig.savefig(path/"tracking.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    import sys
    for root in sys.argv[1:]:
        for episode in sorted(Path(root).rglob("episode.json")):
            d=episode.parent
            if (d/"steps.jsonl").exists() and not (d/"tracking.png").exists():
                tracking(d)
                print(d,flush=True)

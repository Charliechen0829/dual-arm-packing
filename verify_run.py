"""Summarize live runs without counting partial completions or controller takeovers."""

from pathlib import Path
import json
import sys
from report_results import audit_trial
from evaluate import plot_run


def read(p):
    return json.loads(p.read_text())


def main(mode, path):
    if mode == "one":
        meta = read(path / "episode.json")
        cases = [(meta["seed"], meta["fault"])]
        plot_run(path)
    else:
        cases = read(Path("configs/test.json"))
        if read(path / "verified-deployment.json")["exact_tensor_matches"] != 352:
            raise ValueError("wrong active adapter")
    report = []
    for seed, fault in cases:
        trial = path if mode == "one" else path / "sft" / str(seed)
        outcome = read(trial / "episode.json")
        if outcome["adapter"] != "models/packing-lora":
            raise ValueError("unexpected LoRA")
        item = audit_trial(trial, "sft", seed, fault, video=True)
        item.update(
            {k: outcome[k] for k in ("failure", "fault_impacted", "fault_recovered", "drops", "inside")}
        )
        report.append(item)
        label = "PASS" if item["success"] else "FAIL"
        print(f"{seed}  {fault:8s}  {label}  {item['stage']}/7  {trial / 'episode.mp4'}")
    wins = sum(r["success"] for r in report)
    print(f"Full task completed in {wins}/{len(report)} trials.")
    (path / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))

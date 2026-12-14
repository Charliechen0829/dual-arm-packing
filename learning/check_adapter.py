"""Verify that deployed adapter tensors are active and match the portable checkpoint."""
from pathlib import Path


def verify_loaded_adapter(model, directory):
    """Check deployed layer names and every adapter value against the saved weights."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors import safe_open
    target = Path(directory) / "adapter_model.safetensors"
    state = get_peft_model_state_dict(model, adapter_name="default")
    if list(model.active_adapters) != ["default"]:
        raise ValueError("deployed LoRA is not active")
    with safe_open(target, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        if not keys or set(state) != keys:
            missing = sorted(keys - set(state))
            extra = sorted(set(state) - keys)
            raise ValueError(f"deployed adapter keys differ: missing={missing[:3]}, extra={extra[:3]}")
        if any(".language_model." not in key or ".lora_" not in key for key in keys):
            raise ValueError("deployed adapter extends outside language-model LoRA")
        for key in keys:
            expected = checkpoint.get_tensor(key)
            actual = state[key].detach().cpu()
            if not torch.equal(actual, expected.to(dtype=actual.dtype)):
                raise ValueError(f"adapter tensor differs from saved checkpoint: {key}")
    return {"active":list(model.active_adapters), "exact_tensor_matches":len(keys),
            "language_only":True, "file":str(target)}


def audit_training(run):
    """Verify finite trained LoRA matrices and summarize completed optimizer updates."""
    import hashlib
    import json
    import numpy as np
    from safetensors import safe_open
    cfg = json.loads((run/"training.json").read_text())
    metrics = [json.loads(line) for line in (run/"metrics.jsonl").read_text().splitlines()]
    delta = next((r["first_parameter_delta"] for r in metrics if "first_parameter_delta" in r),0)
    if not np.isfinite(delta) or delta == 0:
        raise ValueError("no verified nonzero optimizer change")
    snapshots = []
    for epoch in range(1,cfg["epochs"]+1):
        directory = run / f"epoch-{epoch:03d}"
        path = directory / "adapter_model.safetensors"
        updates = [r for r in metrics if r.get("epoch") == epoch and "grad_norm" in r]
        valid = [r for r in metrics if r.get("epoch") == epoch and "val_loss" in r]
        config = json.loads((directory/"adapter_config.json").read_text())
        if not updates or len(valid) != 1 or config["r"] != cfg["rank"]:
            raise ValueError(f"incomplete epoch {epoch}")
        train_size = cfg["split_manifest"]["counts"]["train"]
        budget = cfg["updates_per_epoch"] * cfg["accumulate"]
        examples = min(train_size, budget) if budget else train_size
        expected_step_ends = list(range(cfg["accumulate"], examples, cfg["accumulate"])) + [examples]
        if [update["samples"] for update in updates] != expected_step_ends:
            raise ValueError(f"incomplete optimizer trace for epoch {epoch}")
        if not all(np.isfinite(update[key]) for update in updates for key in ("loss", "grad_norm")):
            raise ValueError(f"nonfinite optimizer trace for epoch {epoch}")
        if not np.isfinite(valid[0]["val_loss"]):
            raise ValueError(f"nonfinite validation loss for epoch {epoch}")
        with safe_open(path, framework="numpy") as weights:
            keys = weights.keys()
            if not keys or any(".language_model." not in k or ".lora_" not in k for k in keys):
                raise ValueError("unexpected adapter layer")
            counts = []
            changed = 0
            for key in keys:
                matrix = weights.get_tensor(key)
                if not np.isfinite(matrix).all():
                    raise ValueError(f"nonfinite weights at {key}")
                counts.append(matrix.size)
                if ".lora_B." in key and np.any(matrix):
                    changed += 1
            if sum(counts) != cfg["trainable"] or changed == 0:
                raise ValueError("trained tensor count or change proof failed")
        difference = {}
        if epoch > 1:
            previous = run / f"epoch-{epoch-1:03d}" / "adapter_model.safetensors"
            with safe_open(previous, framework="numpy") as old, safe_open(path, framework="numpy") as new:
                if set(old.keys()) != set(new.keys()):
                    raise ValueError("adapter keys changed between epochs")
                changed_tensors = 0
                max_change = 0.0
                for key in old.keys():
                    peak = float(np.max(np.abs(new.get_tensor(key) - old.get_tensor(key))))
                    changed_tensors += peak > 0
                    max_change = max(max_change, peak)
                if not changed_tensors:
                    raise ValueError("saved adapters are identical in successive epochs")
                difference = dict(tensors_changed_since_previous_epoch=changed_tensors,
                                  max_abs_change_since_previous_epoch=max_change)
        snapshots.append(dict(epoch=epoch,updates=len(updates),examples=updates[-1]["samples"],
             training_loss=float(np.mean([u["loss"] for u in updates])),
             validation_loss=valid[0]["val_loss"],peak_vram_gb=max(u["peak_vram_gb"] for u in updates),
             nonzero_initially_zero_lora_B_matrices=changed,tensors=len(keys),size_bytes=path.stat().st_size,
             sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **difference))
    return dict(base_revision=cfg["revision"],first_parameter_delta=delta,
                trainable_parameters=cfg["trainable"],snapshots=snapshots)


def plot_losses(run, output):
    import json
    from statistics import mean
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    epochs = sorted({row["epoch"] for row in rows if "val_loss" in row})
    fig, ax = plt.subplots(figsize=(8.1, 4.0), layout="constrained")
    start = 0
    for epoch in epochs:
        losses = [row["loss"] for row in rows if row.get("epoch") == epoch and "grad_norm" in row]
        validation = next(row["val_loss"] for row in rows if row.get("epoch") == epoch and "val_loss" in row)
        groups = [losses[i:i+16] for i in range(0, len(losses), 16)]
        centers = [start + i*16 + (len(group)+1)/2 for i, group in enumerate(groups)]
        ax.plot(centers, [mean(group) for group in groups], color="#2a548b", lw=2,
                marker=".", label="Training (mean of up to 16 updates)" if not start else None)
        start += len(losses)
        ax.scatter([start], [validation], marker="D", s=52, color="#c14d28", zorder=3,
                   label="Held-out action loss" if epoch == epochs[0] else None)
        ax.axvline(start, lw=0.9, ls=":", color="#888888")
    ax.set(xlabel="AdamW updates", ylabel="Tool-call cross-entropy (nats/token)",
           title="Neso-4B LoRA training on robot demonstrations")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    import argparse, json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--plot",type=Path,help="Write the per-epoch training and held-out action loss plot")
    a=p.parse_args()
    result=json.dumps(audit_training(a.run),indent=2)
    print(result)
    if a.out:
        a.out.write_text(result+"\n")
    if a.plot:
        plot_losses(a.run,a.plot)

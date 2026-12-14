"""Keep a single Neso policy on GPU while independent simulators request decisions."""

import argparse
from argparse import Namespace
import json
import multiprocessing as mp
from pathlib import Path
import time

from episode import run
from evaluate import episode_path, summarize, HERE
from learning.schema import TOOLS, parse_call


class RemotePolicy:
    def __init__(self, pipe):
        self.pipe = pipe

    def act(self, rgb, observation, history):
        self.pipe.send(("observation", (rgb, observation, history)))
        status, payload = self.pipe.recv()
        if status == "invalid":
            raise ValueError(payload)
        if status != "call":
            raise RuntimeError(payload)
        return payload


def simulate(args, pipe):
    with pipe:
        code = run(args, policy=RemotePolicy(pipe))
        pipe.send(("done", code))


def generate(policy, observations):
    import torch
    from learning.policy import messages

    prompts = [messages(*obs) for obs in observations]
    processor = policy.processor
    batch = processor.apply_chat_template(
        prompts,
        tools=TOOLS,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    ).to(policy.model.device)
    with torch.inference_mode():
        ids = policy.model.generate(**batch, do_sample=False, max_new_tokens=256)
    texts = processor.tokenizer.batch_decode(
        ids[:, batch.input_ids.shape[1] :], skip_special_tokens=False
    )
    replies = []
    for text in texts:
        try:
            replies.append(("call", parse_call(text)))
        except (ValueError, KeyError, TypeError) as exc:
            replies.append(("invalid", str(exc)))
    return replies


def generate_group(policy, observations):
    """Split only a failed inference batch; every simulator retains its live physical state."""
    import torch

    try:
        return generate(policy, observations)
    except torch.OutOfMemoryError:
        if len(observations) == 1:
            raise
    # 等失败批次释放显存后再拆分，仿真状态保持不变。
    torch.cuda.empty_cache()
    mid = len(observations) // 2
    return generate_group(policy, observations[:mid]) + generate_group(policy, observations[mid:])


def pool(policy, episodes, log, worker=simulate):
    # 每个场景保留独立的物理状态，模型只加载一份。
    ctx = mp.get_context("spawn")
    clients = {}
    try:
        for args in episodes:
            pipe, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(args, child))
            process.start()
            child.close()
            clients[pipe] = (process, args.seed)
        while clients:
            waiting = []
            observations = []
            for pipe, (process, seed) in list(clients.items()):
                try:
                    tag, payload = pipe.recv()
                except EOFError as exc:
                    raise RuntimeError(f"simulator for seed {seed} exited unexpectedly") from exc
                if tag == "done":
                    process.join()
                    pipe.close()
                    del clients[pipe]
                    if payload:
                        raise RuntimeError(f"seed {seed} could not finish; see its episode.json")
                    continue
                waiting.append(pipe)
                observations.append(payload)
            if observations:
                start = time.monotonic()
                replies = generate_group(policy, observations)
                print(
                    json.dumps(
                        {
                            "seeds": [clients[p][1] for p in waiting],
                            "generation_wall_s": time.monotonic() - start,
                            "results": [status for status, _ in replies],
                        }
                    ),
                    file=log,
                    flush=True,
                )
                for pipe, reply in zip(waiting, replies):
                    pipe.send(reply)
    finally:
        for pipe, (process, _) in clients.items():
            if process.is_alive():
                process.terminate()
            process.join()
            pipe.close()


def main():
    from learning import make_policy

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--method", choices=["neso", "sft"], required=True)
    p.add_argument("--model", default="molinx-ai/Neso-4B")
    p.add_argument("--adapter")
    p.add_argument("--cases", type=Path, default=HERE / "configs/test.json")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--horizon", type=int, default=2400)
    p.add_argument("--max-actions", type=int, default=180)
    p.add_argument("--decision-steps", type=int, default=32)
    p.add_argument("--video", action="store_true")
    a = p.parse_args()
    if min(a.batch, a.horizon, a.max_actions, a.decision_steps) < 1:
        p.error("budgets must be positive")
    cases = json.loads(a.cases.read_text())
    episodes = []
    for seed, fault in cases:
        directory = episode_path(a.out, a.method, seed)
        file = directory / "episode.json"
        kwargs = dict(
            method=a.method,
            model=a.model,
            adapter=a.adapter,
            horizon=a.horizon,
            max_actions=a.max_actions,
            decision_steps=a.decision_steps,
            seed=seed,
            fault=fault,
        )
        if file.exists():
            done = json.loads(file.read_text())
            if done.get("status") == "completed" and all(done.get(k) == v for k, v in kwargs.items()):
                continue
            raise ValueError(f"incompatible or incomplete existing run at {directory}")
        episodes.append(Namespace(**kwargs, out=directory, video=a.video, record_data=False))
    if episodes:
        a.out.mkdir(parents=True, exist_ok=True)
        policy = make_policy(a.method, a.model, a.adapter)
        if a.method == "sft":
            from learning.check_adapter import verify_loaded_adapter

            evidence = verify_loaded_adapter(policy.model, a.adapter)
            (a.out / "verified-deployment.json").write_text(json.dumps(evidence, indent=2) + "\n")
            print(json.dumps({"verified_deployment": evidence}), flush=True)
        with (a.out / f"{a.method}-batches.jsonl").open("a") as log:
            for start in range(0, len(episodes), a.batch):
                pool(policy, episodes[start : start + a.batch], log)
    if a.cases.resolve() == (HERE / "configs/test.json").resolve():
        summarize(a.out, cases, figures=True)


if __name__ == "__main__":
    main()

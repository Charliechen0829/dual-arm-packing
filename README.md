# Dual-arm packing

Two UR5e arms pack three loose parts into a basket and deliver it in MuJoCo. A feedback controller and a fine-tuned Neso-4B each completed **8 of 10** fixed scenarios. The original Neso-4B completed **0 of 10**.

![A Neso-4B policy moves the empty basket, recovers a dropped red part, loads all three parts and delivers the basket](media/packing.gif)

**Real closed-loop simulation at 4× speed.** The right panel follows the logged stage transitions in trial 5058102. The left gripper drops the red block at 21.20 s, grasps it again at 27.60 s and releases it inside the basket. Both arms deliver the loaded basket at 55.10 s. The right arm confirms dispatch at 61.20 s.

[Uncut video at 1×](media/recovery.mp4) · [Trained LoRA](https://huggingface.co/Nacgisac/dual-arm-packing-lora) · [Per-trial results](results/trials.csv) · [中文说明](README.zh-CN.md)

## Quick start

```bash
git clone https://github.com/Charliechen0829/dual-arm-packing.git
cd dual-arm-packing
```

Both launchers create local virtual environments and run headless. Each trial starts from a newly initialized workcell. The terminal prints the result and the path to a new recording under `runs/`. You need Linux x86-64, Bash and Python with venv. The first run downloads public dependencies.

### Option 1 · Feedback controller

Use Python 3.13 and EGL or OSMesa. This option runs without a model or a CUDA device. On a CPU-only Ubuntu system install the distribution's `libosmesa6` first. For a different Python location, set `PYTHON=/path/to/python3.13`.

```bash
bash controller.sh
bash controller.sh ten
```

The default case uses seed 5058102 and forces a grasp loss. Use `MUJOCO_GL=osmesa bash controller.sh` for software rendering. The second command runs the scheduled ten cases consecutively. This standalone version uses **MuJoCo 4.1.0** and completed [9/10](results/controller-4.1.csv). It adapts robosuite 1.5.2 in the local virtual environment and selects single-contact convex collisions for compatibility with the gripper geometry. Object collisions remain enabled. Keep this result separate from the three-way comparison below.

### Option 2 · Neso-4B with LoRA

Use Python 3.12, EGL and a BF16-capable NVIDIA GPU with a CUDA 13 compatible driver. The tested machine used one RTX 5090 D v2 with 24 GB of memory. Reserve at least 25 GB of free disk space. The ten-case batch runs close to the VRAM limit.

```bash
bash run.sh
```

The launcher installs locked dependencies, downloads the [9.34 GB base checkpoint](https://huggingface.co/molinx-ai/Neso-4B/tree/76f75446e79cadde4990f2fce670cb3d394f69b4) and the [55.9 MB adapter](https://huggingface.co/Nacgisac/dual-arm-packing-lora/tree/90c8823078525c4387348edcd63e8452eb2ca118), checks file hashes and runs a normal trial with seed 5058100. It needs no account, API key, additional training or network access during inference. The simulation runs at 20 Hz in simulated time. Inference can take several minutes per trial.

| Command | Effect |
|---|---|
| `bash run.sh setup` | Install dependencies and verify both checkpoints |
| `bash run.sh one --seed 5058102 --fault gripper` | Run the scenario in the preview with fresh decisions |
| `bash run.sh one --seed 5058104 --fault vision` | Interrupt vision and camera-derived localization |
| `bash run.sh ten` | Run the ten SFT scenarios with shared GPU inference |
| `bash run.sh compare` | Run the controller, original Neso-4B and tuned Neso-4B on all ten cases |
| `.venv/bin/python -m unittest runtime.test_commands runtime.test_geometry -v` | Check synchronized commands, projection, volume containment and seeded layouts |

For slow networks, run setup separately. Repeat it to resume completed 32 MiB ranges. `DOWNLOAD_METHOD=hub bash run.sh setup` uses the standard Hugging Face downloader if your network blocks byte ranges. If you have the full base snapshot, set `export NESO_DIR=/absolute/path/to/Neso-4B` before launching. All 13 files in [the base manifest](learning/checkpoint.json) must be present. An existing GPU Python environment can be used with `TA_PYTHON=/path/to/python`. To install from local wheels set `WHEELHOUSE` to a directory containing every wheel in the corresponding lock files. The model files remain in `models/` and stay outside Git.

## What counts as success

1. Press enable with the left arm.
2. Grasp both handles, lift the empty basket, move it to the loading area, set it down and release both handles.
3. Load the red block with the left arm.
4. Load the blue block with the right arm.
5. Load the green block with the left arm.
6. Carry all three blocks together to the discharge area and release the basket.
7. Press the final switch with the right arm. At that instant every block corner must be inside the basket, the basket must be seated and stable within 20 mm of the target, and neither gripper may be touching it.

The controller uses simulator poses, velocities and contacts. Neso receives an unannotated RGB image, RGB-D estimates, touch, proprioception, switches and recent tool feedback. The policy selects the next tool call, and a Cartesian feedback loop executes both arm targets together. A closed gripper alone does not count as a grasp. The learning policy has no privileged fallback, mid-trial reset or fault flag.

## Results on the same ten cases

The [three-way comparison](results/summary.csv) uses Python 3.12.16, MuJoCo 3.3.7 and robosuite 1.5.2. Each learned policy has a limit of 180 calls, 32 control steps per call and 2,400 steps in total. The cases vary the basket pose, part poses and disturbance timing. Both learning policies use the same observation and action interfaces.

| Policy | Empty basket seated | All three loaded | Full success | Normal | Camera outage assigned | Grasp loss assigned |
|---|---:|---:|---:|---:|---:|---:|
| Feedback controller | 10/10 | 8/10 | 8/10 | 4/4 | 3/3 | 1/3 |
| Neso-4B | 0/10 | 0/10 | 0/10 | 0/4 | 0/3 | 0/3 |
| Neso-4B + LoRA | 9/10 | 9/10 | 8/10 | 4/4 | 1/3 | 3/3 |
| LoRA in a clean second installation | 9/10 | 9/10 | 8/10 | 4/4 | 2/3 | 2/3 |

One scheduled camera outage never triggered because the basket failed to seat. Both actual outages and all three actual drops were recovered from in each learned-policy re-evaluation with LoRA. A later failure can still end the task. The original LoRA run failed on 5058101 and 5058107. The [clean rerun](results/recheck.csv) failed on 5058101 and 5058108. The two runs cover the same ten seeds. Precision, drivers and batch composition can change the commands.

![Dual-arm trajectories and task error by stage](media/trajectory-errors.png)

[Arm tracking error](media/tracking.png) · [Stage comparison](media/comparison.png) · [Failure log](results/outcomes.md) · [Recovery trace summary](results/recovery.json)

## Training and scope

A rank-8 LoRA with 13,959,168 trainable parameters was applied to the language network. The visual encoder stayed frozen. Training used executed controller and GPT demonstrations, then continued with 17 full GPT-operated training trajectories and review of long transfers and recovery commands. Six candidate checkpoints were evaluated on [three validation cases](results/validation.csv) before the ten fixed tests. The selected model incorporates 1,764 optimizer updates. This repository reproduces inference and evaluation. Training logs, raw demonstration images and earlier checkpoints are in the separate full project archive.

Read [station.py](station.py) for physics, disturbances and outcome checks, [control.py](control.py) for command validation, [episode.py](episode.py) for the feedback loop and [learning/policy.py](learning/policy.py) for inference. The original task uses the [Neso](https://github.com/molinx-ai/Neso) tool conventions adapted to a custom [robosuite](https://github.com/ARISE-Initiative/robosuite) workcell. The project is simulation-only. It has not been validated on physical robots.

# 双臂协作装筐

两台 UR5e 在 MuJoCo 中协作。左臂按使能键，双臂搬空筐，左、右、左依次装入红蓝绿三块物料，双臂搬满筐，最后松开把手并按出料确认键。最后一刻仍要检查三块物料都在筐内，筐在出料位放稳，双臂与筐脱离接触。

![微调模型闭环实测，夹爪掉落后自主重抓](media/packing.gif)

[正式测试原速录像](media/recovery.mp4)由项目微调模型从初态连续执行，未接管。动图为 4 倍速。红块在 21.20 秒掉落，27.60 秒重新抓起，55.10 秒满筐送达，61.20 秒确认出料。[微调权重](https://huggingface.co/Nacgisac/dual-arm-packing-lora)与[基础模型](https://huggingface.co/molinx-ai/Neso-4B)均可匿名下载。

## 运行

在 Linux x86-64 上安装 Bash、Python 和对应的 venv 组件。第一次运行需要联网。命令会在仓库内部创建隔离环境，每次实跑在 `runs/` 下新建目录，保存视频、动作、物理状态和结果。

```bash
git clone https://github.com/Charliechen0829/dual-arm-packing.git
cd dual-arm-packing
```

**控制器**需要 Python 3.13 和 EGL，或系统的 libOSMesa。没有显卡时，在 Ubuntu 安装 libosmesa6 后使用 `MUJOCO_GL=osmesa bash controller.sh`。此路径无需下载模型。使用独立的 MuJoCo 4.1.0 环境，连续十轮首次与复测均为 9/10。

```bash
bash controller.sh
bash controller.sh ten
```

**微调模型**需要 Python 3.12、EGL、支持 CUDA 13 及 BF16 的 NVIDIA 显卡，建议预留 25 GB 磁盘。实测显卡为 24 GB 的 RTX 5090 D v2。首次下载包含约 9.34 GB 的基础模型、约 56 MB 的 LoRA 和约 3 GB 的安装依赖。默认命令直接运行正常场景 5058100，无需自行训练或配置令牌。

```bash
bash run.sh
```

| 目的 | 命令 |
|---|---|
| 仅安装并核对权重 | `bash run.sh setup` |
| 掉落与重抓 | `bash run.sh one --seed 5058102 --fault gripper` |
| 短时黑屏 | `bash run.sh one --seed 5058104 --fault vision` |
| 批量测试同一组十个初态 | `bash run.sh ten` |
| 同环境重跑控制器、原始模型、微调模型三组对照 | `bash run.sh compare` |

若下载中断，请重跑安装命令，已完成的分块会保留。网络不支持分段请求时使用 `DOWNLOAD_METHOD=hub bash run.sh setup`。有完整基础权重时，可先执行 `export NESO_DIR=/绝对路径/Neso-4B`，脚本只读校验该目录。使用全量离线包时，也可以在解压后的 RobotLearning 目录直接运行 `./bootstrap-learning.sh sft --seed 5058100`。

## 结果与限制

主实验统一使用 MuJoCo 3.3.7。控制器可以读取仿真真值。模型只能使用 RGB 图像、RGB-D 定位、触觉、本体状态、按钮读数及最近四次工具反馈。两组学习策略均限制在 180 次调用、2,400 个控制步内，动作范围和执行器一致。控制循环为 20 Hz，仿真时间与推理耗时不同。

| 策略 | 空筐放稳 | 装齐三块 | 满筐出料并确认 |
|---|---:|---:|---:|
| 反馈控制器 | 10/10 | 8/10 | 8/10 |
| 原始 Neso-4B | 0/10 | 0/10 | 0/10 |
| Neso-4B + LoRA | 9/10 | 9/10 | 8/10 |
| 微调模型重新安装后复测 | 9/10 | 9/10 | 8/10 |

[正式测试](results/trials.csv)中的微调模型失败于 5058101、5058107，[干净环境复测](results/recheck.csv)失败于 5058101、5058108。两次都是 10 个相同初态。夹爪干预后重抓成功也可能在后续满筐搬运时失误。浮点计算和批量大小可能改变模型决策，不能据此保证其他机器或新初态的成功率。

仓库用于实跑与评估。训练原始数据和完整实验记录保存在单独的全量项目包中。[英文运行说明](README.md) · [双臂轨迹与阶段误差](media/trajectory-errors.png) · [逐步跟踪误差](media/tracking.png)

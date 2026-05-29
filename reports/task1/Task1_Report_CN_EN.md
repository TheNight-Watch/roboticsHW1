# Advanced Topics for Robotics Homework 1 Report

## 中文报告

### 任务目标

本任务完成 single trajectory mimic：将云盘 CSV 动作数据转换为可训练的 NPZ 格式，在 Isaac Lab / RSL-RL 中训练 L7 29DoF humanoid 跟踪该单条轨迹，并保存训练曲线、模型 checkpoint 和评估视频。

### 环境与数据

- 服务器：NVIDIA A800 80GB
- Python 环境：`/root/miniconda3/envs/env_isaaclab`
- 仿真与训练：Isaac Sim 5.1.0、Isaac Lab 2.3.2、PyTorch 2.7.0 + CUDA 12.8
- 任务名：`Tracking-Flat-L7_29Dof-v0`
- CSV：`motions/robotera_l7_walk1_subject1_normal.csv`
- NPZ：`motions/robotera_l7_walk1_subject1_normal.npz`

转换后的 NPZ 主要内容如下：

| key | shape |
|---|---:|
| fps | (1,) |
| joint_pos | (13064, 29) |
| joint_vel | (13064, 29) |
| body_pos_w | (13064, 30, 3) |
| body_quat_w | (13064, 30, 4) |
| body_lin_vel_w | (13064, 30, 3) |
| body_ang_vel_w | (13064, 30, 3) |

数据检查结果：无 NaN。

### 实验设置

正式训练前先完成 smoke test，确认 CSV 下载、NPZ 转换、训练、checkpoint 保存、ONNX 导出和视频录制闭环均可运行。正式训练使用 8192 个并行环境，并比较三个学习率：

| run | learning rate | iterations | checkpoint |
|---|---:|---:|---|
| baseline | 1e-3 | 151 | `model_150.pt` |
| low LR | 5e-4 | 101 | `model_100.pt` |
| high LR | 2e-3 | 101 | `model_100.pt` |

核心训练命令格式：

```bash
OMNI_KIT_ACCEPT_EULA=YES VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
HTTPS_PROXY= HTTP_PROXY= ALL_PROXY= http_proxy= https_proxy= all_proxy= \
/root/miniconda3/envs/env_isaaclab/bin/python scripts/rsl_rl/train.py \
  --task=Tracking-Flat-L7_29Dof-v0 \
  --motion_file motions/robotera_l7_walk1_subject1_normal.npz \
  --num_envs=8192 --headless
```

### 结果

最终训练指标如下，前三行是 Task 1 学习率对比，最后一行是 Task 2 多轨迹训练结果：

| run | final iter | mean reward | episode length | anchor pos err | anchor rot err | body pos err | joint pos err | joint vel err | ee termination |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Task 1 baseline lr=1e-3 | 150 | 0.679 | 39.75 | 0.498 | 0.613 | 0.305 | 4.176 | 10.594 | 0.991 |
| Task 1 low lr=5e-4 | 100 | 0.263 | 17.60 | 0.269 | 0.424 | 0.224 | 3.175 | 11.855 | 0.996 |
| Task 1 high lr=2e-3 | 100 | -0.056 | 9.62 | 0.129 | 0.257 | 0.167 | 2.241 | 15.291 | 0.999 |
| Task 2 multi lr=1e-3 | 100 | 0.540 | 23.23 | 0.320 | 0.437 | 0.240 | 2.262 | 10.872 | 0.999 |

曲线文件：

- `figures/mean_reward.png`
- `figures/mean_episode_length.png`
- `figures/error_anchor_pos.png`
- `figures/error_body_pos.png`
- `figures/error_joint_pos.png`
- `figures/error_joint_vel.png`

![Mean reward](figures/mean_reward.png)

![Mean episode length](figures/mean_episode_length.png)

![Anchor position error](figures/error_anchor_pos.png)

![Body position error](figures/error_body_pos.png)

![Joint position error](figures/error_joint_pos.png)

![Joint velocity error](figures/error_joint_vel.png)

视频文件：

- 策略评估视频：`logs/rsl_rl/mimic/2026-05-29_00-31-41_task1_baseline_lr1e-3_iter151/videos/play/rl-video-step-0.mp4`
- Task 2 策略评估视频：`logs/rsl_rl/mimic/2026-05-29_01-38-50_task2_multi_lr1e-3_iter101/videos/play/rl-video-step-0.mp4`
- 参考动作预览：`figures/reference_motion_preview.mp4`

### 分析

baseline 的 mean reward 和 episode length 最高，说明它更能稳定地完成较长时间的轨迹跟踪。低学习率训练更保守，若训练更久可能继续提升，但在 100 次迭代时回报和 episode length 仍低于 baseline。高学习率在部分短期 tracking error 上最低，但 episode length 很短，且 `ee_body_pos` 终止比例接近 1，说明策略容易快速偏离末端身体位置约束并提前结束。因此，高学习率并不代表整体效果最好。

本次结果说明：对该任务而言，`1e-3` 是三组中更平衡的学习率；`2e-3` 学得更激进但稳定性差；`5e-4` 更稳定但收敛速度较慢。

### Task 2: 多轨迹模仿

为完成 bonus 多轨迹实验，新增 `MultiMotionLoader`，当 `--motion_file` 指向目录或逗号分隔 NPZ 列表时，训练环境会在 reset/adaptive sampling 时为每个并行环境随机选择一条 motion，并按该 motion 的真实长度采样时间步。单文件路径仍保持 Task 1 行为。

Task 2 数据集目录为 `motions/task2_multi/`，包含 `dance_7.npz`、`dance_9.npz`、`long_motion_1.npz` 和 `robotera_l7_walk1_subject1_normal.npz` 四条轨迹。训练命令使用 8192 个环境、`lr=1e-3`、101 次迭代，run 目录为 `logs/rsl_rl/mimic/2026-05-29_01-38-50_task2_multi_lr1e-3_iter101`。

Task 2 最终 mean reward 为 0.540，低于 Task 1 baseline 的 0.679，但显著高于 Task 1 的 100-iteration 低/高学习率对照。相较 Task 1 baseline，Task 2 在同等 100-iteration 级别下 joint velocity error 接近，并且训练覆盖了多种动作；相较单轨迹 baseline 的 150 iterations，Task 2 episode length 较短，说明多轨迹任务更难、收敛需要更长训练。用 Task 2 模型评估 Task 1 选定动作的视频已保存，用于观察同一动作上的泛化表现。

### 结论

HW1 已完成完整闭环：CSV 下载、NPZ 转换、数据检查、动作预览、Task 1 单轨迹 PPO 训练、超参数对比、Task 2 多轨迹训练、曲线生成、单轨迹与多轨迹策略评估视频保存。强制 Task 1 最终建议使用 baseline `lr=1e-3` 的 `model_150.pt`；Task 2 提交模型为 `model_100.pt`。

### AI 辅助与参考说明

本次实验使用 AI 辅助的部分主要限于数据预处理流程整理、代码审核和 report 微调。实际训练、数据转换、曲线数据和视频证据均来自本机运行产物。代码审核/微调涉及的文件集中在：

- `scripts/l7_csv_to_npz.py`：按命令行 `--save_to` 指定路径保存 NPZ，并在保存后结束转换流程，避免重复覆盖。
- `scripts/rsl_rl/cli_args.py`：加入 `--learning_rate` 和 `--save_interval` 参数，便于做学习率对比和更频繁保存 checkpoint。
- `source/era_okcc_humanoid_lab/era_okcc_humanoid_lab/tasks/mimic/mdp/commands.py`：新增多轨迹 loader 和每环境 motion 采样，用于 Task 2。
- `source/era_okcc_humanoid_lab/era_okcc_humanoid_lab/utils/exporter.py`：保持单轨迹/多轨迹 loader 下 ONNX 导出的兼容性。
- `reports/task1/scripts/summarize_task1.py`：从 TensorBoard event 文件导出训练曲线和最终指标表。
- `reports/task1/scripts/make_reference_video.py`：生成参考动作预览视频，用于和策略评估视频对比。

## English Report

### Objective

This task performs single trajectory mimic learning. A cloud CSV motion file is converted into the NPZ format consumed by the current Isaac Lab task, then an L7 29DoF humanoid policy is trained with PPO to track the reference trajectory.

### Environment and Data

- Server: NVIDIA A800 80GB
- Python environment: `/root/miniconda3/envs/env_isaaclab`
- Simulator/training stack: Isaac Sim 5.1.0, Isaac Lab 2.3.2, PyTorch 2.7.0 + CUDA 12.8
- Task: `Tracking-Flat-L7_29Dof-v0`
- CSV: `motions/robotera_l7_walk1_subject1_normal.csv`
- NPZ: `motions/robotera_l7_walk1_subject1_normal.npz`

The converted NPZ contains joint positions, joint velocities, body poses, body quaternions, and linear/angular velocities. No NaN values were found.

### Experimental Setup

A smoke test was executed before the full batch training to verify the full pipeline: CSV download, NPZ conversion, replay/preview, PPO training, checkpoint saving, ONNX export, and video recording. The formal experiments used 8192 parallel environments and compared three learning rates.

| run | learning rate | iterations | checkpoint |
|---|---:|---:|---|
| baseline | 1e-3 | 151 | `model_150.pt` |
| low LR | 5e-4 | 101 | `model_100.pt` |
| high LR | 2e-3 | 101 | `model_100.pt` |

### Results

| run | final iter | mean reward | episode length | anchor pos err | anchor rot err | body pos err | joint pos err | joint vel err | ee termination |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Task 1 baseline lr=1e-3 | 150 | 0.679 | 39.75 | 0.498 | 0.613 | 0.305 | 4.176 | 10.594 | 0.991 |
| Task 1 low lr=5e-4 | 100 | 0.263 | 17.60 | 0.269 | 0.424 | 0.224 | 3.175 | 11.855 | 0.996 |
| Task 1 high lr=2e-3 | 100 | -0.056 | 9.62 | 0.129 | 0.257 | 0.167 | 2.241 | 15.291 | 0.999 |
| Task 2 multi lr=1e-3 | 100 | 0.540 | 23.23 | 0.320 | 0.437 | 0.240 | 2.262 | 10.872 | 0.999 |

The baseline achieved the best mean reward and longest episode length. The high learning rate reduced some short-horizon tracking errors, but it also terminated very early due to end-effector/body-position constraints. The low learning rate was more conservative and had not matched the baseline within 100 iterations.

### Task 2: Multiple-Trajectory Mimic

For the bonus experiment, `MultiMotionLoader` was added. If `--motion_file` points to a directory or a comma-separated list of NPZ files, each parallel environment samples one motion and a valid time step from that motion at reset/adaptive sampling time. Single-file usage remains compatible with Task 1.

The Task 2 dataset directory is `motions/task2_multi/`, containing `dance_7.npz`, `dance_9.npz`, `long_motion_1.npz`, and `robotera_l7_walk1_subject1_normal.npz`. Training used 8192 environments, `lr=1e-3`, and 101 iterations. The run is `logs/rsl_rl/mimic/2026-05-29_01-38-50_task2_multi_lr1e-3_iter101`.

The final Task 2 mean reward is 0.540. It is below the 150-iteration single-trajectory baseline, but it is much better than the 100-iteration low/high learning-rate Task 1 ablations and covers four motions. Evaluating the Task 2 policy on the same Task 1 motion produced `logs/rsl_rl/mimic/2026-05-29_01-38-50_task2_multi_lr1e-3_iter101/videos/play/rl-video-step-0.mp4`.

### Conclusion

The complete HW1 pipeline was completed successfully, including Task 1 and the Task 2 bonus experiment. Among the Task 1 hyperparameters, `lr=1e-3` gave the best balance between reward, stability, and trajectory tracking. The recommended Task 1 checkpoint is `model_150.pt`; the Task 2 multi-trajectory checkpoint is `model_100.pt`.

### AI-Assisted Programming Note

AI assistance was used mainly for data-preprocessing workflow cleanup, code review, and minor report polishing. The training runs, converted motion data, curves, checkpoints, and videos are evidence generated on this machine. The reviewed/polished files are limited to:

- `scripts/l7_csv_to_npz.py`: respect the command-line `--save_to` output path and stop after saving the requested NPZ.
- `scripts/rsl_rl/cli_args.py`: add `--learning_rate` and `--save_interval` overrides for hyperparameter comparison and checkpoint cadence.
- `source/era_okcc_humanoid_lab/era_okcc_humanoid_lab/tasks/mimic/mdp/commands.py`: add multi-motion loading and per-environment motion sampling for Task 2.
- `source/era_okcc_humanoid_lab/era_okcc_humanoid_lab/utils/exporter.py`: keep ONNX export compatible with the single/multiple motion loader.
- `reports/task1/scripts/summarize_task1.py`: export TensorBoard scalar data and final summary tables.
- `reports/task1/scripts/make_reference_video.py`: render the retargeted reference-motion preview video for comparison with policy playback.

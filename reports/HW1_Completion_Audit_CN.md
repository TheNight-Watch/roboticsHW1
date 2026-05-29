# HW1 完成情况审计

审计依据：`/root/robotics/HW1.pdf` 三页原始作业要求，以及当前 `humanoid-lab` 工作树中的实际文件、日志、模型、视频和压缩包。

## 结论

HW1 强制 100 分范围与 Task 2 bonus 均已补齐并验证完成。Task 2 新增多轨迹采样训练，结果已并入报告和交付包。

## 逐项核对

| 原始要求 | 当前证据 | 状态 |
|---|---|---|
| 最终提交 PDF 报告 | `reports/task1/HW1_Report.pdf`，4 页 PDF | 完成 |
| 最终提交源码 | `scripts/l7_csv_to_npz.py`、`scripts/rsl_rl/cli_args.py`、`reports/task1/scripts/*.py`、`reports/task1/source_patch.diff` 已纳入压缩包 | 完成 |
| 如使用 AI 辅助，报告说明具体参考/辅助部分 | `reports/task1/Task1_Report_CN_EN.md` 中 `AI 辅助与参考说明` / `AI-Assisted Programming Note` | 完成 |
| Task 0: clone 仓库并安装可运行环境 | `/root/robotics/humanoid-lab`、`/root/robotics/IsaacLab` 存在；训练和回放日志证明 Isaac Lab/RSL-RL 环境可运行 | 完成 |
| Task 1 Motion Preprocessing: 下载 CSV 到 `motions/` 并说明所选文件 | `motions/robotera_l7_walk1_subject1_normal.csv`，报告中列明 | 完成 |
| Task 1 Motion Preprocessing: CSV 转 NPZ | `motions/robotera_l7_walk1_subject1_normal.npz` | 完成 |
| Task 1 Motion Preprocessing: NPZ 包含完整 FK 信息并无 NaN | 验证 `fps`、`joint_pos`、`joint_vel`、`body_pos_w`、`body_quat_w`、`body_lin_vel_w`、`body_ang_vel_w`，均无 NaN | 完成 |
| Task 1 Motion Preprocessing: replay/参考动作视频 | `reports/task1/figures/reference_motion_preview.mp4` | 完成 |
| Task 1 Policy Training: 8192 env 训练 | baseline 日志 `logs/rsl_rl/mimic/2026-05-29_00-31-41_task1_baseline_lr1e-3_iter151`，并包含 `model_150.pt` | 完成 |
| Task 1 Policy Training: 曲线和 tracking error 图 | `reports/task1/figures/mean_reward.png`、`mean_episode_length.png`、`error_anchor_pos.png`、`error_body_pos.png`、`error_joint_pos.png`、`error_joint_vel.png` | 完成 |
| Task 1 Policy Evaluation: 策略评估视频 | `logs/rsl_rl/mimic/2026-05-29_00-31-41_task1_baseline_lr1e-3_iter151/videos/play/rl-video-step-0.mp4` | 完成 |
| Task 1 Discussion: 找出影响最大的超参数并用证据支持 | 报告比较 `1e-3`、`5e-4`、`2e-3` 三组学习率，表格和曲线支持结论 | 完成 |
| Task 2 Bonus: 所有 motion 预处理为多轨迹数据集 | `motions/task2_multi/` 包含 `dance_7.npz`、`dance_9.npz`、`long_motion_1.npz`、`robotera_l7_walk1_subject1_normal.npz` | 完成 |
| Task 2 Bonus: 修改代码支持多轨迹训练 | `source/era_okcc_humanoid_lab/era_okcc_humanoid_lab/tasks/mimic/mdp/commands.py` 中 `MultiMotionLoader` 与每环境 `motion_ids` 采样 | 完成 |
| Task 2 Bonus: 多轨迹训练并与 Task 1 曲线对比 | `logs/rsl_rl/mimic/2026-05-29_01-38-50_task2_multi_lr1e-3_iter101`，最终 mean reward 0.540；曲线和 summary 已并入 `reports/task1/figures` 与 `reports/task1/tables` | 完成 |
| Task 2 Bonus: 使用新策略评估 Task 1 同一动作并报告观察 | `logs/rsl_rl/mimic/2026-05-29_01-38-50_task2_multi_lr1e-3_iter101/videos/play/rl-video-step-0.mp4`，报告中 Task 2 章节已说明 | 完成 |
| 交付包包含报告、源码、数据、模型和视频 | `reports/task1_deliverables.tar.gz` 已验证包含 CSV、NPZ、PDF/MD 报告、图表、脚本、源码、checkpoint、policy 视频和 reference 视频 | 完成 |

## 验证命令摘要

- `python -m py_compile reports/task1/scripts/render_task1_pdf.py reports/task1/scripts/summarize_task1.py reports/task1/scripts/make_reference_video.py scripts/l7_csv_to_npz.py scripts/rsl_rl/cli_args.py`
- `file reports/task1/Task1_Report.pdf .../rl-video-step-0.mp4 reports/task1/figures/reference_motion_preview.mp4`
- `python` 检查 NPZ key、shape 和 NaN
- `python` 检查 TensorBoard 三组 run 的 scalar tag 和最终 reward step
- `tar -tzf reports/task1_deliverables.tar.gz`

# Task 1 执行计划与小白说明

## 结论：批量训练前应该先跑个例闭环

应该。原因是批量训练一次会占用很多 GPU 时间，如果 CSV 下载、CSV 转 NPZ、动作重放、训练脚本、视频录制中任何一环有问题，直接批量跑会浪费时间。我们已经先做了 smoke test：小规模训练能启动、能保存 checkpoint、能导出 ONNX、能生成视频，然后再扩大到 8192 个环境做正式训练。

## 每一步在做什么

1. 检查任务 PDF 和代码仓库
   - PDF 说明要做 single trajectory mimic。
   - 当前仓库的真实任务名是 `Tracking-Flat-L7_29Dof-v0`，所以命令按仓库实际脚本写。

2. 检查服务器环境
   - A800 GPU 可以跑本任务。
   - Isaac Sim 需要 Vulkan、图形库、EULA 环境变量。
   - 服务器里代理变量指向本地端口，跑 Isaac/apt 时要清空代理变量，避免联网或启动失败。

3. 下载 CSV
   - 已直接下载到 `/root/robotics/motions/robotera_l7_walk1_subject1_normal.csv`。
   - CSV 是原始动作数据，里面保存机器人每一帧的姿态、速度或相关状态。

4. CSV 转 NPZ
   - NPZ 是 NumPy 的压缩数据包，训练脚本更容易直接读取。
   - 输出文件：`/root/robotics/humanoid-lab/motions/robotera_l7_walk1_subject1_normal.npz`。
   - 已验证没有 NaN，主要数组包括 `joint_pos`、`joint_vel`、`body_pos_w`、`body_quat_w` 等。

5. 个例闭环 smoke test
   - 用少量环境、少量迭代确认流程能跑完。
   - 产物在 `logs/rsl_rl/mimic/2026-05-29_00-22-28_smoke_robotera_walk1`。

6. 正式训练和超参数对比
   - baseline：learning rate = `1e-3`，151 iterations。
   - low LR：learning rate = `5e-4`，101 iterations。
   - high LR：learning rate = `2e-3`，101 iterations。
   - `num_envs=8192` 表示一次并行模拟 8192 个机器人环境，用 GPU 批量收集经验。

7. 生成曲线、表格、视频
   - TensorBoard event 文件被解析成 CSV 表格。
   - 生成 reward、episode length、tracking error 曲线。
   - 生成 baseline 策略评估视频和参考动作预览视频。

8. 写实验报告
   - 报告同时包含中文和英文摘要/结论。
   - 重点解释了不同学习率对训练稳定性和动作跟踪的影响。

## 关键概念

- PPO：一种强化学习算法，让策略通过试错优化动作。
- Policy：神经网络控制器，输入机器人状态，输出关节动作。
- Reward：奖励，越高代表策略越符合任务目标。
- Episode length：单次尝试持续多久，越长通常说明越稳定。
- Tracking error：策略动作和参考动作之间的误差，越小越像原始动作。
- Checkpoint：训练保存的模型文件，例如 `model_150.pt`。
- TensorBoard event：训练日志文件，里面记录 reward、loss、误差等曲线。


"""Render the Task 1 report PDF from verified experiment artifacts."""

from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = ROOT / "reports" / "task1"
FIG_DIR = REPORT_DIR / "figures"
TABLE_PATH = REPORT_DIR / "tables" / "task1_final_summary.csv"
PDF_PATH = REPORT_DIR / "HW1_Report.pdf"


def add_text_page(pdf: PdfPages, title: str, paragraphs: list[str], fontsize: int = 10) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.08, 0.06, 0.84, 0.88])
    ax.axis("off")
    ax.text(0, 1.02, title, fontsize=18, weight="bold", va="bottom")

    y = 0.98
    for paragraph in paragraphs:
        wrapped = textwrap.wrap(paragraph, width=92) or [""]
        for line in wrapped:
            ax.text(0, y, line, fontsize=fontsize, va="top", family="DejaVu Sans")
            y -= 0.027
        y -= 0.018
        if y < 0.06:
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.patch.set_facecolor("white")
            ax = fig.add_axes([0.08, 0.06, 0.84, 0.88])
            ax.axis("off")
            y = 0.98
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_table_page(pdf: PdfPages) -> None:
    with TABLE_PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))

    columns = [
        "run",
        "final_step",
        "Train/mean_reward",
        "Train/mean_episode_length",
        "Metrics/motion/error_anchor_pos",
        "Metrics/motion/error_body_pos",
        "Metrics/motion/error_joint_pos",
        "Metrics/motion/error_joint_vel",
    ]
    labels = [
        "run",
        "iter",
        "reward",
        "ep len",
        "anchor pos",
        "body pos",
        "joint pos",
        "joint vel",
    ]
    values = []
    for row in rows:
        values.append(
            [
                row["run"],
                row["final_step"],
                f'{float(row["Train/mean_reward"]):.3f}',
                f'{float(row["Train/mean_episode_length"]):.2f}',
                f'{float(row["Metrics/motion/error_anchor_pos"]):.3f}',
                f'{float(row["Metrics/motion/error_body_pos"]):.3f}',
                f'{float(row["Metrics/motion/error_joint_pos"]):.3f}',
                f'{float(row["Metrics/motion/error_joint_vel"]):.3f}',
            ]
        )

    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.04, 0.08, 0.92, 0.82])
    ax.axis("off")
    ax.text(0, 1.06, "Final Training Metrics", fontsize=18, weight="bold", transform=ax.transAxes)
    table = ax.table(cellText=values, colLabels=labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#777777")
        cell.set_linewidth(0.6)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def add_figure_page(pdf: PdfPages, figure_names: list[str], title: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=18, weight="bold")
    for ax, name in zip(axes.flat, figure_names):
        image = plt.imread(FIG_DIR / name)
        ax.imshow(image)
        ax.set_title(name.replace("_", " ").replace(".png", ""), fontsize=10)
        ax.axis("off")
    for ax in axes.flat[len(figure_names) :]:
        ax.axis("off")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    paragraphs = [
        "Advanced Topics for Robotics Homework 1: Task 1 single-trajectory mimic and Task 2 multiple-trajectory mimic bonus.",
        "Task 1 objective: convert one provided L7 retargeted CSV motion into NPZ, verify it with a replay/reference video, train an RSL-RL PPO policy in Isaac Lab, evaluate the trained policy, and discuss which hyperparameter most affects policy behavior.",
        "Environment: NVIDIA A800 80GB, /root/miniconda3/envs/env_isaaclab, Isaac Sim 5.1.0, Isaac Lab 2.3.2, PyTorch 2.7.0 with CUDA 12.8.",
        "Selected CSV: motions/robotera_l7_walk1_subject1_normal.csv. Converted NPZ: motions/robotera_l7_walk1_subject1_normal.npz. The NPZ contains fps, joint positions, joint velocities, body world poses, body quaternions, and body linear/angular velocities. No NaN values were found.",
        "Training task: Tracking-Flat-L7_29Dof-v0. The formal runs used 8192 parallel environments. Three learning rates were compared: baseline 1e-3 for 151 iterations, low LR 5e-4 for 101 iterations, and high LR 2e-3 for 101 iterations.",
        "Main result: the baseline 1e-3 run achieved the highest final mean reward and longest episode length. The high learning rate reduced several short-horizon tracking errors but terminated much earlier, so it was less stable overall. The low learning rate was more conservative but had not caught up within 100 iterations.",
        "Task 2 implementation: MultiMotionLoader was added so --motion_file can point to a directory or comma-separated NPZ list. Each environment samples one motion and a valid time step during reset/adaptive sampling, while single-file behavior remains compatible with Task 1.",
        "Task 2 dataset: motions/task2_multi contains dance_7.npz, dance_9.npz, long_motion_1.npz, and robotera_l7_walk1_subject1_normal.npz. Training used 8192 environments, lr=1e-3, and 101 iterations. The final mean reward was 0.540 with mean episode length 23.23.",
        "Video evidence: the retargeted reference preview is reports/task1/figures/reference_motion_preview.mp4. The policy evaluation video is logs/rsl_rl/mimic/2026-05-29_00-31-41_task1_baseline_lr1e-3_iter151/videos/play/rl-video-step-0.mp4.",
        "Task 2 evaluation video on the Task 1 selected motion is logs/rsl_rl/mimic/2026-05-29_01-38-50_task2_multi_lr1e-3_iter101/videos/play/rl-video-step-0.mp4.",
        "AI-assisted programming note: AI assistance was used mainly for data-preprocessing workflow cleanup, code review, and minor report polishing. The generated training data, checkpoints, curves, and videos are local run artifacts. The reviewed/polished files include the CSV-to-NPZ save-path fix, RSL-RL learning-rate/save-interval CLI overrides, the multi-motion loader, the summarization script, and this report-rendering workflow.",
    ]
    with PdfPages(PDF_PATH) as pdf:
        add_text_page(pdf, "Homework 1 Report", paragraphs)
        add_table_page(pdf)
        add_figure_page(pdf, ["mean_reward.png", "mean_episode_length.png", "error_anchor_pos.png", "error_body_pos.png"], "Training Curves")
        add_figure_page(pdf, ["error_joint_pos.png", "error_joint_vel.png"], "Tracking Errors")
    print(PDF_PATH)


if __name__ == "__main__":
    main()

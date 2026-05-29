#!/usr/bin/env python3
"""Generate HW1 scalar summaries and plots from RSL-RL TensorBoard logs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator


ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = ROOT / "reports" / "task1"
FIGURE_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"

RUNS = {
    "baseline_lr1e-3": ROOT / "logs/rsl_rl/mimic/2026-05-29_00-31-41_task1_baseline_lr1e-3_iter151",
    "low_lr5e-4": ROOT / "logs/rsl_rl/mimic/2026-05-29_00-44-22_task1_lr5e-4_iter101",
    "high_lr2e-3": ROOT / "logs/rsl_rl/mimic/2026-05-29_00-53-23_task1_lr2e-3_iter101",
    "task2_multi_lr1e-3": ROOT / "logs/rsl_rl/mimic/2026-05-29_01-38-50_task2_multi_lr1e-3_iter101",
}

TAGS = [
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Metrics/motion/error_anchor_pos",
    "Metrics/motion/error_anchor_rot",
    "Metrics/motion/error_body_pos",
    "Metrics/motion/error_joint_pos",
    "Metrics/motion/error_joint_vel",
    "Episode_Termination/ee_body_pos",
]


def load_run(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    accumulator = event_accumulator.EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    available = set(accumulator.Tags().get("scalars", []))
    scalars: dict[str, list[tuple[int, float]]] = {}
    for tag in TAGS:
        if tag not in available:
            scalars[tag] = []
            continue
        scalars[tag] = [(event.step, event.value) for event in accumulator.Scalars(tag)]
    return scalars


def write_scalar_csv(all_scalars: dict[str, dict[str, list[tuple[int, float]]]]) -> None:
    out = TABLE_DIR / "task1_scalars.csv"
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "tag", "step", "value"])
        for run, scalars in all_scalars.items():
            for tag, points in scalars.items():
                for step, value in points:
                    writer.writerow([run, tag, step, f"{value:.8g}"])


def write_final_summary(all_scalars: dict[str, dict[str, list[tuple[int, float]]]]) -> None:
    out = TABLE_DIR / "task1_final_summary.csv"
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "final_step", *TAGS])
        for run, scalars in all_scalars.items():
            final_step = max((points[-1][0] for points in scalars.values() if points), default="")
            row = [run, final_step]
            for tag in TAGS:
                points = scalars[tag]
                row.append(f"{points[-1][1]:.6g}" if points else "")
            writer.writerow(row)


def plot_metric(all_scalars: dict[str, dict[str, list[tuple[int, float]]]], tag: str, filename: str) -> None:
    plt.figure(figsize=(7.5, 4.5), dpi=140)
    for run, scalars in all_scalars.items():
        points = scalars[tag]
        if not points:
            continue
        steps = [p[0] for p in points]
        values = [p[1] for p in points]
        plt.plot(steps, values, label=run, linewidth=1.8)
    plt.xlabel("Training iteration")
    plt.ylabel(tag)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename)
    plt.close()


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    all_scalars = {name: load_run(path) for name, path in RUNS.items() if path.exists()}
    write_scalar_csv(all_scalars)
    write_final_summary(all_scalars)

    plot_metric(all_scalars, "Train/mean_reward", "mean_reward.png")
    plot_metric(all_scalars, "Train/mean_episode_length", "mean_episode_length.png")
    plot_metric(all_scalars, "Metrics/motion/error_anchor_pos", "error_anchor_pos.png")
    plot_metric(all_scalars, "Metrics/motion/error_body_pos", "error_body_pos.png")
    plot_metric(all_scalars, "Metrics/motion/error_joint_pos", "error_joint_pos.png")
    plot_metric(all_scalars, "Metrics/motion/error_joint_vel", "error_joint_vel.png")


if __name__ == "__main__":
    main()

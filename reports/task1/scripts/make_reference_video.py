#!/usr/bin/env python3
"""Render a compact reference-motion preview from the converted NPZ file."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter


ROOT = Path(__file__).resolve().parents[3]
MOTION_FILE = ROOT / "motions" / "robotera_l7_walk1_subject1_normal.npz"
OUT_FILE = ROOT / "reports" / "task1" / "figures" / "reference_motion_preview.mp4"


def set_equal_axes(ax, xyz: np.ndarray) -> None:
    center = xyz.reshape(-1, 3).mean(axis=0)
    span = np.ptp(xyz.reshape(-1, 3), axis=0).max()
    radius = max(span * 0.55, 0.5)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(max(0.0, center[2] - radius), center[2] + radius)


def main() -> None:
    data = np.load(MOTION_FILE)
    fps = int(np.asarray(data["fps"]).reshape(-1)[0])
    body_pos = data["body_pos_w"]

    frame_count = min(len(body_pos), fps * 10)
    stride = max(1, frame_count // 300)
    frames = np.arange(0, frame_count, stride)
    clip = body_pos[frames]

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.2, 5.4), dpi=140)
    ax = fig.add_subplot(111, projection="3d")

    writer = FFMpegWriter(fps=min(fps, 30), bitrate=1800)
    with writer.saving(fig, str(OUT_FILE), dpi=140):
        for index, frame in enumerate(clip):
            ax.cla()
            set_equal_axes(ax, clip)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_zlabel("z (m)")
            ax.view_init(elev=18, azim=-65)
            ax.scatter(frame[:, 0], frame[:, 1], frame[:, 2], s=28, c=np.arange(frame.shape[0]), cmap="viridis")
            root = frame[0]
            ax.scatter([root[0]], [root[1]], [root[2]], s=90, c="red", marker="x")
            ax.set_title(f"Reference motion from NPZ, frame {frames[index]}")
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    main()

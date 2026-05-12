import matplotlib.pyplot as plt
import numpy as np

from config import OPERATION_TYPES


def plot_voxel_grid(grid: np.ndarray, title: str = "", pmi_grid: np.ndarray = None):
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    voxels = np.argwhere(grid > 0)
    if pmi_grid is None:
        colours = "steelblue"
    else:
        tol = pmi_grid[grid > 0, 0]
        palette = np.array(["red", "gold", "green", "grey"])
        idx = np.clip(np.rint(tol * 3).astype(int), 0, 3)
        colours = palette[idx]
    if voxels.size:
        ax.scatter(voxels[:, 0], voxels[:, 1], voxels[:, 2], c=colours, s=8)
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    return fig, ax


def plot_machining_sequence(sequence: list, grid_size: int, title: str = ""):
    fig, ax = plt.subplots(figsize=(6, 6))
    colours = {"ROUGHING": "tab:blue", "SEMI_FINISHING": "tab:orange", "FINISHING": "tab:green"}
    for i, step in enumerate(sequence):
        action = step["action"]
        op = step["op_type"]
        ax.scatter(action[0], action[1], c=colours[op], s=30, alpha=0.7)
        if i % 10 == 0:
            ax.text(action[0], action[1], str(i), fontsize=7)
    ax.set_xlim(-1, grid_size)
    ax.set_ylim(-1, grid_size)
    ax.set_aspect("equal")
    ax.set_title(title)
    return fig, ax


def plot_operation_distribution(tight_seq: list, loose_seq: list):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    labels = list(OPERATION_TYPES.keys())
    for ax, title, seq in zip(axes, ["Tight PMI", "Loose PMI"], [tight_seq, loose_seq]):
        ops = [s["op_type"] for s in seq]
        ax.bar(labels, [ops.count(label) for label in labels], color=["tab:blue", "tab:orange", "tab:green"])
        ax.set_title(title)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig, axes


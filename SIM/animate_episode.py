import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from config import OPERATION_TYPES
from data.generator import PartGenerator
from data.step2vox_loader import load_step2vox_part
from env.accessibility import AccessibilityChecker
from env.voxel_env import VoxelMachiningEnv


def main():
    parser = argparse.ArgumentParser(
        description="Render a voxel machining episode as an animated GIF."
    )
    parser.add_argument(
        "--step2vox-npz",
        type=Path,
        default=None,
        help="Optional Step2Vox .npz file. If omitted, a synthetic blind hole is used.",
    )
    parser.add_argument("--json", type=Path, default=None, help="Optional Step2Vox JSON sidecar.")
    parser.add_argument("--out", type=Path, default=Path("previews/machining_episode.gif"))
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument(
        "--op",
        choices=list(OPERATION_TYPES.keys()),
        default="ROUGHING",
        help="Operation type used by the simple scripted preview policy.",
    )
    parser.add_argument(
        "--interval-ms",
        type=int,
        default=180,
        help="Delay between GIF frames.",
    )
    parser.add_argument(
        "--view",
        choices=["layers", "iso", "combined"],
        default="layers",
        help="Frame layout: layer maps, isometric 3D stock, or both.",
    )
    parser.add_argument(
        "--max-3d-points",
        type=int,
        default=12000,
        help="Maximum visible surface voxels drawn in the 3D view.",
    )
    args = parser.parse_args()

    part = _load_part(args.step2vox_npz, args.json)
    env = VoxelMachiningEnv(
        part["stock_grid"],
        part["target_grid"],
        part["pmi_grid"],
        max_steps=args.steps,
        allow_gouging=False,
    )
    env.reset()

    actions = _scripted_actions(env, args.op, args.steps)
    render_options = {"view": args.view, "max_3d_points": args.max_3d_points}
    frames = [_render_image(env, "Initial stock", 0.0, {}, render_options)]

    for i, action in enumerate(actions, start=1):
        _, reward, terminated, truncated, info = env.step(action)
        frames.append(_render_image(env, f"Step {i}: {args.op}", reward, info, render_options))
        if terminated or truncated:
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    _save_gif(frames, args.out, args.interval_ms)

    print(f"Saved {args.out}")
    print(f"Frames: {len(frames)}")
    print(f"Remaining removable voxels: {np.count_nonzero((env.current == 1) & (env.target == 0))}")


def _load_part(npz_path: Path | None, json_path: Path | None):
    if npz_path is not None:
        return load_step2vox_part(npz_path, json_path)
    return PartGenerator(seed=1).generate_blind_hole(
        {"tolerance": "H6", "finish": "Ra0.8"}, seed=1
    )


def _scripted_actions(env: VoxelMachiningEnv, op_type: str, steps: int) -> list[list[int]]:
    op_idx = OPERATION_TYPES[op_type]
    removal_columns = np.argwhere(np.any((env.stock == 1) & (env.target == 0), axis=2))
    if removal_columns.size == 0:
        removal_columns = np.argwhere(np.any(env.stock == 1, axis=2))

    centre = np.array([env.nx / 2.0, env.ny / 2.0])
    order = np.argsort(np.linalg.norm(removal_columns - centre, axis=1))
    columns = removal_columns[order]

    actions = []
    for i in range(steps):
        x, y = columns[i % len(columns)]
        if AccessibilityChecker.get_top_surface_z(env.current, int(x), int(y)) < 0:
            continue
        actions.append([int(x), int(y), op_idx])
    return actions


def _render_frame(
    env: VoxelMachiningEnv,
    title: str,
    reward: float,
    info: dict,
    render_options: dict,
):
    current_height = env.current.sum(axis=2)
    target_height = env.target.sum(axis=2)
    removed = env.stock.sum(axis=2) - current_height
    remaining_to_cut = np.count_nonzero((env.current == 1) & (env.target == 0))
    view = render_options["view"]

    if view == "iso":
        fig = plt.figure(figsize=(7, 6), constrained_layout=True)
        ax = fig.add_subplot(111, projection="3d")
        _draw_isometric_stock(ax, env, render_options["max_3d_points"])
    elif view == "combined":
        fig = plt.figure(figsize=(15, 5), constrained_layout=True)
        grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.35])
        axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
        ax3d = fig.add_subplot(grid[0, 3], projection="3d")
        _draw_layer_views(fig, axes, current_height, target_height, removed)
        _draw_isometric_stock(ax3d, env, render_options["max_3d_points"])
    else:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
        _draw_layer_views(fig, axes, current_height, target_height, removed)

    fig.suptitle(
        f"{title} | reward={reward:.2f} | cut={info.get('voxels_removed', 0)} | remaining={remaining_to_cut}",
        fontsize=11,
    )
    return fig


def _draw_layer_views(fig, axes, current_height, target_height, removed):
    h0 = axes[0].imshow(current_height.T, origin="lower", cmap="viridis")
    axes[0].set_title("Current stock height")
    fig.colorbar(h0, ax=axes[0], fraction=0.046)

    h1 = axes[1].imshow(removed.T, origin="lower", cmap="magma")
    axes[1].set_title("Material removed")
    fig.colorbar(h1, ax=axes[1], fraction=0.046)

    delta = current_height - target_height
    h2 = axes[2].imshow(delta.T, origin="lower", cmap="coolwarm")
    axes[2].set_title("Still to remove")
    fig.colorbar(h2, ax=axes[2], fraction=0.046)

    for ax in axes:
        ax.set_xlabel("X")
        ax.set_ylabel("Y")


def _draw_isometric_stock(ax, env: VoxelMachiningEnv, max_points: int):
    visible_current = _visible_surface_mask(env.current.astype(bool))
    target_surface = _visible_surface_mask(env.target.astype(bool))
    cut_surface = visible_current & (env.target == 0)
    keep_surface = visible_current & (env.target == 1)

    _scatter_mask(ax, target_surface & (env.current == 0), "#2ca25f", 3, max_points // 4)
    _scatter_mask(ax, keep_surface, "#8da0cb", 4, max_points)
    _scatter_mask(ax, cut_surface, "#fdae61", 5, max_points)

    ax.set_title("Isometric stock during cut")
    ax.set_xlim(0, env.nx)
    ax.set_ylim(0, env.ny)
    ax.set_zlim(0, env.nz)
    ax.set_box_aspect((env.nx, env.ny, env.nz))
    ax.view_init(elev=28, azim=-45)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")


def _visible_surface_mask(grid: np.ndarray) -> np.ndarray:
    surface = np.zeros_like(grid, dtype=bool)
    for axis in range(3):
        surface |= grid & ~_shift_bool(grid, 1, axis)
        surface |= grid & ~_shift_bool(grid, -1, axis)
    return surface & grid


def _shift_bool(mask: np.ndarray, amount: int, axis: int) -> np.ndarray:
    shifted = np.zeros_like(mask, dtype=bool)
    src = [slice(None)] * mask.ndim
    dst = [slice(None)] * mask.ndim
    if amount > 0:
        src[axis] = slice(0, -amount)
        dst[axis] = slice(amount, None)
    else:
        src[axis] = slice(-amount, None)
        dst[axis] = slice(0, amount)
    shifted[tuple(dst)] = mask[tuple(src)]
    return shifted


def _scatter_mask(ax, mask: np.ndarray, color: str, size: int, max_points: int):
    points = np.argwhere(mask)
    if points.size == 0:
        return
    if len(points) > max_points:
        stride = int(np.ceil(len(points) / max_points))
        points = points[::stride]
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color, s=size, alpha=0.75, depthshade=False)


def _render_image(
    env: VoxelMachiningEnv,
    title: str,
    reward: float,
    info: dict,
    render_options: dict,
):
    fig = _render_frame(env, title, reward, info, render_options)
    image = _figure_to_image(fig)
    plt.close(fig)
    return image


def _save_gif(images, out_path: Path, interval_ms: int):
    images[0].save(
        out_path,
        save_all=True,
        append_images=images[1:],
        duration=interval_ms,
        loop=0,
    )


def _figure_to_image(fig):
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgba = rgba.reshape((height, width, 4))
    return Image.fromarray(rgba).convert("P", palette=Image.Palette.ADAPTIVE)


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from data.step2vox_loader import load_step2vox_part
from evaluation.visualise import plot_voxel_grid


def main():
    parser = argparse.ArgumentParser(description="Preview Step2Vox output in this RL project")
    parser.add_argument("npz_file", type=Path)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("previews/step2vox_target.png"))
    args = parser.parse_args()

    part = load_step2vox_part(args.npz_file, args.json)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    fig, _ = plot_voxel_grid(
        part["target_grid"],
        f"Step2Vox target: {args.npz_file.name}",
        part["pmi_grid"],
    )
    fig.savefig(args.out, dpi=150, bbox_inches="tight")

    print(f"Saved {args.out}")
    print(f"Shape: {part['target_grid'].shape}")
    print(f"PMI records: {len(part['pmi_records'])}")
    print(f"Removable voxels from block stock: {(part['stock_grid'] - part['target_grid']).sum()}")


if __name__ == "__main__":
    main()

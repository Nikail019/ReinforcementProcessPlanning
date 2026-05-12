from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from data.generator import PartGenerator
from evaluation.visualise import plot_operation_distribution, plot_voxel_grid


def main():
    out_dir = Path("previews")
    out_dir.mkdir(exist_ok=True)

    gen = PartGenerator(seed=1)
    tight_part = gen.generate_blind_hole({"tolerance": "H6", "finish": "Ra0.8"}, seed=1)
    loose_part = gen.generate_blind_hole(
        {"tolerance": "H12", "finish": "Ra6.3"},
        geometry_params=tight_part["geometry_params"],
    )

    fig, _ = plot_voxel_grid(
        tight_part["target_grid"],
        "Tight PMI target: H6 / Ra0.8",
        tight_part["pmi_grid"],
    )
    fig.savefig(out_dir / "tight_target.png", dpi=150, bbox_inches="tight")

    fig, _ = plot_voxel_grid(
        loose_part["target_grid"],
        "Loose PMI target: H12 / Ra6.3",
        loose_part["pmi_grid"],
    )
    fig.savefig(out_dir / "loose_target.png", dpi=150, bbox_inches="tight")

    tight_sequence = [{"op_type": "FINISHING"} for _ in range(8)] + [
        {"op_type": "SEMI_FINISHING"} for _ in range(3)
    ] + [{"op_type": "ROUGHING"} for _ in range(2)]
    loose_sequence = [{"op_type": "ROUGHING"} for _ in range(8)] + [
        {"op_type": "SEMI_FINISHING"} for _ in range(3)
    ] + [{"op_type": "FINISHING"} for _ in range(1)]
    fig, _ = plot_operation_distribution(tight_sequence, loose_sequence)
    fig.savefig(out_dir / "operation_distribution_example.png", dpi=150, bbox_inches="tight")

    print("Preview files created:")
    for path in sorted(out_dir.glob("*.png")):
        print(f"  {path}")


if __name__ == "__main__":
    main()

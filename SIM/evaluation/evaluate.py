import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO

from config import OPERATION_TYPES
from data.generator import PartGenerator
from env.voxel_env import VoxelMachiningEnv


def evaluate_and_compare():
    gen = PartGenerator(seed=7)
    tight_part = gen.generate_blind_hole({"tolerance": "H6", "finish": "Ra0.8"}, seed=7)
    geometry = tight_part["geometry_params"]
    loose_part = gen.generate_blind_hole(
        {"tolerance": "H12", "finish": "Ra6.3"}, geometry_params=geometry
    )

    results = {}
    for label, part in [("tight", tight_part), ("loose", loose_part)]:
        model = PPO.load(PROJECT_ROOT / "models" / "saved" / f"ppo_{label}")
        env = VoxelMachiningEnv(
            part["stock_grid"], part["target_grid"], part["pmi_grid"]
        )
        obs, _ = env.reset()
        sequence = []
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            sequence.append(
                {
                    "action": action,
                    "op_type": list(OPERATION_TYPES.keys())[int(action[2])],
                    "reward": reward,
                    "info": info,
                }
            )

        results[label] = sequence

    for label, seq in results.items():
        ops = [s["op_type"] for s in seq]
        print(f"\n{label.upper()} PMI sequence:")
        print(f"  Total steps: {len(ops)}")
        print(f"  Roughing:       {ops.count('ROUGHING')}")
        print(f"  Semi-finishing: {ops.count('SEMI_FINISHING')}")
        print(f"  Finishing:      {ops.count('FINISHING')}")
        finishing_pct = ops.count("FINISHING") / max(len(ops), 1) * 100
        print(f"  Finishing %:    {finishing_pct:.1f}%")

    return results


if __name__ == "__main__":
    evaluate_and_compare()

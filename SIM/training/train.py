import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from config import LEARNING_RATE, N_ENVS, TOTAL_TIMESTEPS
from data.generator import PartGenerator
from env.voxel_env import VoxelMachiningEnv
from models.cnn_extractor import VoxelCNNExtractor


def make_env(pmi_spec, seed=0):
    def _init():
        gen = PartGenerator(seed=seed)
        part = gen.generate_blind_hole(pmi_spec, seed=seed)
        return VoxelMachiningEnv(
            part["stock_grid"], part["target_grid"], part["pmi_grid"]
        )

    return _init


def train():
    tight_pmi = {"tolerance": "H6", "finish": "Ra0.8"}
    loose_pmi = {"tolerance": "H12", "finish": "Ra6.3"}

    for label, pmi_spec in [("tight", tight_pmi), ("loose", loose_pmi)]:
        envs = DummyVecEnv([make_env(pmi_spec, seed=i) for i in range(N_ENVS)])
        policy_kwargs = dict(
            features_extractor_class=VoxelCNNExtractor,
            features_extractor_kwargs=dict(features_dim=256),
        )
        model = PPO(
            "MlpPolicy",
            envs,
            policy_kwargs=policy_kwargs,
            learning_rate=LEARNING_RATE,
            n_steps=256,
            batch_size=64,
            verbose=1,
            tensorboard_log=str(PROJECT_ROOT / "logs" / label),
        )
        model.learn(total_timesteps=TOTAL_TIMESTEPS)
        save_path = PROJECT_ROOT / "models" / "saved" / f"ppo_{label}"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(save_path)
        print(f"Saved model for {label} PMI spec")


if __name__ == "__main__":
    train()

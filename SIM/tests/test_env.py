import numpy as np
from stable_baselines3.common.env_checker import check_env

from config import OPERATION_TYPES
from data.generator import PartGenerator
from env.voxel_env import VoxelMachiningEnv


def _part(pmi=None):
    return PartGenerator(seed=8).generate_blind_hole(
        pmi or {"tolerance": "H6", "finish": "Ra0.8"}
    )


def test_env_passes_sb3_check():
    part = _part()
    env = VoxelMachiningEnv(
        part["stock_grid"], part["target_grid"], part["pmi_grid"], max_steps=10
    )
    check_env(env)


def test_observation_shape():
    part = _part()
    env = VoxelMachiningEnv(part["stock_grid"], part["target_grid"], part["pmi_grid"])
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)


def test_gouge_gives_negative_reward():
    part = _part()
    env = VoxelMachiningEnv(part["stock_grid"], part["target_grid"], part["pmi_grid"])
    env.reset()
    env.current = env.target.copy()
    x, y, z = np.argwhere(env.current == 1)[0]
    _, reward, _, _, info = env.step([x, y, OPERATION_TYPES["ROUGHING"]])
    assert reward < 0
    assert info["gouge"] < 0


def test_tight_pmi_rewards_finishing():
    part = _part({"tolerance": "H6", "finish": "Ra0.8"})
    voxel = tuple(part["feature_labels"][0]["surface_voxels"][0])
    env = VoxelMachiningEnv(part["stock_grid"], part["target_grid"], part["pmi_grid"])
    env.reset()
    prev = env.current.copy()
    finish_reward, _ = env.reward_fn.compute(prev, _remove(prev, voxel), [voxel], "FINISHING", True)
    rough_reward, _ = env.reward_fn.compute(prev, _remove(prev, voxel), [voxel], "ROUGHING", True)
    assert finish_reward > 0
    assert rough_reward < finish_reward


def test_loose_pmi_accepts_roughing():
    part = _part({"tolerance": "H12", "finish": "Ra6.3"})
    voxel = tuple(part["feature_labels"][0]["surface_voxels"][0])
    env = VoxelMachiningEnv(part["stock_grid"], part["target_grid"], part["pmi_grid"])
    env.reset()
    reward, _ = env.reward_fn.compute(
        env.current.copy(), _remove(env.current, voxel), [voxel], "ROUGHING", True
    )
    assert reward > 0


def test_completion_bonus():
    part = _part()
    env = VoxelMachiningEnv(part["stock_grid"], part["target_grid"], part["pmi_grid"])
    env.reset()
    reward, info = env.reward_fn.compute(
        env.stock.copy(), env.target.copy(), [], "FINISHING", True
    )
    assert info["completion"] > 0
    assert reward > 0


def test_episode_terminates_at_max_steps():
    part = _part()
    env = VoxelMachiningEnv(
        part["stock_grid"], part["target_grid"], part["pmi_grid"], max_steps=1
    )
    env.reset()
    _, _, terminated, truncated, _ = env.step([0, 0, OPERATION_TYPES["ROUGHING"]])
    assert terminated or truncated


def test_stock_never_goes_below_target_when_gouging_disabled():
    part = _part()
    env = VoxelMachiningEnv(
        part["stock_grid"],
        part["target_grid"],
        part["pmi_grid"],
        allow_gouging=False,
    )
    env.reset(seed=9)
    for _ in range(100):
        action = env.action_space.sample()
        env.step(action)
        assert not np.any((env.current == 0) & (env.target == 1))


def _remove(grid, voxel):
    result = grid.copy()
    result[voxel] = 0
    return result


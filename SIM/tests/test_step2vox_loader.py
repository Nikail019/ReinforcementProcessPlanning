from pathlib import Path

import numpy as np

from data.step2vox_loader import load_step2vox_part
from env.voxel_env import VoxelMachiningEnv


FIXTURE = Path("/Users/nikail/Step2Vox/Square_Hole_voxel_semantic.npz")


def test_load_step2vox_fixture_if_present():
    if not FIXTURE.exists():
        return

    part = load_step2vox_part(FIXTURE)
    assert part["stock_grid"].shape == part["target_grid"].shape
    assert part["pmi_grid"].shape == (*part["target_grid"].shape, 2)
    assert np.count_nonzero(part["stock_grid"] - part["target_grid"]) > 0
    assert "occupancy" not in part


def test_step2vox_fixture_can_create_env_if_present():
    if not FIXTURE.exists():
        return

    part = load_step2vox_part(FIXTURE)
    env = VoxelMachiningEnv(
        part["stock_grid"],
        part["target_grid"],
        part["pmi_grid"],
        max_steps=5,
    )
    obs, _ = env.reset()
    assert obs.shape == (*part["target_grid"].shape, 3)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert obs.shape == (*part["target_grid"].shape, 3)
    assert isinstance(float(reward), float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "voxels_removed" in info


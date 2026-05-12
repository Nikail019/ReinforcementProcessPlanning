import numpy as np

from config import R_EPISODE_COMPLETE, R_GOUGE
from data.generator import PartGenerator
from data.pmi_schema import PMIToken
from env.reward import RewardFunction


def test_required_operation_uses_strictest_pmi():
    assert PMIToken.required_operation("H6", "Ra6.3") == "FINISHING"
    assert PMIToken.required_operation("H12", "Ra3.2") == "SEMI_FINISHING"
    assert PMIToken.required_operation("NONE", "NONE") == "ROUGHING"


def test_operation_satisfies_pmi_rank_order():
    assert PMIToken.operation_satisfies_pmi("FINISHING", "H6", "Ra0.8")
    assert not PMIToken.operation_satisfies_pmi("ROUGHING", "H6", "Ra0.8")
    assert PMIToken.operation_satisfies_pmi("ROUGHING", "H12", "Ra6.3")


def test_reward_penalises_gouge():
    target = np.ones((4, 4, 4), dtype=np.uint8)
    pmi = np.ones((4, 4, 4, 2), dtype=np.float32)
    prev = target.copy()
    curr = target.copy()
    curr[1, 1, 1] = 0
    reward, info = RewardFunction(target, pmi).compute(
        prev, curr, [(1, 1, 1)], "ROUGHING", True
    )
    assert reward <= R_GOUGE
    assert info["gouge"] == R_GOUGE


def test_completion_bonus_is_awarded():
    target = np.zeros((4, 4, 4), dtype=np.uint8)
    pmi = np.ones((4, 4, 4, 2), dtype=np.float32)
    prev = np.ones_like(target)
    curr = target.copy()
    reward, info = RewardFunction(target, pmi).compute(
        prev, curr, [(0, 0, 0)], "ROUGHING", True
    )
    assert info["completion"] == R_EPISODE_COMPLETE
    assert reward >= R_EPISODE_COMPLETE


def test_tight_surface_rewards_finishing_over_roughing():
    part = PartGenerator(seed=5).generate_blind_hole(
        {"tolerance": "H6", "finish": "Ra0.8"}
    )
    voxel = tuple(part["feature_labels"][0]["surface_voxels"][0])
    target = part["target_grid"]
    pmi = part["pmi_grid"]
    prev = part["stock_grid"]
    curr = prev.copy()
    curr[voxel] = 0
    finishing_reward, _ = RewardFunction(target, pmi).compute(
        prev, curr, [voxel], "FINISHING", True
    )
    roughing_reward, _ = RewardFunction(target, pmi).compute(
        prev, curr, [voxel], "ROUGHING", True
    )
    assert finishing_reward > 0
    assert roughing_reward < finishing_reward


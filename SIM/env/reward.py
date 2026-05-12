import numpy as np

from config import (
    R_ACCESSIBILITY_VIOL,
    R_CORRECT_OPERATION,
    R_EPISODE_COMPLETE,
    R_GOUGE,
    R_MATERIAL_REMOVED,
    R_WRONG_OPERATION,
    SURFACE_FINISH,
    TOLERANCE_CLASSES,
)
from data.pmi_schema import PMIToken


class RewardFunction:
    def __init__(self, target_grid: np.ndarray, pmi_grid: np.ndarray):
        self.target = target_grid
        self.pmi = pmi_grid

    def compute(
        self,
        prev_grid: np.ndarray,
        curr_grid: np.ndarray,
        voxels_removed: list[tuple[int, int, int]],
        operation_type: str,
        accessible: bool,
    ) -> tuple[float, dict]:
        components = {
            "correct_operation": 0.0,
            "wrong_operation": 0.0,
            "gouge": 0.0,
            "progress": 0.0,
            "completion": 0.0,
            "accessibility": 0.0,
        }

        for x, y, z in voxels_removed:
            if self.target[x, y, z] == 1:
                components["gouge"] += R_GOUGE
                continue

            pmi = self._get_pmi_at_voxel(x, y, z)
            if PMIToken.operation_satisfies_pmi(
                operation_type, pmi["tolerance_class"], pmi["surface_finish"]
            ):
                components["correct_operation"] += R_CORRECT_OPERATION
            else:
                components["wrong_operation"] += R_WRONG_OPERATION

        prev_remaining = np.count_nonzero((prev_grid == 1) & (self.target == 0))
        curr_remaining = np.count_nonzero((curr_grid == 1) & (self.target == 0))
        components["progress"] = R_MATERIAL_REMOVED * (prev_remaining - curr_remaining)

        if self.is_complete(curr_grid):
            components["completion"] = R_EPISODE_COMPLETE

        if not accessible:
            components["accessibility"] = R_ACCESSIBILITY_VIOL

        reward = float(sum(components.values()))
        return reward, {
            **components,
            "voxels_removed": len(voxels_removed),
            "complete": self.is_complete(curr_grid),
        }

    def _get_pmi_at_voxel(self, x: int, y: int, z: int) -> dict:
        tol_value = float(self.pmi[x, y, z, 0])
        finish_value = float(self.pmi[x, y, z, 1])
        return {
            "tolerance_class": _denormalise_token(tol_value, TOLERANCE_CLASSES),
            "surface_finish": _denormalise_token(finish_value, SURFACE_FINISH),
        }

    def is_complete(self, curr_grid: np.ndarray) -> bool:
        return np.array_equal(curr_grid, self.target)


def _denormalise_token(value: float, vocab: dict[str, int]) -> str:
    max_idx = max(vocab.values())
    idx = int(round(value * max_idx)) if max_idx > 0 else 0
    reverse = {v: k for k, v in vocab.items()}
    return reverse.get(idx, "NONE")


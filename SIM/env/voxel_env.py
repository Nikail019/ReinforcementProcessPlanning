import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import OPERATION_TYPES
from env.accessibility import AccessibilityChecker
from env.reward import RewardFunction
from env.tool_model import ToolModel


class VoxelMachiningEnv(gym.Env):
    """
    Voxel-based CNC machining environment.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        stock_grid,
        target_grid,
        pmi_grid,
        max_steps=500,
        render_mode=None,
        allow_gouging=True,
    ):
        super().__init__()

        if stock_grid.shape != target_grid.shape:
            raise ValueError("stock_grid and target_grid must have the same shape")
        if pmi_grid.shape[:3] != stock_grid.shape or pmi_grid.shape[3] != 2:
            raise ValueError("pmi_grid must have shape stock_grid.shape + (2,)")

        self.shape = tuple(int(v) for v in stock_grid.shape)
        self.N = self.shape[0]
        self.nx, self.ny, self.nz = self.shape
        self.stock = stock_grid.astype(np.uint8).copy()
        self.target = target_grid.astype(np.uint8).copy()
        self.pmi = pmi_grid.astype(np.float32).copy()
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.allow_gouging = allow_gouging

        self.current = None
        self.step_count = 0
        self.reward_fn = RewardFunction(self.target, self.pmi)
        self.tool = ToolModel()
        self.access = AccessibilityChecker()
        self._op_names = list(OPERATION_TYPES.keys())

        self.action_space = spaces.MultiDiscrete([self.nx, self.ny, len(OPERATION_TYPES)])
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(*self.shape, 3),
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current = self.stock.copy()
        self.step_count = 0
        return self._get_obs(), {}

    def step(self, action):
        cx, cy, op_idx = np.asarray(action, dtype=np.int64).tolist()
        op_type = self._op_names[op_idx]
        accessible = self.access.is_accessible(self.current, cx, cy)
        kernel = self.tool.get_kernel(op_type)
        cz = self.access.get_top_surface_z(self.current, cx, cy)
        prev_grid = self.current.copy()

        if accessible and cz >= 0:
            candidate_removed = self.tool.get_voxels_removed(
                self.current, kernel, cx, cy, cz
            )
            voxels_removed = (
                candidate_removed
                if self.allow_gouging
                else [v for v in candidate_removed if self.target[v] == 0]
            )
            self.current = self.current.copy()
            for x, y, z in voxels_removed:
                self.current[x, y, z] = 0
        else:
            voxels_removed = []

        reward, info = self.reward_fn.compute(
            prev_grid, self.current, voxels_removed, op_type, accessible
        )

        self.step_count += 1
        terminated = self.reward_fn.is_complete(self.current)
        truncated = self.step_count >= self.max_steps and not terminated
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        return np.stack(
            [
                self.current.astype(np.float32),
                self.pmi[:, :, :, 0],
                self.pmi[:, :, :, 1],
            ],
            axis=-1,
        ).astype(np.float32)

    def render(self):
        occupied = np.argwhere(self.current > 0)
        image = np.zeros((self.nx, self.ny, 3), dtype=np.uint8)
        if occupied.size:
            heights = self.current.sum(axis=2)
            image[:, :, 1] = np.clip(heights / self.nz * 255, 0, 255).astype(np.uint8)
        return image

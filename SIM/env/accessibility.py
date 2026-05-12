import numpy as np


class AccessibilityChecker:
    """
    Top-down 2.5D accessibility for prismatic parts.
    """

    @staticmethod
    def is_accessible(grid: np.ndarray, cx: int, cy: int) -> bool:
        return AccessibilityChecker.get_top_surface_z(grid, cx, cy) >= 0

    @staticmethod
    def get_accessible_positions(grid: np.ndarray) -> np.ndarray:
        positions = []
        for x in range(grid.shape[0]):
            for y in range(grid.shape[1]):
                z = AccessibilityChecker.get_top_surface_z(grid, x, y)
                if z >= 0:
                    positions.append((x, y, z))
        return np.asarray(positions, dtype=np.int64)

    @staticmethod
    def get_top_surface_z(grid: np.ndarray, cx: int, cy: int) -> int:
        if cx < 0 or cy < 0 or cx >= grid.shape[0] or cy >= grid.shape[1]:
            return -1
        occupied = np.flatnonzero(grid[cx, cy, :] > 0)
        return int(occupied[-1]) if occupied.size else -1


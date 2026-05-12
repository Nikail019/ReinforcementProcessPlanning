import numpy as np


class ToolModel:
    """
    Simplified tool models as voxel kernels.
    """

    SPECS = {
        "ROUGHING": (5, 5, 3),
        "SEMI_FINISHING": (3, 3, 2),
        "FINISHING": (3, 3, 1),
    }

    @staticmethod
    def get_kernel(operation_type: str) -> np.ndarray:
        if operation_type not in ToolModel.SPECS:
            raise ValueError(f"Unknown operation type: {operation_type}")
        sx, sy, sz = ToolModel.SPECS[operation_type]
        rx = sx // 2
        ry = sy // 2
        kernel = np.zeros((sx, sy, sz), dtype=np.uint8)
        for x in range(sx):
            for y in range(sy):
                if ((x - rx) / max(rx, 1)) ** 2 + ((y - ry) / max(ry, 1)) ** 2 <= 1:
                    kernel[x, y, :] = 1
        return kernel

    @staticmethod
    def apply_kernel(
        grid: np.ndarray, kernel: np.ndarray, cx: int, cy: int, cz: int
    ) -> np.ndarray:
        result = grid.copy()
        for x, y, z in ToolModel.get_voxels_removed(grid, kernel, cx, cy, cz):
            result[x, y, z] = 0
        return result

    @staticmethod
    def get_voxels_removed(
        grid: np.ndarray, kernel: np.ndarray, cx: int, cy: int, cz: int
    ) -> list[tuple[int, int, int]]:
        kx, ky, kz = kernel.shape
        ox, oy = kx // 2, ky // 2
        voxels = []
        for ix in range(kx):
            gx = cx + ix - ox
            if gx < 0 or gx >= grid.shape[0]:
                continue
            for iy in range(ky):
                gy = cy + iy - oy
                if gy < 0 or gy >= grid.shape[1]:
                    continue
                for iz in range(kz):
                    gz = cz - iz
                    if 0 <= gz < grid.shape[2] and kernel[ix, iy, iz] and grid[gx, gy, gz]:
                        voxels.append((gx, gy, gz))
        return voxels


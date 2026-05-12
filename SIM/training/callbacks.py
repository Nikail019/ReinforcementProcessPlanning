from stable_baselines3.common.callbacks import BaseCallback


class OperationStatsCallback(BaseCallback):
    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "voxels_removed" in info:
                self.logger.record("machining/voxels_removed", info["voxels_removed"])
        return True


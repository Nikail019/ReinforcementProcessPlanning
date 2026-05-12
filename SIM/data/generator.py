import numpy as np

from config import GRID_SIZE, SURFACE_FINISH, TOLERANCE_CLASSES


class PartGenerator:
    """
    Generates synthetic voxelised prismatic parts with embedded PMI.
    """

    def __init__(self, grid_size=GRID_SIZE, seed: int | None = None):
        self.N = grid_size
        self.rng = np.random.default_rng(seed)

    def generate_blind_hole(
        self,
        pmi_spec: dict,
        seed: int | None = None,
        geometry_params: dict | None = None,
    ) -> dict:
        rng = self._rng(seed)
        params = geometry_params or self._sample_blind_hole_params(rng)
        stock, target, pmi = self._blank_part()
        x, y, z = np.indices((self.N, self.N, self.N))
        mask_xy = (x - params["cx"]) ** 2 + (y - params["cy"]) ** 2 <= params["radius"] ** 2
        z_min = self.N - params["depth"]
        feature_mask = mask_xy & (z >= z_min)
        target[feature_mask] = 0
        surface_mask = self._surface_voxels(feature_mask)
        self._set_pmi_on_surface_voxels(pmi, surface_mask, pmi_spec)
        return self._pack(stock, target, pmi, "blind_hole", params, pmi_spec, surface_mask)

    def generate_rectangular_pocket(
        self,
        pmi_spec: dict,
        seed: int | None = None,
        geometry_params: dict | None = None,
    ) -> dict:
        rng = self._rng(seed)
        params = geometry_params or self._sample_rectangular_params(rng)
        stock, target, pmi = self._blank_part()
        z_min = self.N - params["depth"]
        feature_mask = np.zeros_like(target, dtype=bool)
        feature_mask[
            params["x0"] : params["x0"] + params["length"],
            params["y0"] : params["y0"] + params["width"],
            z_min : self.N,
        ] = True
        target[feature_mask] = 0
        surface_mask = self._surface_voxels(feature_mask)
        self._set_pmi_on_surface_voxels(pmi, surface_mask, pmi_spec)
        return self._pack(
            stock, target, pmi, "rectangular_pocket", params, pmi_spec, surface_mask
        )

    def generate_slot(
        self,
        pmi_spec: dict,
        seed: int | None = None,
        geometry_params: dict | None = None,
    ) -> dict:
        rng = self._rng(seed)
        params = geometry_params or self._sample_slot_params(rng)
        stock, target, pmi = self._blank_part()
        z_min = 0 if params["through"] else self.N - params["depth"]
        feature_mask = np.zeros_like(target, dtype=bool)
        feature_mask[
            params["x0"] : params["x0"] + params["length"],
            params["y0"] : params["y0"] + params["width"],
            z_min : self.N,
        ] = True
        target[feature_mask] = 0
        surface_mask = self._surface_voxels(feature_mask)
        self._set_pmi_on_surface_voxels(pmi, surface_mask, pmi_spec)
        return self._pack(stock, target, pmi, "slot", params, pmi_spec, surface_mask)

    def generate_multi_feature_part(
        self,
        n_features: int = 2,
        pmi_specs: list | None = None,
        seed: int | None = None,
        geometry_params: list[dict] | None = None,
    ) -> dict:
        rng = self._rng(seed)
        stock, target, pmi = self._blank_part()
        feature_labels = []
        occupied_features = np.zeros_like(target, dtype=bool)
        feature_types = ["blind_hole", "rectangular_pocket", "slot"]

        for i in range(n_features):
            pmi_spec = (
                pmi_specs[i]
                if pmi_specs is not None and i < len(pmi_specs)
                else self._random_pmi(rng)
            )
            params = geometry_params[i] if geometry_params is not None else None

            for _ in range(100):
                feature_type = (
                    params["type"] if params and "type" in params else rng.choice(feature_types)
                )
                candidate_params = params or self._sample_params(feature_type, rng)
                feature_mask = self._mask_for_feature(feature_type, candidate_params)
                if not np.any(feature_mask & occupied_features):
                    break
                params = None
            else:
                continue

            target[feature_mask] = 0
            occupied_features |= feature_mask
            surface_mask = self._surface_voxels(feature_mask)
            self._set_pmi_on_surface_voxels(pmi, surface_mask, pmi_spec)
            label_params = {**candidate_params, "type": feature_type}
            feature_labels.append(
                {
                    "type": feature_type,
                    "geometry_params": label_params,
                    "pmi": dict(pmi_spec),
                    "surface_voxels": np.argwhere(surface_mask),
                }
            )

        return {
            "stock_grid": stock,
            "target_grid": target,
            "pmi_grid": pmi,
            "feature_labels": feature_labels,
            "geometry_params": [f["geometry_params"] for f in feature_labels],
        }

    def _set_pmi_on_surface_voxels(
        self, pmi_grid: np.ndarray, feature_mask: np.ndarray, pmi_spec: dict
    ):
        pmi_grid[feature_mask, 0] = _normalise(
            pmi_spec.get("tolerance", "NONE"), TOLERANCE_CLASSES
        )
        pmi_grid[feature_mask, 1] = _normalise(
            pmi_spec.get("finish", "NONE"), SURFACE_FINISH
        )

    def _blank_part(self):
        stock = np.ones((self.N, self.N, self.N), dtype=np.uint8)
        target = stock.copy()
        pmi = np.ones((self.N, self.N, self.N, 2), dtype=np.float32)
        return stock, target, pmi

    def _pack(self, stock, target, pmi, feature_type, params, pmi_spec, surface_mask):
        label_params = {**params, "type": feature_type}
        return {
            "stock_grid": stock,
            "target_grid": target,
            "pmi_grid": pmi,
            "feature_labels": [
                {
                    "type": feature_type,
                    "geometry_params": label_params,
                    "pmi": dict(pmi_spec),
                    "surface_voxels": np.argwhere(surface_mask),
                }
            ],
            "geometry_params": label_params,
        }

    def _rng(self, seed):
        return np.random.default_rng(seed) if seed is not None else self.rng

    def _random_pmi(self, rng):
        return {
            "tolerance": rng.choice(list(TOLERANCE_CLASSES.keys())),
            "finish": rng.choice(list(SURFACE_FINISH.keys())),
        }

    def _sample_params(self, feature_type, rng):
        if feature_type == "blind_hole":
            return self._sample_blind_hole_params(rng)
        if feature_type == "rectangular_pocket":
            return self._sample_rectangular_params(rng)
        return self._sample_slot_params(rng)

    def _sample_blind_hole_params(self, rng):
        radius = int(rng.integers(2, max(3, self.N // 4 + 1)))
        margin = radius + 1
        return {
            "cx": int(rng.integers(margin, self.N - margin)),
            "cy": int(rng.integers(margin, self.N - margin)),
            "radius": radius,
            "depth": int(rng.integers(max(2, self.N // 4), max(3, self.N // 2 + 1))),
        }

    def _sample_rectangular_params(self, rng):
        length = int(rng.integers(max(3, self.N // 5), max(4, self.N // 2)))
        width = int(rng.integers(max(3, self.N // 5), max(4, self.N // 2)))
        return {
            "x0": int(rng.integers(1, self.N - length - 1)),
            "y0": int(rng.integers(1, self.N - width - 1)),
            "length": length,
            "width": width,
            "depth": int(rng.integers(max(2, self.N // 4), max(3, self.N // 2 + 1))),
        }

    def _sample_slot_params(self, rng):
        along_x = bool(rng.integers(0, 2))
        length = int(rng.integers(self.N // 2, self.N - 2))
        width = int(rng.integers(2, max(3, self.N // 4 + 1)))
        if along_x:
            x0 = int(rng.integers(1, self.N - length))
            y0 = int(rng.integers(1, self.N - width - 1))
        else:
            x0 = int(rng.integers(1, self.N - width - 1))
            y0 = int(rng.integers(1, self.N - length))
            length, width = width, length
        return {
            "x0": x0,
            "y0": y0,
            "length": length,
            "width": width,
            "depth": int(rng.integers(max(2, self.N // 4), max(3, self.N // 2 + 1))),
            "through": bool(rng.integers(0, 2)),
        }

    def _mask_for_feature(self, feature_type, params):
        if feature_type == "blind_hole":
            x, y, z = np.indices((self.N, self.N, self.N))
            z_min = self.N - params["depth"]
            return (
                (x - params["cx"]) ** 2 + (y - params["cy"]) ** 2
                <= params["radius"] ** 2
            ) & (z >= z_min)
        z_min = 0 if params.get("through", False) else self.N - params["depth"]
        mask = np.zeros((self.N, self.N, self.N), dtype=bool)
        mask[
            params["x0"] : params["x0"] + params["length"],
            params["y0"] : params["y0"] + params["width"],
            z_min : self.N,
        ] = True
        return mask

    def _surface_voxels(self, mask: np.ndarray) -> np.ndarray:
        interior = mask.copy()
        for axis in range(3):
            interior &= np.roll(mask, 1, axis=axis)
            interior &= np.roll(mask, -1, axis=axis)
        boundary = mask & ~interior
        boundary[:, :, self.N - 1] = False
        return boundary


def _normalise(token: str, vocab: dict[str, int]) -> float:
    return vocab[token] / max(vocab.values())


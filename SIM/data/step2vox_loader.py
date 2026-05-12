import json
from pathlib import Path
from typing import Any

import numpy as np

from config import SURFACE_FINISH, TOLERANCE_CLASSES


def load_step2vox_part(
    npz_path: str | Path,
    json_path: str | Path | None = None,
    stock_mode: str = "block",
    default_tolerance: str = "NONE",
    default_finish: str = "NONE",
    project_pmi_to_removed_voxels: bool = True,
) -> dict[str, Any]:
    """
    Load Step2Vox output as a voxel machining part.

    Step2Vox occupancy is interpreted as the finished part geometry. The stock
    grid is a simple all-material block by default, so machining removes
    stock_grid - target_grid. PMI records linked to Step2Vox region IDs are
    converted into the two PMI channels used by the RL reward function.
    """
    npz_path = Path(npz_path)
    json_path = Path(json_path) if json_path else npz_path.with_suffix(".json")

    data = np.load(npz_path)
    target_grid = data["occupancy"].astype(np.uint8)
    region_grid = data["region_id_grid"].astype(np.int32)

    if stock_mode == "block":
        stock_grid = np.ones_like(target_grid, dtype=np.uint8)
    elif stock_mode == "target":
        stock_grid = target_grid.copy()
    else:
        raise ValueError("stock_mode must be 'block' or 'target'")

    pmi_grid = np.ones((*target_grid.shape, 2), dtype=np.float32)
    metadata: dict[str, Any] = {
        "source_npz": str(npz_path),
        "source_json": str(json_path) if json_path.exists() else None,
        "pitch": float(data["pitch"]) if "pitch" in data else None,
        "bounds": data["bounds"].tolist() if "bounds" in data else None,
        "transform": data["transform"].tolist() if "transform" in data else None,
        "stock_mode": stock_mode,
    }

    pmi_records = []
    if json_path.exists():
        sidecar = json.loads(json_path.read_text(encoding="utf-8"))
        pmi_records = sidecar.get("pmi_records", [])
        _write_pmi_from_records(
            pmi_grid,
            target_grid,
            region_grid,
            pmi_records,
            default_tolerance,
            default_finish,
            project_pmi_to_removed_voxels,
        )

    return {
        "stock_grid": stock_grid,
        "target_grid": target_grid,
        "pmi_grid": pmi_grid,
        "region_id_grid": region_grid,
        "pmi_records": pmi_records,
        "metadata": metadata,
        "feature_labels": _feature_labels_from_regions(region_grid, pmi_records),
    }


def _write_pmi_from_records(
    pmi_grid: np.ndarray,
    target_grid: np.ndarray,
    region_grid: np.ndarray,
    pmi_records: list[dict[str, Any]],
    default_tolerance: str,
    default_finish: str,
    project_to_removed_voxels: bool,
) -> None:
    for record in pmi_records:
        if not record.get("valid_association", False):
            continue
        tolerance, finish = _record_to_pmi_tokens(record, default_tolerance, default_finish)
        region_ids = [int(rid) for rid in record.get("linked_region_ids", [])]
        if not region_ids:
            continue

        region_mask = np.isin(region_grid, region_ids)
        cut_side_mask = _project_surface_pmi_to_cut_side(region_mask, target_grid)
        write_mask = cut_side_mask if project_to_removed_voxels else region_mask
        pmi_grid[write_mask, 0] = _normalise(tolerance, TOLERANCE_CLASSES)
        pmi_grid[write_mask, 1] = _normalise(finish, SURFACE_FINISH)


def _record_to_pmi_tokens(
    record: dict[str, Any], default_tolerance: str, default_finish: str
) -> tuple[str, str]:
    category = str(record.get("category", "")).lower()
    subtype = str(record.get("subtype", "")).lower()
    value = record.get("value")

    if category == "geometric_tolerance" or "tolerance" in subtype:
        if value is not None and float(value) <= 0.1:
            return "H6", "Ra0.8"
        if value is not None and float(value) <= 0.5:
            return "H9", "Ra3.2"
        return "H12", "Ra6.3"

    if "surface" in category or "roughness" in subtype or "finish" in subtype:
        if value is not None and float(value) <= 0.8:
            return default_tolerance, "Ra0.8"
        if value is not None and float(value) <= 3.2:
            return default_tolerance, "Ra3.2"
        return default_tolerance, "Ra6.3"

    return default_tolerance, default_finish


def _project_surface_pmi_to_cut_side(region_mask: np.ndarray, target_grid: np.ndarray) -> np.ndarray:
    cut_side = np.zeros_like(region_mask, dtype=bool)
    for axis in range(3):
        cut_side |= _shift(region_mask, 1, axis) & (target_grid == 0)
        cut_side |= _shift(region_mask, -1, axis) & (target_grid == 0)
    return cut_side


def _shift(mask: np.ndarray, amount: int, axis: int) -> np.ndarray:
    shifted = np.zeros_like(mask, dtype=bool)
    src = [slice(None)] * mask.ndim
    dst = [slice(None)] * mask.ndim
    if amount > 0:
        src[axis] = slice(0, -amount)
        dst[axis] = slice(amount, None)
    else:
        src[axis] = slice(-amount, None)
        dst[axis] = slice(0, amount)
    shifted[tuple(dst)] = mask[tuple(src)]
    return shifted


def _feature_labels_from_regions(
    region_grid: np.ndarray, pmi_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    labels = []
    for record in pmi_records:
        region_ids = [int(rid) for rid in record.get("linked_region_ids", [])]
        if not region_ids:
            continue
        labels.append(
            {
                "type": "step2vox_region",
                "region_ids": region_ids,
                "pmi": record,
                "surface_voxels": np.argwhere(np.isin(region_grid, region_ids)),
            }
        )
    return labels


def _normalise(token: str, vocab: dict[str, int]) -> float:
    return vocab[token] / max(vocab.values())


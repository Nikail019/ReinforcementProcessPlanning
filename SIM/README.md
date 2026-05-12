# Voxel-Based Machining RL Environment with PMI Embedding

This repository implements a Gymnasium environment for CNC process planning on
PMI-enriched voxel parts. The observation is a 3D voxel grid with current
material occupancy plus tolerance and surface-finish PMI channels. Rewards
encourage operation choices that satisfy the embedded PMI.

## Setup

```bash
python -m pip install -r requirements.txt
pytest
```

## Train

```bash
python -m training.train
```

The training script saves two PPO agents:

- `models/saved/ppo_tight`
- `models/saved/ppo_loose`

## Evaluate

```bash
python -m evaluation.evaluate
```

The evaluation regenerates identical geometry with different PMI annotations
and compares operation distributions.

## Use Step2Vox as the Precursor

Step2Vox converts `.step` files into:

- `<part>_voxel_semantic.npz`
- `<part>_voxel_semantic.json`

This project can load those files directly:

```python
from data.step2vox_loader import load_step2vox_part
from env.voxel_env import VoxelMachiningEnv

part = load_step2vox_part(
    "/Users/nikail/Step2Vox/Square_Hole_voxel_semantic.npz",
    "/Users/nikail/Step2Vox/Square_Hole_voxel_semantic.json",
)

env = VoxelMachiningEnv(
    part["stock_grid"],
    part["target_grid"],
    part["pmi_grid"],
)
```

The loader interprets Step2Vox `occupancy` as the finished target geometry and
creates a simple block stock around it. Voxel removal is therefore simulated as
removing `stock_grid - target_grid`.

Preview a Step2Vox part:

```bash
python preview_step2vox.py /Users/nikail/Step2Vox/Square_Hole_voxel_semantic.npz
```

This writes:

```text
previews/step2vox_target.png
```

PMI handling is intentionally pragmatic for now. Step2Vox stores PMI in the JSON
sidecar as records linked to face/region IDs. The loader maps geometric
tolerance records to the RL environment's coarse tolerance/finish classes and
projects those labels into adjacent removable voxels so the machining reward can
see them during cutting. If a STEP file has no usable tolerance/finish PMI, the
PMI channels default to `NONE`.

## Notes

`GRID_SIZE` defaults to 16 for fast development and tests. Increase it to 32 in
`config.py` for larger experiments.

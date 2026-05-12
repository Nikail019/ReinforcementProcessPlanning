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

## Notes

`GRID_SIZE` defaults to 16 for fast development and tests. Increase it to 32 in
`config.py` for larger experiments.


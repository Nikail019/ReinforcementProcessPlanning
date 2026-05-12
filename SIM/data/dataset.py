from torch.utils.data import Dataset

from data.generator import PartGenerator


class VoxelPartDataset(Dataset):
    def __init__(self, size: int = 1024, grid_size: int = 16, seed: int | None = None):
        self.size = size
        self.generator = PartGenerator(grid_size=grid_size, seed=seed)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.generator.generate_multi_feature_part(seed=idx)


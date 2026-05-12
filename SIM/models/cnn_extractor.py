import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class VoxelCNNExtractor(BaseFeaturesExtractor):
    """
    3D CNN feature extractor for channels-last voxel observations.
    """

    def __init__(self, observation_space: gym.Space, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[-1]
        self.cnn = nn.Sequential(
            nn.Conv3d(n_input_channels, 32, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv3d(32, 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.as_tensor(observation_space.sample()[None]).float()
            n_flatten = self.cnn(self._channels_first(sample)).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(self._channels_first(observations.float())))

    @staticmethod
    def _channels_first(observations: torch.Tensor) -> torch.Tensor:
        return observations.permute(0, 4, 1, 2, 3).contiguous()


import torch.nn as nn
import torch.nn.functional as F

# Neural Network Module used for the experiments
class FederatedNetModule(nn.Module):
    """
    Simple CNN used by each federated client.

    Architecture:
    Conv -> Pool -> Conv -> Pool -> FC -> FC
    """

    def __init__(self):
        super(FederatedNetModule, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channel=1,
            out_channels=20,
            kernel_size=5
        )

        self.conv2 = nn.Conv2d(
            in_channels=20,
            out_channels=50,
            kernel_size=5
        )

        self.fc1 = nn.Linear(
            in_features=4*4*50,
            out_features=500
        )

        self.fc2 = nn.Linear(
            in_features=500,
            out_features=10
        )

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 800) # 4 * 4 * 50
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
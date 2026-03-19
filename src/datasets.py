from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from dataclasses import dataclass

@dataclass
class Datasets:
    train: datasets.MNIST
    test: datasets.MIST
    test_loader: DataLoader

    def new():
        transform = transforms.Compose([
            transforms.ToTensor()
        ])

        train_dataset = datasets.MNIST(
            "./data",
            train=True,
            download=True,
            transform=transform
        )

        test_dataset = datasets.MNIST(
            "./data",
            train=False,
            transform=transform
        )

        # Test loader used for representation extraction
        test_loader = DataLoader(
            test_dataset,
            batch_size=256,
            shuffle=False
        )

        return Datasets(
            train=train_dataset,
            test=test_dataset,
            test_loader=test_loader
        )
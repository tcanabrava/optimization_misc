from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from dataclasses import dataclass
from .cli_arguments import Dataset


def get_dataset_from_args(dt: Dataset, transform: transforms.Compose, train: bool = True):
    if dt == Dataset.MNIST:
        return datasets.MNIST("./data", train=train, download=True, transform=transform)
    elif dt == Dataset.FashionMNIST:
        return datasets.FashionMNIST(
            "./data", train=train, download=True, transform=transform
        )
    elif dt == Dataset.USPS:
        return datasets.USPS("./data", train=train, download=True, transform=transform)
    elif dt == Dataset.CIFAR10:
        return datasets.CIFAR10(
            "./data", train=train, download=True, transform=transform
        )


@dataclass
class Datasets:
    train: datasets.MNIST
    test: datasets.MNIST
    test_loader: DataLoader

    @staticmethod
    def new(dt: Dataset):
        transform = transforms.Compose([transforms.ToTensor()])

        train_dataset = get_dataset_from_args(dt, transform)

        test_dataset = get_dataset_from_args(dt, transform, train=False)

        # Test loader used for representation extraction
        test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

        return Datasets(train=train_dataset, test=test_dataset, test_loader=test_loader)

#!/usr/bin/env -S uv run python3

from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor, transforms
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    logger.info("Starting the download of the models")
    trainset = datasets.FashionMNIST(
        root="./data/mnist", train=True, download=True, transform=ToTensor()
    )

    logger.info("Trainset downloaded, downloading Test set")
    testset = datasets.FashionMNIST(
        root="data/mnist", train=False, download=True, transform=ToTensor()
    )
    logger.info("Finished downloading models")


if __name__ == "__main__":
    main()

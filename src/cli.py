from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor, transforms

from .log import logger

import typer

app = typer.Typer()


@app.command(help="Run the sequential simulation")
def sequential():
    pass


@app.command(help="Run the simple batched simulation")
def simple_batch_simulation():
    pass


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

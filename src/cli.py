from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor, transforms

from .log import logger

from .server import LinearServer, ClassicFederatedServer, GroupFederatedServer
from .client import Client
import random

import typer
from typing import List

app = typer.Typer()


def create_clients(num: int) -> List[Client]:
    clients = []
    for i in range(0, num):
        clients.append(Client(i))
    return clients


@app.command(help="Run the sequential simulation")
def sequential(client_count: int = 600, turns: int = 10, client_turns: int = 0):
    if client_turns != 0:
        logger.info("Client turns send to sequential simulation, ignoring.")

    server = LinearServer()
    clients = create_clients(client_count)
    server.connectToClients(clients)

    for _ in range(0, turns):
        server.run_learning_algorithm(client_turns)
        server.update_clients()


@app.command(help="Run the classic federated simulation")
def classic_federated_simulation(
    client_count: int = 600, turns: int = 10, client_turns: int = 0
):
    server = ClassicFederatedServer()
    clients = create_clients(client_count)
    server.connectToClients(clients)

    for turn in range(0, turns):
        server.update_clients()

        # the code below should be sequential in reality.
        rand_client_idxs = random.sample(
            range(0, len(clients)),  # maximum range of the random numbers.
            random.randint(0, len(clients)),  # maximum number of values to fetch.
        )

        for idx in rand_client_idxs:
            clients[idx].train_local_dataset(client_turns)

        # the code below should also be sequential in reality.
        server.update_data()


@app.command(help="Run the group federated simulation")
def group_federated_simulation(
    client_count: int = 600, turns: int = 10, client_turns: int = 0
):
    server = GroupFederatedServer()
    clients = create_clients(client_count)
    server.connectToClients(clients)

    for turn in range(0, turns):
        server.update_clients()

        # the code below should be sequential in reality.
        rand_client_idxs = random.sample(
            range(0, len(clients)),  # maximum range of the random numbers.
            random.randint(0, len(clients)),  # maximum number of values to fetch.
        )

        for idx in rand_client_idxs:
            # TODO: Find the group of this client here.
            clients[idx].train_local_dataset(client_turns)

        # the code below should also be sequential in reality.
        server.update_data()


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

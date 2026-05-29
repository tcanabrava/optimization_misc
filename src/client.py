import copy

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, random_split, Subset
from typing import List

from .learningmodel import FederatedNetModule
from .datasets import Datasets
from .cli_arguments import Arguments


class Client:
    def __init__(self, loader: DataLoader, dataset: Subset, device: torch.device):
        self.loader = loader
        self.dataset = dataset
        self.device = device

        self._model: FederatedNetModule|None = None
        self._trained_model: FederatedNetModule|None = None

    @staticmethod
    def list_from_arguments(
        device: torch.device, datasets: Datasets, args: Arguments
    ) -> List[Client]:

        if args.non_iid:
            # Non-IID: sort data by digit label, give each client mostly certain digits
            labels = torch.tensor([datasets.train[i][1] for i in range(len(datasets.train))])
            sorted_indices = torch.argsort(labels)
            chunk_size = len(sorted_indices) // args.num_clients
            client_datasets = [
                Subset(datasets.train, sorted_indices[i * chunk_size:(i + 1) * chunk_size].tolist())
                for i in range(args.num_clients)
            ]
        else:
            # IID: random split with fixed seed for reproducibility
            generator = torch.Generator().manual_seed(args.seed)
            client_data_size = len(datasets.train) // args.num_clients
            client_datasets = random_split(
                datasets.train,
                [client_data_size] * args.num_clients,
                generator=generator,
            )

        client_loaders = [
            DataLoader(dataset, batch_size=64, shuffle=True)
            for dataset in client_datasets
        ]

        clients = [
            Client(loader=loader, dataset=dataset, device=device)
            for dataset, loader in zip(client_datasets, client_loaders)
        ]

        return clients

    def set_model(self, model: FederatedNetModule):
        print("Setting the model on local client")
        self._model = copy.deepcopy(model)

    def model(self) -> FederatedNetModule:
        return self._model

    def trained_model(self) -> FederatedNetModule:
        return self._trained_model

    def train(self, params: Arguments) -> None:
        print("Training local client")
        self._model.train()

        # USe a Stochastic Gradient Descent as optimization algorithm.
        optimizer = torch.optim.SGD(self._model.parameters(), lr=params.learning_rate)

        for _ in range(params.epochs):
            for x, y in self.loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                output = self._model(x)
                loss = F.cross_entropy(output, y)
                loss.backward()
                optimizer.step()

        state_dict = self._model.state_dict()
        self._trained_model = FederatedNetModule().to(self.device)
        self._trained_model.load_state_dict(state_dict)

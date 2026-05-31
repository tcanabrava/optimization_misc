from .learningmodel import FederatedNetModule
from .client import Client

import torch
import torch.nn.functional as F
from torchvision import datasets

from typing import List


def federated_average(global_model: FederatedNetModule, clients: List[Client]):
    print("Calculating federated average on the collection of clients")
    global_dict = global_model.state_dict()
    client_state_dicts = []
    for client in clients:
        model = client.model()
        state_dict = model.state_dict()
        client_state_dicts.append(state_dict)

    for key in global_dict:
        global_dict[key] = torch.stack(
            [client_state_dicts[i][key].float() for i in range(len(client_state_dicts))]
        ).mean(0)

    global_model.load_state_dict(global_dict)
    return global_model


def extract_features(
    model: FederatedNetModule, dataloader: datasets.MNIST, device: torch.device
) -> torch.Tensor:
    model.eval()
    features = []
    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            x = F.relu(model.conv1(x))
            x = F.max_pool2d(x, 2)
            x = F.relu(model.conv2(x))
            x = F.max_pool2d(x, 2)
            x = x.view(-1, 4 * 4 * 50)

            # Representation layer
            x = F.relu(model.fc1(x))

            features.append(x.cpu())
    return torch.cat(features, dim=0)


def compute_accuracy(
    model: FederatedNetModule, dataloader, device: torch.device
) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=-1)
            correct += (pred == y).sum().item()
            total += len(y)
    return correct / total


def extract_representations(
    clients: List[Client], test_loader: datasets.MNIST, device: torch.device
) -> List[torch.Tensor]:
    
    print("Extracting the tensor representation")
    representations = []
    for client in clients:
        rep = extract_features(client.model(), test_loader, device)
        representations.append(rep)
    return representations

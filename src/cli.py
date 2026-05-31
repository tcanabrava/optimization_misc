from .cli_arguments import Arguments, Approach, Dataset
from .client import Client
from .datasets import Datasets
from .learningmodel import FederatedNetModule
from .metrics import (
    CKA,
    PredictionDisagreement,
    SimilarityMetrics,
    JensenShannonDivergence,
)
from .utils import federated_average, extract_representations, extract_features, compute_accuracy
from . import graphics

from torch.utils.data import DataLoader
from pathlib import Path
import typer
from typing import Dict, List

import torch

app = typer.Typer()

# the only global, command line parameters:
params: Arguments | None


@app.callback()
def fetch_arguments(
    num_clients: int = typer.Option(
        default=5, help="The number of clients for the simulation"
    ),
    learning_rate: float = typer.Option(
        default=0.01, help="The learning rate for the simulation"
    ),
    epochs: int = typer.Option(
        default=5, help="The number of epochs for the simulation"
    ),
    communication_rounds: int = typer.Option(
        default=10, help="How many times the clients talk to the server"
    ),
    dataset_type: Dataset = typer.Option(
        help="The possible dataset", default=Dataset.MNIST
    ),
    approach: List[Approach] = typer.Option(default=[], help="The algorithm to test"),
    output_folder: Path = typer.Option(help="Output folder for the images"),
    num_runs: int = typer.Option(default=10, help="How many independent runs to average"),
    seed: int = typer.Option(default=42, help="Random seed for data splitting"),
    non_iid: bool = typer.Option(default=False, help="Use non-IID data distribution"),
):
    global params
    params = Arguments(
        num_clients=num_clients,
        learning_rate=learning_rate,
        epochs=epochs,
        communication_rounds=communication_rounds,
        num_runs=num_runs,
        dataset=dataset_type,
        approach=approach,
        output_folder=output_folder,
        seed=seed,
        non_iid=non_iid,
    )
    output_folder.mkdir(exist_ok=True)


def filter_classifiers(classifier_list: List[SimilarityMetrics], args: Arguments):
    if len(args.approach) == 0:
        return classifier_list

    filtered: List[SimilarityMetrics] = []
    for x in classifier_list:
        if x.name() in [x.value for x in args.approach]:
            filtered.append(x)

    return filtered


@app.command()
def run_experiment():
    global params

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets: Datasets = Datasets.new(params.dataset)

    all_runs_data: Dict[str, List[List[torch.Tensor]]] = {}
    all_accuracy_runs: List[Dict[str, List[float]]] = []

    for run_idx in range(params.num_runs):
        print(f"\n{'#'*60}")
        print(f"Run {run_idx + 1}/{params.num_runs}")
        print(f"{'#'*60}")

        fed_global_model = FederatedNetModule().to(device)
        non_fed_global_model = FederatedNetModule().to(device)
        non_fed_client = Client(
            loader=DataLoader(
                dataset=datasets.train, batch_size=64 * params.num_clients, shuffle=True
            ),
            device=device,
            dataset=datasets,
        )
        non_fed_client.set_model(non_fed_global_model)

        classifiers = filter_classifiers(
            [PredictionDisagreement(), JensenShannonDivergence(), CKA()],
            params,
        )

        clients: List[Client] = Client.list_from_arguments(device, datasets, params)
        run_accuracy: Dict[str, List[float]] = {"clients": [], "global_fed": [], "non_fed": []}

        for round in range(params.communication_rounds):
            print(f"\n{'='*60}")
            print(f"Run {run_idx + 1}/{params.num_runs}  Round {round + 1}/{params.communication_rounds}")
            print(f"{'='*60}")

            non_fed_client.set_model(non_fed_global_model)
            for _ in range(params.num_clients):
                non_fed_client.train(params)

            for client in clients:
                client.set_model(fed_global_model)
                client.train(params)

            fed_global_model = federated_average(fed_global_model, clients)

            fed_representations = extract_representations(clients, datasets.test_loader, device)
            global_fed_rep = extract_features(fed_global_model, datasets.test_loader, device)
            non_fed_representation = extract_representations([non_fed_client], datasets.test_loader, device)

            for classifier in classifiers:
                print(f"\n{'─'*60}")
                print(f"{classifier.name()}")
                print(f"{'─'*60}")

                classifier.run(fed_representations)

                classifier.log_divergence_from_reference(
                    fed_representations, global_fed_rep, "federated global"
                )

                classifier.log_divergence_from_reference(
                    [global_fed_rep], non_fed_representation[0], "non-federated"
                )

                print(f"\n[Geometric similarity — Clients vs non-federated model]")
                classifier.loss_and_accuracy(
                    fed_representations, non_fed_representation[0], "non-federated model"
                )

                classifier.plot_heatmap(params.output_folder, run_idx, round)

            client_accs = [compute_accuracy(c.model(), datasets.test_loader, device) for c in clients]
            global_fed_acc = compute_accuracy(fed_global_model, datasets.test_loader, device)
            non_fed_acc = compute_accuracy(non_fed_client.model(), datasets.test_loader, device)

            print(f"\n[Accuracy]")
            for i, acc in enumerate(client_accs):
                print(f"  Client {i:>2}: {acc:.4f} ({acc * 100:.2f}%)")
            print(f"  Global federated: {global_fed_acc:.4f} ({global_fed_acc * 100:.2f}%)")
            print(f"  Non-federated:    {non_fed_acc:.4f} ({non_fed_acc * 100:.2f}%)")

            run_accuracy["clients"].append(sum(client_accs) / len(client_accs))
            run_accuracy["global_fed"].append(global_fed_acc)
            run_accuracy["non_fed"].append(non_fed_acc)

        all_accuracy_runs.append(run_accuracy)

        for classifier in classifiers:
            name = classifier.name()
            if name not in all_runs_data:
                all_runs_data[name] = []
            all_runs_data[name].append(list(classifier.rounds))

    for classifier in filter_classifiers(
        [PredictionDisagreement(), JensenShannonDivergence(), CKA()], params
    ):
        classifier.plot_similarity_evolution(
            output_folder=params.output_folder,
            all_runs=all_runs_data[classifier.name()],
            communication_rounds=params.communication_rounds,
        )

    graphics.plot_accuracy_evolution(
        output_folder=params.output_folder,
        all_runs=all_accuracy_runs,
        rounds=params.communication_rounds,
        title="Accuracy Across FL Rounds",
    )

    print("Finished")

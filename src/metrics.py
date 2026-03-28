import torch

from typing import List

from src import graphics


class SimilarityMetrics:
    def __init__(self):
        self.rounds: List[torch.Tensor] = []

    def run(self, representations: List[torch.Tensor]):
        pass


class CKA(SimilarityMetrics):
    def __init__(self):
        super().__init__()

    """
    Compute Linear CKA similarity between
    two representation matrices.

    X shape: [samples, features]
    Y shape: [samples, features]
    """

    @staticmethod
    def _linear_CKA(X: torch.Tensor, Y: torch.Tensor):
        X = X - X.mean(dim=0, keepdim=True)
        Y = Y - Y.mean(dim=0, keepdim=True)

        hsic = torch.norm(X.T @ Y, p="fro") ** 2
        norm_x = torch.norm(X.T @ X, p="fro")
        norm_y = torch.norm(Y.T @ Y, p="fro")

        return hsic / (norm_x * norm_y)

    def name():
        return "CKA Similarity"

    def run(self, representations: List[torch.Tensor]):
        print("Running similarity Experiment")
        num_models = len(representations)
        cka_matrix = torch.zeros(num_models, num_models)

        for i in range(num_models):
            for j in range(num_models):
                cka_matrix[i, j] = CKA._linear_CKA(
                    representations[i], representations[j]
                )
        self.rounds.append(cka_matrix)

    def plot_heatmap(self, output_folder: str):
        graphics.plot_heatmap(
            output_folder=output_folder,
            tensor=self.rounds[-1],
            x_label="Client",
            y_label="Client",
            title=f"{self.name()} - Round {round + 1}",
        )

    def plot_similarity_evolution(self, output_folder: str, communication_rounds: int):
        graphics.plot_similarity_evolution(
            output_folder=output_folder,
            tensors=self.rounds,
            rounds=communication_rounds,
            x_label="Communication Round",
            y_label="Average Client CKA Similarity",
            title="Client Representation Similarity Across FL Rounds",
        )

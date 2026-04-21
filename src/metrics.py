import torch

from typing import List
import torch.nn.functional as F
from src import graphics


class SimilarityMetrics:
    def __init__(self):
        self.rounds: List[torch.Tensor] = []

    # Run one pass of the experiment for this metric
    def run(self, representations: List[torch.Tensor]):
        pass

    # Returns the name of this metric
    def name(self):
        pass

    def plot_heatmap(self, output_folder: str, round: int):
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
            y_label=f"Average Client {self.name()}",
            title=f"{self.name()} Across FL Rounds",
        )


class CKA(SimilarityMetrics):
    """
    Compute Linear CKA similarity between
    two representation matrices.

    X shape: [samples, features]
    Y shape: [samples, features]
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def _linear_CKA(X: torch.Tensor, Y: torch.Tensor):
        X = X - X.mean(dim=0, keepdim=True)
        Y = Y - Y.mean(dim=0, keepdim=True)

        hsic = torch.norm(X.T @ Y, p="fro") ** 2
        norm_x = torch.norm(X.T @ X, p="fro")
        norm_y = torch.norm(Y.T @ Y, p="fro")

        return hsic / (norm_x * norm_y)

    def name(self):
        return "CKA"

    def run(self, representations: List[torch.Tensor]):
        print("Running similarity Experiment")
        num_models = len(representations)
        cka_matrix = torch.zeros(num_models, num_models)

        for i in range(num_models):
            # the diagonal of the matrix is always 1.0 because
            # we are comparing with two sets of representations.
            # when a value is compared with itself, then, it's 1.0
            cka_matrix[i, i] = 1.0

            # And we only need to compute the upper triangle of the matrix
            # and copy the result to the opposite triangle.
            for j in range(i + 1, num_models):
                val = CKA._linear_CKA(representations[i], representations[j])
                cka_matrix[i, j] = val
                cka_matrix[j, i] = val

        self.rounds.append(cka_matrix)


class PredictionDisagreement(SimilarityMetrics):
    def __init__(self):
        super().__init__()

    def name(self):
        return "PredictionDisagreement"

    @staticmethod
    def _compute_disagreement(preds_a: torch.Tensor, preds_b: torch.Tensor):
        """
        Computes the fraction of samples where predictions differ.
        Input shapes: [samples] or [samples, classes] (if logits)
        """
        # Convert logits to class indices if necessary
        if preds_a.ndim > 1:
            preds_a = preds_a.argmax(dim=-1)
        if preds_b.ndim > 1:
            preds_b = preds_b.argmax(dim=-1)

        # Agreement is the mean of matches; Disagreement is 1 - Agreement
        agreement = (preds_a == preds_b).float().mean()
        return 1.0 - agreement

    def run(self, representations: List[torch.Tensor]):
        print("Running Prediction Disagreement Experiment")
        num_models = len(representations)
        dis_matrix = torch.zeros(num_models, num_models)

        for i in range(num_models):
            # Diagonal is 0.0 (a model never disagrees with itself)
            for j in range(i + 1, num_models):
                val = self._compute_disagreement(representations[i], representations[j])
                dis_matrix[i, j] = val
                dis_matrix[j, i] = val

        self.rounds.append(dis_matrix)


# Implemented based on https://infomeasure.readthedocs.io/en/0.5.0/guide/JSD/
class JensenShannonDivergence(SimilarityMetrics):
    def __init__(self):
        self.rounds: List[torch.Tensor] = []

    def name(self):
        return "JensenShannonDivergence"

    def run(self, representations: List[torch.Tensor]):
        num_models = len(representations)
        dis_matrix = torch.zeros(num_models, num_models)
        probs = [F.softmax(r, dim=-1) for r in representations]

        for i in range(num_models):
            for j in range(num_models):
                p, q = probs[i], probs[j]
                m = 0.5 * (p + q)

                # Calculate JSD
                kl_pm = F.kl_div(m.log(), p, reduction="batchmean")
                kl_qm = F.kl_div(m.log(), q, reduction="batchmean")
                jsd = 0.5 * (kl_pm + kl_qm)

                dis_matrix[i, j] = jsd

        self.rounds.append(dis_matrix)

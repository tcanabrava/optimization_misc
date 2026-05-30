import torch

from typing import List
import torch.nn.functional as F
from src import graphics


class SimilarityMetrics:
    def __init__(self):
        self.rounds: List[torch.Tensor] = []

    def run(self, representations: List[torch.Tensor]):
        pass

    def name(self):
        pass

    def log_divergence_from_reference(
        self,
        client_representations: List[torch.Tensor],
        reference: torch.Tensor,
        reference_label: str = "reference",
    ):
        pass

    def loss_and_accuracy(
        self,
        predictions: List[torch.Tensor],
        global_model: torch.Tensor,
        reference_label: str = "global",
    ):
        """
        Compare client representations against a global reference.

        If `global_model` is a 1D tensor, it is treated as labels.
        If `global_model` is a 2D tensor, it is treated as a reference representation.
        """
        if global_model.ndim == 1:
            for i, logits in enumerate(predictions):
                loss = F.cross_entropy(logits, global_model)
                pred_classes = logits.argmax(dim=-1)
                accuracy = (pred_classes == global_model).float().mean()

                num_classes = logits.shape[-1]
                print(f"\n--- Client {i} vs {reference_label} ---")
                print(f"  Loss:             {loss:.4f}")
                print(f"  Overall Accuracy: {accuracy:.4f} ({accuracy.item()*100:.2f}%)")

                print("  Per-Class Accuracy:")
                for class_idx in range(num_classes):
                    class_mask = (global_model == class_idx)
                    if class_mask.sum() <= 0:
                        continue
                    class_acc = (pred_classes[class_mask] == global_model[class_mask]).float().mean()
                    print(f"    Class {class_idx}: {class_acc:.4f} ({class_acc.item()*100:.2f}%)")

        elif global_model.ndim == 2:
            for i, representation in enumerate(predictions):
                if representation.shape != global_model.shape:
                    raise RuntimeError(
                        f"Representation shape mismatch: client {representation.shape} "
                        f"vs {reference_label} {global_model.shape}"
                    )
                mse = F.mse_loss(representation, global_model)
                cosine = F.cosine_similarity(representation, global_model, dim=1).mean()

                print(f"\n--- Client {i} vs {reference_label} ---")
                print(f"  Representation MSE:        {mse:.4f}")
                print(f"  Avg cosine similarity:     {cosine:.4f}")

        else:
            raise ValueError(
                "global_model must be either label targets (1D) or a reference representation (2D)."
            )

    def plot_heatmap(self, output_folder: str, run: int, round: int):
        graphics.plot_heatmap(
            output_folder=output_folder,
            tensor=self.rounds[-1],
            x_label="Client",
            y_label="Client",
            title=f"{self.name()} - Run {run + 1} Round {round + 1}",
        )

    def plot_similarity_evolution(
        self,
        output_folder: str,
        all_runs: List[List[torch.Tensor]],
        communication_rounds: int,
    ):
        graphics.plot_similarity_evolution(
            output_folder=output_folder,
            all_runs=all_runs,
            rounds=communication_rounds,
            x_label="Communication Round",
            y_label=f"Average Client {self.name()}",
            title=f"{self.name()} Across FL Rounds",
        )


class PredictionDisagreement(SimilarityMetrics):
    def __init__(self):
        super().__init__()

    def name(self):
        return "PredictionDisagreement"

    @staticmethod
    def _compute_disagreement(preds_a: torch.Tensor, preds_b: torch.Tensor) -> torch.Tensor:
        """Fraction of samples where argmax predictions differ."""
        if preds_a.ndim > 1:
            preds_a = preds_a.argmax(dim=-1)
        if preds_b.ndim > 1:
            preds_b = preds_b.argmax(dim=-1)
        agreement = (preds_a == preds_b).float().mean()
        return 1.0 - agreement

    def run(self, representations: List[torch.Tensor]):
        print("\n[PredictionDisagreement — Client Pairwise]")
        num_models = len(representations)
        dis_matrix = torch.zeros(num_models, num_models)

        for i in range(num_models):
            for j in range(i + 1, num_models):
                val = self._compute_disagreement(representations[i], representations[j])
                dis_matrix[i, j] = val
                dis_matrix[j, i] = val

        self.rounds.append(dis_matrix)

        header = "        " + "  ".join(f"  C{j}" for j in range(num_models))
        print(f"  {header}")
        for i in range(num_models):
            row = "  ".join(f"{dis_matrix[i, j].item():6.4f}" for j in range(num_models))
            print(f"  C{i}  [ {row} ]")

        off_diag = dis_matrix[~torch.eye(num_models, dtype=bool)]
        print(f"  Mean pairwise disagreement: {off_diag.mean():.4f}  |  Max: {off_diag.max():.4f}")

    def log_divergence_from_reference(
        self,
        client_representations: List[torch.Tensor],
        reference: torch.Tensor,
        reference_label: str = "reference",
    ):
        print(f"\n[PredictionDisagreement — Clients vs {reference_label}]")
        vals = []
        for i, rep in enumerate(client_representations):
            val = self._compute_disagreement(rep, reference).item()
            vals.append(val)
            print(f"  Client {i:>2}  disagreement: {val:.4f}  ({val * 100:.2f}%)")
        if len(vals) > 1:
            print(f"  Average disagreement vs {reference_label}: {sum(vals) / len(vals):.4f}")


# Implemented based on https://infomeasure.readthedocs.io/en/0.5.0/guide/JSD/
class JensenShannonDivergence(SimilarityMetrics):
    def __init__(self):
        self.rounds: List[torch.Tensor] = []

    def name(self):
        return "JensenShannonDivergence"

    @staticmethod
    def _compute_jsd(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        m = 0.5 * (p + q)
        kl_pm = F.kl_div(m.log(), p, reduction="batchmean")
        kl_qm = F.kl_div(m.log(), q, reduction="batchmean")
        return 0.5 * (kl_pm + kl_qm)

    def run(self, representations: List[torch.Tensor]):
        print("\n[JensenShannonDivergence — Client Pairwise]")
        num_models = len(representations)
        dis_matrix = torch.zeros(num_models, num_models)
        probs = [F.softmax(r, dim=-1) for r in representations]

        for i in range(num_models):
            for j in range(num_models):
                dis_matrix[i, j] = self._compute_jsd(probs[i], probs[j])

        self.rounds.append(dis_matrix)

        header = "        " + "  ".join(f"  C{j}" for j in range(num_models))
        print(f"  {header}")
        for i in range(num_models):
            row = "  ".join(f"{dis_matrix[i, j].item():6.4f}" for j in range(num_models))
            print(f"  C{i}  [ {row} ]")

        off_diag = dis_matrix[~torch.eye(num_models, dtype=bool)]
        print(f"  Mean pairwise JSD: {off_diag.mean():.6f}  |  Max: {off_diag.max():.6f}")

    def log_divergence_from_reference(
        self,
        client_representations: List[torch.Tensor],
        reference: torch.Tensor,
        reference_label: str = "reference",
    ):
        print(f"\n[JensenShannonDivergence — Clients vs {reference_label}]")
        ref_prob = F.softmax(reference, dim=-1)
        vals = []
        for i, rep in enumerate(client_representations):
            p = F.softmax(rep, dim=-1)
            jsd = self._compute_jsd(p, ref_prob).item()
            vals.append(jsd)
            print(f"  Client {i:>2}  JSD: {jsd:.6f}")
        if len(vals) > 1:
            print(f"  Average JSD vs {reference_label}: {sum(vals) / len(vals):.6f}")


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
        print("\n[CKA — Client Pairwise]")
        num_models = len(representations)
        cka_matrix = torch.zeros(num_models, num_models)

        for i in range(num_models):
            cka_matrix[i, i] = 1.0
            for j in range(i + 1, num_models):
                val = CKA._linear_CKA(representations[i], representations[j])
                cka_matrix[i, j] = val
                cka_matrix[j, i] = val

        self.rounds.append(cka_matrix)

        header = "        " + "  ".join(f"  C{j}" for j in range(num_models))
        print(f"  {header}")
        for i in range(num_models):
            row = "  ".join(f"{cka_matrix[i, j].item():6.4f}" for j in range(num_models))
            print(f"  C{i}  [ {row} ]")

        off_diag = cka_matrix[~torch.eye(num_models, dtype=bool)]
        print(f"  Mean pairwise CKA: {off_diag.mean():.4f}  |  Min: {off_diag.min():.4f}")

    def log_divergence_from_reference(
        self,
        client_representations: List[torch.Tensor],
        reference: torch.Tensor,
        reference_label: str = "reference",
    ):
        print(f"\n[CKA — Clients vs {reference_label}]")
        vals = []
        for i, rep in enumerate(client_representations):
            val = CKA._linear_CKA(rep, reference).item()
            vals.append(val)
            print(f"  Client {i:>2}  CKA: {val:.4f}")
        if len(vals) > 1:
            print(f"  Average CKA vs {reference_label}: {sum(vals) / len(vals):.4f}")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from pathlib import Path
from typing import List


def plot_heatmap(
    output_folder: Path, tensor: torch.Tensor, x_label: str, y_label: str, title: str
):

    print("Plotting heatmap")
    plt.figure(figsize=(6, 5))
    sns.heatmap(tensor.numpy(), annot=True, cmap="viridis", vmin=0, vmax=1)

    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.savefig(f"{str(output_folder)}/{title}.png")
    plt.close()


def plot_accuracy_evolution(
    output_folder: Path,
    all_runs: List[dict],
    rounds: int,
    title: str,
):
    print("Plotting Accuracy Evolution")
    x = list(range(1, rounds + 1))

    def stats(key):
        data = np.array([[run[key][r] for r in range(rounds)] for run in all_runs])
        return data.mean(axis=0), data.min(axis=0), data.max(axis=0)

    clients_mean, clients_min, clients_max = stats("clients")
    global_mean, global_min, global_max = stats("global_fed")
    non_fed_mean, non_fed_min, non_fed_max = stats("non_fed")

    plt.figure(figsize=(8, 5))

    plt.plot(x, clients_mean, marker="o", label="Clients (avg)", color="steelblue")
    plt.fill_between(x, clients_min, clients_max, alpha=0.2, color="steelblue")

    plt.plot(x, global_mean, marker="s", label="Global federated", color="darkorange")
    plt.fill_between(x, global_min, global_max, alpha=0.2, color="darkorange")

    plt.plot(x, non_fed_mean, marker="^", label="Non-federated", color="green")
    plt.fill_between(x, non_fed_min, non_fed_max, alpha=0.2, color="green")

    plt.xlabel("Communication Round")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{str(output_folder)}/{title}.png")
    plt.close()


def plot_similarity_evolution(
    output_folder: Path,
    all_runs: List[List[torch.Tensor]],
    rounds: int,
    x_label: str,
    y_label: str,
    title: str,
):
    print("Plotting Evolution")

    per_run_avgs = []
    for run in all_runs:
        run_avgs = []
        for mat in run:
            n = mat.shape[0]
            vals = [mat[i, j].item() for i in range(n) for j in range(i + 1, n)]
            run_avgs.append(np.mean(vals))
        per_run_avgs.append(run_avgs)

    data = np.array(per_run_avgs)  # shape: [num_runs, rounds]
    mean_vals = data.mean(axis=0)
    min_vals = data.min(axis=0)
    max_vals = data.max(axis=0)

    x = list(range(1, rounds + 1))
    plt.figure(figsize=(7, 5))
    plt.plot(x, mean_vals, marker="o", label="Mean")
    plt.fill_between(x, min_vals, max_vals, alpha=0.3, label="Min/Max range")
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{str(output_folder)}/{title}.png")
    plt.close()

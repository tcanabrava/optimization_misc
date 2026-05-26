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

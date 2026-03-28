import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from pathlib import Path
from typing import List

def plot_heatmap(
        output_folder: Path,
        tensor: torch.Tensor,
        x_label: str,
        y_label: str,
        title: str):

    print("Plotting heatmap")
    plt.figure(figsize=(6,5))
    sns.heatmap(
        tensor.numpy(),
        annot=True,
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.savefig(f"{str(output_folder)}/{title}.png")

def plot_similarity_evolution(
    output_folder: Path,
    tensors: List[torch.Tensor],
    rounds: int, 
    x_label: str,
    y_label: str,
    title: str):

    print("Plotting Evolution")
    avg_similarity = []

    for mat in tensors:
        n = mat.shape[0]
        vals = []

        for i in range(n):
            for j in range(i+1, n):
                vals.append(mat[i, j].item())

        avg_similarity.append(np.mean(vals))

    plt.figure(figsize=(7,5))
    plt.plot(
        range(1, rounds+1),
        avg_similarity,
        marker="o"
    )

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True)
    plt.savefig(f"{str(output_folder)}/{title}.png")
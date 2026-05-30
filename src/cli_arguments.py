from enum import Enum
from dataclasses import dataclass
from typing import List
from pathlib import Path


class Approach(str, Enum):
    CKA = "CKA"
    pred_disagreement = "PredictionDisagreement"
    jensen_shannon = "JensenShannonDivergence"


class Dataset(str, Enum):
    MNIST = "MNIST"
    FashionMNIST = "FashionMNST"
    USPS = "USPS"
    CIFAR10 = "CIFAR10"


@dataclass
class Arguments:
    num_clients: int
    extraction_batch_size: int
    client_batch_size: int
    learning_rate: float
    epochs: int
    communication_rounds: int
    num_runs: int
    dataset: Dataset
    approach: List[Approach]
    output_folder: Path
    seed: int = 42
    non_iid: bool = False

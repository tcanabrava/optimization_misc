from enum import Enum
from dataclasses import dataclass
from typing import List
from pathlib import Path


class Approach(str, Enum):
    cka = "cka"
    coiso = "coiso"


@dataclass
class Arguments:
    num_clients: int
    extraction_batch_size: int
    client_batch_size: int
    learning_rate: float
    epochs: int
    communication_rounds: int
    approach: List[Approach]
    output_folder: Path

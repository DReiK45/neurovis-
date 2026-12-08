"""nn-lab: нейросеть с нуля на numpy (без PyTorch)."""
from .nn import MLP, Dense, ReLU, SoftmaxCrossEntropy, SGD, Adam
from .data import load_digits_data, split_data

__all__ = [
    "MLP", "Dense", "ReLU", "SoftmaxCrossEntropy", "SGD", "Adam",
    "load_digits_data", "split_data",
]
__version__ = "1.0.0"

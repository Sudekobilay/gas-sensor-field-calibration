"""Single-layer unidirectional GRU regression model for six-hour windows."""

from torch import nn

from ..training.trainers import TorchTrainer
from .recurrent import RecurrentRegressor


class GRURegressor(RecurrentRegressor):
    """Predict one target from the final output of a 6-by-6 input window."""

    model_name = "GRU"
    recurrent_layer = nn.GRU

    def __init__(self, trainer: TorchTrainer) -> None:
        super().__init__(trainer)

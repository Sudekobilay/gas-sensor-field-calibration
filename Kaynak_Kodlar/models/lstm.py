"""Single-layer unidirectional LSTM regression model for six-hour windows."""

from torch import nn

from ..training.trainers import TorchTrainer
from .recurrent import RecurrentRegressor


class LSTMRegressor(RecurrentRegressor):
    """Predict one target from the final output of a 6-by-6 input window."""

    model_name = "LSTM"
    recurrent_layer = nn.LSTM

    def __init__(self, trainer: TorchTrainer) -> None:
        super().__init__(trainer)

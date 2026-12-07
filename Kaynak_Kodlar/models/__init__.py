"""Target-independent regression model architectures."""

from .base import BaseRegressor
from .linear_regression import LinearRegression
from .mlp import MLP

__all__ = ["BaseRegressor", "LinearRegression", "MLP"]

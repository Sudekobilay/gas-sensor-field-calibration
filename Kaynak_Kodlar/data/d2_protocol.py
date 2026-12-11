"""Canonical settings for the primary D2 model comparison."""

from datetime import datetime

D2_TARGET = "C6H6(GT)"
D2_FEATURE_COLUMNS: tuple[str, ...] = (
    "PT08.S1(CO)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
)
D2_TRAIN_START = datetime(2004, 3, 10, 18, 0)
D2_TRAIN_END = datetime(2004, 10, 30, 0, 0)
D2_VALIDATION_END = datetime(2005, 1, 1, 0, 0)
D2_TEST_END = datetime(2005, 4, 5, 0, 0)  # exclusive upper bound
D2_EMBARGO_HOURS = 48
D2_IMPUTATION_STRATEGY = "mean"
D2_SCALING = "standard"
D2_FIT_TARGET_VALID_ONLY = True

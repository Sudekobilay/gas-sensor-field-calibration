"""Numerically guarded regression metrics for generic real-valued targets.

Inputs are converted to finite IEEE-754 float64 values. Integers must be
exactly representable after conversion; integers whose conversion would lose
precision are rejected. Float64 has about 53 bits of significand precision and
a finite range of approximately +/-1.7976931348623157e308. Values already
provided as float64 are interpreted as those represented values.
"""

import warnings
from collections.abc import Callable
from fractions import Fraction
from math import exp, fsum, isfinite, log, sqrt
from numbers import Integral, Real
from typing import Any

import numpy as np


def _guard_operation(stage: str, operation: Callable[[], Any]) -> Any:
    """Run floating-point work with overflow and runtime warnings guarded."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return operation()
    except (FloatingPointError, OverflowError, RuntimeWarning) as error:
        raise ValueError(
            f"{stage} is not representable as a finite float64 result"
        ) from error


def _ensure_finite(values: Any, stage: str) -> np.ndarray:
    """Convert a numeric intermediate to float64 and reject non-finite values."""
    try:
        result = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"{stage} is not representable as a finite float64 result"
        ) from error
    if not np.isfinite(result).all():
        raise ValueError(f"{stage} produced NaN or infinity")
    return result


def _checked_array(stage: str, operation: Callable[[], Any]) -> np.ndarray:
    """Run an operation and validate its array result."""
    return _ensure_finite(_guard_operation(stage, operation), stage)


def _checked_float(stage: str, operation: Callable[[], Any]) -> float:
    """Run an operation and return one finite Python float."""
    value = _ensure_finite(_guard_operation(stage, operation), stage)
    if value.ndim != 0:
        raise ValueError(f"{stage} did not produce a scalar result")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{stage} produced NaN or infinity")
    return result


def _coerce_vector(values: object, name: str) -> np.ndarray:
    """Validate one supported input vector and convert it to float64."""
    if isinstance(values, np.ndarray):
        raw_values = values
    elif isinstance(values, list):
        try:
            raw_values = np.asarray(values, dtype=object)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must be one-dimensional") from error
    else:
        raise TypeError(f"{name} must be a Python list or NumPy array")

    if raw_values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if raw_values.size == 0:
        raise ValueError(f"{name} must not be empty")

    converted: list[float] = []
    for index, value in enumerate(raw_values.tolist()):
        location = f"{name}[{index}]"
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{location} must be real numeric, not boolean")
        if isinstance(value, (complex, np.complexfloating)):
            raise TypeError(f"{location} must be real numeric, not complex")
        if not isinstance(value, (Real, np.integer, np.floating)):
            raise TypeError(f"{location} must be a real numeric value")

        try:
            number = float(
                _guard_operation(
                    f"Float64 conversion of {location}",
                    lambda value=value: np.float64(value),
                )
            )
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"{location} cannot be represented as float64"
            ) from error
        if not isfinite(number):
            raise ValueError(f"{location} must be finite")

        if isinstance(value, (Integral, np.integer)):
            if int(number) != int(value):
                raise ValueError(
                    f"{location} loses integer precision when converted to float64"
                )
        elif isinstance(value, np.floating):
            try:
                round_trip = type(value)(number)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(
                    f"{location} loses precision when converted to float64"
                ) from error
            if round_trip != value:
                raise ValueError(
                    f"{location} loses precision when converted to float64"
                )

        converted.append(number)

    return np.asarray(converted, dtype=np.float64)


def _validate_inputs(
    y_true: object, y_pred: object
) -> tuple[np.ndarray, np.ndarray]:
    """Validate both supported vectors through one shared code path."""
    actual = _coerce_vector(y_true, "y_true")
    predicted = _coerce_vector(y_pred, "y_pred")
    if actual.size != predicted.size:
        raise ValueError("y_true and y_pred must contain the same number of values")
    return actual, predicted


def _exact_float64_mean(values: np.ndarray, stage: str) -> float:
    """Average finite float64 values using an exact integer accumulator.

    Every finite float64 is an integer multiple of the smallest positive
    subnormal (2**-1074). Summing those integer units avoids both intermediate
    overflow and the loss of small terms during scale normalization. Converting
    the exact rational mean to float performs the final correctly-rounded
    float64 conversion.
    """
    subnormal_denominator = 1 << 1074
    exact_total = 0
    for value in values:
        numerator, denominator = float(value).as_integer_ratio()
        exact_total += numerator * (subnormal_denominator // denominator)

    if exact_total == 0:
        return 0.0

    exact_mean = Fraction(exact_total, subnormal_denominator * values.size)
    result = _checked_float(stage, lambda: float(exact_mean))
    if result == 0.0:
        raise ValueError(f"{stage} underflowed outside float64 representation")
    return result


def _scaled_mean(values: np.ndarray, stage: str) -> float:
    """Calculate a signed mean without overflow or cancellation loss."""
    return _exact_float64_mean(values, stage)


def _scaled_mean_absolute(values: np.ndarray, stage: str) -> float:
    """Calculate a mean absolute value without overflowing its total."""
    magnitudes = _checked_array(stage, lambda: np.abs(values))
    return _exact_float64_mean(magnitudes, stage)


def _relative_errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Calculate relative errors, avoiding overflow in opposite-sign subtraction."""
    if np.equal(y_true, 0.0).any():
        raise ValueError("Relative metrics are undefined when y_true contains zero")

    max_float = np.finfo(np.float64).max
    true_magnitude = _checked_array("Relative error absolute value", lambda: np.abs(y_true))
    pred_magnitude = _checked_array("Relative error absolute value", lambda: np.abs(y_pred))
    risky_subtraction = (
        np.signbit(y_true) != np.signbit(y_pred)
    ) & (pred_magnitude > max_float - true_magnitude)
    relative = np.empty_like(y_true)
    safe = ~risky_subtraction

    if safe.any():
        difference = _checked_array(
            "Relative error subtraction",
            lambda: np.subtract(y_pred[safe], y_true[safe]),
        )
        relative[safe] = _checked_array(
            "Relative error division",
            lambda: np.divide(difference, y_true[safe]),
        )
    if risky_subtraction.any():
        quotient = _checked_array(
            "Relative error division",
            lambda: np.divide(y_pred[risky_subtraction], y_true[risky_subtraction]),
        )
        relative[risky_subtraction] = _checked_array(
            "Relative error subtraction",
            lambda: np.subtract(quotient, 1.0),
        )
    return _ensure_finite(relative, "Relative errors")


def _r2_residual_ratio(
    residual_scale: float,
    target_scale: float,
    residual_sum: float,
    total_sum: float,
) -> float:
    """Calculate SS_res / SS_tot without constructing potentially huge squares."""
    if residual_sum == 0.0:
        return 0.0

    fraction = _checked_float(
        "R2 normalized sum-of-squares ratio",
        lambda: residual_sum / total_sum,
    )
    root_fraction = _checked_float(
        "R2 normalized sum-of-squares ratio",
        lambda: sqrt(fraction),
    )
    max_float = np.finfo(np.float64).max
    max_root = sqrt(max_float)

    scale_ratio_is_finite = target_scale >= 1.0 or residual_scale <= (
        max_float * target_scale
    )
    if scale_ratio_is_finite:
        scale_ratio = _checked_float(
            "R2 scale ratio",
            lambda: residual_scale / target_scale,
        )
        can_multiply_safely = (
            scale_ratio <= max_root
            if root_fraction <= 1.0
            else scale_ratio <= max_root / root_fraction
        )
        if can_multiply_safely:
            component = _checked_float(
                "R2 residual ratio",
                lambda: scale_ratio * root_fraction,
            )
            return _checked_float(
                "R2 residual ratio",
                lambda: component * component,
            )

    log_component = _checked_float(
        "R2 logarithmic residual ratio",
        lambda: log(residual_scale)
        - log(target_scale)
        + 0.5 * (log(residual_sum) - log(total_sum)),
    )
    if log_component > 0.5 * log(max_float):
        raise ValueError("R2 is outside the finite float64 range")
    component = _checked_float(
        "R2 residual ratio",
        lambda: exp(log_component),
    )
    return _checked_float(
        "R2 residual ratio",
        lambda: component * component,
    )


def calculate_regression_metrics(
    y_true: list[Real] | np.ndarray,
    y_pred: list[Real] | np.ndarray,
) -> dict[str, float]:
    """Calculate MAE, MSE, RMSE, and signed bias for paired predictions.

    For each observation, ``error_i = y_pred_i - y_true_i``. The returned
    mapping has the fixed keys ``mae``, ``mse``, ``rmse``, and ``bias``:
    ``MAE = mean(abs(error_i))``, ``MSE = mean(error_i**2)``,
    ``RMSE = sqrt(MSE)``, and ``bias = mean(error_i)``. All values are Python
    floats in the input's units (MSE is in squared units). Positive bias means
    average overprediction; negative bias means average underprediction. Zero
    bias means only that signed errors average to zero, not that every
    prediction is exact. R2 is deliberately calculated independently.

    Inputs must be one-dimensional Python lists or NumPy arrays of finite real
    values. Values are represented as float64; large integers not exactly
    representable in float64 are rejected rather than silently rounded.
    """
    actual, predicted = _validate_inputs(y_true, y_pred)
    errors = _checked_array(
        "Error subtraction",
        lambda: np.subtract(predicted, actual),
    )
    absolute_errors = _checked_array("Absolute error", lambda: np.abs(errors))

    mae = _scaled_mean_absolute(errors, "MAE")
    error_scale = float(np.max(absolute_errors))
    if error_scale == 0.0:
        mse = 0.0
        rmse = 0.0
    else:
        normalized = _checked_array(
            "MSE normalization",
            lambda: errors / error_scale,
        )
        normalized_square_mean = _checked_float(
            "MSE normalized square mean",
            lambda: fsum(float(value) * float(value) for value in normalized)
            / normalized.size,
        )
        normalized_rmse = _checked_float(
            "RMSE normalized square root",
            lambda: sqrt(normalized_square_mean),
        )
        rmse = _checked_float("RMSE", lambda: error_scale * normalized_rmse)
        if rmse == 0.0 and normalized_rmse != 0.0:
            raise ValueError("RMSE underflowed outside float64 representation")
        mse = _checked_float("MSE", lambda: rmse * rmse)
        if mse == 0.0 and rmse != 0.0:
            raise ValueError("MSE underflowed outside float64 representation")

    bias = _scaled_mean(errors, "Bias")
    return {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "bias": float(bias),
    }


def calculate_r2(
    y_true: list[Real] | np.ndarray,
    y_pred: list[Real] | np.ndarray,
) -> float:
    """Calculate the unbounded coefficient of determination, R-squared.

    ``R2 = 1 - SS_res / SS_tot``, where
    ``SS_res = sum((y_true_i - y_pred_i)**2)`` and
    ``SS_tot = sum((y_true_i - mean(y_true))**2)``. The result is unitless;
    negative values are valid and the result is never clipped to [0, 1].
    At least two observations and a non-constant ``y_true`` are required.
    A one-observation input or zero ``SS_tot`` makes R2 undefined and raises
    ``ValueError`` (including a perfect prediction of a constant target).
    These errors are independent of the other regression metrics.

    Inputs use the shared finite-real float64 validation. Each input float is
    represented exactly as an integer multiple of the smallest float64
    subnormal (2**-1074). Integer accumulators then calculate both sums of
    squares and their ratio without floating-point centering, normalization,
    intermediate overflow, or cancellation loss. Only the final exact rational
    R2 is rounded to float64; a result outside its finite range raises
    ``ValueError``.
    """
    actual, predicted = _validate_inputs(y_true, y_pred)
    if actual.size < 2:
        raise ValueError("R2 requires at least two observations")
    if np.equal(actual, actual[0]).all():
        raise ValueError("R2 is undefined when y_true is constant")

    subnormal_denominator = 1 << 1074

    def to_subnormal_units(value: np.float64) -> int:
        numerator, denominator = float(value).as_integer_ratio()
        return numerator * (subnormal_denominator // denominator)

    actual_units_sum = 0
    actual_units_square_sum = 0
    residual_units_square_sum = 0
    for actual_value, predicted_value in zip(actual, predicted):
        actual_units = to_subnormal_units(actual_value)
        predicted_units = to_subnormal_units(predicted_value)
        actual_units_sum += actual_units
        actual_units_square_sum += actual_units * actual_units
        residual_units = actual_units - predicted_units
        residual_units_square_sum += residual_units * residual_units

    count = actual.size
    total_units_square_sum = (
        count * actual_units_square_sum - actual_units_sum * actual_units_sum
    )
    if total_units_square_sum == 0:
        raise ValueError("R2 is undefined when y_true is constant")

    # SS_tot = total_units_square_sum / count in units of 2**-2148;
    # SS_res = residual_units_square_sum in the same units.
    # The common unit cancels, leaving an exact rational ratio.
    r2_numerator = (
        total_units_square_sum - count * residual_units_square_sum
    )
    exact_r2 = Fraction(r2_numerator, total_units_square_sum)
    return _checked_float("R2", lambda: float(exact_r2))


def calculate_spearman(
    y_true: list[Real] | np.ndarray,
    y_pred: list[Real] | np.ndarray,
) -> float:
    """Return Spearman's rank correlation for paired finite observations.

    At least two observations and non-constant values in both arrays are
    required. Tied ranks use SciPy's standard average-rank convention.
    """
    actual, predicted = _validate_inputs(y_true, y_pred)
    if actual.size < 2:
        raise ValueError("Spearman correlation requires at least two observations")
    if np.equal(actual, actual[0]).all() or np.equal(predicted, predicted[0]).all():
        raise ValueError("Spearman correlation is undefined for a constant input")
    def average_ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        ranks = np.empty(values.size, dtype=np.float64)
        start = 0
        while start < values.size:
            end = start + 1
            while end < values.size and values[order[end]] == values[order[start]]:
                end += 1
            ranks[order[start:end]] = (start + 1 + end) / 2.0
            start = end
        return ranks

    actual_ranks = average_ranks(actual)
    predicted_ranks = average_ranks(predicted)
    actual_centered = actual_ranks - np.mean(actual_ranks)
    predicted_centered = predicted_ranks - np.mean(predicted_ranks)
    denominator = sqrt(
        float(np.dot(actual_centered, actual_centered))
        * float(np.dot(predicted_centered, predicted_centered))
    )
    result = float(np.dot(actual_centered, predicted_centered) / denominator)
    if not isfinite(result):
        raise ValueError("Spearman correlation is not finite")
    return result


def calculate_relative_metrics(
    y_true: list[Real] | np.ndarray,
    y_pred: list[Real] | np.ndarray,
) -> dict[str, float]:
    """Calculate signed relative-error summaries and percentage MAPE.

    For each observation ``RE_i = (y_pred_i - y_true_i) / y_true_i``.
    The fixed output keys are ``mre``, ``std_re``, and ``mape``:
    ``MRE = mean(RE_i)`` and ``STD_RE`` is their population standard
    deviation (``ddof=0``), both reported as unitless ratios, not percentages.
    ``MAPE = mean(abs(RE_i)) * 100`` is reported as a percentage. MRE is signed
    and may be negative; MAPE is non-negative and must not be substituted for
    MRE. Zero values in ``y_true`` make relative error undefined and raise
    ``ValueError``; zeros are never removed or adjusted with epsilon.

    Inputs use the shared finite-real float64 validation. A finite result that
    cannot be represented in float64, including overflow during conversion or
    calculation, raises ``ValueError``.
    """
    actual, predicted = _validate_inputs(y_true, y_pred)
    relative = _relative_errors(actual, predicted)
    mre = _scaled_mean(relative, "MRE")

    relative_scale = float(np.max(np.abs(relative)))
    if relative_scale == 0.0:
        std_re = 0.0
        mean_absolute_relative = 0.0
    else:
        normalized = _checked_array(
            "STD_RE normalization",
            lambda: relative / relative_scale,
        )
        normalized_mean = _checked_float(
            "STD_RE normalized mean",
            lambda: fsum(float(value) for value in normalized) / normalized.size,
        )
        centered = _checked_array(
            "STD_RE centering",
            lambda: normalized - normalized_mean,
        )
        normalized_variance = _checked_float(
            "STD_RE population variance",
            lambda: fsum(float(value) * float(value) for value in centered)
            / centered.size,
        )
        normalized_std = _checked_float(
            "STD_RE population standard deviation",
            lambda: sqrt(normalized_variance),
        )
        std_re = _checked_float(
            "STD_RE",
            lambda: relative_scale * normalized_std,
        )
        if std_re == 0.0 and normalized_std != 0.0:
            raise ValueError("STD_RE underflowed outside float64 representation")
        mean_absolute_relative = _scaled_mean_absolute(relative, "MAPE mean")

    mape = _checked_float(
        "MAPE percentage conversion",
        lambda: mean_absolute_relative * 100.0,
    )
    if mape == 0.0 and mean_absolute_relative != 0.0:
        raise ValueError("MAPE underflowed outside float64 representation")
    return {
        "mre": float(mre),
        "std_re": float(std_re),
        "mape": float(mape),
    }

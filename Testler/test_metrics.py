"""Synthetic tests for generic regression metrics."""

from fractions import Fraction

import numpy as np
import pytest

from Kaynak_Kodlar.metrics.metrics import (
    _scaled_mean,
    _scaled_mean_absolute,
    calculate_r2,
    calculate_regression_metrics,
    calculate_relative_metrics,
)


def _fraction_r2_reference(
    y_true: list[float], y_pred: list[float]
) -> Fraction:
    """Calculate R2 exactly from the rational values of input float64s."""
    actual = [Fraction.from_float(float(value)) for value in y_true]
    predicted = [Fraction.from_float(float(value)) for value in y_pred]
    mean = sum(actual, Fraction()) / len(actual)
    ss_tot = sum(((value - mean) ** 2 for value in actual), Fraction())
    if ss_tot == 0:
        raise ValueError("Fraction reference is undefined for a constant target")
    ss_res = sum(
        ((value - estimate) ** 2 for value, estimate in zip(actual, predicted)),
        Fraction(),
    )
    return Fraction(1) - ss_res / ss_tot


def test_regression_metrics_match_hand_calculation() -> None:
    metrics = calculate_regression_metrics([1, 2, 3], [2, 2, 5])

    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["mse"] == pytest.approx(5 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert metrics["bias"] == pytest.approx(1.0)
    assert all(type(value) is float for value in metrics.values())


def test_perfect_prediction_returns_zero_errors() -> None:
    metrics = calculate_regression_metrics([1, -2, 4], [1, -2, 4])

    assert metrics == {"mae": 0.0, "mse": 0.0, "rmse": 0.0, "bias": 0.0}


@pytest.mark.parametrize(
    ("actual", "predicted", "expected_bias"),
    [([1, 2], [3, 4], 2.0), ([1, 2], [-1, 0], -2.0)],
)
def test_bias_sign_matches_over_or_under_prediction(
    actual: list[float], predicted: list[float], expected_bias: float
) -> None:
    assert (
        calculate_regression_metrics(actual, predicted)["bias"]
        == pytest.approx(expected_bias)
    )


def test_zero_bias_does_not_require_zero_individual_errors() -> None:
    metrics = calculate_regression_metrics([0, 0], [1, -1])

    assert metrics["bias"] == 0.0
    assert metrics["mae"] == 1.0


def test_negative_values_and_list_array_inputs_are_supported() -> None:
    expected = calculate_regression_metrics([-2, -4], [-3, -2])
    actual = calculate_regression_metrics(
        np.array([-2, -4]), np.array([-3, -2])
    )

    assert actual == expected
    assert actual["bias"] == pytest.approx(0.5)


def test_r2_matches_hand_calculation_and_perfect_prediction() -> None:
    assert calculate_r2([1, 2, 3], [2, 2, 4]) == pytest.approx(0.0)
    assert calculate_r2([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_r2_can_be_negative() -> None:
    assert calculate_r2([1, 2, 3], [3, 2, 1]) == pytest.approx(-3.0)


@pytest.mark.parametrize(
    ("actual", "message"),
    [([2, 2], "constant"), ([2], "at least two")],
)
def test_r2_rejects_undefined_target(
    actual: list[int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        calculate_r2(actual, actual)


def test_r2_undefined_does_not_prevent_basic_metrics() -> None:
    assert calculate_regression_metrics([2, 2], [2, 3])["mae"] == 0.5
    with pytest.raises(ValueError, match="constant"):
        calculate_r2([2, 2], [2, 3])


def test_relative_metrics_match_hand_calculation_and_population_std() -> None:
    metrics = calculate_relative_metrics([2, -4, 5], [3, -2, 4])
    relative_errors = np.array([0.5, -0.5, -0.2])

    assert metrics["mre"] == pytest.approx(relative_errors.mean())
    assert metrics["std_re"] == pytest.approx(relative_errors.std(ddof=0))
    assert metrics["std_re"] != pytest.approx(relative_errors.std(ddof=1))
    assert metrics["mape"] == pytest.approx(40.0)
    assert all(type(value) is float for value in metrics.values())


def test_mre_is_signed_and_distinct_from_mape() -> None:
    metrics = calculate_relative_metrics([1, 1], [0, 0.5])

    assert metrics["mre"] == pytest.approx(-0.75)
    assert metrics["mape"] == pytest.approx(75.0)


def test_relative_metrics_reject_zero_truth_without_affecting_other_metrics() -> None:
    actual = [0, 2]
    predicted = [1, 3]

    with pytest.raises(ValueError, match="contains zero"):
        calculate_relative_metrics(actual, predicted)
    assert calculate_regression_metrics(actual, predicted)["mae"] == 1.0
    assert np.isfinite(calculate_r2(actual, predicted))


@pytest.mark.parametrize("bad", [[], np.array([])])
def test_empty_inputs_are_rejected(bad: object) -> None:
    with pytest.raises(ValueError, match="empty"):
        calculate_regression_metrics(bad, [1])  # type: ignore[arg-type]


def test_unsupported_input_type_is_type_error() -> None:
    with pytest.raises(TypeError, match="Python list or NumPy array"):
        calculate_r2((1, 2), [1, 2])  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [np.array([[1, 2]]), np.ones((1, 1, 2))])
def test_multidimensional_inputs_are_rejected(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        calculate_relative_metrics(bad, bad)


def test_length_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="same number"):
        calculate_regression_metrics([1, 2], [1])


@pytest.mark.parametrize(
    ("bad", "error_type"),
    [
        ([1, "2"], TypeError),
        ([1, True], TypeError),
        ([1, 2j], TypeError),
        ([1, np.nan], ValueError),
        ([1, np.inf], ValueError),
        ([1, -np.inf], ValueError),
    ],
)
def test_invalid_values_are_rejected(bad: list[object], error_type: type) -> None:
    with pytest.raises(error_type):
        calculate_regression_metrics(bad, [1, 2])  # type: ignore[arg-type]


def test_numpy_boolean_and_complex_arrays_are_rejected() -> None:
    with pytest.raises(TypeError, match="boolean"):
        calculate_r2(np.array([True, False]), [1, 0])
    with pytest.raises(TypeError, match="complex"):
        calculate_r2(np.array([1 + 2j, 2 + 0j]), [1, 2])


def test_float64_conversion_overflow_and_integer_precision_loss_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite|represented|float64"):
        calculate_regression_metrics([10**400], [0])
    with pytest.raises(ValueError, match="precision"):
        calculate_regression_metrics([2**53 + 1], [2**53 + 1])


def test_inputs_are_not_mutated() -> None:
    actual = np.array([1.0, 2.0])
    predicted = [2.0, 3.0]
    actual_before = actual.copy()
    predicted_before = predicted.copy()

    calculate_regression_metrics(actual, predicted)

    np.testing.assert_array_equal(actual, actual_before)
    assert predicted == predicted_before


def test_large_finite_values_with_representable_metrics_are_supported() -> None:
    large = 1.0e200
    metrics = calculate_regression_metrics([large, large], [large, large])

    assert metrics == {"mae": 0.0, "mse": 0.0, "rmse": 0.0, "bias": 0.0}


def test_error_subtraction_overflow_is_reported() -> None:
    with pytest.raises(ValueError, match="Error subtraction"):
        calculate_regression_metrics([-1.7e308], [1.7e308])


def test_mse_overflow_is_reported_when_squared_result_is_unrepresentable() -> None:
    with pytest.raises(ValueError, match="MSE"):
        calculate_regression_metrics([0.0], [1.0e200])


def test_scaled_mse_avoids_unnecessary_square_sum_overflow() -> None:
    result = calculate_regression_metrics(
        [0.0, 0.0, 0.0, 0.0], [1.0e154, 1.0e154, 0.0, 0.0]
    )

    assert result["mse"] == pytest.approx(5.0e307)
    assert np.isfinite(result["rmse"])


def test_scaled_mean_avoids_unnecessary_sum_overflow() -> None:
    values = np.array([1.0e308, 1.0e308, -1.0e308])

    assert _scaled_mean(values, "test mean") == pytest.approx(1.0e308 / 3)


def test_r2_scaled_calculation_handles_large_values() -> None:
    assert calculate_r2([1.7e308, 1.6e308], [1.7e308, 1.6e308]) == 1.0
    assert calculate_r2([1.0e308, -1.0e308], [-1.0e308, 1.0e308]) == -3.0


def test_r2_rejects_unrepresentable_result() -> None:
    with pytest.raises(ValueError, match="R2"):
        calculate_r2([1.0e-308, 2.0e-308], [1.7e308, -1.7e308])


def test_relative_std_uses_scaled_population_calculation() -> None:
    metrics = calculate_relative_metrics(
        [1.0, 1.0, 1.0, 1.0], [1.0e154, -1.0e154, 1.0, 1.0]
    )

    assert metrics["std_re"] == pytest.approx(np.sqrt(0.5) * 1.0e154)
    assert np.isfinite(metrics["std_re"])


def test_mape_percentage_overflow_is_reported() -> None:
    with pytest.raises(ValueError, match="MAPE"):
        calculate_relative_metrics([1.0], [1.0e307])


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1.0e308, -1.0e308, 1.0e-100], 1.0e-100 / 3),
        ([1.0e308, 1.0e308, -1.0e308], 1.0e308 / 3),
        ([1.0e308, 1.0e308, 1.0e308], 1.0e308),
    ],
)
def test_exact_signed_mean_preserves_cancellation_and_large_values(
    values: list[float], expected: float
) -> None:
    result = _scaled_mean(np.array(values), "test mean")

    assert result == pytest.approx(expected, rel=1e-15, abs=0.0)
    if expected < 1.0:
        assert result != 0.0


def test_exact_signed_mean_preserves_subnormal_values() -> None:
    smallest = np.nextafter(0.0, 1.0)

    assert _scaled_mean(np.array([smallest, smallest, smallest]), "mean") == smallest
    assert _scaled_mean(np.array([smallest, 2 * smallest, 0.0]), "mean") == smallest


def test_exact_absolute_mean_handles_overflowing_total_and_mixed_scales() -> None:
    large_mean = _scaled_mean_absolute(
        np.array([1.0e308, 1.0e308, 1.0e308]), "absolute mean"
    )
    mixed_mean = _scaled_mean_absolute(
        np.array([1.0e308, 1.0e308, 1.0e-100]), "absolute mean"
    )

    assert large_mean == 1.0e308
    assert mixed_mean == pytest.approx((1.0e308 / 3) * 2, rel=1e-15)


def test_exact_absolute_mean_preserves_subnormal_values() -> None:
    smallest = np.nextafter(0.0, 1.0)

    assert (
        _scaled_mean_absolute(
            np.array([smallest, smallest, smallest]), "absolute mean"
        )
        == smallest
    )
    assert (
        _scaled_mean_absolute(
            np.array([smallest, 2 * smallest, 0.0]), "absolute mean"
        )
        == smallest
    )


def test_bias_and_mae_preserve_small_error_amid_large_cancellation() -> None:
    actual = [0.0, 0.0, 0.0]
    predicted = [1.0e154, -1.0e154, 1.0e-100]

    metrics = calculate_regression_metrics(actual, predicted)

    assert metrics["bias"] == pytest.approx(1.0e-100 / 3, rel=1e-15, abs=0.0)
    assert metrics["bias"] != 0.0
    assert metrics["mae"] == pytest.approx(2.0e154 / 3, rel=1e-15)
    # 2e308/3 is finite (~6.67e307), despite the unscaled numerator
    # overflowing float64. The mean square remains representable.
    assert metrics["mse"] == pytest.approx((1.0e308 / 3) * 2, rel=1e-15)


def test_mre_preserves_small_relative_error_amid_large_cancellation() -> None:
    metrics = calculate_relative_metrics(
        [1.0, 1.0, 1.0e-100], [1.0e305, -1.0e305, 2.0e-100]
    )

    # The first two relative errors cancel; the third is exactly one.
    assert metrics["mre"] == pytest.approx(1.0 / 3, rel=1e-15, abs=0.0)
    assert metrics["mre"] != 0.0
    expected_mape = (1.0e305 / 3) * 200
    assert metrics["mape"] == pytest.approx(expected_mape, rel=1e-15)


def test_relative_metrics_keep_signed_and_absolute_means_distinct() -> None:
    metrics = calculate_relative_metrics(
        [1.0, 1.0, 1.0e-100], [1.0e305, -1.0e305, 2.0e-100]
    )

    assert metrics["mre"] == pytest.approx(1.0 / 3, rel=1e-15)
    assert metrics["mape"] > abs(metrics["mre"])
    assert np.isfinite(metrics["std_re"])


def test_float64_mean_rejects_nonzero_result_below_subnormal_range() -> None:
    smallest = np.nextafter(0.0, 1.0)

    with pytest.raises(ValueError, match="underflowed"):
        _scaled_mean(np.array([smallest, 0.0]), "mean")


_SMALLEST_SUBNORMAL = float(np.nextafter(0.0, 1.0))
_LARGE_BASE = 1.0e308
_SMALL_BASE = 1.0e-300


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        (
            [0.9999999999999998, 1.0000000000000002, 1.0],
            [1.0, 1.0000000000000002, 0.9999999999999998],
        ),
        (
            [
                np.nextafter(_LARGE_BASE, -np.inf),
                _LARGE_BASE,
                np.nextafter(_LARGE_BASE, np.inf),
            ],
            [
                _LARGE_BASE,
                np.nextafter(_LARGE_BASE, np.inf),
                np.nextafter(_LARGE_BASE, -np.inf),
            ],
        ),
        (
            [
                np.nextafter(_SMALL_BASE, -np.inf),
                _SMALL_BASE,
                np.nextafter(_SMALL_BASE, np.inf),
            ],
            [
                _SMALL_BASE,
                np.nextafter(_SMALL_BASE, np.inf),
                np.nextafter(_SMALL_BASE, -np.inf),
            ],
        ),
        (
            [
                np.nextafter(1.0, -np.inf),
                1.0,
                np.nextafter(1.0, np.inf),
            ],
            [
                np.nextafter(1.0, np.inf),
                np.nextafter(1.0, -np.inf),
                1.0,
            ],
        ),
        ([-1.0e308, 1.0e308], [1.0e308, -1.0e308]),
        (
            [
                _SMALLEST_SUBNORMAL,
                2 * _SMALLEST_SUBNORMAL,
                3 * _SMALLEST_SUBNORMAL,
            ],
            [
                _SMALLEST_SUBNORMAL,
                3 * _SMALLEST_SUBNORMAL,
                2 * _SMALLEST_SUBNORMAL,
            ],
        ),
        (
            [1.0e308, np.nextafter(1.0e308, np.inf), 1.0e308],
            [1.0e308, np.nextafter(1.0e308, np.inf), 1.0e308],
        ),
        ([1.0, 2.0, 3.0], [1.0, 2.0, 2.0]),
        ([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]),
        (
            [1.0, 2.0, 3.0],
            [1.0, 2.0, np.nextafter(3.0, np.inf)],
        ),
        (
            [1.0e308, _SMALLEST_SUBNORMAL, 2 * _SMALLEST_SUBNORMAL],
            [1.0e308, 2 * _SMALLEST_SUBNORMAL, _SMALLEST_SUBNORMAL],
        ),
    ],
)
def test_r2_matches_exact_fraction_reference(
    actual: list[float], predicted: list[float]
) -> None:
    expected = float(_fraction_r2_reference(actual, predicted))

    assert calculate_r2(actual, predicted) == expected


def test_r2_fraction_reference_outside_float64_range_is_rejected() -> None:
    actual = [1.0e-308, 2.0e-308]
    predicted = [1.7e308, -1.7e308]
    exact_reference = _fraction_r2_reference(actual, predicted)

    with pytest.raises(OverflowError):
        float(exact_reference)
    with pytest.raises(ValueError, match="R2.*finite float64"):
        calculate_r2(actual, predicted)


def test_r2_exact_reference_with_constant_predictions() -> None:
    actual = [1.0, 2.0, 3.0, 4.0]
    predicted = [2.0, 2.0, 2.0, 2.0]
    expected = float(_fraction_r2_reference(actual, predicted))

    assert calculate_r2(actual, predicted) == expected

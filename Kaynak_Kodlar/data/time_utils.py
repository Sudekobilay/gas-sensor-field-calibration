"""Shared parser for AirQualityUCI time-of-day values."""

import re
from datetime import datetime, time, timedelta
from numbers import Real

import pandas as pd

_TIME_PATTERN = re.compile(r"^(\d{2})([:.])(\d{2})\2(\d{2})(?:\.(\d+))?$")
_DAY_NANOSECONDS = pd.Timedelta(days=1).value


def _time_from_nanoseconds(
    value: int,
    *,
    tzinfo: object = None,
    fold: int = 0,
) -> tuple[time, pd.Timedelta]:
    """Split a within-day duration into a Python time and sub-microsecond tail."""
    if value < 0 or value >= _DAY_NANOSECONDS:
        raise ValueError("Time value must be within one day")
    seconds, nanoseconds = divmod(value, 1_000_000_000)
    hours, seconds = divmod(seconds, 3_600)
    minutes, seconds = divmod(seconds, 60)
    clock = time(
        int(hours),
        int(minutes),
        int(seconds),
        microsecond=int(nanoseconds // 1_000),
        tzinfo=tzinfo,
        fold=fold,
    )
    remainder = pd.Timedelta(int(nanoseconds % 1_000), unit="ns")
    return clock, remainder


def parse_time_value(value: object) -> tuple[time, pd.Timedelta]:
    """Parse supported UCI, Python, pandas, and Excel time-of-day values.

    Excel numeric values follow the spreadsheet convention: a finite real in
    ``[0, 1)`` is a fraction of a day. Datetime values contribute their clock
    component. Missing values and durations outside one day are rejected.
    Precision finer than nanoseconds is rejected rather than silently rounded.
    """
    if value is None or value is pd.NaT or value is pd.NA or pd.isna(value):
        raise ValueError("Time value is missing")

    if isinstance(value, pd.Timestamp):
        nanoseconds = (
            (value.hour * 3_600 + value.minute * 60 + value.second)
            * 1_000_000_000
            + value.microsecond * 1_000
            + value.nanosecond
        )
        return _time_from_nanoseconds(
            nanoseconds,
            tzinfo=value.tzinfo,
            fold=value.fold,
        )
    if isinstance(value, datetime):
        value = value.timetz()

    if isinstance(value, time):
        nanoseconds = (
            (value.hour * 3_600 + value.minute * 60 + value.second)
            * 1_000_000_000
            + value.microsecond * 1_000
        )
        return _time_from_nanoseconds(
            nanoseconds,
            tzinfo=value.tzinfo,
            fold=value.fold,
        )

    if isinstance(value, (pd.Timedelta, timedelta)):
        try:
            duration = pd.Timedelta(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Time duration is invalid") from error
        if pd.isna(duration):
            raise ValueError("Time duration is missing")
        return _time_from_nanoseconds(int(duration.value))

    if isinstance(value, Real) and not isinstance(value, bool):
        if not 0 <= value < 1:
            raise TypeError("Excel numeric Time values must be in [0, 1)")
        try:
            duration = pd.to_timedelta(value, unit="D")
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Excel numeric Time value is invalid") from error
        if pd.isna(duration):
            raise ValueError("Excel numeric Time value is missing")
        return _time_from_nanoseconds(int(duration.value))

    if isinstance(value, str):
        text = value.strip()
        match = _TIME_PATTERN.fullmatch(text)
        if match is None:
            raise ValueError(
                f"Invalid Time format: {value!r}; expected HH:MM:SS or HH.MM.SS"
            )
        fraction = match.group(5) or ""
        if len(fraction) > 9 and any(digit != "0" for digit in fraction[9:]):
            raise ValueError("Time precision finer than nanoseconds is unsupported")
        fraction_nanoseconds = int(fraction[:9].ljust(9, "0") or "0")
        try:
            clock = time(
                int(match.group(1)),
                int(match.group(3)),
                int(match.group(4)),
                microsecond=fraction_nanoseconds // 1_000,
            )
        except ValueError as error:
            raise ValueError(f"Invalid Time value: {value!r}") from error
        remainder = pd.Timedelta(fraction_nanoseconds % 1_000, unit="ns")
        return clock, remainder

    raise TypeError(f"Unsupported Time value type: {type(value).__name__}")

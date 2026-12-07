"""AirQualityUCI ham verisi için doğrulama raporu ve kontrolleri."""

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum

import pandas as pd

from .loader import EXPECTED_COLUMNS
from .time_utils import parse_time_value


class Severity(str, Enum):
    """Bir doğrulama kontrolünün raporlama önem düzeyi."""

    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"


class CheckStatus(str, Enum):
    """Bir doğrulama kontrolünün çalıştırılma ve sonuç durumu."""

    PASSED = "PASSED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


@dataclass(frozen=True)
class ValidationIssue:
    """Tek bir doğrulama kontrolünün sonucunu ve kanıtını taşır."""

    name: str
    severity: Severity
    passed: bool
    message: str
    observed: object = None
    expected: object = None
    status: CheckStatus | None = None

    def __post_init__(self) -> None:
        """`passed` ile `status` alanlarının çelişmesini önler."""
        status = self.status
        if status is None:
            status = CheckStatus.PASSED if self.passed else CheckStatus.FAILED
            object.__setattr__(self, "status", status)
        elif self.passed != (status == CheckStatus.PASSED):
            raise ValueError("passed alanı status ile tutarlı olmalıdır")


@dataclass
class ValidationReport:
    """Kontrol listesinden türetilen sonuç görünümlerini sunar."""

    checks: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        """FAILED durumundaki ERROR kontrollerini döndürür."""
        return [
            check
            for check in self.checks
            if check.severity == Severity.ERROR
            and check.status == CheckStatus.FAILED
        ]

    @property
    def warnings(self) -> list[ValidationIssue]:
        """FAILED durumundaki WARNING kontrollerini döndürür."""
        return [
            check
            for check in self.checks
            if check.severity == Severity.WARNING
            and check.status == CheckStatus.FAILED
        ]

    @property
    def infos(self) -> list[ValidationIssue]:
        """Atlanmamış INFO kontrollerini döndürür."""
        return [
            check
            for check in self.checks
            if check.severity == Severity.INFO
            and check.status != CheckStatus.SKIPPED
        ]

    @property
    def is_valid(self) -> bool:
        """FAILED durumundaki ERROR kontrolü yoksa True döndürür."""
        return not self.errors

    @property
    def summary(self) -> str:
        """Kontrol, hata, uyarı ve bilgi sayılarını özetler."""
        skipped = sum(
            check.status == CheckStatus.SKIPPED for check in self.checks
        )
        return (
            f"{len(self.checks)} kontrol; {len(self.errors)} hata, "
            f"{len(self.warnings)} uyarı, {len(self.infos)} bilgi, "
            f"{skipped} atlandı"
        )


_NUMERIC_COLUMNS = tuple(
    column for column in EXPECTED_COLUMNS if column not in ("Date", "Time")
)
_DATE_PATTERN = re.compile(r"^\d{2}/\d{2}/\d{4}$")
_ZERO = pd.Timedelta(0, unit="ns")


def _issue(
    name: str,
    severity: Severity,
    passed: bool | None,
    message: str,
    observed: object = None,
    expected: object = None,
) -> ValidationIssue:
    """Bir doğrulama sonucu oluşturur; None koşulu SKIPPED anlamına gelir."""
    status = (
        CheckStatus.SKIPPED
        if passed is None
        else CheckStatus.PASSED
        if passed
        else CheckStatus.FAILED
    )
    return ValidationIssue(
        name=name,
        severity=severity,
        passed=status == CheckStatus.PASSED,
        message=message,
        observed=observed,
        expected=expected,
        status=status,
    )


def _parse_time(value: object) -> pd.Timedelta | None:
    """UCI metin saatlerini ve temel pandas/Excel saat değerlerini ayrıştırır."""
    try:
        parsed, remainder = parse_time_value(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is not None:
        return None
    return (
        pd.Timedelta(
            hours=parsed.hour,
            minutes=parsed.minute,
            seconds=parsed.second,
            microseconds=parsed.microsecond,
        )
        + remainder
    )


def _parse_date(value: object) -> pd.Timestamp | None:
    """Kesin biçimli AirQualityUCI metin ve Excel tarih değerlerini ayrıştırır."""
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.normalize() if not pd.isna(value) else None
    if isinstance(value, datetime):
        return pd.Timestamp(value.date())
    if isinstance(value, date):
        return pd.Timestamp(value)
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not _DATE_PATTERN.fullmatch(text):
        return None
    try:
        return pd.Timestamp(datetime.strptime(text, "%d/%m/%Y"))
    except ValueError:
        return None


def _make_timestamps(dataframe: pd.DataFrame) -> pd.Series | None:
    """Date ve Time sütunlarından özgün veriye dokunmadan zaman damgaları üretir."""
    if list(dataframe.columns).count("Date") != 1:
        return None
    if list(dataframe.columns).count("Time") != 1:
        return None

    dates = pd.Series(
        [_parse_date(value) for value in dataframe["Date"].tolist()],
        index=dataframe.index,
        dtype="datetime64[ns]",
    )
    date_values = dates.dt.normalize()
    time_deltas = pd.to_timedelta(
        [_parse_time(value) for value in dataframe["Time"].tolist()]
    )
    return date_values + time_deltas


def _skipped_time_checks(reason: str) -> list[ValidationIssue]:
    """Önkoşulları sağlanmayan zaman serisi kontrollerini SKIPPED olarak üretir."""
    return [
        _issue(
            "duplicate_timestamps",
            Severity.ERROR,
            None,
            f"Yinelenen zaman damgası kontrolü çalıştırılmadı: {reason}",
        ),
        _issue(
            "chronological_order",
            Severity.ERROR,
            None,
            f"Kronolojik sıra kontrolü çalıştırılmadı: {reason}",
        ),
        _issue(
            "frequency_gaps",
            Severity.WARNING,
            None,
            f"Büyük boşluk kontrolü çalıştırılmadı: {reason}",
        ),
        _issue(
            "frequency_short_intervals",
            Severity.WARNING,
            None,
            f"Küçük aralık kontrolü çalıştırılmadı: {reason}",
        ),
        _issue(
            "frequency_irregularities",
            Severity.WARNING,
            None,
            f"Düzensiz aralık kontrolü çalıştırılmadı: {reason}",
        ),
    ]


def validate_dataset(
    dataframe: pd.DataFrame,
    expected_frequency: str = "1h",
) -> ValidationReport:
    """DataFrame'i değiştirmeden AirQualityUCI yapısı ve zaman serisini denetler.

    Args:
        dataframe: Doğrulanacak DataFrame.
        expected_frequency: Pozitif, sabit pandas zaman aralığı (ör. ``1h``).

    Returns:
        Kontrol sonuçlarını ve türetilmiş sınıflandırmaları içeren rapor.

    Raises:
        TypeError: Girdi DataFrame değilse.
        ValueError: Frekans geçersiz, pozitif değil veya sabit değilse.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe bir pandas DataFrame olmalıdır")
    try:
        offset = pd.tseries.frequencies.to_offset(expected_frequency)
        frequency = pd.Timedelta(offset.nanos, unit="ns")
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Beklenen frekans pozitif ve sabit bir zaman aralığı olmalıdır; "
            f"takvim frekansları desteklenmez: {expected_frequency!r}"
        ) from error
    if pd.isna(frequency) or frequency <= _ZERO:
        raise ValueError("Beklenen frekans pozitif bir zaman aralığı olmalıdır")

    checks: list[ValidationIssue] = []
    if len(dataframe) == 0:
        checks.append(
            _issue(
                "non_empty_dataset",
                Severity.ERROR,
                False,
                "DataFrame boş; en az bir satır bekleniyor.",
                {"rows": 0},
                {"rows": "en az 1"},
            )
        )
    else:
        checks.append(
            _issue(
                "non_empty_dataset",
                Severity.ERROR,
                True,
                "DataFrame satır içeriyor.",
                {"rows": len(dataframe)},
                {"rows": "en az 1"},
            )
        )

    actual_columns = tuple(str(column) for column in dataframe.columns)
    expected_set = set(EXPECTED_COLUMNS)
    actual_set = set(actual_columns)
    missing_columns = [
        column for column in EXPECTED_COLUMNS if column not in actual_set
    ]
    extra_columns = [
        column for column in actual_columns if column not in expected_set
    ]
    duplicate_mask = dataframe.columns.duplicated(keep=False)
    duplicate_columns = dataframe.columns[duplicate_mask].tolist()

    checks.extend(
        [
            _issue(
                "duplicate_columns",
                Severity.ERROR,
                not duplicate_columns,
                "Yinelenen sütun adları denetlendi.",
                duplicate_columns,
                [],
            ),
            _issue(
                "missing_columns",
                Severity.ERROR,
                not missing_columns,
                "Beklenen sütunların eksikliği denetlendi.",
                missing_columns,
                [],
            ),
            _issue(
                "extra_columns",
                Severity.ERROR,
                not extra_columns,
                "Beklenmeyen sütunlar denetlendi.",
                extra_columns,
                [],
            ),
            _issue(
                "column_order",
                Severity.ERROR,
                actual_columns == EXPECTED_COLUMNS,
                "Mevcut beklenen sütunların sırası denetlendi.",
                actual_columns,
                EXPECTED_COLUMNS,
            ),
        ]
    )

    numeric_occurrences = {
        column: list(dataframe.columns).count(column)
        for column in _NUMERIC_COLUMNS
    }
    unavailable_numeric = [
        column for column, count in numeric_occurrences.items() if count != 1
    ]
    non_numeric = []
    for column in _NUMERIC_COLUMNS:
        if numeric_occurrences[column] != 1:
            continue
        if not pd.api.types.is_numeric_dtype(dataframe[column].dtype):
            non_numeric.append(
                {"column": column, "dtype": str(dataframe[column].dtype)}
            )
    dtype_passed = (
        False
        if non_numeric
        else None
        if unavailable_numeric
        else True
    )
    checks.append(
        _issue(
            "numeric_dtypes",
            Severity.ERROR,
            dtype_passed,
            "Beklenen ölçüm sütunlarının sayısal veri türleri denetlendi.",
            {"non_numeric": non_numeric, "unavailable": unavailable_numeric},
            "Beklenen ölçüm sütunları sayısal olmalı",
        )
    )

    nan_counts = dataframe.isna().sum()
    for position, column in enumerate(dataframe.columns):
        count = int(nan_counts.iloc[position])
        row_count = len(dataframe)
        checks.append(
            _issue(
                f"nan_values.{column}",
                Severity.WARNING,
                count == 0,
                f"{column!r} sütunundaki gerçek NaN değerleri denetlendi.",
                {
                    "count": count,
                    "percent": count / row_count * 100 if row_count else 0.0,
                    "rows": row_count,
                },
                {"count": 0},
            )
        )

    for column in _NUMERIC_COLUMNS:
        occurrences = numeric_occurrences[column]
        dtype_is_numeric = (
            occurrences == 1
            and pd.api.types.is_numeric_dtype(dataframe[column].dtype)
        )
        sentinel_count = (
            int(dataframe[column].eq(-200).sum()) if dtype_is_numeric else None
        )
        row_count = len(dataframe)
        checks.append(
            _issue(
                f"uci_missing_code.{column}",
                Severity.INFO,
                sentinel_count is not None,
                (
                    f"{column!r} sütunundaki UCI -200 eksik ölçüm kodu sayısı."
                    if sentinel_count is not None
                    else f"{column!r} sütununda sayısal veri bulunmadığı için -200 "
                    "kontrolü çalıştırılmadı."
                ),
                {
                    "count": sentinel_count,
                    "percent": (
                        sentinel_count / row_count * 100
                        if row_count and sentinel_count is not None
                        else 0.0
                        if sentinel_count is not None
                        else None
                    ),
                    "rows": row_count,
                },
                {"missing_code": -200},
            )
        )

    infinite_values = []
    for column in _NUMERIC_COLUMNS:
        if numeric_occurrences[column] != 1:
            continue
        series = dataframe[column]
        if pd.api.types.is_numeric_dtype(series.dtype):
            count = int(series.isin((float("inf"), float("-inf"))).sum())
            if count:
                infinite_values.append({"column": column, "count": count})
    unavailable_for_infinity = sorted(
        set(unavailable_numeric) | {item["column"] for item in non_numeric}
    )
    inf_passed = (
        False
        if infinite_values
        else None
        if unavailable_for_infinity
        else True
    )
    checks.append(
        _issue(
            "infinite_values",
            Severity.ERROR,
            inf_passed,
            "Sayısal sütunlardaki sonsuz değerler denetlendi.",
            {"values": infinite_values, "unavailable": unavailable_for_infinity},
            [],
        )
    )

    date_time_counts = {
        column: list(dataframe.columns).count(column) for column in ("Date", "Time")
    }
    unavailable_datetime = [
        column for column, count in date_time_counts.items() if count != 1
    ]
    if unavailable_datetime:
        reason = f"Date/Time sütunları eksik veya yinelenmiş: {unavailable_datetime}"
        checks.extend(
            [
                _issue(
                    "invalid_date_time",
                    Severity.ERROR,
                    None,
                    f"Tarih/saat değerleri incelenmedi: {reason}",
                    {"unavailable_columns": unavailable_datetime},
                ),
                _issue(
                    "timestamps_created",
                    Severity.ERROR,
                    None,
                    f"Zaman damgaları oluşturulmadı: {reason}",
                    {"created": 0},
                    {"created": "tüm satırlar için"},
                ),
            ]
        )
        checks.extend(_skipped_time_checks(reason))
        return ValidationReport(checks=checks)

    if len(dataframe) == 0:
        reason = "DataFrame boş"
        checks.extend(
            [
                _issue(
                    "invalid_date_time",
                    Severity.ERROR,
                    None,
                    f"Tarih/saat değerleri incelenmedi: {reason}",
                    {"invalid_rows": 0},
                ),
                _issue(
                    "timestamps_created",
                    Severity.ERROR,
                    None,
                    f"Zaman damgaları oluşturulmadı: {reason}",
                    {"created": 0},
                    {"created": "tüm satırlar için"},
                ),
            ]
        )
        checks.extend(_skipped_time_checks(reason))
        return ValidationReport(checks=checks)

    timestamps = _make_timestamps(dataframe)
    invalid_count = int(timestamps.isna().sum())
    all_timestamps_created = invalid_count == 0
    checks.extend(
        [
            _issue(
                "invalid_date_time",
                Severity.ERROR,
                all_timestamps_created,
                "Date ve Time değerlerinin geçerliliği denetlendi.",
                {"invalid_rows": invalid_count},
                {"invalid_rows": 0},
            ),
            _issue(
                "timestamps_created",
                Severity.ERROR,
                all_timestamps_created,
                "Her satır için Date ve Time'dan zaman damgası oluşturuldu.",
                {"created": len(dataframe) - invalid_count, "rows": len(dataframe)},
                {"created": "tüm satırlar için"},
            ),
        ]
    )
    if not all_timestamps_created:
        checks.extend(
            _skipped_time_checks("geçersiz tarih/saat satırları var")
        )
        return ValidationReport(checks=checks)

    duplicate_count = int(timestamps.duplicated(keep=False).sum())
    duplicate_passed = duplicate_count == 0
    checks.append(
        _issue(
            "duplicate_timestamps",
            Severity.ERROR,
            duplicate_passed,
            "Yinelenen zaman damgaları denetlendi.",
            {"rows": duplicate_count},
            {"rows": 0},
        )
    )
    if not duplicate_passed:
        checks.append(
            _issue(
                "chronological_order",
                Severity.ERROR,
                None,
                "Kronolojik sıra kontrolü yinelenen zaman damgaları nedeniyle atlandı.",
            )
        )
        checks.extend(_skipped_frequency_checks("yinelenen zaman damgaları var"))
        return ValidationReport(checks=checks)

    chronological = timestamps.is_monotonic_increasing
    checks.append(
        _issue(
            "chronological_order",
            Severity.ERROR,
            chronological,
            "Zaman damgalarının satır sırasındaki kronolojisi denetlendi.",
            {"monotonic_increasing": chronological},
            {"monotonic_increasing": True},
        )
    )
    if not chronological:
        checks.extend(_skipped_frequency_checks("kronolojik sıra bozuk"))
        return ValidationReport(checks=checks)

    intervals = timestamps.diff().dropna()
    large_intervals = intervals[intervals > frequency]
    short_intervals = intervals[(intervals > _ZERO) & (intervals < frequency)]
    irregular_intervals = large_intervals[
        large_intervals.map(lambda interval: interval.value % frequency.value != 0)
    ]
    checks.extend(
        [
            _issue(
                "frequency_gaps",
                Severity.WARNING,
                large_intervals.empty,
                "Beklenen frekanstan büyük zaman boşlukları denetlendi.",
                [str(value) for value in large_intervals.tolist()],
                {"count": 0},
            ),
            _issue(
                "frequency_short_intervals",
                Severity.WARNING,
                short_intervals.empty,
                "Beklenen frekanstan küçük aralıklar denetlendi.",
                [str(value) for value in short_intervals.tolist()],
                {"count": 0},
            ),
            _issue(
                "frequency_irregularities",
                Severity.WARNING,
                irregular_intervals.empty,
                "Beklenen frekansın tam katı olmayan büyük aralıklar denetlendi.",
                [str(value) for value in irregular_intervals.tolist()],
                {"count": 0},
            ),
        ]
    )
    return ValidationReport(checks=checks)


def _skipped_frequency_checks(reason: str) -> list[ValidationIssue]:
    """Frekans önkoşulu yoksa üç frekans kontrolünü de atlar."""
    return [
        _issue(
            name,
            Severity.WARNING,
            None,
            f"{message} kontrolü çalıştırılmadı: {reason}",
        )
        for name, message in (
            ("frequency_gaps", "Büyük zaman boşluğu"),
            ("frequency_short_intervals", "Küçük zaman aralığı"),
            ("frequency_irregularities", "Düzensiz zaman aralığı"),
        )
    ]

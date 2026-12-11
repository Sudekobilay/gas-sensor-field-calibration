"""Reproducible D0 data audit for the raw AirQualityUCI workbook."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .loader import EXPECTED_COLUMNS, _default_dataset_path, load_dataset
from .time_utils import parse_time_value
from .validator import validate_dataset

SENTINEL = -200
TARGET = "C6H6(GT)"
S2_SENSOR = "PT08.S2(NMHC)"
CO_TARGET = "CO(GT)"
S1_SENSOR = "PT08.S1(CO)"
REFERENCE_GAS_COLUMNS = ("CO(GT)", "NMHC(GT)", "NOx(GT)", "NO2(GT)")
SENSOR_COLUMNS = (
    "PT08.S1(CO)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
)
MEASUREMENT_COLUMNS = tuple(
    column for column in EXPECTED_COLUMNS if column not in ("Date", "Time")
)
HISTORICAL_REFERENCES: dict[str, dict[str, float | int]] = {
    "row_count": {"value": 9357},
    "column_count": {"value": 15},
    "c6h6_s2_jointly_valid": {"value": 8991},
    "c6h6_s2_pearson": {"value": 0.981962},
    "c6h6_s2_spearman": {"value": 1.0},
    "c6h6_missing": {"value": 366},
    "s2_missing": {"value": 366},
    "c6h6_s2_repeated_group_observations": {"value": 7582},
    "co_s1_pearson": {"value": 0.879292},
    "co_s1_spearman": {"value": 0.879418},
}


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _timestamp(date_value: object, time_value: object) -> pd.Timestamp:
    """Combine supported workbook date/time cells using the shared time parser."""
    if isinstance(date_value, (pd.Timestamp, datetime, date)):
        day = pd.Timestamp(date_value).normalize()
    elif isinstance(date_value, str):
        day = pd.to_datetime(date_value.strip(), format="%d/%m/%Y").normalize()
    else:
        raise ValueError(f"Unsupported Date value: {date_value!r}")
    clock, remainder = parse_time_value(time_value)
    if clock.tzinfo is not None:
        raise ValueError("Timezone-aware Time values are unsupported in this dataset")
    return day + pd.Timedelta(
        hours=clock.hour,
        minutes=clock.minute,
        seconds=clock.second,
        microseconds=clock.microsecond,
    ) + remainder


def _timestamps(dataframe: pd.DataFrame) -> pd.Series:
    values: list[pd.Timestamp | pd.NaT] = []
    for date_value, time_value in zip(
        dataframe["Date"].tolist(), dataframe["Time"].tolist(), strict=True
    ):
        try:
            values.append(_timestamp(date_value, time_value))
        except (TypeError, ValueError, OverflowError):
            values.append(pd.NaT)
    return pd.Series(pd.DatetimeIndex(values), index=dataframe.index, name="timestamp")


def _clean_measurements(dataframe: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    return dataframe.loc[:, columns].replace(SENTINEL, np.nan)


def _correlation(left: pd.Series, right: pd.Series, method: str) -> float | None:
    if len(left) < 2:
        return None
    value = left.corr(right, method=method)
    return None if pd.isna(value) else float(value)


def _pair_analysis(
    dataframe: pd.DataFrame,
    timestamps: pd.Series,
    reference_column: str,
    sensor_column: str,
) -> dict[str, Any]:
    valid = _clean_measurements(dataframe, (reference_column, sensor_column)).dropna()
    reference = valid[reference_column]
    sensor = valid[sensor_column]
    groups = valid.groupby(sensor_column, sort=False)[reference_column].agg(
        observations="size", distinct_reference_values="nunique"
    )
    repeated = groups[groups["observations"] > 1]
    multi_reference = repeated[repeated["distinct_reference_values"] > 1]

    transitions: list[tuple[float, float]] = []
    for position in range(1, len(dataframe)):
        previous_time = timestamps.iloc[position - 1]
        current_time = timestamps.iloc[position]
        if pd.isna(previous_time) or pd.isna(current_time):
            continue
        if current_time - previous_time != pd.Timedelta(hours=1):
            continue
        previous = dataframe.iloc[position - 1]
        current = dataframe.iloc[position]
        previous_reference = previous[reference_column]
        current_reference = current[reference_column]
        previous_sensor = previous[sensor_column]
        current_sensor = current[sensor_column]
        if any(
            pd.isna(value) or value == SENTINEL
            for value in (
                previous_reference,
                current_reference,
                previous_sensor,
                current_sensor,
            )
        ):
            continue
        transitions.append(
            (float(current_sensor - previous_sensor), float(current_reference - previous_reference))
        )

    monthly: list[dict[str, Any]] = []
    month_values = timestamps.dt.to_period("M")
    for month in sorted(month_values.dropna().unique()):
        positions = month_values[month_values == month].index
        monthly_valid = _clean_measurements(
            dataframe.loc[positions], (reference_column, sensor_column)
        ).dropna()
        monthly.append(
            {
                "month": str(month),
                "jointly_valid_observations": int(len(monthly_valid)),
                "pearson": _correlation(
                    monthly_valid[reference_column],
                    monthly_valid[sensor_column],
                    "pearson",
                ),
                "spearman": _correlation(
                    monthly_valid[reference_column],
                    monthly_valid[sensor_column],
                    "spearman",
                ),
            }
        )

    sensor_deltas = np.asarray([pair[0] for pair in transitions], dtype=np.float64)
    reference_deltas = np.asarray([pair[1] for pair in transitions], dtype=np.float64)
    increasing_sensor = sensor_deltas > 0
    repeated_observations = int(repeated["observations"].sum())
    return {
        "reference_column": reference_column,
        "sensor_column": sensor_column,
        "jointly_valid_observations": int(len(valid)),
        "pearson": _correlation(reference, sensor, "pearson"),
        "spearman": _correlation(reference, sensor, "spearman"),
        "distinct_reference_values": int(reference.nunique()),
        "distinct_sensor_values": int(sensor.nunique()),
        "repeated_sensor_value_groups": int(len(repeated)),
        "observations_in_repeated_sensor_groups": repeated_observations,
        "repeated_sensor_groups_mapping_to_multiple_reference_values": int(
            len(multi_reference)
        ),
        "each_repeated_sensor_value_maps_to_one_reference_value": bool(
            multi_reference.empty
        ),
        "adjacent_valid_hourly_transitions": int(len(transitions)),
        "transitions_where_sensor_increases": int(increasing_sensor.sum()),
        "sensor_increases_while_reference_decreases": int(
            (increasing_sensor & (reference_deltas < 0)).sum()
        ),
        "monthly_correlations": monthly,
    }


def _missing_analysis(dataframe: pd.DataFrame, timestamps: pd.Series) -> dict[str, Any]:
    by_column: dict[str, dict[str, int | float]] = {}
    missing_masks: dict[str, pd.Series] = {}
    monthly: list[dict[str, Any]] = []
    months = timestamps.dt.to_period("M")

    for column in MEASUREMENT_COLUMNS:
        values = dataframe[column]
        sentinel_count = int(values.eq(SENTINEL).sum())
        nan_count = int(values.isna().sum())
        missing_count = sentinel_count + nan_count
        by_column[column] = {
            "sentinel_count": sentinel_count,
            "sentinel_percent": sentinel_count / len(dataframe) * 100,
            "actual_nan_count": nan_count,
            "missing_count": missing_count,
            "missing_percent": missing_count / len(dataframe) * 100,
            "valid_observation_count": len(dataframe) - missing_count,
        }
        missing_masks[column] = values.eq(SENTINEL) | values.isna()
        for month in sorted(months.dropna().unique()):
            positions = months[months == month].index
            month_values = values.loc[positions]
            month_sentinels = int(month_values.eq(SENTINEL).sum())
            month_nans = int(month_values.isna().sum())
            month_missing = month_sentinels + month_nans
            monthly.append(
                {
                    "month": str(month),
                    "column": column,
                    "row_count": int(len(month_values)),
                    "sentinel_count": month_sentinels,
                    "sentinel_percent": (
                        month_sentinels / len(month_values) * 100
                        if len(month_values)
                        else 0.0
                    ),
                    "actual_nan_count": month_nans,
                    "missing_count": month_missing,
                    "missing_percent": (
                        month_missing / len(month_values) * 100
                        if len(month_values)
                        else 0.0
                    ),
                    "valid_observation_count": int(
                        len(month_values) - month_sentinels - month_nans
                    ),
                }
            )

    reference_and_sensor_columns = (
        *REFERENCE_GAS_COLUMNS,
        *SENSOR_COLUMNS,
    )
    missing_timestamp_sets = {
        column: set(timestamps.loc[mask].dropna().tolist())
        for column, mask in missing_masks.items()
    }
    c6h6_timestamps = missing_timestamp_sets[TARGET]
    s2_timestamps = missing_timestamp_sets[S2_SENSOR]
    comparisons: list[dict[str, Any]] = []
    for column in reference_and_sensor_columns:
        column_timestamps = missing_timestamp_sets[column]
        comparisons.append(
            {
                "column": column,
                "missing_timestamps": len(column_timestamps),
                "shared_with_c6h6_missing": len(column_timestamps & c6h6_timestamps),
                "identical_to_c6h6_missing_set": column_timestamps == c6h6_timestamps,
                "shared_with_s2_missing": len(column_timestamps & s2_timestamps),
                "identical_to_s2_missing_set": column_timestamps == s2_timestamps,
            }
        )

    return {
        "by_column": by_column,
        "monthly_by_column": monthly,
        "c6h6_s2_timestamp_overlap": {
            "c6h6_missing_timestamps": len(c6h6_timestamps),
            "s2_missing_timestamps": len(s2_timestamps),
            "shared_missing_timestamps": len(c6h6_timestamps & s2_timestamps),
            "missing_only_in_c6h6": len(c6h6_timestamps - s2_timestamps),
            "missing_only_in_s2": len(s2_timestamps - c6h6_timestamps),
            "sets_are_identical": c6h6_timestamps == s2_timestamps,
        },
        "reference_and_sensor_pattern_comparison": comparisons,
    }


def _descriptive_statistics(dataframe: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    columns = (TARGET, S2_SENSOR, S1_SENSOR)
    cleaned = _clean_measurements(dataframe, columns)
    statistics: dict[str, dict[str, float | int]] = {}
    for column in columns:
        values = cleaned[column].dropna()
        statistics[column] = {
            "count": int(values.count()),
            "mean": float(values.mean()),
            "standard_deviation_sample": float(values.std(ddof=1)),
            "minimum": float(values.min()),
            "q25": float(values.quantile(0.25)),
            "median": float(values.median()),
            "q75": float(values.quantile(0.75)),
            "maximum": float(values.max()),
        }
    return statistics


def _dataset_identity(dataframe: pd.DataFrame, timestamps: pd.Series) -> dict[str, Any]:
    valid_timestamps = timestamps.dropna()
    deltas = valid_timestamps.diff().dropna()
    positive_deltas = deltas[deltas > pd.Timedelta(0)]
    frequency = (
        positive_deltas.value_counts().sort_values(ascending=False).index[0]
        if len(positive_deltas)
        else None
    )
    intervals: list[int] = []
    if frequency is not None:
        intervals = [int(value.value) for value in positive_deltas]
    frequency_ns = None if frequency is None else int(frequency.value)
    missing_interval_count = (
        0
        if not frequency_ns
        else sum(max(delta_ns // frequency_ns - 1, 0) for delta_ns in intervals)
    )
    all_deltas = [int(value.value) for value in deltas]
    irregular_count = (
        0 if frequency_ns is None else sum(delta_ns != frequency_ns for delta_ns in all_deltas)
    )
    return {
        "row_count": int(len(dataframe)),
        "column_count": int(len(dataframe.columns)),
        "columns_in_order": [str(column) for column in dataframe.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in dataframe.dtypes.items()},
        "first_timestamp": None if valid_timestamps.empty else valid_timestamps.iloc[0].isoformat(),
        "last_timestamp": None if valid_timestamps.empty else valid_timestamps.iloc[-1].isoformat(),
        "invalid_timestamp_rows": int(timestamps.isna().sum()),
        "duplicate_timestamps": int(valid_timestamps.duplicated().sum()),
        "chronological_order_violations": int(sum(delta <= 0 for delta in all_deltas)),
        "timestamp_interval_count": int(len(deltas)),
        "modal_timestamp_frequency": None if frequency is None else str(frequency),
        "irregular_interval_count_vs_modal_frequency": int(irregular_count),
        "missing_intervals_inferred_from_modal_frequency": int(missing_interval_count),
    }


def _historical_comparison(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    identity = report["dataset_identity"]
    missing = report["missing_values"]["by_column"]
    benzene = report["relationships"]["c6h6_s2"]
    co = report["relationships"]["co_s1"]
    observed: dict[str, float | int] = {
        "row_count": identity["row_count"],
        "column_count": identity["column_count"],
        "c6h6_s2_jointly_valid": benzene["jointly_valid_observations"],
        "c6h6_s2_pearson": benzene["pearson"],
        "c6h6_s2_spearman": benzene["spearman"],
        "c6h6_missing": missing[TARGET]["sentinel_count"],
        "s2_missing": missing[S2_SENSOR]["sentinel_count"],
        "c6h6_s2_repeated_group_observations": benzene[
            "observations_in_repeated_sensor_groups"
        ],
        "co_s1_pearson": co["pearson"],
        "co_s1_spearman": co["spearman"],
    }
    comparisons = []
    for metric, historic in HISTORICAL_REFERENCES.items():
        reference = historic["value"]
        value = observed[metric]
        tolerance = 1e-6 if isinstance(reference, float) else 0
        comparisons.append(
            {
                "metric": metric,
                "historical_reference": reference,
                "calculated_value": value,
                "difference": float(value - reference),
                "matches_within_tolerance": abs(value - reference) <= tolerance,
                "tolerance": tolerance,
            }
        )
    return comparisons


def analyze_dataframe(
    dataframe: pd.DataFrame,
    *,
    source_path: str,
    source_sha256: str,
    worksheet: str,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Analyze an already loaded workbook sheet and return JSON-safe results."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame")
    if tuple(dataframe.columns) != EXPECTED_COLUMNS:
        raise ValueError("DataFrame columns do not match the AirQualityUCI schema")

    timestamps = _timestamps(dataframe)
    validation = validate_dataset(dataframe)
    report: dict[str, Any] = {
        "report_schema_version": 1,
        "generated_at_utc": generated_at
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "path_relative_to_repository": source_path,
            "sha256": source_sha256,
            "worksheet": worksheet,
        },
        "dataset_identity": _dataset_identity(dataframe, timestamps),
        "validation": {
            "is_valid": validation.is_valid,
            "summary": validation.summary,
            "checks": [
                {
                    "name": check.name,
                    "severity": check.severity.value,
                    "status": check.status.value,
                    "message": check.message,
                    "observed": check.observed,
                    "expected": check.expected,
                }
                for check in validation.checks
            ],
        },
        "missing_values": _missing_analysis(dataframe, timestamps),
        "relationships": {
            "c6h6_s2": _pair_analysis(dataframe, timestamps, TARGET, S2_SENSOR),
            "co_s1": _pair_analysis(dataframe, timestamps, CO_TARGET, S1_SENSOR),
        },
        "descriptive_statistics": _descriptive_statistics(dataframe),
        "calculation_definitions": {
            "missing": "-200 ve gerçek NaN eksik kabul edilir; geçerli sayım her ikisini de dışlar.",
            "correlations": "Pearson ve Spearman, iki sütunda da geçerli gözlemlerle hesaplanır; -200 dışlanır.",
            "repeated_sensor_groups": "Birden fazla ortak geçerli satırda bulunan sensör değerleri gruplanır; gözlem sayısı bu gruplardaki satırların toplamıdır.",
            "functional_dependency": "Her tekrarlanan sensör değeri için farklı referans değerleri sayılır; bu zamansal bir test değildir.",
            "temporal_transitions": "Kaynakta ardışık satırlar arasında timestamp farkı tam bir saat olan ve iki uçtaki dört ölçümü de geçerli çiftler; artış/azalış katı eşitsizlikle belirlenir.",
            "monthly_correlations": "Pearson ve Spearman, timestamp takvim ayına göre gruplanmış ortak geçerli gözlemlerle yeniden hesaplanır.",
            "timestamp_frequency": "Ardışık geçerli timestamp'ler arasındaki pozitif farkların modu. Düzensiz aralıklar bu moddan farklıdır. Pozitif boşluklardaki eksik aralıklar, modal frekansa göre atlanan zaman dilimlerinin sayısıdır.",
            "descriptive_statistics": "-200 ve NaN çıkarılır; standart sapma örnek standart sapmasıdır (ddof=1).",
            "missing_timestamp_overlap": "Bir sütun için değer -200 veya NaN ise satır timestamp'i eksik sayılır; kümeler satır indeksine değil timestamp değerlerine göre karşılaştırılır.",
        },
        "warnings_and_limitations": [
            "Güçlü korelasyon veya fonksiyonel bağımlılık, değerlerden hangisinin fiziksel olarak ölçüldüğünü, diğer sütundan hesaplandığını ya da ortak bir işlem hattından geldiğini belirlemez.",
            "Bu denetim sızıntının yönünü kanıtlamaz. Ölçüm kökeni yetkili veri dokümantasyonu veya edinim kayıtlarıyla doğrulanmalıdır.",
            "Aylık sonuçlar betimseldir; zamansal otokorelasyonu veya korelasyon kestirimlerinin belirsizliğini hesaba katmaz.",
            "Tarihsel değerler yalnızca karşılaştırma referansıdır; hesaplanan güncel değerler çalışma anında Excel dosyasından üretilir.",
        ],
        "scientific_interpretation": {
            "observed_evidence": [
                "İkili ilişki, tekrar eden değer eşleşmesi, zamansal geçiş ve eksik zaman örtüşmesi bu çalışma kitabında gözlenen örüntülerdir.",
                "CO-S1 sonucu kontrol karşılaştırmasıdır; çiftlerden herhangi birinin bağımsız olduğunu kanıtlamaz.",
            ],
            "unverified_hypotheses": [
                "C6H6(GT), PT08.S2(NMHC) ile güçlü ilişki gösteren bağımsız bir referans ölçümü olabilir.",
                "C6H6(GT), PT08.S2(NMHC) değerinden türetilmiş olabilir veya iki sütun ortak bir ölçüm/işlem kaynağını paylaşabilir.",
            ],
        },
    }
    report["historical_comparison"] = _historical_comparison(report)
    return json.loads(
        json.dumps(report, ensure_ascii=False, allow_nan=False)
    )


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a human-readable report from the machine-readable report object."""
    identity = report["dataset_identity"]
    missing = report["missing_values"]
    relationships = report["relationships"]
    stats = report["descriptive_statistics"]
    lines = [
        "# D0 AirQualityUCI Veri Denetimi",
        "",
        f"- **Üretim zamanı (UTC):** {report['generated_at_utc']}",
        f"- **Kaynak:** `{report['source']['path_relative_to_repository']}`",
        f"- **Çalışma sayfası:** `{report['source']['worksheet']}`",
        f"- **SHA-256:** `{report['source']['sha256']}`",
        "",
        "## A. Dosya ve veri kümesi kimliği",
        "",
        f"- Boyut: {identity['row_count']:,} satır × {identity['column_count']} sütun",
        f"- İlk/son zaman: {identity['first_timestamp']} — {identity['last_timestamp']}",
        f"- Mod zaman aralığı: {identity['modal_timestamp_frequency']}",
        f"- Timestamp aralığı sayısı: {identity['timestamp_interval_count']}",
        f"- Yinelenen zaman damgası: {identity['duplicate_timestamps']}",
        f"- Kronolojik sıra ihlali: {identity['chronological_order_violations']}",
        f"- Mod aralığa göre düzensiz aralık: {identity['irregular_interval_count_vs_modal_frequency']}",
        f"- Pozitif boşluklarda çıkarılan eksik zaman aralığı: {identity['missing_intervals_inferred_from_modal_frequency']}",
        f"- Geçersiz timestamp satırı: {identity['invalid_timestamp_rows']}",
        f"- Validator: {report['validation']['summary']}",
        "",
        "Sütun sırası: " + ", ".join(f"`{name}`" for name in identity["columns_in_order"]),
        "",
        "| Sütun | Veri tipi |",
        "|---|---|",
        *[
            f"| `{column}` | `{dtype}` |"
            for column, dtype in identity["dtypes"].items()
        ],
        "",
        "## B. Eksik değerler",
        "",
        "`-200` sentinel olarak eksik sayıldı; geçerli sayım sentinel ve gerçek NaN hücrelerini dışlar. Yüzdelerin paydası sütun için toplam satır sayısıdır.",
        "",
        "| Ölçüm | -200 | Sentinel % | Gerçek NaN | Toplam eksik | Eksik % | Geçerli |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for column, values in missing["by_column"].items():
        lines.append(
            f"| `{column}` | {values['sentinel_count']:,} | {values['sentinel_percent']:.4f}% | {values['actual_nan_count']:,} | {values['missing_count']:,} | {values['missing_percent']:.4f}% | {values['valid_observation_count']:,} |"
        )
    lines.extend(
        [
            "",
            "### Aylık eksiklik",
            "",
            "| Ay | Sütun | Satır | Sentinel | Sentinel % | Gerçek NaN | Toplam eksik | Eksik % | Geçerli |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in missing["monthly_by_column"]:
        lines.append(
            f"| {row['month']} | `{row['column']}` | {row['row_count']} | {row['sentinel_count']} | {row['sentinel_percent']:.4f}% | {row['actual_nan_count']} | {row['missing_count']} | {row['missing_percent']:.4f}% | {row['valid_observation_count']} |"
        )
    lines.extend(["", "## C. C6H6(GT)–PT08.S2(NMHC)", ""])
    c6 = relationships["c6h6_s2"]
    lines.extend(_relationship_markdown(c6))
    lines.extend(
        [
            "### Aylık korelasyonlar",
            "",
            "| Ay | Ortak geçerli | Pearson | Spearman |",
            "|---|---:|---:|---:|",
        ]
    )
    for month in c6["monthly_correlations"]:
        lines.append(
            f"| {month['month']} | {month['jointly_valid_observations']:,} | {_fmt(month['pearson'])} | {_fmt(month['spearman'])} |"
        )
    overlap = missing["c6h6_s2_timestamp_overlap"]
    lines.extend(
        [
            "",
            "## D. Eksik timestamp örtüşmesi",
            "",
            f"- C6H6 eksik: {overlap['c6h6_missing_timestamps']:,}; S2 eksik: {overlap['s2_missing_timestamps']:,}.",
            f"- Ortak eksik: {overlap['shared_missing_timestamps']:,}; yalnız C6H6: {overlap['missing_only_in_c6h6']:,}; yalnız S2: {overlap['missing_only_in_s2']:,}.",
            f"- Eksik timestamp kümeleri aynı: **{overlap['sets_are_identical']}**.",
            "",
            "| Sütun | Eksik | C6H6 ile ortak | C6H6 kümesi aynı | S2 ile ortak | S2 kümesi aynı |",
            "|---|---:|---:|:---:|---:|:---:|",
        ]
    )
    for row in missing["reference_and_sensor_pattern_comparison"]:
        lines.append(
            f"| `{row['column']}` | {row['missing_timestamps']:,} | {row['shared_with_c6h6_missing']:,} | {row['identical_to_c6h6_missing_set']} | {row['shared_with_s2_missing']:,} | {row['identical_to_s2_missing_set']} |"
        )
    lines.extend(["", "## E. Kontrol: CO(GT)–PT08.S1(CO)", ""])
    lines.extend(_relationship_markdown(relationships["co_s1"]))
    lines.extend(
        [
            "### Aylık CO-S1 korelasyonları",
            "",
            "| Ay | Ortak geçerli | Pearson | Spearman |",
            "|---|---:|---:|---:|",
        ]
    )
    for month in relationships["co_s1"]["monthly_correlations"]:
        lines.append(
            f"| {month['month']} | {month['jointly_valid_observations']:,} | {_fmt(month['pearson'])} | {_fmt(month['spearman'])} |"
        )
    lines.extend(
        [
            "",
            "## F. Betimsel istatistikler",
            "",
            "`-200` ve NaN çıkarıldı; standart sapma örnek standart sapmasıdır (`ddof=1`).",
            "",
            "| Sütun | n | Ortalama | Std. sapma | Min | Q1 | Medyan | Q3 | Maks |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for column, values in stats.items():
        lines.append(
            f"| `{column}` | {values['count']:,} | {values['mean']:.6f} | {values['standard_deviation_sample']:.6f} | {values['minimum']:.6f} | {values['q25']:.6f} | {values['median']:.6f} | {values['q75']:.6f} | {values['maximum']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## G. Tarihsel değerlerle karşılaştırma",
            "",
            "Tarihsel değerler yalnızca karşılaştırma referansıdır; bu raporun hesaplanan sütunu her çalıştırmada ham Excel’den üretilir.",
            "",
            "| Ölçüt | Tarihsel referans | Bu çalışma | Fark | Uyum |",
            "|---|---:|---:|---:|:---:|",
        ]
    )
    for row in report["historical_comparison"]:
        lines.append(
            f"| `{row['metric']}` | {row['historical_reference']} | {row['calculated_value']} | {row['difference']:.9g} | {row['matches_within_tolerance']} |"
        )
    lines.extend(
        [
            "",
            "## H. Yorum, sınırlılıklar ve açık hipotezler",
            "",
            "### Gözlenen kanıt",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in report["scientific_interpretation"]["observed_evidence"])
    lines.extend(["", "### Doğrulanmamış hipotezler", ""])
    lines.extend(f"- {item}" for item in report["scientific_interpretation"]["unverified_hypotheses"])
    lines.extend(["", "### Uyarılar ve sınırlılıklar", ""])
    lines.extend(f"- {item}" for item in report["warnings_and_limitations"])
    lines.extend(
        [
            "",
            "### Hesaplama tanımları",
            "",
        ]
    )
    lines.extend(
        f"- **{key}:** {value}"
        for key, value in report["calculation_definitions"].items()
    )
    lines.append("")
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.6f}"


def _relationship_markdown(relationship: Mapping[str, Any]) -> list[str]:
    return [
        f"- Ortak geçerli gözlem: {relationship['jointly_valid_observations']:,}",
        f"- Pearson: {_fmt(relationship['pearson'])}; Spearman: {_fmt(relationship['spearman'])}",
        f"- Farklı referans/sensör değeri: {relationship['distinct_reference_values']:,} / {relationship['distinct_sensor_values']:,}",
        f"- Tekrarlanan sensör değeri grubu: {relationship['repeated_sensor_value_groups']:,}; bu gruplardaki gözlem: {relationship['observations_in_repeated_sensor_groups']:,}",
        f"- Tekrarlanan sensör değeri her zaman tek referans değerine eşleniyor: {relationship['each_repeated_sensor_value_maps_to_one_reference_value']}; çoklu referanslı grup: {relationship['repeated_sensor_groups_mapping_to_multiple_reference_values']:,}",
        f"- Ardışık geçerli saatlik geçiş: {relationship['adjacent_valid_hourly_transitions']:,}; sensör artışı: {relationship['transitions_where_sensor_increases']:,}; bu artışlarda referans düşüşü: {relationship['sensor_increases_while_reference_decreases']:,}",
        "",
    ]


def write_reports(report: Mapping[str, Any], json_path: str | Path, markdown_path: str | Path) -> None:
    """Write JSON and Markdown reports to caller-selected paths."""
    json_target = Path(json_path)
    markdown_target = Path(markdown_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    markdown_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_target.write_text(render_markdown(report), encoding="utf-8")


def run_d0_audit(
    workbook_path: str | Path | None = None,
    *,
    json_path: str | Path | None = None,
    markdown_path: str | Path | None = None,
    worksheet: str = "AirQualityUCI",
) -> dict[str, Any]:
    """Load the raw workbook, audit it, and write default research reports."""
    repository_root = Path(__file__).resolve().parents[2]
    workbook = Path(workbook_path) if workbook_path is not None else _default_dataset_path()
    relative_path = workbook.resolve().relative_to(repository_root.resolve()).as_posix()
    dataframe = load_dataset(path=workbook, sheet_name=worksheet)
    report = analyze_dataframe(
        dataframe,
        source_path=relative_path,
        source_sha256=sha256_file(workbook),
        worksheet=worksheet,
    )
    output_json = Path(json_path) if json_path is not None else repository_root / "Arastirma" / "05_D0_Denetim_Raporu.json"
    output_markdown = Path(markdown_path) if markdown_path is not None else repository_root / "Arastirma" / "05_D0_Denetim_Raporu.md"
    write_reports(report, output_json, output_markdown)
    return report


if __name__ == "__main__":
    result = run_d0_audit()
    print(f"D0 audit reports written; rows={result['dataset_identity']['row_count']}")

"""AirQualityUCI verisini hedef ve özellik seçimine göre hazırlar."""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from .loader import EXPECTED_COLUMNS

_MEASUREMENT_COLUMNS = tuple(
    column for column in EXPECTED_COLUMNS if column not in ("Date", "Time")
)
_REFERENCE_GAS_COLUMNS = ("CO(GT)", "NMHC(GT)", "NOx(GT)", "NO2(GT)")
_DEFAULT_FEATURE_COLUMNS = (
    "PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)",
    "PT08.S5(O3)", "T", "RH", "AH",
)
_MISSING_SUMMARY_COLUMNS = (
    "sentinel_count",
    "nan_count",
    "missing_count",
    "missing_percent",
)


@dataclass
class PreparedDataset:
    """Özellikleri, hedefi, zamanı ve eksiklik özetini bir arada taşır."""

    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame
    missing_summary: pd.DataFrame
    target_column: str
    input_rows: int
    output_rows: int
    dropped_target_rows: int
    experiment_type: str = "primary"


def _validate_dataframe(dataframe: object) -> None:
    """Girdi türünü, şemayı, ölçüm türlerini ve sonsuz değerleri doğrular."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe bir pandas DataFrame olmalıdır")
    if dataframe.empty:
        raise ValueError("DataFrame boş olamaz")

    actual_columns = tuple(dataframe.columns)
    if dataframe.columns.has_duplicates:
        duplicates = dataframe.columns[dataframe.columns.duplicated()].tolist()
        raise ValueError(f"Yinelenen sütun adları bulundu: {duplicates}")
    if actual_columns != EXPECTED_COLUMNS:
        missing = [name for name in EXPECTED_COLUMNS if name not in actual_columns]
        extra = [name for name in actual_columns if name not in EXPECTED_COLUMNS]
        details = []
        if missing:
            details.append(f"eksik sütunlar: {missing}")
        if extra:
            details.append(f"fazladan sütunlar: {extra}")
        if not missing and not extra:
            details.append("sütun sırası beklenen sıradan farklı")
        raise ValueError("Sütun şeması geçersiz; " + "; ".join(details))

    non_numeric = [
        column
        for column in _MEASUREMENT_COLUMNS
        if not pd.api.types.is_numeric_dtype(dataframe[column].dtype)
    ]
    if non_numeric:
        raise ValueError(f"Sayısal olması gereken ölçüm sütunları: {non_numeric}")

    infinite = [
        column
        for column in _MEASUREMENT_COLUMNS
        if dataframe[column].isin((float("inf"), float("-inf"))).any()
    ]
    if infinite:
        raise ValueError(f"Ölçüm sütunlarında sonsuz değer bulundu: {infinite}")


def _validate_features(
    target_column: str,
    feature_columns: Sequence[str] | None,
    allow_c6h6_s2_sensitivity: bool,
) -> list[str]:
    """Hedef ve özellik seçimlerini doğrular, özellik sırasını korur."""
    if not isinstance(target_column, str):
        raise TypeError("target_column bir sütun adı metni olmalıdır")
    if target_column not in _MEASUREMENT_COLUMNS:
        raise ValueError(
            f"target_column sayısal bir ölçüm sütunu olmalıdır: {target_column!r}"
        )

    if not isinstance(allow_c6h6_s2_sensitivity, bool):
        raise TypeError("allow_c6h6_s2_sensitivity must be a boolean")
    if feature_columns is None:
        if allow_c6h6_s2_sensitivity:
            raise ValueError("S2 sensitivity requires an explicit feature_columns list")
        return [
            column for column in _DEFAULT_FEATURE_COLUMNS
            if column != target_column
            and not (target_column == "C6H6(GT)" and column == "PT08.S2(NMHC)")
        ]
    if isinstance(feature_columns, (str, bytes)) or not isinstance(
        feature_columns, Sequence
    ):
        raise TypeError("feature_columns sıralı bir sütun adı listesi olmalıdır")
    if not feature_columns:
        raise ValueError("feature_columns boş olamaz")
    if any(not isinstance(column, str) for column in feature_columns):
        raise TypeError("feature_columns içindeki her değer sütun adı metni olmalıdır")

    features = list(feature_columns)
    duplicates = sorted(
        {column for column in features if features.count(column) > 1}
    )
    if duplicates:
        raise ValueError(f"Tekrarlanan özellik sütunları: {duplicates}")
    invalid = [column for column in features if column not in _MEASUREMENT_COLUMNS]
    if invalid:
        raise ValueError(f"Geçersiz özellik sütunları: {invalid}")
    if target_column in features:
        raise ValueError("Hedef sütun özellikler arasında bulunamaz")
    forbidden_reference_columns = [
        column for column in features if column in _REFERENCE_GAS_COLUMNS
    ]
    if forbidden_reference_columns:
        raise ValueError(
            "Reference gas measurements cannot be used as features: "
            f"{forbidden_reference_columns}"
        )
    includes_c6h6_s2 = (
        target_column == "C6H6(GT)" and "PT08.S2(NMHC)" in features
    )
    if includes_c6h6_s2 and not allow_c6h6_s2_sensitivity:
        raise ValueError(
            "PT08.S2(NMHC) for C6H6(GT) requires "
            "allow_c6h6_s2_sensitivity=True for a controlled sensitivity experiment"
        )
    if allow_c6h6_s2_sensitivity and not includes_c6h6_s2:
        raise ValueError(
            "Sensitivity flag requires target C6H6(GT) and explicit PT08.S2(NMHC)"
        )
    return features


def prepare_dataset(
    dataframe: pd.DataFrame,
    target_column: str,
    feature_columns: Sequence[str] | None = None,
    *,
    allow_c6h6_s2_sensitivity: bool = False,
) -> PreparedDataset:
    """Ham DataFrame'i temizleme/imputasyon yapmadan X, y ve metadata'ya ayırır.

    -200 kodu yalnızca ölçüm sütunlarında NaN'a çevrilir. Hedefi eksik satırlar
    çıkarılır; özellik eksiklikleri korunur. Girdi DataFrame değiştirilmez.

    Args:
        dataframe: Tam AirQualityUCI sütun şemasına sahip ham DataFrame.
        target_column: Tahmin edilecek sayısal ölçüm sütunu.
        feature_columns: İsteğe bağlı, sırası korunacak ölçüm sütunları.

    Returns:
        X, y, Date/Time metadata'sı ve kaynak eksiklik özetini içeren sonuç.

    Raises:
        TypeError: DataFrame, hedef adı veya özellik listesi türü geçersizse.
        ValueError: Şema, hedef/özellik seçimi veya ölçüm değerleri geçersizse.
    """
    _validate_dataframe(dataframe)
    features = _validate_features(
        target_column, feature_columns, allow_c6h6_s2_sensitivity
    )

    input_rows = len(dataframe)
    working = dataframe.copy(deep=True)
    missing_summary = pd.DataFrame(index=_MEASUREMENT_COLUMNS)
    measurement_columns = list(_MEASUREMENT_COLUMNS)
    sentinel_counts = working.loc[:, measurement_columns].eq(-200).sum()
    nan_counts = working.loc[:, measurement_columns].isna().sum()
    missing_counts = sentinel_counts + nan_counts
    missing_summary["sentinel_count"] = sentinel_counts.astype("int64")
    missing_summary["nan_count"] = nan_counts.astype("int64")
    missing_summary["missing_count"] = missing_counts.astype("int64")
    missing_summary["missing_percent"] = missing_counts / input_rows * 100
    missing_summary = missing_summary.loc[:, _MISSING_SUMMARY_COLUMNS]

    for column in _MEASUREMENT_COLUMNS:
        working[column] = working[column].mask(
            working[column].eq(-200), other=float("nan")
        )

    keep_positions = working[target_column].notna().to_numpy()
    output_rows = int(keep_positions.sum())
    dropped_target_rows = input_rows - output_rows
    if output_rows == 0:
        raise ValueError(f"Hedef sütununda geçerli değer yok: {target_column!r}")

    X = working.loc[:, features].iloc[keep_positions].copy()
    y = working[target_column].iloc[keep_positions].copy()
    metadata = working.loc[:, ["Date", "Time"]].iloc[keep_positions].copy()

    if output_rows + dropped_target_rows != input_rows:
        raise RuntimeError("Hazırlama sonrası satır sayısı eşitliği sağlanamadı")

    return PreparedDataset(
        X=X,
        y=y,
        metadata=metadata,
        missing_summary=missing_summary,
        target_column=target_column,
        input_rows=input_rows,
        output_rows=output_rows,
        dropped_target_rows=dropped_target_rows,
        experiment_type=(
            "c6h6_s2_sensitivity"
            if allow_c6h6_s2_sensitivity
            else "primary"
        ),
    )

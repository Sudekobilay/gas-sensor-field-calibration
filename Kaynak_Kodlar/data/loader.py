"""YSA-Projesi için ham AirQualityUCI Excel verisini yükleme yardımcıları."""

import hashlib
import os
from pathlib import Path

import pandas as pd

EXPECTED_COLUMNS: tuple[str, ...] = (
    "Date",
    "Time",
    "CO(GT)",
    "PT08.S1(CO)",
    "NMHC(GT)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
)


def _default_dataset_path() -> Path:
    """Döndürür ham Excel dosyasının proje köküne göre varsayılan yolunu."""
    project_root = Path(__file__).resolve().parents[2]
    return project_root / "Veri_Seti" / "raw" / "AirQualityUCI.xlsx"


def dataset_source_metadata(path: str | Path | None = None) -> dict[str, str]:
    """Return repository-relative source path and SHA-256 for the actual file."""
    source_path = Path(path) if path is not None else _default_dataset_path()
    try:
        resolved_path = source_path.resolve(strict=True)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"AirQualityUCI Excel dosyası bulunamadı: {source_path}"
        ) from error
    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"AirQualityUCI Excel dosyası bulunamadı: {resolved_path}"
        )

    repository_root = Path(__file__).resolve().parents[2]
    relative_path = Path(os.path.relpath(resolved_path, repository_root)).as_posix()
    digest = hashlib.sha256()
    with resolved_path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"repository_relative_path": relative_path, "sha256": digest.hexdigest()}


def _validate_columns(columns: pd.Index) -> None:
    """Sütun adlarını ve sıralarını beklenen AirQualityUCI şemasıyla karşılaştırır."""
    actual = tuple(str(column) for column in columns)
    if actual == EXPECTED_COLUMNS:
        return

    expected_set = set(EXPECTED_COLUMNS)
    actual_set = set(actual)
    missing = [column for column in EXPECTED_COLUMNS if column not in actual_set]
    extra = [column for column in actual if column not in expected_set]
    details: list[str] = []
    if missing:
        details.append(f"eksik sütunlar: {missing}")
    if extra:
        details.append(f"fazladan sütunlar: {extra}")
    if not missing and not extra:
        details.append("sütun sırası beklenen sıradan farklı")
    details.append(f"beklenen sıra: {list(EXPECTED_COLUMNS)}")
    details.append(f"bulunan sıra: {list(actual)}")
    raise ValueError("Excel sütun şeması geçersiz; " + "; ".join(details))


def load_dataset(
    path: str | Path | None = None,
    sheet_name: str = "AirQualityUCI",
) -> pd.DataFrame:
    """AirQualityUCI sayfasını ham biçimde yükler ve beklenen sütun şemasını doğrular.

    Args:
        path: Excel dosyasının yolu. Verilmezse proje içindeki ham dosya kullanılır.
            Özel göreli yollar mevcut çalışma dizinine göre çözümlenir.
        sheet_name: Yüklenecek Excel sayfasının adı.

    Returns:
        Okunan sayfanın, değerleri ve satır sırası değiştirilmemiş DataFrame'i.

    Raises:
        FileNotFoundError: Excel dosyası belirtilen/varsayılan yolda bulunamazsa.
        ValueError: İstenen sayfa yoksa veya sütun şeması beklenenden farklıysa.
    """
    dataset_path = Path(path) if path is not None else _default_dataset_path()
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"AirQualityUCI Excel dosyası bulunamadı: {dataset_path}"
        )

    with pd.ExcelFile(dataset_path, engine="openpyxl") as workbook:
        if sheet_name not in workbook.sheet_names:
            available = ", ".join(workbook.sheet_names) or "yok"
            raise ValueError(
                f"Excel sayfası bulunamadı: {sheet_name!r}. "
                f"Mevcut sayfalar: {available}"
            )
        dataframe = pd.read_excel(
            workbook,
            sheet_name=sheet_name,
            engine="openpyxl",
        )

    _validate_columns(dataframe.columns)
    return dataframe

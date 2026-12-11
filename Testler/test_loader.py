"""Kaynak_Kodlar.data.loader modülü için yükleme ve şema testleri."""

import hashlib
import os
from pathlib import Path

import pandas as pd
import pytest

from Kaynak_Kodlar.data import loader

EXPECTED_COLUMNS = list(loader.EXPECTED_COLUMNS)


def _write_excel(path: Path, columns: list[str] | None = None, value: int = 1) -> Path:
    """Test için belirtilen sütunlarla geçici bir Excel çalışma kitabı yazar."""
    selected_columns = EXPECTED_COLUMNS if columns is None else columns
    dataframe = pd.DataFrame(
        [[value] * len(selected_columns)],
        columns=selected_columns,
    )
    dataframe.to_excel(path, sheet_name="AirQualityUCI", index=False, engine="openpyxl")
    return path


def test_default_path_is_relative_to_loader_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Varsayılan yolun çalışma dizini yerine loader konumundan çözüldüğünü doğrular."""
    fake_loader = tmp_path / "Kaynak_Kodlar" / "data" / "loader.py"
    monkeypatch.setattr(loader, "__file__", str(fake_loader))
    expected_path = tmp_path / "Veri_Seti" / "raw" / "AirQualityUCI.xlsx"
    expected_path.parent.mkdir(parents=True)
    _write_excel(expected_path)

    result = loader.load_dataset()
    source_metadata = loader.dataset_source_metadata()

    assert result.columns.tolist() == EXPECTED_COLUMNS
    assert loader._default_dataset_path() == expected_path
    assert source_metadata["repository_relative_path"] == (
        "Veri_Seti/raw/AirQualityUCI.xlsx"
    )
    assert source_metadata["sha256"] == hashlib.sha256(
        expected_path.read_bytes()
    ).hexdigest()


def test_successful_excel_load_preserves_values_and_order(tmp_path: Path) -> None:
    """Özel dosya yolu üzerinden geçerli Excel sayfasının yüklendiğini doğrular."""
    path = _write_excel(tmp_path / "valid.xlsx", value=7)

    result = loader.load_dataset(path=path)

    assert result.columns.tolist() == EXPECTED_COLUMNS
    assert result.iloc[0].tolist() == [7] * len(EXPECTED_COLUMNS)


def test_dataset_source_metadata_uses_resolved_path_and_file_sha256(
    tmp_path: Path,
) -> None:
    source = tmp_path / "user-selected.xlsx"
    content = b"source workbook bytes for provenance"
    source.write_bytes(content)

    metadata = loader.dataset_source_metadata(source)
    repository_root = Path(loader.__file__).resolve().parents[2]
    expected_relative_path = Path(
        os.path.relpath(source.resolve(), repository_root)
    ).as_posix()

    assert metadata == {
        "repository_relative_path": expected_relative_path,
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """Olmayan bir dosya için FileNotFoundError üretildiğini doğrular."""
    with pytest.raises(FileNotFoundError, match="bulunamadı"):
        loader.load_dataset(tmp_path / "missing.xlsx")


def test_missing_sheet_raises_value_error(tmp_path: Path) -> None:
    """İstenen sayfa bulunmadığında mevcut sayfa adlarının raporlandığını doğrular."""
    path = tmp_path / "other_sheet.xlsx"
    pd.DataFrame([[1]]).to_excel(
        path,
        sheet_name="Other",
        index=False,
        engine="openpyxl",
    )

    with pytest.raises(ValueError, match="Mevcut sayfalar: Other"):
        loader.load_dataset(path, sheet_name="AirQualityUCI")


@pytest.mark.parametrize(
    ("columns", "expected_message"),
    [
        (EXPECTED_COLUMNS[:-1], "eksik sütunlar"),
        (EXPECTED_COLUMNS[:-1] + ["Unexpected"], "fazladan sütunlar"),
    ],
)
def test_missing_or_extra_columns_are_reported(
    tmp_path: Path, columns: list[str], expected_message: str
) -> None:
    """Eksik veya fazladan sütunları açıklayıcı şema hatasıyla raporlar."""
    path = _write_excel(tmp_path / "invalid_columns.xlsx", columns=columns)

    with pytest.raises(ValueError, match=expected_message):
        loader.load_dataset(path)


def test_reordered_columns_are_reported(tmp_path: Path) -> None:
    """Aynı sütunların farklı sırada olması durumunda sıra hatasını raporlar."""
    columns = EXPECTED_COLUMNS.copy()
    columns[0], columns[1] = columns[1], columns[0]
    path = _write_excel(tmp_path / "reordered.xlsx", columns=columns)

    with pytest.raises(ValueError, match="sütun sırası"):
        loader.load_dataset(path)


def test_minus_200_values_are_preserved(tmp_path: Path) -> None:
    """Eksik değer kodu olan -200 değerinin NaN'a dönüştürülmediğini doğrular."""
    path = _write_excel(tmp_path / "sentinel.xlsx", value=-200)

    result = loader.load_dataset(path)

    assert (result.iloc[0] == -200).all()
    assert not result.isna().any().any()

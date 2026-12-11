"""PreparedDataset için deterministik, kronolojik veri bölme araçları."""

import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from typing import Any

import pandas as pd

from .preparation import PreparedDataset
from .time_utils import parse_time_value

_DATE_PATTERN = re.compile(r"^\d{2}/\d{2}/\d{4}$")


def _is_missing(value: object) -> bool:
    """Dönüştürülebilen tekil metadata değerlerinin eksik olup olmadığını döndürür."""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _parse_date(value: object) -> tuple[date, Any]:
    """İzin verilen Date türünü takvim tarihi ve saat dilimi olarak ayrıştırır."""
    if _is_missing(value):
        raise ValueError("Date değeri boş veya geçersiz olamaz")
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("Date değeri boş veya geçersiz olamaz")
        return value.date(), value.tzinfo
    if isinstance(value, datetime):
        return value.date(), value.tzinfo
    if isinstance(value, date):
        return value, None
    if not isinstance(value, str):
        raise TypeError(f"Desteklenmeyen Date türü: {type(value).__name__}")

    text = value.strip()
    if not _DATE_PATTERN.fullmatch(text):
        raise ValueError(f"Geçersiz Date biçimi: {value!r}; beklenen %d/%m/%Y")
    try:
        return datetime.strptime(text, "%d/%m/%Y").date(), None
    except ValueError as error:
        raise ValueError(f"Geçersiz Date değeri: {value!r}") from error


def _parse_time(value: object) -> tuple[time, Any, pd.Timedelta]:
    """Parse a shared time value and retain its timezone and nanosecond tail."""
    try:
        parsed, remainder = parse_time_value(value)
    except (TypeError, ValueError) as error:
        raise type(error)(f"Invalid Time value {value!r}: {error}") from error
    return parsed, parsed.tzinfo, remainder


def _timezone_offset(timezone_value: Any, local_datetime: datetime) -> Any:
    """Verilen yerel ana göre timezone offset'ini dönüşüm yapmadan alır."""
    if timezone_value is None:
        return None
    if type(timezone_value).__module__.partition(".")[0] == "pytz":
        raise ValueError("pytz saat dilimleri bu modülde desteklenmiyor")
    aware_datetime = local_datetime.replace(tzinfo=timezone_value)
    return timezone_value.utcoffset(aware_datetime)


def _timezone_compatible(
    left_timezone: Any, right_timezone: Any, local_datetime: datetime
) -> bool:
    """Saat dilimlerini adın yanında nesne ve UTC offset semantiğiyle karşılaştırır."""
    left_offset = _timezone_offset(left_timezone, local_datetime)
    right_offset = _timezone_offset(right_timezone, local_datetime)
    left_aware = left_offset is not None
    right_aware = right_offset is not None
    if left_aware != right_aware:
        return False
    if not left_aware:
        return True
    if left_timezone == right_timezone:
        return True

    left_key = getattr(left_timezone, "key", None) or getattr(
        left_timezone, "zone", None
    )
    right_key = getattr(right_timezone, "key", None) or getattr(
        right_timezone, "zone", None
    )
    left_local = local_datetime.replace(tzinfo=left_timezone)
    right_local = local_datetime.replace(tzinfo=right_timezone)
    left_dst = left_timezone.dst(left_local)
    right_dst = right_timezone.dst(right_local)

    if left_key is not None and right_key is not None:
        return (
            left_key == right_key
            and left_offset == right_offset
            and left_dst == right_dst
        )
    if left_key is not None or right_key is not None:
        named_key = left_key if left_key is not None else right_key
        other_timezone = right_timezone if left_key is not None else left_timezone
        return (
            named_key in {"UTC", "Etc/UTC", "Etc/GMT", "GMT"}
            and other_timezone == timezone.utc
            and left_offset == right_offset
            and left_dst == right_dst
        )
    return (
        isinstance(left_timezone, timezone)
        and isinstance(right_timezone, timezone)
        and left_offset == right_offset
        and left_dst == right_dst
    )


def _same_timestamp_timezone(left: pd.Timestamp, right: pd.Timestamp) -> bool:
    """Timestamp saat dilimlerinin naive/aware ve bölge semantiğini karşılaştırır."""
    local_datetime = left.to_pydatetime(warn=False).replace(tzinfo=None)
    return _timezone_compatible(left.tzinfo, right.tzinfo, local_datetime)


def _ensure_same_timezone(
    timestamps: list[pd.Timestamp], context: str
) -> None:
    """Değerlerin saat dilimi durumunu ve saat dilimini tutarlı kılar."""
    if not timestamps:
        return
    if any(
        not _same_timestamp_timezone(timestamps[0], value)
        for value in timestamps[1:]
    ):
        raise ValueError(f"{context} içinde saat dilimi uyumsuzluğu var")


def _combine_timestamp(date_value: object, time_value: object) -> pd.Timestamp:
    """Bir Date ve Time değerini özgün metadata'yı değiştirmeden birleştirir."""
    calendar_date, date_timezone = _parse_date(date_value)
    clock_time, time_timezone, submicrosecond = _parse_time(time_value)
    local_datetime = datetime.combine(
        calendar_date, clock_time.replace(tzinfo=None)
    )
    date_aware = _timezone_offset(date_timezone, local_datetime) is not None
    time_aware = _timezone_offset(time_timezone, local_datetime) is not None
    if date_aware != time_aware:
        raise ValueError("Date ve Time saat dilimi durumu tutarlı olmalıdır")
    if date_aware and not _timezone_compatible(
        date_timezone, time_timezone, local_datetime
    ):
        raise ValueError("Date ve Time saat dilimleri birbiriyle uyumlu değil")
    try:
        return (
            pd.Timestamp(datetime.combine(calendar_date, clock_time))
            + submicrosecond
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "Date ve Time birleştirilerek geçerli timestamp üretilemedi"
        ) from error


def _metadata_timestamps(metadata: pd.DataFrame) -> list[pd.Timestamp]:
    """Date/Time metadata'sından satır sırasını koruyan timestamp listesi üretir."""
    for column in ("Date", "Time"):
        if list(metadata.columns).count(column) != 1:
            raise ValueError(f"metadata tam olarak bir {column!r} sütunu içermelidir")

    timestamps = [
        _combine_timestamp(date_value, time_value)
        for date_value, time_value in zip(
            metadata["Date"].tolist(), metadata["Time"].tolist()
        )
    ]
    _ensure_same_timezone(timestamps, "Metadata timestamp değerleri")
    return timestamps


def _boundary_timestamp(value: object, name: str) -> pd.Timestamp:
    """Yalnızca datetime veya pandas.Timestamp bölme sınırlarını doğrular."""
    if not isinstance(value, (datetime, pd.Timestamp)):
        raise TypeError(f"{name} datetime veya pandas.Timestamp olmalıdır")
    if pd.isna(value):
        raise ValueError(f"{name} geçerli bir timestamp olmalıdır")
    try:
        return pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} geçerli bir timestamp olmalıdır") from error


def _validate_strictly_increasing(timestamps: list[pd.Timestamp]) -> None:
    """Timestamp listesinin benzersiz ve kesin artan sırada olduğunu doğrular."""
    if len(set(timestamps)) != len(timestamps):
        raise ValueError("Yinelenen timestamp değerleri desteklenmez")
    if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("Timestamp değerleri kesin artan sırada olmalıdır")


def _copy_frame_positions(
    dataframe: pd.DataFrame,
    positions: list[int],
) -> pd.DataFrame:
    """Pozisyonla seçer ve object hücrelerindeki mutable değerleri kopyalar."""
    result = dataframe.iloc[positions].copy(deep=True)
    for column_position in range(result.shape[1]):
        column = result.iloc[:, column_position]
        if column.dtype == object:
            values = [deepcopy(value) for value in column.tolist()]
            result.isetitem(
                column_position,
                pd.Series(values, index=result.index, name=column.name, dtype=object),
            )
    return result


def _copy_series_positions(series: pd.Series, positions: list[int]) -> pd.Series:
    """Pozisyonla seçer ve object hücrelerindeki mutable değerleri kopyalar."""
    result = series.iloc[positions].copy(deep=True)
    if result.dtype == object:
        result = pd.Series(
            [deepcopy(value) for value in result.tolist()],
            index=result.index,
            name=result.name,
            dtype=object,
        )
    return result


@dataclass
class DatasetPartition:
    """X, y ve metadata'nın tek bir doğrulanmış kronolojik bölümünü temsil eder."""

    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame
    start_timestamp: datetime | pd.Timestamp
    end_timestamp: datetime | pd.Timestamp

    def __post_init__(self) -> None:
        """Bölüm türü, hizası ve kronolojik zaman aralığını doğrular."""
        if not isinstance(self.X, pd.DataFrame):
            raise TypeError("X bir pandas DataFrame olmalıdır")
        if not isinstance(self.y, pd.Series):
            raise TypeError("y bir pandas Series olmalıdır")
        if not isinstance(self.metadata, pd.DataFrame):
            raise TypeError("metadata bir pandas DataFrame olmalıdır")
        if not (len(self.X) == len(self.y) == len(self.metadata)):
            raise ValueError("X, y ve metadata satır sayıları eşit olmalıdır")
        if not (
            self.X.index.equals(self.y.index)
            and self.X.index.equals(self.metadata.index)
        ):
            raise ValueError("X, y ve metadata indeksleri aynı olmalıdır")
        if len(self.X) == 0:
            raise ValueError("Veri bölümü boş olamaz")

        start = _boundary_timestamp(self.start_timestamp, "start_timestamp")
        end = _boundary_timestamp(self.end_timestamp, "end_timestamp")
        _ensure_same_timezone([start, end], "Bölüm sınırları")
        if start > end:
            raise ValueError("start_timestamp, end_timestamp değerinden büyük olamaz")

        timestamps = _metadata_timestamps(self.metadata)
        _validate_strictly_increasing(timestamps)
        _ensure_same_timezone([start, end, *timestamps], "Bölüm timestamp değerleri")
        if timestamps[0] != start or timestamps[-1] != end:
            raise ValueError(
                "Bölüm sınırları ilk/son metadata timestamp değerleriyle "
                "eşleşmelidir"
            )

    @property
    def row_count(self) -> int:
        """Bölümdeki gözlem sayısını döndürür."""
        return len(self.X)


@dataclass
class DatasetSplit:
    """Training, validation ve test bölümlerini ve kesim sınırlarını taşır."""

    train: DatasetPartition
    validation: DatasetPartition
    test: DatasetPartition
    train_end: datetime | pd.Timestamp
    validation_end: datetime | pd.Timestamp
    target_column: str
    rows_before_split: int
    embargo_hours: int = 0
    excluded_rows: int = 0

    def __post_init__(self) -> None:
        """Bölümleri, sınırları, satır toplamını ve tarih aralıklarını doğrular."""
        for name in ("train", "validation", "test"):
            if not isinstance(getattr(self, name), DatasetPartition):
                raise TypeError(f"{name} bir DatasetPartition olmalıdır")
        train_end = _boundary_timestamp(self.train_end, "train_end")
        validation_end = _boundary_timestamp(
            self.validation_end, "validation_end"
        )
        _ensure_same_timezone(
            [train_end, validation_end], "Bölme sınırlarının"
        )
        if train_end >= validation_end:
            raise ValueError("train_end, validation_end değerinden küçük olmalıdır")
        if not isinstance(self.target_column, str) or not self.target_column.strip():
            raise ValueError("target_column boş olmayan bir string olmalıdır")
        if (
            isinstance(self.embargo_hours, bool)
            or not isinstance(self.embargo_hours, int)
            or self.embargo_hours < 0
        ):
            raise ValueError("embargo_hours sıfır veya pozitif bir tam sayı olmalıdır")
        if (
            isinstance(self.rows_before_split, bool)
            or not isinstance(self.rows_before_split, int)
            or self.rows_before_split <= 0
        ):
            raise ValueError(
                "rows_before_split pozitif bir tam sayı olmalıdır"
            )
        if (
            isinstance(self.excluded_rows, bool)
            or not isinstance(self.excluded_rows, int)
            or self.excluded_rows < 0
        ):
            raise ValueError("excluded_rows sıfır veya pozitif bir tam sayı olmalıdır")
        if self.total_rows + self.excluded_rows != self.rows_before_split:
            raise ValueError(
                "Bölüm toplamı ve dışlanan satırlar rows_before_split ile "
                "eşleşmiyor"
            )

        boundary_times = [
            train_end,
            validation_end,
            self.train.start_timestamp,
            self.train.end_timestamp,
            self.validation.start_timestamp,
            self.validation.end_timestamp,
            self.test.start_timestamp,
            self.test.end_timestamp,
        ]
        normalized_boundaries = [
            _boundary_timestamp(value, "partition timestamp")
            for value in boundary_times
        ]
        _ensure_same_timezone(normalized_boundaries, "Bölümler ve sınırlar")
        if not self.train.end_timestamp < train_end:
            raise ValueError("Training bitişi train_end sınırından önce olmalıdır")
        embargo = pd.Timedelta(hours=self.embargo_hours)
        if not self.validation.start_timestamp >= train_end + embargo:
            raise ValueError(
                "Validation başlangıcı train_end ve embargo aralığından "
                "sonra veya bu sınırda olmalıdır"
            )
        if not self.validation.end_timestamp < validation_end:
            raise ValueError(
                "Validation bitişi validation_end sınırından önce olmalıdır"
            )
        if not self.test.start_timestamp >= validation_end + embargo:
            raise ValueError(
                "Test başlangıcı validation_end ve embargo aralığından "
                "sonra veya bu sınırda olmalıdır"
            )

    @property
    def total_rows(self) -> int:
        """Üç bölümdeki toplam gözlem sayısını döndürür."""
        return self.train.row_count + self.validation.row_count + self.test.row_count


def split_dataset(
    prepared_dataset: PreparedDataset,
    train_end: datetime | pd.Timestamp,
    validation_end: datetime | pd.Timestamp,
    *,
    embargo_hours: int = 0,
    start_timestamp: datetime | pd.Timestamp | None = None,
    end_timestamp_exclusive: datetime | pd.Timestamp | None = None,
) -> DatasetSplit:
    """Hazırlanmış veriyi açık sınırlarla, satır sırasını koruyarak böler.

    Training ``timestamp < train_end``, validation
    ``train_end + embargo <= timestamp < validation_end`` ve test
    ``timestamp >= validation_end + embargo`` koşuluyla seçilir. Varsayılan
    sıfır saat embargo mevcut split davranışını korur. Embargo aralıklarındaki
    gözlemler hiçbir bölüme atanmaz. Hiçbir satır sıralanmaz veya karıştırılmaz.

    Args:
        prepared_dataset: preparation modülünden gelen hazırlanmış veri.
        train_end: Validation başlangıç sınırı.
        validation_end: Test başlangıç sınırı.
        embargo_hours: Train/validation ve validation/test sınırlarının her
            birinde dışarıda bırakılacak saat sayısı; varsayılanı sıfırdır.

    Returns:
        Bağımsız kopyalardan oluşan üç doğrulanmış kronolojik bölüm.

    Raises:
        TypeError: Girdi veya tarih sınırı türü desteklenmiyorsa.
        ValueError: Veri hizası, timestamp sırası ya da bölme sınırları geçersizse.
    """
    if not isinstance(prepared_dataset, PreparedDataset):
        raise TypeError("prepared_dataset bir PreparedDataset olmalıdır")
    if not isinstance(prepared_dataset.X, pd.DataFrame):
        raise TypeError("prepared_dataset.X bir pandas DataFrame olmalıdır")
    if not isinstance(prepared_dataset.y, pd.Series):
        raise TypeError("prepared_dataset.y bir pandas Series olmalıdır")
    if not isinstance(prepared_dataset.metadata, pd.DataFrame):
        raise TypeError("prepared_dataset.metadata bir pandas DataFrame olmalıdır")
    if not (
        len(prepared_dataset.X)
        == len(prepared_dataset.y)
        == len(prepared_dataset.metadata)
    ):
        raise ValueError("X, y ve metadata satır sayıları eşit olmalıdır")
    if not (
        prepared_dataset.X.index.equals(prepared_dataset.y.index)
        and prepared_dataset.X.index.equals(prepared_dataset.metadata.index)
    ):
        raise ValueError("X, y ve metadata indeksleri aynı olmalıdır")
    if len(prepared_dataset.X) == 0:
        raise ValueError("Bölünecek PreparedDataset boş olamaz")
    if (
        isinstance(embargo_hours, bool)
        or not isinstance(embargo_hours, int)
        or embargo_hours < 0
    ):
        raise ValueError("embargo_hours sıfır veya pozitif bir tam sayı olmalıdır")
    if (
        isinstance(prepared_dataset.output_rows, bool)
        or not isinstance(prepared_dataset.output_rows, int)
        or prepared_dataset.output_rows != len(prepared_dataset.X)
    ):
        raise ValueError("output_rows, len(prepared_dataset.X) ile eşleşmelidir")

    train_boundary = _boundary_timestamp(train_end, "train_end")
    validation_boundary = _boundary_timestamp(validation_end, "validation_end")
    range_start = (
        _boundary_timestamp(start_timestamp, "start_timestamp")
        if start_timestamp is not None
        else None
    )
    range_end = (
        _boundary_timestamp(end_timestamp_exclusive, "end_timestamp_exclusive")
        if end_timestamp_exclusive is not None
        else None
    )
    embargo = pd.Timedelta(hours=embargo_hours)
    _ensure_same_timezone(
        [
            value
            for value in (range_start, train_boundary, validation_boundary, range_end)
            if value is not None
        ],
        "Bölme sınırlarının",
    )
    if train_boundary >= validation_boundary:
        raise ValueError("train_end, validation_end değerinden küçük olmalıdır")
    if range_start is not None and range_end is not None and range_start >= range_end:
        raise ValueError(
            "start_timestamp, end_timestamp_exclusive değerinden küçük olmalıdır"
        )

    timestamps = _metadata_timestamps(prepared_dataset.metadata)
    _validate_strictly_increasing(timestamps)
    _ensure_same_timezone(
        [
            *timestamps,
            *(
                value
                for value in (
                    range_start,
                    train_boundary,
                    validation_boundary,
                    range_end,
                )
                if value is not None
            ),
        ],
        "Veri timestamp değerleri ve bölme sınırları",
    )

    train_positions = [
        position
        for position, timestamp in enumerate(timestamps)
        if timestamp < train_boundary
        and (range_start is None or timestamp >= range_start)
        and (range_end is None or timestamp < range_end)
    ]
    validation_positions = [
        position
        for position, timestamp in enumerate(timestamps)
        if train_boundary + embargo <= timestamp < validation_boundary
        and (range_start is None or timestamp >= range_start)
        and (range_end is None or timestamp < range_end)
    ]
    test_positions = [
        position
        for position, timestamp in enumerate(timestamps)
        if timestamp >= validation_boundary + embargo
        and (range_start is None or timestamp >= range_start)
        and (range_end is None or timestamp < range_end)
    ]
    partitions = (
        ("training", train_positions),
        ("validation", validation_positions),
        ("test", test_positions),
    )
    empty_partitions = [name for name, positions in partitions if not positions]
    if empty_partitions:
        raise ValueError(f"Tarih sınırları boş bölüm oluşturuyor: {empty_partitions}")

    def make_partition(positions: list[int]) -> DatasetPartition:
        """Belirtilen satır pozisyonlarından bağımsız bölüm üretir."""
        selected_timestamps = [timestamps[position] for position in positions]
        return DatasetPartition(
            X=_copy_frame_positions(prepared_dataset.X, positions),
            y=_copy_series_positions(prepared_dataset.y, positions),
            metadata=_copy_frame_positions(prepared_dataset.metadata, positions),
            start_timestamp=selected_timestamps[0],
            end_timestamp=selected_timestamps[-1],
        )

    split = DatasetSplit(
        train=make_partition(train_positions),
        validation=make_partition(validation_positions),
        test=make_partition(test_positions),
        train_end=train_boundary,
        validation_end=validation_boundary,
        target_column=prepared_dataset.target_column,
        rows_before_split=len(prepared_dataset.X),
        embargo_hours=embargo_hours,
        excluded_rows=(
            len(prepared_dataset.X)
            - len(train_positions)
            - len(validation_positions)
            - len(test_positions)
        ),
    )
    if split.total_rows + split.excluded_rows != len(prepared_dataset.X):
        raise RuntimeError("Bölme sonrası satır sayısı ve embargo kaybı tutarsız")
    return split

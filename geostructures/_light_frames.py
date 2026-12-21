"""
The light table into a Polars or a pandas frame, and a frame back into a
light table. Each direction needs numpy and its own tool only, imported when
it is called.

Into Polars, a light-table column becomes a typed column only when every value
stays equal in that type; otherwise it is pl.Object:

- bool, int64, float64, StringDType and datetime64[us] columns keep their type
  (Boolean, Int64, Float64, String, Datetime('us')); a missing value is null,
  except NaN in a float column that also holds no None, which stays NaN
- an object column of:
    - only None: Null
    - ints (with None): Int64, or Int128 outside int64; pl.Object beyond that
    - bools (with None): Boolean
    - floats holding NaN and None: Float64, NaN and null
    - ints and floats: Float64, unless an int is beyond 2**53, which makes it
      pl.Object. The ints come back as floats (equal values, another type)
    - naive datetimes: Datetime('us')
    - zoned datetimes in one zone: Datetime in that zone; in several zones:
      Datetime('us', 'UTC'), the same instants. Datetimes in several zones
      come back in UTC (equal values)
    - any other one type Polars holds exactly (dates, durations, lists, dicts
      with the same keys, numpy scalars): that Polars type, if every value
      read back equals the one it was made from (NaN equal to NaN). A numpy
      scalar comes back as a Python one (equal values, another type)
    - numpy scalars mixed with Python values of their kind (np.float64 with
      float, np.int64 with int, np.bool_ with bool), or str with a subclass of
      str: the type Polars chooses, else the kind's own (Float64, Int64,
      Boolean, String), if every value stays equal
    - anything else (ints and strings, dicts with different keys, naive and
      zoned datetimes together, Decimals with a NaN or infinity): pl.Object
- a key some rows lack is null in those rows: a frame has no "absent", so a
  light table read back from the frame holds an explicit None there

Into pandas, every column keeps its numpy array (a StringDType column becomes
pandas' default for strings: str on pandas 3, object on pandas 2); an object
column stays object. A missing value is NaN in a float column, NaT in a
datetime column and None otherwise.

Back from either tool, a column becomes what LightTable.from_rows makes of its
values read as Python ones, a missing value read as None (so a float NaN read
from pandas, where it means missing, comes back as None).
"""

__all__ = [
    'light_to_pandas', 'light_to_polars', 'pandas_to_light', 'polars_series', 'polars_to_light', 'polars_values',
]

import contextlib
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional

import numpy as np

from geostructures._light_table import _STRING, LightTable, _column
from geostructures.utils.conditional_imports import import_optional

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)
_FLOAT_INTS = 2 ** 53  # every int up to this is exact as a float
_INT64 = np.iinfo(np.int64)


def _zone_name(value: datetime) -> str:
    """The name of a zoned datetime's zone, as Polars spells it"""
    tz: Any = value.tzinfo
    for attr in ('key', 'zone'):  # zoneinfo; pytz
        name = getattr(tz, attr, None)
        if isinstance(name, str):
            return name
    offset = value.utcoffset()
    assert offset is not None
    if not offset:
        return 'UTC'
    minutes = int(offset.total_seconds()) // 60
    sign = '-' if minutes < 0 else '+'
    return f'{sign}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}'


def _zoned_series(pl: Any, name: str, values: List[Optional[datetime]]) -> Any:
    """
    Zoned datetimes as a Datetime column: in their zone where they share one
    Polars knows, else in UTC
    """
    micros = [None if x is None else (x - _EPOCH) // _MICROSECOND for x in values]
    series = pl.Series(name, micros, dtype=pl.Int64).cast(pl.Datetime('us', 'UTC'))
    zones = {_zone_name(x) for x in values if x is not None}
    if len(zones) == 1:
        try:
            return series.dt.convert_time_zone(zones.pop())
        except Exception:  # pylint: disable=broad-exception-caught
            # A zone Polars does not know: the same instants, in UTC
            pass
    return series


def _equal(a: Any, b: Any) -> bool:  # pylint: disable=too-many-return-statements
    """a == b, NaN equal to NaN and a bool never equal to a number, all the way into lists, tuples and dicts"""
    if a is b:
        return True
    if isinstance(a, (bool, np.bool_)) != isinstance(b, (bool, np.bool_)):
        # True == 1, but a bool and an int are not the same value here
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        # A numpy array held as a list
        return _equal(a.tolist() if isinstance(a, np.ndarray) else a, b.tolist() if isinstance(b, np.ndarray) else b)
    try:
        return bool(a == b) or (a != a and b != b)  # pylint: disable=comparison-with-itself
    except (TypeError, ValueError):
        # A comparison without one answer (numpy arrays)
        return False


def _checked(pl: Any, name: str, values: List[Any], dtype: Any = None) -> Any:
    """
    values as the Series Polars makes of them (of dtype, if given), if every
    value read back stays equal (NaN equal to NaN); else pl.Object
    """
    try:
        series = pl.Series(name, values) if dtype is None else pl.Series(name, values, dtype=dtype, strict=False)
    except Exception:  # pylint: disable=broad-exception-caught
        # A type Polars cannot hold, or values it cannot hold in one type
        return pl.Series(name, values, dtype=pl.Object)
    # Polars may change a value to fit the type it chose (a dict's keys, a list's items)
    back = series.to_list()
    # back == values is enough where the type holds no number or bool, else
    # NaN and True == 1 need _equal, all the way down
    numbers = any(x in str(series.dtype) for x in ('Boolean', 'Int', 'Float', 'Decimal'))
    with contextlib.suppress(TypeError, ValueError):
        if not numbers and back == values:
            return series
    if _equal(back, values):
        return series
    return pl.Series(name, values, dtype=pl.Object)


def _one_kind(pl: Any, name: str, values: List[Any], kind: type) -> Any:  # pylint: disable=too-many-return-statements
    """Values of one Python type (None where missing) as a Series, by the rule in the module docstring"""
    exact = {float: pl.Float64, bool: pl.Boolean, str: pl.String}
    if kind in exact:
        return pl.Series(name, values, dtype=exact[kind])
    if kind is int:
        # Int64, or Int128 outside it (Polars would infer the type from the first values)
        for dtype in (pl.Int64, pl.Int128):
            with contextlib.suppress(TypeError, OverflowError):
                return pl.Series(name, values, dtype=dtype)
        return pl.Series(name, values, dtype=pl.Object)
    if kind is datetime:
        zoned = {x.tzinfo is not None for x in values if x is not None}
        if zoned == {False}:
            return pl.Series(name, values, dtype=pl.Datetime('us'))
        if zoned == {True}:
            return _zoned_series(pl, name, values)
        return pl.Series(name, values, dtype=pl.Object)
    if kind is Decimal and not all(x.is_finite() for x in values if x is not None):
        # Polars' Decimal holds no NaN or infinity (it panics on one)
        return pl.Series(name, values, dtype=pl.Object)
    return _checked(pl, name, values)


def _group(kind: type) -> type:
    """The Python type a value's type is grouped with: numpy scalars and subclasses with their base"""
    if issubclass(kind, (bool, np.bool_)):
        return bool
    if issubclass(kind, (int, np.integer)):
        return int
    if issubclass(kind, (float, np.floating)):
        return float
    if issubclass(kind, str):
        return str
    return kind


def polars_values(pl: Any, name: str, values: List[Any]) -> Any:
    """
    A column's values, None where missing, as a Polars Series: a typed column
    only where every value stays equal in that type, else pl.Object (see the
    module docstring)
    """
    kinds = set(map(type, values))
    kinds.discard(type(None))
    if not kinds:
        return pl.Series(name, values, dtype=pl.Null)
    if len(kinds) == 1:
        return _one_kind(pl, name, values, next(iter(kinds)))
    groups = {_group(x) for x in kinds}
    if len(groups) == 1:
        # numpy scalars or subclasses with their Python type: the type Polars
        # chooses, else the group's own
        group = groups.pop()
        typed = _checked(pl, name, values)
        if typed.dtype != pl.Object:
            return typed
        exact = {bool: pl.Boolean, int: pl.Int64, float: pl.Float64, str: pl.String}
        return _checked(pl, name, values, exact[group])
    ints = (x for x in values if isinstance(x, (int, np.integer)))
    if groups == {int, float} and all(abs(int(x)) <= _FLOAT_INTS for x in ints):
        return _checked(pl, name, values, pl.Float64)
    return pl.Series(name, values, dtype=pl.Object)


def _with_missing(pl: Any, series: Any, present: Optional[np.ndarray]) -> Any:
    """series, null where present is False"""
    if present is None:
        return series
    return pl.select(pl.when(pl.Series(present)).then(series).alias(series.name)).to_series()


def polars_series(
    pl: Any, name: str, values: np.ndarray, present: Optional[np.ndarray], nan_is_none: bool
) -> Any:
    """
    One light-table column (its array, its presence mask and whether NaN
    stands for None) as a Polars Series
    """
    kind = values.dtype.kind
    if kind == 'O':
        # A row without the key holds None already, as in StringDType and datetime64 (NaT)
        return polars_values(pl, name, values.tolist())
    if kind == 'T':
        series = pl.Series(name, values)
        # Polars infers Object from a StringDType array whose first value is missing
        return series if series.dtype == pl.String else pl.Series(name, values.tolist(), dtype=pl.String)
    series = pl.Series(name, values)
    if kind != 'f':
        return series
    if nan_is_none:
        series = series.fill_nan(None)
    # A row without the key holds NaN
    return _with_missing(pl, series, present)


def light_to_polars(table: LightTable) -> Any:
    """
    A light table as a Polars DataFrame, one column for each of the table's,
    in its order (see the module docstring for the types)

    Args:
        table:
            The light table

    Returns:
        A Polars DataFrame of len(table) rows
    """
    import_optional('polars')
    import polars as pl

    present = table._present  # pylint: disable=protected-access
    nan_is_none = table._nan_is_none  # pylint: disable=protected-access
    columns = [
        polars_series(pl, name, values, present.get(name), name in nan_is_none)
        for name, values in table.frame.items()
    ]
    return pl.DataFrame(columns) if columns else pl.DataFrame(height=len(table))


def light_to_pandas(table: LightTable) -> Any:
    """
    A light table as a pandas DataFrame with a RangeIndex, one column for each
    of the table's, in its order (see the module docstring for the types).
    The columns are copies, so a change to the frame leaves the table as it was.

    Args:
        table:
            The light table

    Returns:
        A pandas DataFrame of len(table) rows
    """
    import_optional('pandas')
    import pandas as pd

    index = pd.RangeIndex(len(table))
    columns: Dict[str, Any] = {}
    for name, values in table.frame.items():
        kind = values.dtype.kind
        if kind == 'T':
            # pandas' own default for strings: str on pandas 3, object on pandas 2
            columns[name] = values.astype(object)
        elif kind == 'O':
            # Kept object, whatever the values (pandas 3 would make strings str)
            columns[name] = pd.Series(values.copy(), index=index, dtype=object, copy=False)
        else:
            columns[name] = values.copy()
    # Each column is a copy already
    return pd.DataFrame(columns, index=index, copy=False)


def _light_table(n: int, columns: Dict[str, Any]) -> LightTable:
    """A light table from (array, mask, nan_is_none) per column"""
    return LightTable(
        {name: column[0] for name, column in columns.items()},
        {},
        n,
        frozenset(name for name, column in columns.items() if column[2]),
    )


def _polars_light_column(pl: Any, series: Any) -> Any:  # pylint: disable=too-many-return-statements
    """
    One Polars column as a light-table column: what _column makes of its
    values, taken in bulk where the type allows
    """
    n, nulls = len(series), series.null_count()
    dtype = series.dtype
    if nulls < n:
        if dtype in (pl.Float32, pl.Float64):
            values = series.cast(pl.Float64)
            if not nulls:
                return values.to_numpy(), None, False
            if not values.is_nan().any():
                return values.fill_null(np.nan).to_numpy(), None, True
        elif not nulls and dtype == pl.Boolean:
            return series.to_numpy(), None, False
        elif not nulls and dtype.is_integer() and _INT64.min <= series.min() and series.max() <= _INT64.max:
            return series.cast(pl.Int64).to_numpy(), None, False
        elif dtype == pl.String:
            return np.array(series.to_list(), dtype=_STRING), None, False
        elif isinstance(dtype, pl.Datetime) and dtype.time_zone is None:
            return series.dt.cast_time_unit('us').to_numpy(), None, False
    return _column(series.to_list())


def polars_to_light(frame: Any) -> LightTable:
    """
    A Polars DataFrame as a light table: each column what LightTable.from_rows
    makes of its values (see the module docstring)

    Args:
        frame:
            A Polars DataFrame

    Returns:
        A LightTable of frame.height rows, with the frame's columns in order
    """
    import_optional('polars')
    import polars as pl

    return _light_table(
        frame.height, {x.name: _polars_light_column(pl, x) for x in frame.get_columns()}
    )


def _pandas_light_column(pd: Any, column: Any) -> Any:  # pylint: disable=too-many-return-statements
    """
    One pandas column as a light-table column: what _column makes of its
    values, a missing value read as None, taken in bulk where the type allows
    """
    dtype = column.dtype
    missing = column.isna().to_numpy()
    if isinstance(dtype, np.dtype) and dtype.kind == 'O':
        # An object column's values are kept as they are
        return _column(column.tolist())
    if not missing.all():
        if isinstance(dtype, np.dtype) and dtype.kind in 'biuf':
            values = column.to_numpy()
            if dtype.kind == 'f':
                return values.astype(np.float64, copy=True), None, bool(missing.any())
            if dtype.kind == 'b':
                return values.copy(), None, False
            if _INT64.min <= values.min() and values.max() <= _INT64.max:
                return values.astype(np.int64, copy=True), None, False
        elif isinstance(dtype, np.dtype) and dtype.kind == 'M':
            return column.to_numpy().astype('datetime64[us]'), None, False
        elif isinstance(dtype, pd.DatetimeTZDtype):
            values = np.asarray(column.array.to_pydatetime(), dtype=object)
            return _column([None if x else values[i] for i, x in enumerate(missing)])
    values = column.tolist()
    return _column([None if x else values[i] for i, x in enumerate(missing)])


def pandas_to_light(frame: Any) -> LightTable:
    """
    A pandas DataFrame as a light table: each column what LightTable.from_rows
    makes of its values, a missing value (NaN, NaT, None, pd.NA) of a
    column that is not object read as None. The index is not kept.

    Args:
        frame:
            A pandas DataFrame

    Returns:
        A LightTable of len(frame) rows, with the frame's columns in order
    """
    import_optional('pandas')
    import pandas as pd

    return _light_table(
        len(frame), {name: _pandas_light_column(pd, frame[name]) for name in frame.columns}
    )

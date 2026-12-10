"""
Reading a pandas DataFrame of points into a collection
"""

__all__ = ['shapes_from_pandas']

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from geostructures._base import BaseShape
from geostructures._crs import WGS84, is_wgs84, project_xy
from geostructures._shapely_io import LazyPoints
from geostructures.time import _endpoint, _TimeColumns
from geostructures.utils.conditional_imports import import_optional
from geostructures.utils.functions import default_to_zulu
from geostructures.utils.logging import warn_once


def _box(pd: Any, value: Any) -> Any:
    """
    A frame's value as DataFrame.to_dict('records') gives it: numpy scalars
    as Python ones (datetimes and timedeltas as pandas'), and NA as None
    """
    if isinstance(value, np.generic):
        if isinstance(value, np.datetime64):
            return pd.Timestamp(value)
        if isinstance(value, np.timedelta64):
            return pd.Timedelta(value)
        return value.item()
    return None if value is pd.NA else value


class _PandasRows(Sequence[Dict]):
    """
    The data of a collection held in a pandas DataFrame: the rows, each built
    as a dict only when it's asked for, with the values to_dict('records')
    would give. Row i belongs to point i; the frame's index is kept but not
    read.
    """

    def __init__(self, frame: Any):
        self._frame = frame

    def __len__(self) -> int:
        return len(self._frame)

    def __getitem__(self, row):  # type: ignore[override]
        import pandas as pd  # pylint: disable=import-outside-toplevel

        frame = self._frame
        return {name: _box(pd, frame.iat[row, j]) for j, name in enumerate(frame.columns)}

    @property
    def columns(self) -> List[str]:
        """The data's column names"""
        return list(self._frame.columns)

    @property
    def frame(self) -> Any:
        """The data, as a pandas.DataFrame"""
        return self._frame

    def take(self, idx: np.ndarray) -> '_PandasRows':
        """The rows idx selects, in its order"""
        return _PandasRows(self._frame.take(idx))


def _copy_on_write(pd: Any) -> bool:
    """Whether pandas copies a column before writing to one a frame shares"""
    if int(pd.__version__.split('.', maxsplit=1)[0]) >= 3:
        return True
    # pandas 2 has False (its default), True or 'warn'; 'warn' does not copy
    return pd.get_option('mode.copy_on_write') is True


def _data(pd: Any, df: Any, columns: List[str]) -> Any:
    """
    The frame's data columns, sharing their memory with the frame. drop does
    that where pandas copies on write; pandas 2 without copy-on-write would
    copy every column, so the columns are put together without a copy.
    """
    if _copy_on_write(pd):
        return df.drop(columns=[x for x in df.columns if x not in columns])
    if not columns:
        return pd.DataFrame(index=df.index)
    return pd.concat([df[x] for x in columns], axis=1, copy=False)


def _coordinates(column: Any) -> Tuple[np.ndarray, Optional[Any]]:
    """
    A coordinate column as float64, and the Series that array is a view of
    (None where it had to be copied: another numeric type, a nullable type)
    """
    values = column.to_numpy(dtype=np.float64, na_value=np.nan)
    if isinstance(column.dtype, np.dtype) and column.dtype == np.float64:
        return values, column
    return values, None


def _time_endpoints(pd: Any, df: Any, field: str):
    """
    Microseconds, presence, and timezone of each row's value for a time
    field, as CollectionBase.from_geopandas reads them, and the Series the
    microseconds are a view of (if they are one). Presence is None when every
    row has a value, and the timezone is one zone for a datetime column (see
    _TimeColumns.from_endpoints).
    """
    n = len(df)
    if field not in df.columns:
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool), None, None

    column = df[field]
    if pd.api.types.is_datetime64_any_dtype(column):
        tz = column.dt.tz
        if tz is None:
            warn_once(
                'Datetime does not contain timezone information; Zulu/UTC time '
                'assumed. (this warning will not repeat)'
            )
            tz = timezone.utc
        if column.dt.unit != 'us':
            column = column.dt.as_unit('us')
        # UTC microseconds for a zoned column, and NaT as a sentinel; never
        # to_numpy(), which gives a zoned column as Timestamp objects
        micros = column.array.asi8
        if column.hasnans:
            present = column.notna().to_numpy()
            return np.where(present, micros, 0), present, tz, None
        return micros, None, tz, column

    # Anything other than a datetime (missing values, strings) is treated as absent
    micros, present = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    tzs = np.full(n, None, dtype=object)
    for i, value in enumerate(column.tolist()):
        if isinstance(value, datetime) and not pd.isnull(value):
            micros[i], tzs[i] = _endpoint(default_to_zulu(value))
            present[i] = True
    return micros, present, tzs, None


def shapes_from_pandas(
    df: Any,
    time_start_field: str = 'datetime_start',
    time_end_field: str = 'datetime_end',
    lon_field: str = 'longitude',
    lat_field: str = 'latitude',
    crs: Optional[str] = None,
) -> Union[List[BaseShape], LazyPoints]:
    """
    Read shapes from a pandas DataFrame. See CollectionBase.from_pandas.

    The points' longitudes, latitudes and times are held as numpy views of the
    frame's own columns wherever the column's type allows; the frame's other
    columns are held as a frame sharing their memory (see _data).

    Args:
        df:
            A pandas.DataFrame

        time_start_field: (Default 'datetime_start')
            The column holding each row's start time

        time_end_field: (Default 'datetime_end')
            The column holding each row's end time

        lon_field: (Default 'longitude')
            The column holding each point's longitude

        lat_field: (Default 'latitude')
            The column holding each point's latitude

        crs: (Optional)
            The CRS of the longitude and latitude columns, projected to WGS84
            as they're read. Not applied to a 'geometry' column of shapes.
            Defaults to None, meaning WGS84.

    Returns:
        The shapes held in a 'geometry' column of shapes, as a list; otherwise
        a LazyPoints with one point per row, holding the frame's other columns
        in a _PandasRows
    """
    wgs84 = is_wgs84(crs)
    import_optional('pandas')
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f'Expected a pandas DataFrame, not {type(df).__name__}')
    if df.columns.has_duplicates:
        duplicated = df.columns[df.columns.duplicated()].unique().tolist()
        raise ValueError(f'Column names must be unique; repeated {", ".join(map(repr, duplicated))}')

    names = list(df.columns)
    if 'geometry' in names:
        column = df['geometry']
        if column.dtype == object:
            shapes = column.tolist()
            if all(isinstance(x, BaseShape) for x in shapes):
                return shapes
        # Not shapes (e.g. text written by another tool), so not a property either
        names.remove('geometry')

    missing = [x for x in (lon_field, lat_field) if x not in names]
    if missing:
        raise ValueError(
            f'Expected longitude and latitude columns {lon_field!r} and {lat_field!r} '
            f'(or a geometry column of shapes); missing {", ".join(map(repr, missing))}'
        )

    store_fields = list(dict.fromkeys(
        x for x in (lon_field, lat_field, time_start_field, time_end_field) if x in names
    ))

    series: Dict[str, Any] = {}
    lons, lon_series = _coordinates(df[lon_field])
    lats, lat_series = _coordinates(df[lat_field])
    if not wgs84:
        lons, lats = project_xy(lons, lats, crs, WGS84)
    else:
        series.update({lon_field: lon_series, lat_field: lat_series})

    start = _time_endpoints(pd, df, time_start_field)
    # One column for both endpoints is read once, so the store holds it once
    end = (
        start if time_end_field == time_start_field
        else _time_endpoints(pd, df, time_end_field)
    )
    series.update({time_start_field: start[3], time_end_field: end[3]})
    times = _TimeColumns.from_endpoints(*start[:3], *end[:3])

    rows = _PandasRows(_data(pd, df, [x for x in names if x not in store_fields]))
    columns = {
        'longitude': lon_field, 'latitude': lat_field,
        'datetime_start': time_start_field, 'datetime_end': time_end_field,
    }
    return LazyPoints(
        lons, lats, times, rows, columns, {k: v for k, v in series.items() if v is not None},
        None if wgs84 else crs,
    )

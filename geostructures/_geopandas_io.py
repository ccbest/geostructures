"""
geopandas and shapely points onto the held form, and a collection's held data
out to a GeoDataFrame in bulk.

A GeoDataFrame whose every geometry is a point is held as a pandas-held
collection: its attribute columns in a pandas frame (no dict per row), its
time columns in the time store and its points in the point store, so it takes
pipe. Shapely points (from_shapely, from_ragged_array) are held in the
point store beside a light table with no columns. Any other GeoDataFrame is
read as it was before (a lazy array of shapely geometries); for other shapely
geometries see _shapely_stores.

to_geopandas takes a collection's data columns from the held data (a pandas
frame, a Polars frame or the light table) column by column, each with the
type and values the collection's properties read one row at a time would
give (see _as_rows_give), so its output is the one it was before; only the
column order is fixed: the data columns, the times, then 'geometry'.
"""

__all__ = ['data_to_geopandas', 'points_from_geopandas', 'points_from_shapely']

import contextlib
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from geostructures._frame_calls import _calls, _state, absent_columns, collected, naive_columns
from geostructures._light_frames import light_to_pandas
from geostructures._light_table import LightTable
from geostructures._pandas_io import (
    _box, _copy_on_write, _data, _naive, _PandasRows, _polars_series, _time_endpoints, _warn_old,
)
from geostructures._shapely_io import _POINT, LazyPoints, _shapely
from geostructures._stored_in_place import followed
from geostructures.time import _TimeColumns

# The names a shape's properties give its times under (see BaseShape.properties)
_START, _END = 'datetime_start', 'datetime_end'

# The coordinates of a source's points: longitudes, latitudes, and Z and M
# where the points have them
_Coordinates = Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]


def _point_coordinates(geometries: np.ndarray) -> Optional[_Coordinates]:
    """
    The coordinates of shapely geometries (already checked, see
    as_geometry_array) when there is at least one and every one is a point,
    and they all have Z or all lack it (the same for M); otherwise None
    """
    shapely = _shapely()
    n = len(geometries)
    if n == 0 or not bool((shapely.get_type_id(geometries) == _POINT).all()):
        return None

    has_z = shapely.has_z(geometries)
    # M support arrived in shapely 2.1
    has_m = shapely.has_m(geometries) if hasattr(shapely, 'has_m') else np.zeros(n, dtype=bool)
    z, m = bool(has_z[0]), bool(has_m[0])
    if bool((has_z != z).any()) or bool((has_m != m).any()):
        return None

    kwargs = {'include_m': True} if m else {}
    coords = shapely.get_coordinates(geometries, include_z=z, **kwargs)
    columns = [np.ascontiguousarray(coords[:, j]) for j in range(coords.shape[1])]
    return (
        columns[0],
        columns[1],
        columns[2] if z else None,
        columns[-1] if m else None,
    )


def points_from_shapely(geometries: np.ndarray) -> Optional[LazyPoints]:
    """
    Shapely geometries (already checked and in WGS84) as points in the point
    store beside a light table with no columns, when every one is a point
    (see _point_coordinates); otherwise None
    """
    coordinates = _point_coordinates(geometries)
    if coordinates is None:
        return None
    lons, lats, z, m = coordinates
    return LazyPoints(lons, lats, properties=LightTable({}, {}, len(lons)), z=z, m=m)


def points_from_geopandas(
    df: Any, geometries: np.ndarray, time_start_field: str, time_end_field: str
) -> Optional[LazyPoints]:
    """
    A GeoDataFrame's rows as pandas-held points, when every geometry is a
    point (see _point_coordinates) and its column names are unique; otherwise
    None. See CollectionBase.from_geopandas.

    The attribute columns other than the times are held as a pandas frame,
    sharing the GeoDataFrame's memory where pandas copies on write and copied
    where it does not (so neither frame's later changes reach the other).

    Args:
        df:
            The GeoDataFrame, in WGS84 or without a CRS

        geometries:
            Its geometries, checked (see as_geometry_array) and in WGS84

        time_start_field:
            The column holding each row's start time

        time_end_field:
            The column holding each row's end time
    """
    import pandas as pd  # pylint: disable=import-outside-toplevel

    coordinates = _point_coordinates(geometries)
    if coordinates is None or df.columns.has_duplicates:
        return None
    lons, lats, z, m = coordinates

    _warn_old(pd)
    share = _copy_on_write(pd)
    frame = pd.DataFrame(df)

    def _endpoints(field: str) -> Tuple[Any, ...]:
        micros, present, zones, column = _time_endpoints(pd, frame, field)
        if column is not None and not share:
            # Without copy-on-write the microseconds would be the frame's own memory
            micros, column = micros.copy(), None
        return micros, present, zones, column

    start = _endpoints(time_start_field)
    # One column for both endpoints is read once, so the store holds it once
    end = start if time_end_field == time_start_field else _endpoints(time_end_field)
    series = {
        name: column for name, column in ((time_start_field, start[3]), (time_end_field, end[3]))
        if column is not None
    }
    times = _TimeColumns.from_endpoints(*start[:3], *end[:3])

    stored = (df.geometry.name, time_start_field, time_end_field)
    data = _data(pd, frame, [x for x in frame.columns if x not in stored])
    if not share:
        data = data.copy(deep=True)
    columns = absent_columns(naive_columns(
        {_START: time_start_field, _END: time_end_field},
        _naive(pd, frame, time_start_field, time_end_field),
    ), list(frame.columns))
    return LazyPoints(lons, lats, times, _PandasRows(data), columns, series, None, z, m)


def _inferred(pd: Any, name: Any, values: List[Any]) -> Any:
    """
    A column made from values as pandas makes one from the same values in a
    list of dicts (DataFrame(rows)): the type it infers, and those values
    """
    return pd.DataFrame({name: values})[name]


def _as_rows_give(
    pd: Any, name: Any, column: Optional[Any], values: Callable[[Optional[np.ndarray]], List[Any]]
) -> Any:
    """
    A data or time column as DataFrame(rows) makes it from the rows'
    properties, with a RangeIndex. values(idx) gives the Python values those
    properties hold at the rows idx (all of them for None). column, where not
    None, is the column already typed (with a RangeIndex), and is kept where
    pandas infers its type from those values: a typed column's values are of
    one kind, so its first value and its first missing one show the type
    every row's give. Otherwise the column is made from every row's value.
    """
    if column is not None and column.dtype != object:
        missing = column.isna().to_numpy()
        found = [np.flatnonzero(~missing)[:1], np.flatnonzero(missing)[:1]]
        dtype = _inferred(pd, name, values(np.concatenate(found))).dtype
        if dtype == column.dtype:
            return column
        if _finer_unit(column.dtype, dtype):
            # Datetimes inferred in a finer unit (pandas 2 infers nanoseconds)
            # hold the same values, unless one is out of that unit's range
            with contextlib.suppress(OverflowError, ValueError):
                return column.astype(dtype)
    return _inferred(pd, name, values(None))


# Datetime units, coarsest first
_UNITS = ('s', 'ms', 'us', 'ns')


def _finer_unit(have: Any, want: Any) -> bool:
    """Whether want is have's datetime or timedelta type (and zone) in a finer unit"""
    def _unit(dtype: Any) -> Optional[str]:
        if getattr(dtype, 'kind', None) not in ('M', 'm'):
            return None
        unit = getattr(dtype, 'unit', None) or np.datetime_data(dtype)[0]
        return unit if unit in _UNITS else None

    a, b = _unit(have), _unit(want)
    return (
        a is not None and b is not None and have.kind == want.kind
        and str(getattr(have, 'tz', None)) == str(getattr(want, 'tz', None))
        and _UNITS.index(a) < _UNITS.index(b)
    )


def _pandas_columns(pd: Any, frame: Any) -> Dict[Any, Tuple[Optional[Any], Callable]]:
    """A pandas frame's columns (see _held_columns), each value boxed as to_dict('records') boxes it"""
    frame = frame.reset_index(drop=True)
    missing = type(pd.NA)

    def _values(column: Any) -> Callable[[Optional[np.ndarray]], List[Any]]:
        def _at(idx: Optional[np.ndarray]) -> List[Any]:
            taken = column if idx is None else column.iloc[idx]
            listed = taken.tolist() if taken.dtype.kind in 'biuf' else list(taken)
            # Only numpy scalars and NA are boxed, so a column of neither is kept as listed
            if any(issubclass(kind, np.generic) or kind is missing for kind in set(map(type, listed))):
                return [_box(pd, x) for x in listed]
            return listed
        return _at

    return {name: (frame[name], _values(frame[name])) for name in frame.columns}


def _polars_columns(pd: Any, frame: Any) -> Dict[Any, Tuple[Optional[Any], Callable]]:
    """A Polars DataFrame's columns (see _held_columns), each value as Polars gives it in a row"""
    index = pd.RangeIndex(frame.height)

    def _values(series: Any) -> Callable[[Optional[np.ndarray]], List[Any]]:
        return lambda idx: (series if idx is None else series.gather(idx)).to_list()

    return {
        series.name: (_polars_series(pd, series, index), _values(series))
        for series in frame.get_columns()
    }


def _light_columns(pd: Any, table: LightTable) -> Dict[Any, Tuple[Optional[Any], Callable]]:
    """
    The light table's columns (see _held_columns): typed through its pandas
    conversion where every row has the column, and each row's value, None
    where a row lacks it. A column no row has is left out, as no row's
    properties name it
    """
    frame = light_to_pandas(table)
    present: Dict[str, np.ndarray] = table._present  # pylint: disable=protected-access
    nan_is_none = table._nan_is_none  # pylint: disable=protected-access

    def _values(
        name: str, array: np.ndarray, mask: Optional[np.ndarray]
    ) -> Callable[[Optional[np.ndarray]], List[Any]]:
        def _at(idx: Optional[np.ndarray]) -> List[Any]:
            taken = array if idx is None else array[idx]
            listed = list(taken) if taken.dtype.kind in 'OT' else taken.tolist()
            if taken.dtype.kind == 'f' and name in nan_is_none:
                listed = [None if math.isnan(x) else x for x in listed]
            if mask is not None:
                has = (mask if idx is None else mask[idx]).tolist()
                listed = [x if y else None for x, y in zip(listed, has)]
            return listed
        return _at

    out: Dict[Any, Tuple[Optional[Any], Callable]] = {}
    for name, array in table.frame.items():
        mask = present.get(name)
        if mask is not None and not mask.any():
            continue
        out[name] = (frame[name] if mask is None else None, _values(name, array, mask))
    return out


def _held_columns(pd: Any, held: Any) -> Optional[Dict[Any, Tuple[Optional[Any], Callable]]]:
    """
    For each data column of held data, in order: the column already typed,
    with a RangeIndex (or None), and a function giving its values as the
    rows' properties hold them (see _as_rows_give). None for data that is not
    a pandas frame, a Polars DataFrame or a light table
    """
    if isinstance(held, LightTable):
        return _light_columns(pd, held)
    calls = getattr(held, 'frame_calls', None)
    if calls is None:
        return None
    if isinstance(held, _PandasRows):
        return _pandas_columns(pd, held.frame)
    return _polars_columns(pd, held.frame)


def _time_column(pd: Any, name: str, times: _TimeColumns, end: bool) -> Any:
    """
    The start (or end) of each row's time as the rows' properties give it (a
    datetime in the row's zone, None for a row without a time), made as
    DataFrame(rows) makes it (see _as_rows_give)
    """
    micros = times.ends if end else times.starts
    zones = times._end_zones if end else times._start_zones  # pylint: disable=protected-access
    has = times.has_dt

    def _values(idx: Optional[np.ndarray]) -> List[Any]:
        out = []
        for row in (range(len(times)) if idx is None else idx.tolist()):
            dt = times.interval(row)
            out.append(None if dt is None else (dt.end if end else dt.start))
        return out

    timed = np.flatnonzero(has)
    distinct = (
        [zones.zone] if zones.codes is None
        else [zones.zones[x] for x in np.unique(zones.codes[timed]).tolist()]
    )
    column = None
    if len(distinct) == 1 and distinct[0] is not None:
        # Every time in one zone: the column in that zone, from the microseconds
        column = pd.Series(micros.view('datetime64[us]'), name=name).dt.tz_localize('UTC')
        column = column.dt.tz_convert(distinct[0]).where(has)
    return _as_rows_give(pd, name, column, _values)


def data_to_geopandas(fc: Any, include_properties: Optional[List[str]]) -> Optional[Any]:
    """
    The data and time columns of to_geopandas, in bulk, for a collection of
    points whose data is held (a pandas or Polars frame, or a light table),
    or of any shapes beside a frame: a
    pandas DataFrame with a RangeIndex, equal (columns, values and types) to
    the one built from the rows' properties, DataFrame(rows), with its
    columns in order: the data columns, then the times (or include_properties'
    order). None for any other collection, and for one with a data column
    named as a time or 'geometry' (where the two would share a column).
    """
    import pandas as pd  # pylint: disable=import-outside-toplevel

    source = _state(fc)
    if source is not None and _calls(source).lazy:
        fc = collected(fc)
    shapes = followed(fc)
    if not (isinstance(shapes, LazyPoints) or source is not None) or len(shapes) == 0:
        return None
    source = shapes._source  # pylint: disable=protected-access
    held = _held_columns(pd, source.properties)
    if held is None or {_START, _END, 'geometry'} & set(held):
        return None

    times = shapes.time_columns()
    timed = bool(times.has_dt.any())
    names = [*held, *((_START, _END) if timed else ())]
    columns = {}
    for name in dict.fromkeys(include_properties or names):
        if name in held:
            columns[name] = _as_rows_give(pd, name, *held[name])
        elif name in (_START, _END) and timed:
            columns[name] = _time_column(pd, name, times, name == _END)
        else:
            # No row's properties have it
            columns[name] = _inferred(pd, name, [None] * len(shapes))
    index = pd.RangeIndex(len(shapes))
    if not columns:
        return pd.DataFrame(index=index)
    # Copied where pandas does not copy on write, so a change to the output
    # leaves the held data as it was
    return pd.DataFrame(columns, index=index, copy=not _copy_on_write(pd))

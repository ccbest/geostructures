"""
Frame calls: a collection that holds its data in a frame hands a name it does
not have itself to that frame, in the frame tool's own syntax, and the result
is a collection again with its points and times still matched to its rows.

One cycle per call:

    lend    the held data, plus '__row' (each row's position) and the lent
            columns (each point's longitude and latitude, and its times)
    call    the tool's own method, untouched; geostructures never reads the
            expression
    take    the points and times by '__row' from the result, in its order
            (nothing is taken when '__row' comes back as it was lent)
    drop    '__row' and the lent columns, so the data holds only its own

Everything here is tool-neutral. What differs between tools (building the
lent columns, reading '__row' back, the tool's summary methods) lives in the
tool's adapter, reached through the data's `frame_calls`; a collection whose
data has none takes no frame calls.
"""

__all__ = [
    'NotACollectionWarning', 'RowsRefusedWarning', 'TrackOrderWarning',
    'frame_attribute', 'frame_call', 'frame_item', 'frame_names', 'is_tool_frame',
    'takes_frame_calls',
]

import inspect
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
import warnings

import numpy as np

from geostructures._shapely_io import LazyPoints, _Source
from geostructures.time import _TimeColumns
from geostructures.utils.logging import warn_once


ROW = '__row'

# Methods whose names start with these export the frame. They run on the frame
# with the lent columns and without '__row', so it never reaches a file
_EXPORT_PREFIXES = ('to_', 'write_', 'sink_')

# The roles a source column fills, as recorded in _Source.columns
_LONGITUDE, _LATITUDE = 'longitude', 'latitude'
_START, _END = 'datetime_start', 'datetime_end'


class NotACollectionWarning(UserWarning):
    """A frame call gave back a frame that is not the collection's rows"""


class RowsRefusedWarning(UserWarning):
    """A frame call gave rows that have no point or time, and was refused"""


class TrackOrderWarning(UserWarning):
    """A frame call on a Track gave rows that are not in time order"""


class LentColumn(NamedTuple):
    """One column lent to the frame for the length of a call"""

    name: str
    # 'row' (each row's position), 'number' (a coordinate) or 'time' (microseconds)
    kind: str
    values: np.ndarray
    # For a time: which rows have one (None when every row does), and the
    # zone the column carries
    has: Optional[np.ndarray] = None
    zone: str = 'UTC'


class _Lent:  # pylint: disable=too-few-public-methods
    """
    The names one collection lends under: the source's own column names for
    the points and times, recorded when it was read, with these exceptions:

    - a source read with a crs other than WGS84 lends 'longitude' and
      'latitude', holding what the points hold (WGS84 degrees), not the
      source's x and y names;
    - a source without a time lends no time column, and one source column for
      both endpoints is lent once;
    - a data column that already has a lent name keeps it, and the lent
      column takes 'gs_' and its name instead ('gs_row' for '__row').
    """

    __slots__ = ('row', 'longitude', 'latitude', 'start', 'end')

    def __init__(self, source: _Source, data_columns: List[str]):
        columns: Dict[str, str] = source.columns or {}
        if source.crs is None:
            lon, lat = columns.get(_LONGITUDE, _LONGITUDE), columns.get(_LATITUDE, _LATITUDE)
        else:
            lon, lat = _LONGITUDE, _LATITUDE

        times = source.times
        timed = len(times) == 0 or times._has is None or bool(times._has.any())  # pylint: disable=protected-access
        start: Optional[str] = columns.get(_START, _START) if timed else None
        end: Optional[str] = columns.get(_END, _END) if timed else None
        if end == start:
            end = None

        taken = set(data_columns)
        renamed: List[str] = []

        def _name(name: Optional[str]) -> Optional[str]:
            if name is None or name not in taken:
                return name
            renamed.append(name)
            return 'gs_' + name.strip('_')

        self.row = _name(ROW) or ROW
        self.longitude = _name(lon) or lon
        self.latitude = _name(lat) or lat
        self.start = _name(start)
        self.end = _name(end)
        if renamed:
            warn_once(
                f'Data column(s) {", ".join(map(repr, renamed))} have the name of a column '
                'geostructures lends to frame calls; they keep their names, and '
                'geostructures lends its own as gs_<name>. (this warning will not repeat)'
            )

    @property
    def names(self) -> List[str]:
        """Every lent column, '__row' first"""
        return [x for x in (self.row, self.longitude, self.latitude, self.start, self.end) if x]


def _zone_name(zones: Any) -> str:
    """The zone a lent time column carries: the zone every row shares, else UTC"""
    zone = zones.zone if zones.shared else None
    return getattr(zone, 'key', None) or 'UTC'


def _held(fc: Any) -> Optional[LazyPoints]:
    """The collection's points, if they are held beside a frame that takes frame calls"""
    held = fc.__dict__.get('_shapes')
    if isinstance(held, LazyPoints) and _calls(held) is not None:
        return held
    return None


def _calls(points: LazyPoints) -> Any:
    """The adapter of the tool holding the data, or None"""
    return getattr(points._source.properties, 'frame_calls', None)  # pylint: disable=protected-access


def _frame(points: LazyPoints) -> Any:
    """The held frame"""
    data: Any = points._source.properties  # pylint: disable=protected-access
    return data.frame


def takes_frame_calls(fc: Any) -> bool:
    """Whether a collection holds a frame that takes frame calls"""
    return _held(fc) is not None


def is_tool_frame(fc: Any, value: Any) -> bool:
    """Whether a collection takes frame calls and value is a frame of its tool"""
    held = _held(fc)
    return held is not None and bool(_calls(held).is_frame(value))


def _lend(fc: Any, empty: bool = False) -> Tuple[Any, _Lent, Any]:
    """
    The held frame with '__row' and the lent columns added, the names they
    were lent under, and the tool's adapter. With empty, the same columns
    without rows (for the column names and types).
    """
    points = _held(fc)
    assert points is not None
    source = points._source  # pylint: disable=protected-access
    calls = _calls(points)
    frame = _frame(points)
    lent = _Lent(source, calls.columns(frame))

    lons, lats = source.geometries
    times: _TimeColumns = source.times
    has = times._has  # pylint: disable=protected-access
    n = 0 if empty else len(lons)
    columns = [
        LentColumn(lent.row, 'row', np.arange(n, dtype=np.int64)),
        LentColumn(lent.longitude, 'number', lons[:n]),
        LentColumn(lent.latitude, 'number', lats[:n]),
    ]
    for name, micros, zones in (
        (lent.start, times.starts, times._start_zones),  # pylint: disable=protected-access
        (lent.end, times.ends, times._end_zones),  # pylint: disable=protected-access
    ):
        if name is not None:
            columns.append(LentColumn(
                name, 'time', micros[:n], None if has is None else has[:n], _zone_name(zones)
            ))

    return calls.lend(calls.empty(frame) if empty else frame, columns), lent, calls


def _ordered(times: _TimeColumns) -> bool:
    """
    Whether the rows are in order of their starts. Only asked of rows taken
    from a Track, which all have a time
    """
    starts = times.starts
    return len(starts) < 2 or bool((starts[1:] >= starts[:-1]).all())


def _collection(fc: Any, idx: Optional[np.ndarray], data: Any) -> Any:
    """
    A collection of fc's class (a FeatureCollection, with a warning, where a
    Track's rows would be out of time order) of data, with fc's points and
    times taken by idx (all of them, in order, when idx is None)
    """
    # Imported here: collections imports this module
    from geostructures.collections import FeatureCollection, Track  # pylint: disable=import-outside-toplevel,cyclic-import

    source = fc._shapes._source  # pylint: disable=protected-access
    (lons, lats), times = source.geometries, source.times
    if idx is not None:
        lons, lats, times = lons[idx], lats[idx], times.take(idx)
    points = LazyPoints._from_stores(  # pylint: disable=protected-access
        lons, lats, times, data, source.columns, source.crs
    )

    cls = type(fc)
    if isinstance(fc, Track) and idx is not None and not _ordered(times):
        warnings.warn(
            'The call gave rows that are not in time order, so the result is a '
            'FeatureCollection, not a Track. The original track is unchanged.',
            TrackOrderWarning,
            stacklevel=5,
        )
        cls = FeatureCollection
    return cls._from_shapes(points)


def _rewrap(fc: Any, calls: Any, result: Any, lent_frame: Any, lent: _Lent) -> Any:
    """
    What a frame call returns, from what the tool gave back: a collection when
    the result is rows of this one ('__row' as lent, without missing values,
    every value one of its positions), the collection unchanged when rows
    were added that have no point or time, and anything else as the tool gave
    it (a frame without '__row').
    """
    if not calls.is_frame(result):
        # A Series, a scalar, a dict, a group_by object...
        return result

    status, idx = calls.positions(result, lent.row)
    if status == 'nulls':
        warnings.warn(
            'The call gave rows that have no point or time (an outer join or a '
            'concat, for instance), so it was refused; the collection is returned '
            'unchanged.',
            RowsRefusedWarning,
            stacklevel=4,
        )
        return fc

    n = len(fc)
    if status != 'ok' or (len(idx) and (idx.min() < 0 or idx.max() >= n)):
        warnings.warn(
            "The call gave back a frame that is not the collection's rows (its "
            f"{ROW!r} column is gone or was changed), so it is returned as "
            f'a plain {calls.tool} frame, not a collection.',
            NotACollectionWarning,
            stacklevel=4,
        )
        return calls.drop(result, [lent.row])

    if calls.unchanged(result, lent_frame, lent.row):
        idx = None
    data = calls.held(calls.data(result, lent.names), n if idx is None else len(idx))
    return _collection(fc, idx, data)


def frame_call(fc: Any, name: str, args: Tuple, kwargs: Dict[str, Any]) -> Any:
    """Call the held frame's method name, through the cycle above"""
    lent_frame, lent, calls = _lend(fc)
    if name in calls.summaries or name.startswith(_EXPORT_PREFIXES):
        # Never rows of the collection: run without '__row', returned as the tool's own
        return getattr(calls.drop(lent_frame, [lent.row]), name)(*args, **kwargs)
    result = calls.call(lent_frame, lent.row, name, args, kwargs)
    return _rewrap(fc, calls, result, lent_frame, lent)


def frame_attribute(fc: Any, name: str) -> Any:
    """
    CollectionBase.__getattr__: the held frame's attribute name. A method is
    returned as a function making the call through the cycle above; any other
    attribute is read from the frame with the lent columns, without '__row'.
    """
    cls = type(fc)
    if name.startswith('_'):
        # Private and special names are never handed on: pickling, copy,
        # numpy's and the frame interchange hooks, and an object being unpickled
        raise AttributeError(f'{cls.__name__!r} object has no attribute {name!r}')

    own = inspect.getattr_static(cls, name, None)
    if hasattr(own, '__get__'):
        # One of the collection's own properties raised AttributeError, so
        # Python looked here: let its own error through
        return own.__get__(fc, cls)  # pylint: disable=unnecessary-dunder-call

    points = _held(fc)
    if points is None:
        raise AttributeError(
            f'{cls.__name__!r} object has no attribute {name!r} (it holds no frame, '
            'so it takes no frame calls)'
        )

    calls = _calls(points)
    frame = _frame(points)
    static = inspect.getattr_static(frame, name, None)
    if static is None:
        # The tool's own AttributeError, unless the frame makes the name itself
        getattr(frame, name)
    elif callable(static) or isinstance(static, (classmethod, staticmethod)):
        def _call(*args: Any, **kwargs: Any) -> Any:
            return frame_call(fc, name, args, kwargs)

        _call.__name__ = name
        _call.__doc__ = getattr(type(frame), name).__doc__
        return _call

    empty, lent, _ = _lend(fc, empty=True)
    found, value = calls.described(name, calls.drop(empty, [lent.row]), len(fc))
    if found:
        return value
    lent_frame, lent, _ = _lend(fc)
    return getattr(calls.drop(lent_frame, [lent.row]), name)


def frame_item(fc: Any, key: Any) -> Any:
    """
    fc[key] on a collection that takes frame calls, for a key other than a
    position or a slice: a column for a string (the lent columns included), the
    rows where a boolean mask the length of the collection is True, and
    anything else handed to the frame's own [] and treated as a call's result
    """
    if hasattr(key, 'dtype') and not isinstance(key, str):
        mask = np.asarray(key)
        if mask.dtype == bool and mask.ndim == 1 and len(mask) == len(fc):
            return fc._subset(mask)  # pylint: disable=protected-access

    lent_frame, lent, calls = _lend(fc)
    if isinstance(key, str):
        return lent_frame[key]
    return _rewrap(fc, calls, lent_frame[key], lent_frame, lent)


def frame_names(fc: Any) -> List[str]:
    """The public names of the held frame, for dir(); none without one"""
    points = _held(fc)
    if points is None:
        return []
    frame = _frame(points)
    return [x for x in dir(frame) if not x.startswith('_')]

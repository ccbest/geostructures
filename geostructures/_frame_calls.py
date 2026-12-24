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

On a lazy frame (a Polars LazyFrame) the cycle is built into the plan and
nothing runs: '__row' is numbered on the plan, the lent columns are taken from
the points by it before every call, and the collection the call gives holds
the plan in place of its points ('_pending'). Its rows are worked out the
first time something needs them (its length, a shape, geostructures' own
methods): the plan is run for '__row' alone, and the points and times are
taken by it (resolve). The data stays in the plan.

A call that changes the frame in place (pandas' inplace=True, pop, insert,
item assignment, a write through loc or iloc) runs on the lent frame, and the
collection then takes its points, times and data from that frame by the same
cycle; the caller's frame and the stored points are never written to.

pipe hands the lent frame to a function of the user's, so it is stricter than
the other calls: a function that returns None, or that gives the collection's
rows with a point's coordinates or a time changed, or a frame of another kind
still holding '__row', raises, where another call drops a change to a lent
column without a word. Rows are compared with the
points they are matched to; a lazy plan compares them inside the plan, so
there it raises when the plan runs.

Everything here is tool-neutral. What differs between tools (building the
lent columns, reading '__row' back, the tool's summary methods, which calls
change the frame in place) lives in the tool's adapter, reached through the
data's `frame_calls`; a collection whose data has none takes no frame calls.
"""

__all__ = [
    'NotACollectionWarning', 'RowsRefusedWarning', 'TrackOrderWarning',
    'collected', 'frame_assign', 'frame_attribute', 'frame_call', 'frame_item', 'frame_names',
    'is_tool_frame', 'lent_error', 'lent_kept', 'naive_columns', 'refuse_in_place', 'resolve', 'takes_frame_calls',
]

from datetime import timezone
import inspect
import sys
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple
import warnings

import numpy as np

from geostructures._base import _cached_property_names
from geostructures._shapely_io import LazyPoints, _Source
from geostructures.errors import NotACollectionWarning, RowsRefusedWarning, TrackOrderWarning
from geostructures.time import _TimeColumns
from geostructures.utils.logging import warn_once


ROW = '__row'

# A column a call creates whose name starts with one of these is dropped from
# what the call gives (made from '__row' or a hidden column, as by
# pl.all().name.suffix('_x')), unless the data already had it
_RESERVED = ('__row', '__gs_')

# The key in _Source.columns marking an endpoint whose source column had no
# timezone (lent without one): the role, then this
_NAIVE = ':naive'

# Methods whose names start with these export the frame. They run on the frame
# with the lent columns and without '__row', so it never reaches a file
_EXPORT_PREFIXES = ('to_', 'write_', 'sink_')

# The roles a source column fills, as recorded in _Source.columns
_LONGITUDE, _LATITUDE = 'longitude', 'latitude'
_START, _END = 'datetime_start', 'datetime_end'


class LentColumn(NamedTuple):
    """One column lent to the frame for the length of a call"""

    name: str
    # 'row' (each row's position), 'number' (a coordinate) or 'time' (microseconds)
    kind: str
    values: np.ndarray
    # For a time: which rows have one (None when every row does), and the
    # zone the column carries (None for a source column without one)
    has: Optional[np.ndarray] = None
    zone: Optional[str] = 'UTC'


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
      column takes 'gs_' and its name instead ('gs_row' for '__row'), with
      '_1', '_2'... added where the data has that name too.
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
                if name is not None:
                    taken.add(name)
                return name
            renamed.append(name)
            free = 'gs_' + name.strip('_')
            k = 0
            while free in taken:
                k += 1
                free = f'gs_{name.strip("_")}_{k}'
            taken.add(free)
            return free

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


def _zone_name(zones: Any, naive: bool) -> Optional[str]:
    """
    The zone a lent time column carries: the zone every row shares, else UTC;
    none where the source column had none and every row is still UTC. Named
    by a zoneinfo zone's key, or a pytz zone's name (pandas 2's zones)
    """
    zone = zones.zone if zones.shared else None
    if naive and zone is timezone.utc:
        return None
    return getattr(zone, 'key', None) or getattr(zone, 'zone', None) or 'UTC'


def naive_columns(columns: Dict[str, str], naive: Dict[str, bool]) -> Dict[str, str]:
    """
    A reader's columns (role to source column), marking each time role
    whose source column had no timezone (naive maps role to that), so a
    frame call lends it without one
    """
    return {**columns, **{role + _NAIVE: columns[role] for role, flag in naive.items() if flag}}


def _state(fc: Any) -> Optional[_Source]:
    """
    What a frame call on fc lends from: the source of its points, when they
    are held beside a frame that takes frame calls; or, for a collection made
    by a call on a lazy frame whose rows are not yet known, the points its
    plan's '__row' counts in, with that plan (the tool's pending rows) as
    the data. None for a collection that takes no frame calls.
    """
    pending = fc.__dict__.get('_pending')
    if pending is not None:
        return pending
    held = fc.__dict__.get('_shapes')
    if isinstance(held, LazyPoints):
        source = held._source  # pylint: disable=protected-access
        if _calls(source) is not None:
            return source
    return None


def _calls(source: _Source) -> Any:
    """The adapter of the tool holding the data, or None"""
    return getattr(source.properties, 'frame_calls', None)


def _frame(source: _Source) -> Any:
    """The held frame"""
    data: Any = source.properties
    return data.frame


def takes_frame_calls(fc: Any) -> bool:
    """Whether a collection holds a frame that takes frame calls"""
    return _state(fc) is not None


def is_tool_frame(fc: Any, value: Any) -> bool:
    """Whether a collection takes frame calls and value is a frame of its tool"""
    source = _state(fc)
    return source is not None and bool(_calls(source).is_frame(value))


def refuse_in_place(fc: Any) -> None:
    """
    Raise TypeError if fc holds a lazy frame: a plan's rows are not known
    until it runs, so rows cannot be added to it or removed in place
    """
    source = _state(fc)
    if source is not None and _calls(source).lazy:
        raise TypeError(
            f'A {type(fc).__name__} holding a lazy {_calls(source).tool} frame cannot be '
            'changed in place (append, extend, insert, pop, remove, clear, del or item '
            'assignment); collect() it first.'
        )


def _lent_times(source: _Source, lent: _Lent, n: int) -> List[LentColumn]:
    """
    The lent time columns, of the first n rows: each in the zone its rows
    share (see _zone_name)
    """
    times: _TimeColumns = source.times
    has = times._has  # pylint: disable=protected-access
    roles = source.columns or {}
    columns = []
    for name, role, micros, zones in (
        (lent.start, _START, times.starts, times._start_zones),  # pylint: disable=protected-access
        (lent.end, _END, times.ends, times._end_zones),  # pylint: disable=protected-access
    ):
        if name is not None:
            columns.append(LentColumn(
                name, 'time', micros[:n], None if has is None else has[:n],
                _zone_name(zones, role + _NAIVE in roles),
            ))
    return columns


def _lend(fc: Any, empty: bool = False) -> Tuple[Any, _Lent, Any]:
    """
    The held frame with '__row' and the lent columns added, the names they
    were lent under, and the tool's adapter. With empty, the same columns
    without rows (for the column names and types).
    """
    source = _state(fc)
    assert source is not None
    calls = _calls(source)
    frame = _frame(source)
    lent = _Lent(source, calls.columns(frame))

    points = source.geometries
    lons, lats = points.longitudes, points.latitudes
    # A lazy frame's lent columns are taken from every point by '__row'
    # inside the plan (where '__row' is numbered too); a frame's are the
    # points as they are
    n = 0 if empty and not calls.lazy else len(lons)
    columns = [
        LentColumn(lent.longitude, 'number', lons[:n]),
        LentColumn(lent.latitude, 'number', lats[:n]),
        *_lent_times(source, lent, n),
    ]

    if calls.lazy:
        plan = calls.lend(calls.numbered(source.properties, lent.row), lent.row, columns)
        return (calls.empty(plan) if empty else plan), lent, calls
    # '__row' last, so a column's position counts the data and lent columns alone
    columns.append(LentColumn(lent.row, 'row', np.arange(n, dtype=np.int64)))
    return calls.lend(calls.empty(frame) if empty else frame, columns), lent, calls


def _unnumbered(fc: Any) -> Any:
    """
    The held frame with the lent columns and without '__row', for the calls
    that never give rows (summaries, exports). A lazy plan is never numbered
    for them, so '__row' is not in the plan they run or show: its rows are
    worked out first (resolve), and the lent columns are added to it in
    order, as they are to a frame
    """
    lent_frame, lent, calls = _lend(fc)
    if not calls.lazy:
        return calls.drop(lent_frame, [lent.row])
    _ = fc._shapes  # pylint: disable=protected-access
    source = _state(fc)
    assert source is not None
    rows: Any = source.properties
    return calls.lent_in_order(rows, _lent_points(source, lent))


def _ordered(times: _TimeColumns) -> bool:
    """
    Whether the rows are in order of their starts. Only asked of rows taken
    from a Track, which all have a time
    """
    starts = times.starts
    return len(starts) < 2 or bool((starts[1:] >= starts[:-1]).all())


def _points(source: _Source, idx: Optional[np.ndarray], data: Any) -> LazyPoints:
    """Points holding data, with source's points and times taken by idx (all, in order, if None)"""
    points, times = source.geometries, source.times
    if idx is not None:
        points, times = points.take(idx), times.take(idx)
    return LazyPoints._from_stores(  # pylint: disable=protected-access
        points, times, data, source.columns, source.crs
    )


def _collection(fc: Any, points: LazyPoints, reordered: bool, stacklevel: int) -> Any:
    """
    A collection of fc's class holding points: a FeatureCollection instead,
    with a warning, where a Track's rows were reordered out of time order
    """
    # Imported here: collections imports this module
    from geostructures.collections import FeatureCollection, Track  # pylint: disable=import-outside-toplevel,cyclic-import

    cls = type(fc)
    if isinstance(fc, Track) and reordered and not _ordered(points._source.times):  # pylint: disable=protected-access
        warnings.warn(
            'The call gave rows that are not in time order, so the result is a '
            'FeatureCollection, not a Track. The original track is unchanged.',
            TrackOrderWarning,
            stacklevel=stacklevel + 1,
        )
        cls = FeatureCollection
    return cls._from_shapes(points)


def _positions(calls: Any, frame: Any, row: str, n: int) -> Tuple[str, Optional[np.ndarray]]:
    """
    The positions frame's '__row' holds, and whether they are the rows of a
    collection of n: 'ok'; 'nulls' where some are missing; 'changed' where
    '__row' is gone, of another type or out of range
    """
    status, idx = calls.positions(frame, row)
    if status == 'ok' and len(idx) and (idx.min() < 0 or idx.max() >= n):
        return 'changed', None
    return status, idx


def _named_back(calls: Any, result: Any, lent_frame: Any, lent: _Lent) -> Any:
    """
    result with '__row', the lent columns and the tool's hidden ones given
    back their names, where the call only renamed columns (as many as the
    lent frame, of the same types in the same order) and renamed one of
    those: a rename of a lent column is discarded as any change to one is,
    and the data columns keep their new names. None where the call did
    more, renamed none of them, or renamed a data column to one of their names
    """
    before, after = calls.dtypes(lent_frame), calls.dtypes(result)
    if len(before) != len(after) or any(old[1] != new[1] for old, new in zip(before, after)):
        return None
    lent_names = {*lent.names, *calls.hidden}
    if all(new[0] == old[0] for old, new in zip(before, after) if old[0] in lent_names):
        return None
    names = [
        old[0] if old[0] in lent_names else new[0] for old, new in zip(before, after)
    ]
    data = [new[0] for old, new in zip(before, after) if old[0] not in lent_names]
    if lent_names & set(data) or len(set(names)) != len(names):
        return None
    return calls.named(result, names)


def lent_kept(found: Optional[Tuple[np.ndarray, Optional[np.ndarray]]], lent: LentColumn) -> bool:
    """
    Whether a column a call gave back (its values and which rows have one, as
    the tool's adapter reads them; None where they are not of the lent kind)
    still holds what was lent. A time is compared as an instant, to the
    microsecond, whatever zone it is shown in
    """
    if found is None:
        return False
    values, has = found
    expected = lent.values
    if has is not None or lent.has is not None:
        has = np.ones(len(values), dtype=bool) if has is None else has
        if not np.array_equal(has, np.ones(len(expected), dtype=bool) if lent.has is None else lent.has):
            return False
        values, expected = values[has], expected[has]
    return bool(np.array_equal(values, expected))


def lent_error(names: List[str]) -> ValueError:
    """The error for a function given to pipe that changed the lent columns names"""
    return ValueError(
        f"The function given to pipe changed {', '.join(map(repr, names))}, which geostructures "
        "lends from each row's point and time, so the change cannot be kept. Put the new values "
        "in a column of another name, or change points and times through geostructures' own "
        'methods.'
    )


def _refuse_other_frame(calls: Any, result: Any, lent: _Lent) -> None:
    """
    Raise TypeError where a function given to pipe gave a frame of another
    kind than the one it was handed (a DataFrame for a LazyFrame or the
    reverse, or another tool's) that still holds '__row' or a hidden column:
    its rows cannot be matched or checked, and it would show those columns.
    One without them (a summary) is the function's own result
    """
    polars, pandas = sys.modules.get('polars'), sys.modules.get('pandas')
    if polars is not None and isinstance(result, (polars.DataFrame, polars.LazyFrame)):
        kind, columns = f'a Polars {type(result).__name__}', result.collect_schema().names()
    elif pandas is not None and isinstance(result, pandas.DataFrame):
        kind, columns = 'a pandas DataFrame', list(result.columns)
    else:
        return
    found = [x for x in (lent.row, *calls.hidden) if x in columns]
    if not found:
        return
    if calls.tool == 'Polars' and 'Polars' in kind:
        advice = (
            'Return a LazyFrame, and call collect() on the collection before or after pipe instead'
            if calls.lazy else
            'Return a DataFrame, or call lazy() on the collection before pipe'
        )
    else:
        advice = 'Return the kind of frame the function is given, or convert what pipe gives back'
    raise TypeError(
        f"The function given to pipe returned {kind}, but it was given a {calls.tool} "
        f"{'LazyFrame' if calls.lazy else 'DataFrame'}, so its rows cannot be matched to their "
        f'points and times. {advice}. (For a summary, leave out {", ".join(map(repr, found))}, '
        'which geostructures adds.)'
    )


def _lent_places(
    calls: Any, result: Any, lent_frame: Any, lent: _Lent, renamed: bool
) -> Dict[str, str]:
    """
    The column of a call's result each lent column is to be read from: the one
    of its name, or, where the call only renamed columns (renamed), the one in
    its place. A lent column the call dropped has none
    """
    after = [name for name, _ in calls.dtypes(result)]
    places = {name: name for name in lent.names if name in after}
    if renamed:
        for (name, _), now in zip(calls.dtypes(lent_frame), after):
            if name in lent.names:
                places.setdefault(name, now)
    return places


def _lent_points(source: _Source, lent: _Lent) -> List[LentColumn]:
    """What source's points and times are lent as: every lent column but '__row'"""
    points = source.geometries
    lons, lats = points.longitudes, points.latitudes
    return [
        LentColumn(lent.longitude, 'number', lons),
        LentColumn(lent.latitude, 'number', lats),
        *_lent_times(source, lent, len(lons)),
    ]


def _made(fc: Any, calls: Any, frame: Any, lent: _Lent) -> Tuple[Any, List[str]]:
    """
    frame, a call's result, without what the call made from '__row' or a
    hidden column, and the columns to drop for it: of the columns the data
    did not have, those named with a reserved prefix (pl.all().name.suffix('_x')
    gives '__row_x') or of '__row's own type are dropped, and a struct's
    fields of those names (pl.struct(pl.all())) are taken out of it. The
    prefixes are reserved: a call cannot make columns named that way
    """
    source = _state(fc)
    assert source is not None
    rows: Any = source.properties
    had = {*rows.columns, *lent.names, *calls.hidden}
    made = [x for x in calls.columns(frame) if x not in had]
    if not made:
        return frame, []
    like = set(calls.lent_like(frame))
    drop = [x for x in made if x.startswith(_RESERVED) or x in like]
    fields = calls.fields(frame)
    keep: Dict[str, List[str]] = {}
    for name in made:
        if name in drop or not any(x.startswith(_RESERVED) for x in fields.get(name, ())):
            continue
        keep[name] = [x for x in fields[name] if not x.startswith(_RESERVED)]
        if not keep[name]:
            del keep[name]
            drop.append(name)
    if keep:
        frame = calls.kept_fields(frame, keep)
    return frame, drop


def _not_a_collection(  # pylint: disable=too-many-arguments
    fc: Any, calls: Any, result: Any, lent_frame: Any, lent: _Lent, stacklevel: int
) -> Any:
    """
    The tool's frame result without '__row', with the warning that it is not
    a collection. '__row' is found by its name where that is the only column
    of the name; otherwise (renamed, or a data column renamed to it) by its
    place where the result has the lent frame's columns, and failing that as
    the tool can tell it (row_places: by its type in Polars, by its memory or
    values in pandas). A data column is never dropped for it, nor a column
    the call made from '__row' or a hidden one kept (see _made)
    """
    warnings.warn(
        "The call gave back a frame that is not the collection's rows (its "
        f"{ROW!r} column is gone or was changed), so it is returned as "
        f'a plain {calls.tool} frame, not a collection.',
        NotACollectionWarning,
        stacklevel=stacklevel + 1,
    )
    before, after = calls.dtypes(lent_frame), calls.dtypes(result)
    result, made = _made(fc, calls, result, lent)
    names = [name for name, _ in after]
    if names.count(lent.row) == 1:
        return calls.drop(result, [lent.row, *made])
    row_type = dict(before)[lent.row]
    at = [name for name, _ in before].index(lent.row)
    if len(before) == len(after) and after[at][1] == row_type:
        hidden = [i for i, (name, _) in enumerate(before) if name in calls.hidden]
        return calls.dropped_at(result, [at, *hidden])
    places = calls.row_places(result, lent_frame, lent.row)
    return calls.dropped_at(result, sorted({*places, *(names.index(x) for x in made)}))


def _rewrap(  # pylint: disable=too-many-arguments
    fc: Any, calls: Any, result: Any, lent_frame: Any, lent: _Lent, stacklevel: int = 4,
    strict: bool = False,
) -> Any:
    """
    What a frame call returns, from what the tool gave back: a collection when
    the result is rows of this one ('__row' as lent, without missing values,
    every value one of its positions), the collection unchanged when rows
    were added that have no point or time, and anything else as the tool gave
    it (a frame without '__row'). With strict (pipe), rows of this collection
    whose lent columns were changed raise ValueError.
    """
    if not calls.is_frame(result):
        # A Series (without a '__row' entry, as a row or a result per
        # column gives), a scalar, a dict...
        return calls.without(result, lent.row)

    n = len(fc)
    given = result
    named = _named_back(calls, result, lent_frame, lent)
    if named is not None:
        # Only names changed, the lent ones among them: they take theirs back
        result = named
    idx: Optional[np.ndarray] = None
    if not calls.unchanged(result, lent_frame, lent.row):
        # Only rows that may have changed are read back, which copies them
        status, idx = _positions(calls, result, lent.row, n)
        if status == 'nulls':
            warnings.warn(
                'The call gave rows that have no point or time (an outer join or a '
                'concat, for instance), so it was refused; the collection is returned '
                'unchanged.',
                RowsRefusedWarning,
                stacklevel=stacklevel,
            )
            return fc
        if status != 'ok':
            return _not_a_collection(fc, calls, result, lent_frame, lent, stacklevel)

    result, made = _made(fc, calls, result, lent)
    data = calls.held(calls.data(result, [*lent.names, *made]), n if idx is None else len(idx))
    source = _state(fc)
    assert source is not None
    points = _points(source, idx, data)
    if strict:
        places = _lent_places(calls, given, lent_frame, lent, named is not None)
        changed = [
            x.name for x in _lent_points(points._source, lent)  # pylint: disable=protected-access
            if x.name in places and not lent_kept(calls.values(given, places[x.name], x.kind), x)
        ]
        if changed:
            raise lent_error(changed)
    return _collection(fc, points, idx is not None, stacklevel)


def _rewrap_lazy(  # pylint: disable=too-many-arguments
    fc: Any, calls: Any, result: Any, lent_frame: Any, lent: _Lent, strict: bool = False
) -> Any:
    """
    What a frame call on a lazy frame returns: a collection whose rows are not
    yet known when the plan still holds '__row' as lent, and anything else as
    the tool gave it. A Track's rows are resolved at once, to know whether
    they are still in time order. With strict (pipe), the plan compares the
    lent columns with the points when it runs, and raises ValueError where
    they were changed.
    """
    if not calls.is_frame(result):
        return result

    source = _state(fc)
    assert source is not None
    named = _named_back(calls, result, lent_frame, lent)
    if strict:
        places = _lent_places(calls, result, lent_frame, lent, named is not None)
        result = calls.lent_checked(result, places.get(lent.row), {
            places[x.name]: x for x in _lent_points(source, lent) if x.name in places
        })
        named = None if named is None else _named_back(calls, result, lent_frame, lent)
    if named is not None:
        # Only names changed, the lent ones among them: they take theirs back
        result = named
    result, made = _made(fc, calls, result, lent)
    rows = calls.pending(result, lent.row, [*lent.names[1:], *made], source.properties)
    if rows is None:
        return _not_a_collection(fc, calls, result, lent_frame, lent, 4)

    cls: Any = type(fc)
    new = cls.__new__(cls)
    new.__dict__['_pending'] = _Source(
        source.geometries, source.times, rows, source.columns, crs=source.crs
    )

    from geostructures.collections import Track  # pylint: disable=import-outside-toplevel,cyclic-import

    if isinstance(fc, Track):
        return _collection(fc, resolve(new), True, 4)
    return new


def _identity(idx: np.ndarray, n: int) -> Optional[np.ndarray]:
    """idx, or None where it is every one of n positions in order"""
    if len(idx) == n and bool((idx == np.arange(n)).all()):
        return None
    return idx


def _matched(calls: Any, frame: Any, row: str, n: int) -> Optional[np.ndarray]:
    """
    The positions in n points a run plan's '__row' holds (None for all of
    them, in order). Raises ValueError where they cannot be the collection's
    rows: on a lazy frame that is found only when the plan runs, too late to
    refuse the call or hand back the tool's frame, as on an eager one.
    """
    status, idx = _positions(calls, frame, row, n)
    if status == 'ok':
        assert idx is not None
        return _identity(idx, n)
    cause = (
        'it gave rows that have no point or time (an outer join or a concat, for instance)'
        if status == 'nulls' else f'its {ROW!r} column was changed'
    )
    raise ValueError(
        f"The lazy chain's rows cannot be matched to points: {cause}. On a lazy frame "
        'this is found only when the plan runs. Make the call on the collected '
        'collection (collect() first), where it is refused or gives the tool\'s own frame.'
    )


def resolve(fc: Any) -> LazyPoints:
    """
    The points of a collection made by a call on a lazy frame, worked out the
    first time they are needed: its plan is run for '__row' (and the
    row-order check's columns) alone, the points and times are taken by it,
    and the data stays in the plan. The collection then holds them as any
    collection does. Raises ValueError where the rows cannot be matched.
    """
    source: _Source = fc.__dict__['_pending']
    calls = _calls(source)
    rows: Any = source.properties
    lons = source.geometries.longitudes
    frame = calls.resolve(rows)
    idx = _matched(calls, frame, rows.row, len(lons))
    n = len(lons) if idx is None else len(idx)
    points = _points(source, idx, calls.resolved(rows, n, idx))
    held = points._source.geometries  # pylint: disable=protected-access
    calls.check_guard(rows, frame, held.longitudes, held.latitudes, idx)

    fc.__dict__['_shapes'] = points
    del fc.__dict__['_pending']
    return points


def _changed_kind(fc: Any, name: str, args: Tuple, kwargs: Dict[str, Any]) -> Any:
    """
    lazy() and collect(): a collection holding the frame as the tool's
    method gives it, a lazy frame or a collected one, with the same rows
    """
    source = _state(fc)
    assert source is not None
    calls = _calls(source)
    rows: Any = source.properties
    lons = source.geometries.longitudes

    if not calls.lazy:
        frame = rows.frame
        data = calls.lazied(getattr(frame, name)(*args, **kwargs), frame.columns, len(lons))
        return _collection(fc, _points(source, None, data), False, 4)

    if name == 'lazy':
        # Already lazy: the same rows, known or not
        cls: Any = type(fc)
        new = cls.__new__(cls)
        new.__dict__.update(fc.__dict__)
        return new

    # collect(): the whole plan run once, '__row' with it
    lent = _Lent(source, rows.columns)
    frame = calls.collected(calls.numbered(rows, lent.row), kwargs)
    idx = _matched(calls, frame, lent.row, len(lons))
    n = len(lons) if idx is None else len(idx)
    points = _points(source, idx, calls.eager(frame, rows.columns, n))
    held = points._source.geometries  # pylint: disable=protected-access
    calls.check_guard(rows, frame, held.longitudes, held.latitudes, idx)
    return _collection(fc, points, idx is not None, 4)


def collected(fc: Any) -> Any:
    """
    A collection holding a lazy frame, collected as collect() collects it:
    its rows worked out first where a call made it (resolve), then the plan
    run once, with the row-order check
    """
    _ = fc._shapes  # pylint: disable=protected-access
    return _changed_kind(fc, 'collect', (), {})


def _replace(fc: Any, points: LazyPoints) -> None:
    """fc holds points from now on, forgetting what it worked out from the old ones"""
    for name in _cached_property_names(type(fc)):  # type: ignore[arg-type]
        fc.__dict__.pop(name, None)
    fc.__dict__['_shapes'] = points


def _apply(fc: Any, calls: Any, frame: Any, lent: _Lent, stacklevel: int) -> None:
    """
    After a call changed the lent frame in place: fc takes its rows from it,
    the points and times by '__row' and the data without the lent columns.
    Refused, with a warning and fc unchanged, where the frame is no longer
    the collection's rows, or a Track's rows are no longer in time order (an
    object cannot change its class in place)
    """
    n = len(fc)
    status, idx = _positions(calls, frame, lent.row, n)
    if status != 'ok':
        cause = (
            'rows that have no point or time' if status == 'nulls'
            else f"a frame whose {ROW!r} column is gone or was changed"
        )
        warnings.warn(
            f'The in-place call left {cause}, so it was not applied; the collection '
            'is unchanged.',
            RowsRefusedWarning if status == 'nulls' else NotACollectionWarning,
            stacklevel=stacklevel + 1,
        )
        return
    assert idx is not None
    idx = _identity(idx, n)
    source = _state(fc)
    assert source is not None
    frame, made = _made(fc, calls, frame, lent)
    data = calls.held(calls.data(frame, [*lent.names, *made]), n if idx is None else len(idx))
    points = _points(source, idx, data)

    from geostructures.collections import Track  # pylint: disable=import-outside-toplevel,cyclic-import

    if isinstance(fc, Track) and idx is not None and not _ordered(points._source.times):  # pylint: disable=protected-access
        warnings.warn(
            'The in-place call left rows that are not in time order, so it was not '
            'applied: a Track cannot become a FeatureCollection in place. The track '
            'is unchanged; make the call without inplace to get a FeatureCollection.',
            TrackOrderWarning,
            stacklevel=stacklevel + 1,
        )
        return
    _replace(fc, points)


def _run(act: Callable[[], Any], stacklevel: int) -> Any:
    """
    act(), with the warnings the tool gives while it runs (a deprecation,
    for instance) passed on as from the user's line, stacklevel frames up
    from the caller of this function, rather than from geostructures'
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        value = act()
    for found in caught:
        warnings.warn(found.message, found.category, stacklevel=stacklevel + 1)
    return value


def _in_place(fc: Any, act: Callable[[Any], Any], stacklevel: int) -> Any:
    """
    A call that changes the frame in place: act is run on the lent frame (in
    the tool's safe mode for writes), fc takes its rows from the changed
    frame, and what act gave is returned. stacklevel counts from here
    """
    refuse_in_place(fc)
    lent_frame, lent, calls = _lend(fc)
    with calls.writing():
        value = _run(lambda: act(lent_frame), stacklevel + 1)
    _apply(fc, calls, lent_frame, lent, stacklevel + 1)
    return value


class Indexer:
    """
    A frame tool's indexer (pandas' loc, iloc, at, iat) on a collection: the
    key goes to the indexer of the lent frame. What it gives is treated as a
    call's result (fc.loc[mask] is a collection, fc.loc[mask, 'speed'] a
    Series), and a write through it changes the collection's frame in place.
    """

    __slots__ = ('_fc', '_name')

    def __init__(self, fc: Any, name: str):
        self._fc = fc
        self._name = name

    def __getitem__(self, key: Any) -> Any:
        fc = self._fc
        lent_frame, lent, calls = _lend(fc)
        # A position counts the data and lent columns alone, and '__row' is
        # not a label (the tool's own error)
        key = calls.indexer_key(self._name, key, lent_frame, lent.row)
        result = _run(lambda: getattr(lent_frame, self._name)[key], 2)
        return _rewrap(fc, calls, result, lent_frame, lent, 3)

    def __setitem__(self, key: Any, value: Any) -> None:
        source = _state(self._fc)
        assert source is not None
        calls = _calls(source)
        row = _Lent(source, calls.columns(_frame(source))).row

        def _act(frame: Any) -> None:
            # A row's values go to the data and lent columns alone
            at = calls.indexer_key(self._name, key, frame, row, write=True)
            getattr(frame, self._name)[at] = value

        _in_place(self._fc, _act, 2)


def frame_assign(fc: Any, key: Any, value: Any) -> None:
    """
    fc[key] = value on a collection that takes frame calls, for a key other
    than a position or a slice: handed to the frame's own item assignment
    (pandas sets a column; Polars raises its own error), and the collection
    takes the changed frame. A lent column's name is refused: points and times
    are changed through geostructures' own methods.
    """
    refuse_in_place(fc)
    source = _state(fc)
    assert source is not None
    calls = _calls(source)
    lent = _Lent(source, calls.columns(_frame(source)))
    keys = [key] if isinstance(key, str) else key if isinstance(key, list) else []
    taken = [x for x in keys if isinstance(x, str) and x in lent.names]
    if taken:
        raise ValueError(
            f'{", ".join(map(repr, taken))} is lent by geostructures for the length of a '
            "call (each row's point, time or position), and cannot be assigned to; "
            "change points and times through geostructures' own methods."
        )

    def _act(frame: Any) -> None:
        frame[key] = value

    _in_place(fc, _act, 3)


def frame_call(fc: Any, name: str, args: Tuple, kwargs: Dict[str, Any]) -> Any:
    """Call the held frame's method name, through the cycle above"""
    if name in ('collect', 'lazy'):
        return _changed_kind(fc, name, args, kwargs)

    source = _state(fc)
    assert source is not None
    if _calls(source).mutates(name, kwargs):
        return _in_place(fc, lambda frame: getattr(frame, name)(*args, **kwargs), 3)

    calls = _calls(source)
    if calls.shows_plan(name, kwargs):
        raise TypeError(
            f'{name}() would show the plan as geostructures built it, with the row numbers '
            f'it keeps for a {type(fc).__name__}; collect() it first, then call '
            f'{name}() on the collected frame or lazy() it again.'
        )
    if name in calls.summaries or name.startswith(_EXPORT_PREFIXES):
        # Never rows of the collection: run without '__row', returned as the tool's own
        frame = _unnumbered(fc)
        return _run(lambda: getattr(frame, name)(*args, **kwargs), 3)
    lent_frame, lent, calls = _lend(fc)
    result = _run(lambda: calls.call(lent_frame, lent.row, name, args, kwargs), 3)
    strict = name == 'pipe'
    if strict and result is None:
        raise TypeError(
            'The function given to pipe returned None, so there is nothing to make a collection '
            'from. It may be missing its return statement: return the changed frame (or, for a '
            'function called only for what it does, the frame it was given).'
        )
    if strict and not calls.is_frame(result):
        _refuse_other_frame(calls, result, lent)
    if calls.lazy:
        return _rewrap_lazy(fc, calls, result, lent_frame, lent, strict)
    return _rewrap(fc, calls, result, lent_frame, lent, strict=strict)


def frame_attribute(fc: Any, name: str) -> Any:
    """
    CollectionBase.__getattr__: the held frame's attribute name. A method is
    returned as a function making the call through the cycle above; any other
    attribute is read from the frame with the lent columns, without '__row'.
    A collection whose rows are not yet known works them out (resolve) when
    its points are first asked for.
    """
    cls = type(fc)
    if name == '_shapes' and '_pending' in fc.__dict__:
        return resolve(fc)
    if name.startswith('_'):
        # Private and special names are never handed on: pickling, copy,
        # numpy's and the frame interchange hooks, and an object being unpickled
        raise AttributeError(f'{cls.__name__!r} object has no attribute {name!r}')

    own = inspect.getattr_static(cls, name, None)
    if hasattr(own, '__get__'):
        # One of the collection's own properties raised AttributeError, so
        # Python looked here: let its own error through
        return own.__get__(fc, cls)  # pylint: disable=unnecessary-dunder-call

    source = _state(fc)
    if source is None:
        # Imported here: it imports the tool adapters, which import this module
        from geostructures._as_frame import NoFrameError  # pylint: disable=import-outside-toplevel,cyclic-import

        raise NoFrameError(fc, name)

    calls = _calls(source)
    if name in calls.indexers:
        return Indexer(fc, name)
    frame = _frame(source)
    static = inspect.getattr_static(frame, name, None)
    if static is None:
        # The tool's own AttributeError, unless the frame makes the name itself
        # (pandas gives its columns, the lent ones included, as attributes)
        empty, lent, _ = _lend(fc, empty=True)
        getattr(empty, name)
    elif callable(static) or isinstance(static, (classmethod, staticmethod)):
        def _call(*args: Any, **kwargs: Any) -> Any:
            return frame_call(fc, name, args, kwargs)

        _call.__name__ = name
        _call.__doc__ = getattr(type(frame), name).__doc__
        return _call

    empty, lent, _ = _lend(fc, empty=True)
    # A lazy frame's height is not known without running it
    n = None if calls.lazy else len(fc)
    found, value = calls.described(name, calls.drop(empty, [lent.row]), n)
    if found:
        return value
    lent_frame, lent, _ = _lend(fc)
    return getattr(calls.drop(lent_frame, [lent.row]), name)


def frame_item(fc: Any, key: Any) -> Any:
    """
    fc[key] on a collection that takes frame calls, for a key other than a
    position or a slice: a column for a string (the lent columns included), the
    rows where a boolean mask the length of the collection is True, the
    collection with only those data columns for a list of column names where
    that is how the tool chooses columns (pandas), and anything else handed to
    the frame's own [] and treated as a call's result
    """
    if hasattr(key, 'dtype') and not isinstance(key, str):
        mask = np.asarray(key)
        if mask.dtype == bool and mask.ndim == 1 and len(mask) == len(fc):
            return fc._subset(mask)  # pylint: disable=protected-access

    lent_frame, lent, calls = _lend(fc)
    if calls.is_missing_mask(key):
        raise ValueError(
            'The boolean mask has missing values, so it cannot choose rows. Fill them '
            'first: with False to leave those rows out, or with True to keep them.'
        )
    if isinstance(key, str):
        # '__row' is never handed out: asked for by name, the tool's own error
        return (calls.drop(lent_frame, [lent.row]) if key == lent.row else lent_frame)[key]
    if isinstance(key, tuple):
        # A column's position counts the data and lent columns alone
        key = calls.item_key(key, lent_frame, lent.row)
    if calls.column_lists and isinstance(key, list) and key and all(isinstance(x, str) for x in key):
        # '__row' and the lent columns stay, as with Polars' select
        key = key + [x for x in lent.names if x not in key]
    # (A Polars LazyFrame takes no key but a slice, which a collection takes
    # itself, so it raises its own TypeError here)
    result = lent_frame[key]
    return (
        _rewrap_lazy(fc, calls, result, lent_frame, lent) if calls.lazy
        else _rewrap(fc, calls, result, lent_frame, lent)
    )


def frame_names(fc: Any) -> List[str]:
    """The public names of the held frame, for dir(); none without one"""
    source = _state(fc)
    if source is None:
        return []
    frame = _frame(source)
    return [x for x in dir(frame) if not x.startswith('_')]

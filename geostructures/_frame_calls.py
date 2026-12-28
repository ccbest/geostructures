"""
pipe: a collection that holds its data in a frame hands that frame to a
function of the user's, which works on it in the frame tool's own syntax, and
the result is a collection again with its points and times still matched to
its rows. It is the one way to run frame code on a collection's rows.

One cycle per pipe:

    lend    the held data, plus '__row' (each row's position) and the lent
            columns (each point's longitude and latitude, and its times)
    call    the user's function, on that frame; geostructures never reads
            what it does
    take    the points and times by '__row' from the result, in its order
            (nothing is taken when '__row' comes back as it was lent)
    check   that the lent columns still hold those points and times
    drop    '__row' and the lent columns, so the data holds only its own

A function that returns None, one that gives the collection's rows with a
point's coordinates or a time changed, and one that gives a frame of another
kind still holding '__row', raise. The caller's frame and the stored points
are never written to, whatever the function does to the frame it is given.

On a lazy frame (a Polars LazyFrame) the cycle is built into the plan and
nothing runs: '__row' is numbered on the plan, the lent columns are taken from
the points by it before the function sees it, the check is made inside the
plan, and the collection pipe gives holds the plan in place of its points
('_pending'). Its rows are worked out the first time something needs them (its
length, a shape, geostructures' own methods): the plan is run for '__row'
alone, and the points and times are taken by it (resolve). The data stays in
the plan.

Beside pipe, a collection holding a frame gives a column by its name
(frame_column), and collect() and lazy() change a Polars frame's kind
(frame_kind). No other name is handed to the frame (frame_attribute).

Everything here is tool-neutral. What differs between tools (building the
lent columns, reading '__row' back) lives in the tool's adapter, reached
through the data's `frame_calls`; a collection whose data has none holds no
frame.
"""

__all__ = [
    'NotACollectionWarning', 'RowsRefusedWarning', 'TrackOrderWarning',
    'collected', 'frame_attribute', 'frame_column', 'frame_kind', 'frame_pipe', 'holds_frame',
    'key_error', 'lent_error', 'lent_kept', 'naive_columns', 'refuse_in_place', 'resolve',
]

from datetime import timezone
import inspect
import sys
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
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
                'geostructures lends to pipe; they keep their names, and '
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
    pipe lends it without one
    """
    return {**columns, **{role + _NAIVE: columns[role] for role, flag in naive.items() if flag}}


def _state(fc: Any) -> Optional[_Source]:
    """
    What pipe lends from fc: the source of its points, when they are held
    beside a frame; or, for a collection made by pipe on a lazy frame whose
    rows are not yet known, the points its plan's '__row' counts in, with that
    plan (the tool's pending rows) as the data. None for a collection that holds no frame.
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


def holds_frame(fc: Any) -> bool:
    """Whether a collection holds its data in a frame"""
    return _state(fc) is not None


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


def _lent_times(source: _Source, lent: _Lent) -> List[LentColumn]:
    """
    The lent time columns, each in the zone its rows share (see _zone_name)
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
                name, 'time', micros, has,
                _zone_name(zones, role + _NAIVE in roles),
            ))
    return columns


def _lend(fc: Any) -> Tuple[Any, _Lent, Any]:
    """
    The held frame with '__row' and the lent columns added, the names they
    were lent under, and the tool's adapter.
    """
    source = _state(fc)
    assert source is not None
    calls = _calls(source)
    frame = _frame(source)
    lent = _Lent(source, calls.columns(frame))
    columns = _lent_points(source, lent)

    if calls.lazy:
        # Taken from every point by '__row' inside the plan, where '__row' is
        # numbered too
        return calls.lend(calls.numbered(source.properties, lent.row), lent.row, columns), lent, calls
    columns.append(LentColumn(lent.row, 'row', np.arange(len(source.geometries), dtype=np.int64)))
    return calls.lend(frame, columns), lent, calls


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
            'The function given to pipe gave rows that are not in time order, so the result is a '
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
        *_lent_times(source, lent),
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
        "The function given to pipe gave back a frame that is not the collection's rows (its "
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
    fc: Any, calls: Any, result: Any, lent_frame: Any, lent: _Lent, stacklevel: int = 4
) -> Any:
    """
    What pipe returns, from what the function gave back: a collection when
    the result is rows of this one ('__row' as lent, without missing values,
    every value one of its positions), the collection unchanged when rows
    were added that have no point or time, and anything else as the function
    gave it (a frame without '__row'). Rows of this collection whose lent
    columns were changed raise ValueError.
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
                'The function given to pipe gave rows that have no point or time (an outer '
                'join or a concat, for instance), so it was refused; the collection is '
                'returned unchanged.',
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
    places = _lent_places(calls, given, lent_frame, lent, named is not None)
    changed = [
        x.name for x in _lent_points(points._source, lent)  # pylint: disable=protected-access
        if x.name in places and not lent_kept(calls.values(given, places[x.name], x.kind), x)
    ]
    if changed:
        raise lent_error(changed)
    return _collection(fc, points, idx is not None, stacklevel)


def _rewrap_lazy(fc: Any, calls: Any, result: Any, lent_frame: Any, lent: _Lent) -> Any:
    """
    What pipe on a lazy frame returns: a collection whose rows are not
    yet known when the plan still holds '__row' as lent, and anything else as
    the function gave it. A Track's rows are resolved at once, to know whether
    they are still in time order. The plan compares the lent columns with the
    points when it runs, and raises ValueError where they were changed.
    """
    if not calls.is_frame(result):
        return result

    source = _state(fc)
    assert source is not None
    named = _named_back(calls, result, lent_frame, lent)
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
        f"The rows of the lazy pipe cannot be matched to points: {cause}. On a lazy frame "
        'this is found only when the plan runs. Call pipe on the collected collection '
        '(collect() first), where it is refused or gives the tool\'s own frame.'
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


def frame_kind(fc: Any, name: str, kwargs: Optional[Dict[str, Any]] = None) -> Any:
    """
    CollectionBase.lazy and collect (name): a collection holding the lazy or
    the collected Polars frame, with the same rows. TypeError where the frame
    held has no such kind to change to, NoFrameError where there is none
    """
    source = _state(fc)
    if source is None:
        raise _no_frame(fc, name)
    calls = _calls(source)
    rows: Any = source.properties
    if name not in calls.kinds:
        held = 'a pandas frame' if calls.tool == 'pandas' else 'a Polars DataFrame, already collected'
        raise TypeError(
            f'{name}() is for a collection holding a Polars '
            f"{'LazyFrame' if name == 'collect' else 'frame'}; this {type(fc).__name__} holds {held}."
        )

    if not calls.lazy:
        lons = source.geometries.longitudes
        data = calls.lazied(rows.frame.lazy(), rows.frame.columns, len(lons))
        return _collection(fc, _points(source, None, data), False, 3)

    if name == 'lazy':
        # Already lazy: the same rows, known or not
        cls: Any = type(fc)
        new = cls.__new__(cls)
        new.__dict__.update(fc.__dict__)
        return new

    # collect(): the whole plan run once, '__row' with it
    lons = source.geometries.longitudes
    lent = _Lent(source, rows.columns)
    frame = calls.collected(calls.numbered(rows, lent.row), kwargs or {})
    idx = _matched(calls, frame, lent.row, len(lons))
    n = len(lons) if idx is None else len(idx)
    points = _points(source, idx, calls.eager(frame, rows.columns, n))
    held_points = points._source.geometries  # pylint: disable=protected-access
    calls.check_guard(rows, frame, held_points.longitudes, held_points.latitudes, idx)
    return _collection(fc, points, idx is not None, 3)


def collected(fc: Any) -> Any:
    """
    A collection holding a lazy frame, collected as collect() collects it:
    its rows worked out first where a call made it (resolve), then the plan
    run once, with the row-order check
    """
    _ = fc._shapes  # pylint: disable=protected-access
    return frame_kind(fc, 'collect')


def _replace(fc: Any, points: LazyPoints) -> None:
    """fc holds points from now on, forgetting what it worked out from the old ones"""
    for name in _cached_property_names(type(fc)):  # type: ignore[arg-type]
        fc.__dict__.pop(name, None)
    fc.__dict__['_shapes'] = points


def _no_frame(fc: Any, name: str) -> Exception:
    """The error for fc.name, which needs a frame, on a collection holding none"""
    # Imported here: it imports the tool adapters, which import this module
    from geostructures._as_frame import NoFrameError  # pylint: disable=import-outside-toplevel,cyclic-import

    return NoFrameError(fc, name)


def frame_pipe(fc: Any, function: Any, args: Tuple, kwargs: Dict[str, Any]) -> Any:
    """CollectionBase.pipe: function called on the held frame, through the cycle above"""
    if not holds_frame(fc):
        raise _no_frame(fc, 'pipe')
    lent_frame, lent, calls = _lend(fc)
    result = calls.pipe(lent_frame, function, args, kwargs)
    if result is None:
        raise TypeError(
            'The function given to pipe returned None, so there is nothing to make a collection '
            'from. It may be missing its return statement: return the changed frame (or, for a '
            'function called only for what it does, the frame it was given).'
        )
    if not calls.is_frame(result):
        _refuse_other_frame(calls, result, lent)
    if calls.lazy:
        return _rewrap_lazy(fc, calls, result, lent_frame, lent)
    return _rewrap(fc, calls, result, lent_frame, lent)


def frame_attribute(fc: Any, name: str) -> Any:
    """
    CollectionBase.__getattr__, reached for a name the collection does not
    have: the AttributeError for it, which says to use pipe where the held
    frame has the name. A collection whose rows are not yet known works them
    out (resolve) when its points are first asked for.
    """
    cls = type(fc)
    if name == '_shapes' and '_pending' in fc.__dict__:
        return resolve(fc)
    missing = f'{cls.__name__!r} object has no attribute {name!r}'
    if name.startswith('_'):
        # Private and special names: pickling, copy, numpy's and the frame
        # interchange hooks, and an object being unpickled
        raise AttributeError(missing, name=name, obj=fc)

    own = inspect.getattr_static(cls, name, None)
    if hasattr(own, '__get__'):
        # One of the collection's own properties raised AttributeError, so
        # Python looked here: let its own error through
        return own.__get__(fc, cls)  # pylint: disable=unnecessary-dunder-call

    source = _state(fc)
    if source is None:
        raise _no_frame(fc, name)
    rows: Any = source.properties
    held = inspect.getattr_static(_calls(source).frame_class(), name, None)
    if held is not None:
        use = f'd.{name}(...)' if callable(held) or isinstance(held, (classmethod, staticmethod)) else f'd.{name}'
        missing += f". The frame's own methods run through pipe, as in fc.pipe(lambda d: {use})"
    elif name in rows.columns:
        missing += f'. Read a column with fc[{name!r}]'
    raise AttributeError(missing, name=name, obj=fc)


def frame_column(fc: Any, name: str) -> Any:
    """
    fc[name] on a collection holding a frame: the column, the lent ones
    included, as the tool gives it (a Series). '__row' is never handed out:
    asked for by name, it is the tool's own error, as any missing column is
    """
    source = _state(fc)
    assert source is not None
    if _calls(source).lazy:
        raise TypeError(
            f'A column of a {type(fc).__name__} holding a lazy {_calls(source).tool} frame cannot be '
            f'read until its plan runs: collect() it first, as in fc.collect()[{name!r}].'
        )
    lent_frame, lent, calls = _lend(fc)
    return (calls.drop(lent_frame, [lent.row]) if name == lent.row else lent_frame)[name]


def key_error(fc: Any, key: Any, assigned: bool = False) -> TypeError:
    """
    The error for fc[key], or fc[key] = value (assigned), on a collection
    holding a frame, for a key it does not take
    """
    source = _state(fc)
    assert source is not None
    pandas = _calls(source).tool == 'pandas'
    cls, kind = type(fc).__name__, type(key).__name__
    if assigned:
        use = "d.assign(knots=d['speed'] * 1.944)" if pandas else "d.with_columns(knots=pl.col('speed') * 1.944)"
        return TypeError(
            f'Items of a {cls} are set by position or slice, not {kind}. Set a column with pipe, '
            f'which gives a new collection: fc.pipe(lambda d: {use})'
        )
    use = "d[d['speed'] > 5]" if pandas else "d.filter(pl.col('speed') > 5)"
    return TypeError(
        f"A {cls} holding a frame is indexed by its own keys (a position, a slice...) or one column's "
        f'name, not {kind}. Choose rows or columns with pipe: fc.pipe(lambda d: {use})'
    )

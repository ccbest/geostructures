"""
pipe: a collection that holds its data in a frame hands that frame to a
function of the user's, which works on it in the frame tool's own syntax, and
the frame the function returns is read as the new collection. It is the one
way to run frame code on a collection's rows.

    hand    the frame to_polars() would give, in the collection's own tool:
            the data, then the times, then each point's coordinates, under
            the names the source gave them (see handed). pandas gets the same
            coordinate columns, not to_pandas()' WKT text, which would round them
    call    the user's function, on that frame; geostructures never reads
            what it does
    read    the frame it returns, as from_polars or from_pandas would, by
            the names the columns were handed under: a collection of the same class

Nothing of the old collection is looked up for a returned row: its point and
its time are the ones its own columns hold. Those are checked as geography (see
points_of): every row has a finite longitude and latitude, no latitude is past
90, and no end is before its start.

On a lazy frame (a Polars LazyFrame) nothing runs. The collection pipe gives
holds the plan the function returned in place of its points ('_pending'), and
the next pipe hands that same plan on, so pipes that follow each other are one
plan. The points and times are read from it, and checked, the first time
something needs them (resolve): the plan is run for their columns alone, and the
data stays in it.

Everything here is tool-neutral. What differs between tools (building the frame,
reading a column) lives in the tool's adapter, reached through the data's
`frame_calls`.
"""

__all__ = [
    'Handed', 'frame_column', 'frame_pipe', 'handed', 'handed_plan', 'is_track', 'plan_collected',
    'points_of', 'resolve', 'same_chunks',
]

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from geostructures._frame_calls import _ABSENT, _NAIVE, _calls, _no_frame, _state, _zone_name, not_piped
from geostructures._point_store import PointStore
from geostructures._shapely_io import LazyPoints, _Source, stored_coordinates
from geostructures._stored_shapes import StoredGeometry
from geostructures._tables_out import (
    _END, _LATITUDE, _LONGITUDE, _START, Table, TableColumn, _geometry_columns, _named, _Points,
    _time_columns,
)
from geostructures.time import _TimeColumns

_TYPE = 'geometry_type'
_TIMES = (_START, _END)

# The roles in the order their columns follow the data (see _tables_out)
_ROLES = (_START, _END, _TYPE, _LONGITUDE, _LATITUDE, 'z', 'm')

# What each coordinate column holds, for a message
_HOLDS = {_LONGITUDE: 'longitudes', _LATITUDE: 'latitudes', 'z': 'Z values', 'm': 'M values'}


class Handed(NamedTuple):
    """
    What a function given to pipe is handed beside the data: the column each
    role ('longitude', 'datetime_start', 'z'...) is in, the data's own columns,
    the roles its result must still have, and, for each time role, the zone
    name its column carries and the zone of the rows that stands for (None
    where they have several)
    """

    names: Dict[str, str]
    data: List[str]
    required: Tuple[str, ...]
    zones: Dict[str, Tuple[Optional[str], Any]]


def _source_names(source: _Source) -> Dict[str, str]:
    """The name each role has in the collection's frames, before any that a data column has is changed"""
    roles = source.columns or {}
    names = {role: roles.get(role, role) for role in _ROLES}
    if source.crs is not None:
        # A source read with a crs holds WGS84 degrees, not its x and y
        names[_LONGITUDE], names[_LATITUDE] = _LONGITUDE, _LATITUDE
    return names


def _only_time(source: _Source, times: _TimeColumns) -> Optional[str]:
    """
    The one time role a source had a column for, where it had none for the
    other and every row is still an instant (a shape added in place may not be)
    """
    roles = source.columns or {}
    for role, other in ((_START, _END), (_END, _START)):
        if other + _ABSENT in roles and (times.ends is times.starts or np.array_equal(times.starts, times.ends)):
            return role
    return None


def handed(source: _Source, stacklevel: int = 3, both: bool = False) -> Tuple[Table, Handed]:
    """
    The table a function given to pipe is handed (what to_polars writes, but
    for an endpoint the source had no column for, unless both), and where each
    part of it is. Shapes that are not in a point store have no columns
    in it, which is for frame_column alone
    """
    rows: Any = source.properties
    store: Union[PointStore, StoredGeometry] = source.geometries
    times: _TimeColumns = source.times
    timed = times._has is None or bool(times._has.any())  # pylint: disable=protected-access
    if not len(times):  # pylint: disable=use-implicit-booleaness-not-len
        # Whether the rows of an empty collection had times cannot be told, so
        # it has the columns a function written for its rows would use
        times = _TimeColumns(
            times.starts, times.ends, None, times._start_zones, times._end_zones  # pylint: disable=protected-access
        )
    only = None if both else _only_time(source, times)
    columns = [x for x in _time_columns(times, source.columns or {}) if only in (None, x[0])]
    if isinstance(store, PointStore):
        columns.extend(_geometry_columns(
            _Points(store.longitudes, store.latitudes, store.z, None, store.m, None),
            source.columns or {}, source, True, None,
        ))
    data = list(rows.columns)
    named = _named([column for _, column in columns], data, stacklevel + 1)
    names = {role: column.name for (role, _), column in zip(columns, named)}
    table = Table(source, None, data, [], named, {name: role for role, name in names.items()}, len(store))

    zones = {}
    for role in (x for x in _TIMES if x in names):
        zone = times.zone(role == _END)
        zones[role] = _zone_name(zone, role + _NAIVE in (source.columns or {})), zone
    required = [_LONGITUDE, _LATITUDE, *(x for x in _TIMES if timed and x in names)]
    return table, Handed(names, data, tuple(required), zones)


def _data_of(columns: List[str], given: Handed) -> List[str]:
    """
    The data columns of a returned frame that has columns: all but the ones
    its points and times are read from
    """
    used = set(given.names.values())
    return [x for x in columns if x not in used]


def _with_times(source: _Source, given: Handed, columns: List[str]) -> Handed:
    """
    given, for a returned frame that has columns. Where the collection had no
    times, or no column for one endpoint, a new column of the name its reader
    takes it from is one, as it is to that reader; a data column of that name
    stays data
    """
    names, known = _source_names(source), {*given.data, *given.names.values()}
    found = {x: names[x] for x in _TIMES if x not in given.names and names[x] in columns and names[x] not in known}
    return given._replace(names={**given.names, **found}) if found else given


def _advice(calls: Any) -> str:
    """What to use where a function's result is not to be a collection"""
    return f'For a summary or a reshape, use {calls.output}() and work on the frame it gives.'


def _check_kind(calls: Any, result: Any) -> None:
    """
    Raise TypeError unless a function given to pipe returned a frame of the
    kind it was handed
    """
    if calls.is_frame(result):
        return
    if result is None:
        raise TypeError(
            'The function given to pipe returned None, so there is nothing to make a collection '
            'from. It may be missing its return statement: return the changed frame (or, for a '
            'function called only for what it does, the frame it was given).'
        )
    cls = type(result)
    tool = {'polars': 'Polars ', 'pandas': 'pandas '}.get(cls.__module__.split('.', maxsplit=1)[0], '')
    article = 'an' if not tool and cls.__name__[0].lower() in 'aeiou' else 'a'
    kind = f'{calls.tool} {calls.frame_class().__name__}'
    if tool == 'Polars ' and calls.tool == 'Polars' and cls.__name__ in ('DataFrame', 'LazyFrame'):
        advice = (
            'Return a LazyFrame, and call collect() on the collection before or after pipe instead.'
            if calls.lazy else
            'Return a DataFrame, or call lazy() on the collection before pipe.'
        )
    elif cls.__name__ in ('DataFrame', 'LazyFrame'):
        advice = 'Return the kind of frame the function is given, or convert what pipe gives back.'
    else:
        advice = _advice(calls)
    raise TypeError(
        f'The function given to pipe returned {article} {tool}{cls.__name__}, but pipe reads the frame it '
        f'returns as the new collection, and it was given a {kind}. {advice}'
    )


def _check_columns(calls: Any, result: Any, given: Handed) -> None:
    """
    Raise ValueError unless a returned frame has the columns its points and
    times are read from, holding numbers and datetimes. It reads no value of a
    lazy frame
    """
    columns = calls.columns(result)
    if len(set(columns)) != len(columns):
        repeated = list(dict.fromkeys(x for x in columns if columns.count(x) > 1))
        raise ValueError(
            'The function given to pipe returned a frame with repeated column names '
            f'({", ".join(map(repr, repeated))}); they must be unique.'
        )
    missing = [given.names[x] for x in given.required if given.names[x] not in columns]
    if missing:
        index = [x for x in missing if x in calls.index_names(result)]
        raise ValueError(
            f"The function given to pipe returned a frame without {', '.join(map(repr, missing))}. "
            'Each row it returns is read as a point with its time, so it must keep the columns '
            'they are in'
            + (f' ({", ".join(map(repr, index))} is in the index: add reset_index()). ' if index else '. ')
            + _advice(calls)
        )
    for role in _TIMES:
        name = given.names.get(role)
        if name in columns:
            wrong = calls.not_times(result, name)
            if wrong is not None:
                raise ValueError(
                    f'The function given to pipe returned a frame whose {name!r} column holds {wrong}, '
                    "not datetimes. It holds the points' times: put other values in a column of another name."
                )
    for role in (_LONGITUDE, _LATITUDE, 'z', 'm'):
        name = given.names.get(role)
        if name in columns:
            wrong = calls.not_numbers(result, name)
            if wrong is not None:
                raise ValueError(
                    f'The function given to pipe returned a frame whose {name!r} column holds {wrong}, '
                    f"not numbers. It holds the points' {_HOLDS[role]}: put other values in a column of another name."
                )


def _same(values: np.ndarray, stored: np.ndarray) -> bool:
    """Whether two arrays hold the same values (NaN equal to NaN); free where they are the same memory"""
    if len(values) != len(stored):
        return False
    at = [x.__array_interface__['data'][0] for x in (values, stored)]
    if at[0] == at[1] and values.strides == stored.strides:
        return True
    equal = values == stored
    if equal.all():
        return True
    first = int(np.argmin(equal))
    if not (np.isnan(values[first]) and np.isnan(stored[first])):
        # As in a sorted column, without listing every row that differs
        return False
    rows = np.flatnonzero(~equal)
    return bool((np.isnan(values[rows]) & np.isnan(stored[rows])).all())


def same_chunks(chunks: Sequence[np.ndarray], stored: Optional[np.ndarray]) -> bool:
    """
    Whether a column, in chunks, holds the values of stored. A column a
    function left alone then keeps the array the collection has, which has
    been checked, in place of a copy of it
    """
    if stored is None or sum(map(len, chunks)) != len(stored):
        return False
    at = 0
    for chunk in chunks:
        if not _same(chunk, stored[at:at + len(chunk)]):
            return False
        at += len(chunk)
    return True


def _times_of(
    calls: Any, frame: Any, given: Handed, source: _Source, same_points: bool
) -> _TimeColumns:
    """
    The times of a returned frame. They are the collection's own where no
    row's changed. A column still in the zone it was handed in has the zone that
    stood for (a fixed offset, say, is handed as UTC, as a frame has no name for it)
    """
    held: Optional[_TimeColumns] = source.times
    names, columns = given.names, calls.columns(frame)
    n = calls.height(frame)
    if held is not None and not n and not len(held):  # pylint: disable=use-implicit-booleaness-not-len
        # Whether it has times stays unknown (see handed)
        return held
    start, end = names.get(_START), names.get(_END, names.get(_START))
    absent = (np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool), None)
    has = None if held is None else held._has  # pylint: disable=protected-access

    def _endpoint(role: str, name: Optional[str], stored: Optional[np.ndarray]) -> Tuple[Any, bool]:
        """The endpoint, and whether it is the collection's own"""
        if name is None or name not in columns:
            return absent, False
        micros, present, zone, zone_name = calls.endpoint(frame, name, stored if has is None else None)
        kept = stored is not None and _same(micros, stored) and (
            present is None if has is None else present is not None and np.array_equal(present, has)
        )
        handed_zone, own = given.zones.get(role, (None, None))
        if role not in given.zones or zone_name != handed_zone or isinstance(zone, np.ndarray):
            return (micros, present, zone), False
        if own is not None:
            return (micros, present, own), kept
        # Rows in several zones are handed in UTC, and known again only where none changed
        return (micros, present, zone), kept and same_points

    first, first_kept = _endpoint(_START, start, None if held is None else held.starts)
    if end == start:
        last, last_kept = first, first_kept
    else:
        last, last_kept = _endpoint(_END, end, None if held is None else held.ends)
    if held is not None and first_kept and last_kept:
        return held
    return _TimeColumns.from_endpoints(*first, *last)


def points_of(  # pylint: disable=too-many-arguments
    calls: Any, frame: Any, given: Handed, source: _Source, rows: Any, track: bool
) -> Tuple[LazyPoints, List[str]]:
    """
    The points a returned frame holds, with rows as their data, and the roles
    whose arrays hold their column exactly. track is whether they are a
    Track's, so that every row needs a time. Raises ValueError, naming the
    column and the rule, for a row that is not a point: the one place pipe's
    rules on points and times are applied, eager and lazy
    """
    names, store = given.names, source.geometries
    columns = calls.columns(frame)
    arrays: Dict[str, Optional[np.ndarray]] = {}
    exact: List[str] = []
    for role, attribute in ((_LONGITUDE, 'longitudes'), (_LATITUDE, 'latitudes'), ('z', 'z'), ('m', 'm')):
        name = names.get(role)
        if name not in columns:
            arrays[role] = None
            continue
        stored = None if store is None else getattr(store, attribute)
        array, missing, held = calls.coordinate(frame, name, stored)
        if missing is not None:
            every = role in (_LONGITUDE, _LATITUDE)
            rule = 'every row needs a point' if every else f'a point has {role.upper()} in every row or none'
            raise _unreadable(calls, f'row {missing} has no {name!r}, and {rule}')
        arrays[role] = array
        if held:
            exact.append(role)

    kind = names.get(_TYPE)
    if kind in columns:
        other = calls.not_point(frame, kind)
        if other is not None:
            raise _unreadable(calls, (
                f"row {other[0]}'s {kind!r} is {other[1]!r}, and only 'GeoPoint' is read in this version"
            ))

    lons, lats = arrays[_LONGITUDE], arrays[_LATITUDE]
    assert lons is not None and lats is not None
    same = store is not None and lons is store.longitudes and lats is store.latitudes
    if not same:
        try:
            lons, lats, wrapped = stored_coordinates(
                lons, lats, strict=True, names=(names[_LONGITUDE], names[_LATITUDE])
            )
        except ValueError as exc:
            raise _unreadable(calls, str(exc)) from None
        if wrapped:
            exact = [x for x in exact if x != _LONGITUDE]
    try:
        times = _times_of(calls, frame, given, source, same)
    except ValueError as exc:
        used = ' and '.join(repr(names[x]) for x in _TIMES if x in names)
        raise _unreadable(calls, f'{exc} (the times are in {used})') from None
    if track and times._has is not None and not times._has.all():  # pylint: disable=protected-access
        row, name = int(np.argmin(times._has)), names.get(_START, names.get(_END))  # pylint: disable=protected-access
        raise _unreadable(calls, f'row {row} has no {name!r}, and every row of a Track needs a time')

    roles = {k: v for k, v in (source.columns or {}).items() if not k.endswith((_NAIVE, _ABSENT))}
    roles = {**{x: x for x in (_LONGITUDE, _LATITUDE, *_TIMES)}, **roles}
    start, end = names.get(_START), names.get(_END, names.get(_START))
    naive = calls.naive(frame, start, end)
    roles.update({role + _NAIVE: roles[role] for role, flag in naive.items() if flag})
    absent = [x for x in _TIMES if x not in names]
    if len(absent) == 1 and roles[_START] != roles[_END]:
        roles[absent[0] + _ABSENT] = roles[absent[0]]
    if store is None or not same or arrays['z'] is not store.z or arrays['m'] is not store.m:
        store = PointStore(lons, lats, arrays['z'], arrays['m'])
    points = LazyPoints._from_stores(store, times, rows, roles, source.crs)  # pylint: disable=protected-access
    exact.extend(x for x in _TIMES if x in names and calls.exact_time(frame, names[x]))
    return points, exact


def _unreadable(calls: Any, problem: str) -> ValueError:
    """The error for a returned frame whose rows are not all points"""
    return ValueError(
        f'The frame returned to pipe cannot be read as points: {problem}. {_advice(calls)}'
    )


def is_track(fc: Any) -> bool:
    """Whether fc is a Track, whose rows all have times and are in order of their starts"""
    # Imported here: collections imports this module
    from geostructures.collections import Track  # pylint: disable=import-outside-toplevel,cyclic-import

    return isinstance(fc, Track)


def frame_pipe(fc: Any, function: Any, args: Tuple, kwargs: Dict[str, Any]) -> Any:
    """CollectionBase.pipe: function called on the held frame, and its result read back"""
    source = _state(fc)
    if source is None:
        raise _no_frame(fc, 'pipe')
    calls = _calls(source)
    if '_pending' in fc.__dict__:
        frame, given = handed_plan(fc)
    else:
        if not isinstance(source.geometries, PointStore):
            raise ValueError(f'This {type(fc).__name__} cannot be piped: {not_piped(fc._shapes)}.')
        table, given = handed(source)
        frame = calls.frame(table)
    result = calls.pipe(frame, function, args, kwargs)
    _check_kind(calls, result)
    given = _with_times(source, given, calls.columns(result))
    _check_columns(calls, result, given)
    data = _data_of(calls.columns(result), given)

    if calls.lazy:
        cls: Any = type(fc)
        new = cls.__new__(cls)
        new.__dict__['_pending'] = _Source(
            None, None, calls.pending(result, data, given), source.columns, crs=source.crs  # type: ignore[arg-type]
        )
        return new
    points, _ = points_of(calls, result, given, source, calls.rows_of(result, data), is_track(fc))
    return type(fc)._from_lazy(points)


def frame_column(fc: Any, name: str) -> Any:
    """
    fc[name] on a collection holding a frame: the column, the times' and (of
    points alone) the points' included, as the tool gives it (a Series)
    """
    source = _state(fc)
    assert source is not None
    calls = _calls(source)
    if calls.lazy:
        raise TypeError(
            f'A column of a {type(fc).__name__} holding a lazy {calls.tool} frame cannot be '
            f'read until its plan runs: collect() it first, as in fc.collect()[{name!r}].'
        )
    table, _ = handed(source, both=True)
    table = table._replace(columns=[x for x in table.columns if x.kind != 'type'])
    return calls.frame(table)[name]


def handed_plan(fc: Any, both: bool = False) -> Tuple[Any, Handed]:
    """
    What a function given to pipe is handed on a collection whose points are
    still in the plan of the pipe before: that plan, its columns in the order,
    the types and under the names the collected collection's would have. A
    Track's rows are put in order of their starts, as they will be when read.
    both adds the endpoint the source had no column for, as to_polars writes it
    """
    source: _Source = fc.__dict__['_pending']
    rows: Any = source.properties
    given: Handed = rows.given
    calls = _calls(source)
    plain = _source_names(source)
    present = calls.present(rows.plan, given.names, is_track(fc))
    if any(x in present for x in _TIMES):
        # An endpoint whose column holds no time in any row is the other one
        for role, other in ((_START, _END), (_END, _START)):
            if role not in present and plain[_START] != plain[_END] and (both or role in given.names):
                present[role] = present[other]
    present[_TYPE] = given.names[_TYPE]
    roles = [x for x in _ROLES if x in present]
    named = _named([TableColumn(plain[x], '', None) for x in roles], rows.columns, 4)
    names = {role: column.name for role, column in zip(roles, named)}
    plan = calls.arranged(rows.plan, rows.columns, present, names, is_track(fc))
    required = tuple(x for x in (_LONGITUDE, _LATITUDE, *_TIMES) if x in names)
    return plan, Handed(names, rows.columns, required, calls.zones(plan, names, given.zones))


def resolve(fc: Any) -> Any:
    """
    The points of a collection pipe made on a lazy frame, read the first time
    they are needed: its plan is run for their columns alone, and the data
    stays in the plan. The collection then holds them as any collection does.
    Raises ValueError where a row is not a point (see points_of).
    """
    source: _Source = fc.__dict__['_pending']
    rows: Any = source.properties
    calls = _calls(source)
    new = type(fc)._from_lazy(calls.resolved(rows, source, is_track(fc)))
    fc.__dict__.update(new.__dict__)
    del fc.__dict__['_pending']
    return fc.__dict__['_shapes']


def plan_collected(fc: Any, kwargs: Dict[str, Any]) -> Any:
    """collect() on a collection whose points are still in its plan: the whole plan run once, and read"""
    source: _Source = fc.__dict__['_pending']
    rows: Any = source.properties
    calls = _calls(source).eager
    frame = rows.collect(kwargs)
    points, _ = points_of(calls, frame, rows.given, source, calls.rows_of(frame, rows.columns), is_track(fc))
    return type(fc)._from_lazy(points)

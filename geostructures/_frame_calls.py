"""
What a collection holding its data in a frame (Polars or pandas) does with it
besides pipe (see geostructures._pipe): which frame it holds, collect() and
lazy(), which change a Polars frame's kind (frame_kind), and the errors for a
name or a key that only the frame has, which say to use pipe. No name is
handed to the frame.

Everything here is tool-neutral. What differs between tools lives in the
tool's adapter, reached through the data's `frame_calls`; a collection whose
data has none holds no frame.
"""

__all__ = [
    'absent_columns', 'collected', 'frame_attribute', 'frame_kind', 'holding', 'holds_frame', 'key_error',
    'naive_columns', 'not_piped', 'refuse_in_place',
]

from datetime import timezone
import inspect
from typing import Any, Dict, Optional, Sequence

from geostructures._base import _cached_property_names
from geostructures._point_store import PointStore
from geostructures._shapely_io import LazyPoints, LazyShapes, _Source
from geostructures._stored_shapes import LazyStored
from geostructures.structures import GeoPoint


# The key in _Source.columns marking an endpoint whose source column had no
# timezone (written without one): the role, then this
_NAIVE = ':naive'

# And the key marking an endpoint the source had no column for, though it had
# one for the other: such rows are instants at the time they do have
_ABSENT = ':absent'


def _zone_name(zone: Any, naive: bool) -> Optional[str]:
    """
    The zone a time column geostructures writes carries: zone, the one every
    row with a time has (see _TimeColumns.zone), else UTC; none where the source
    column had none and every row is still UTC. Named by a zoneinfo zone's
    key, or a pytz zone's name (pandas 2's zones)
    """
    if naive and zone is timezone.utc:
        return None
    return getattr(zone, 'key', None) or getattr(zone, 'zone', None) or 'UTC'


def naive_columns(columns: Dict[str, str], naive: Dict[str, bool]) -> Dict[str, str]:
    """
    A reader's columns (role to source column), marking each time role
    whose source column had no timezone (naive maps role to that), so it is
    written without one
    """
    return {**columns, **{role + _NAIVE: columns[role] for role, flag in naive.items() if flag}}


def absent_columns(columns: Dict[str, str], names: Sequence[str]) -> Dict[str, str]:
    """
    naive_columns' result, marking the endpoint a source with the columns
    names had no column for where it had one for the other, so pipe hands on
    only the column there was
    """
    missing = [x for x in ('datetime_start', 'datetime_end') if columns[x] not in names]
    return {**columns, missing[0] + _ABSENT: columns[missing[0]]} if len(missing) == 1 else columns


def _state(fc: Any) -> Optional[_Source]:
    """
    The source of fc's shapes, when they are held beside a frame (its
    geometries a PointStore for points alone, a StoredGeometry for any
    others); or, for a
    collection pipe made on a lazy frame, whose points are still in its plan
    (see geostructures._pipe), one with no points or times and that plan as
    the data. None for a collection that holds no frame.
    """
    pending = fc.__dict__.get('_pending')
    if pending is not None:
        return pending
    held = fc.__dict__.get('_shapes')
    if isinstance(held, (LazyPoints, LazyStored)):
        source = held._source  # pylint: disable=protected-access
        if _calls(source) is not None:
            return held.settled()._source if isinstance(held, LazyStored) else source  # pylint: disable=protected-access
    return None


def _calls(source: _Source) -> Any:
    """The adapter of the tool holding the data, or None"""
    return getattr(source.properties, 'frame_calls', None)


def _frame(source: _Source) -> Any:
    """The held frame"""
    data: Any = source.properties
    return data.frame


def holding(source: _Source, data: Any) -> LazyShapes:
    """The shapes of source, its times, names and crs, beside data in another holder"""
    if not isinstance(source.geometries, PointStore):
        return LazyStored(source.geometries, source.times, data)
    points = LazyPoints._from_stores(  # pylint: disable=protected-access
        source.geometries, source.times, data, source.columns, source.crs
    )
    points._source.series = source.series  # pylint: disable=protected-access
    return points


def holds_frame(fc: Any) -> bool:
    """Whether a collection holds its data in a frame"""
    return _state(fc) is not None


def not_piped(shapes: Any) -> Optional[str]:
    """
    Why pipe does not take shapes once they are beside a frame, and what to
    use instead; None where it does: points alone, all with Z (and M) or none
    """
    if isinstance(shapes, LazyPoints):
        return None
    if isinstance(shapes, LazyStored):
        # Without their data, which a plan would be run for
        shapes = shapes.bare()
    if isinstance(shapes, LazyShapes):
        # A point of a user's class is always held as itself, so no shape is created to find one
        others = [row for row, x in enumerate(shapes.type_names()) if x != 'GeoPoint']
        points, own = not others, isinstance(shapes, LazyStored) and all(
            held and isinstance(shapes[row], GeoPoint)
            for row, held in zip(others, shapes.geometry.objects()[others].tolist())
        )
    else:
        points = all(type(x) is GeoPoint for x in shapes)  # pylint: disable=unidiomatic-typecheck
        own = all(isinstance(x, GeoPoint) for x in shapes)
    if own and not points:
        return (
            'pipe takes plain GeoPoints only, and some of its points are of a class of their own '
            "(a subclass of GeoPoint); use to_polars(geometry_as='wkt') or to_pandas() for a table of it"
        )
    if not points:
        return (
            'pipe takes points only in this version, and it holds other shapes (lines, polygons and the '
            "rest are to follow); use to_polars(geometry_as='wkt') or to_pandas() for a table of it"
        )
    if len({(x.has_z, x.has_m) for x in shapes}) > 1:
        return (
            'pipe takes points that all have Z (and M) or all lack it, and only some of its points '
            'have it; use to_polars() or to_pandas() for a table of it'
        )
    return None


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

    if '_pending' in fc.__dict__ and name == 'collect':
        from geostructures._pipe import plan_collected  # pylint: disable=import-outside-toplevel,cyclic-import

        return plan_collected(fc, kwargs or {})

    cls: Any = type(fc)
    if calls.lazy and name == 'lazy':
        # Already lazy: the same rows, read from the plan or not
        new = cls.__new__(cls)
        new.__dict__.update(fc.__dict__)
        return new

    n = len(source.geometries)
    data = (
        calls.eager.held(rows.collect(**(kwargs or {})), n) if calls.lazy
        else calls.lazied(rows.frame.lazy(), rows.frame.columns, n)
    )
    return cls._from_shapes(holding(source, data))


def collected(fc: Any) -> Any:
    """A collection holding a lazy frame, collected as collect() collects it: the plan run once"""
    return frame_kind(fc, 'collect')


def _replace(fc: Any, points: LazyShapes) -> None:
    """fc holds points from now on, forgetting what it worked out from the old ones"""
    for name in _cached_property_names(type(fc)):  # type: ignore[arg-type]
        fc.__dict__.pop(name, None)
    fc.__dict__['_shapes'] = points


def _no_frame(fc: Any, name: str) -> Exception:
    """The error for fc.name, which needs a frame, on a collection holding none"""
    # Imported here: it imports the tool adapters, which import this module
    from geostructures._as_frame import NoFrameError  # pylint: disable=import-outside-toplevel,cyclic-import

    return NoFrameError(fc, name)


def frame_attribute(fc: Any, name: str) -> Any:
    """
    CollectionBase.__getattr__, reached for a name the collection does not
    have: the AttributeError for it, which says to use pipe where the held
    frame has the name. A collection whose points are still in its plan reads
    them (see geostructures._pipe.resolve) when they are first asked for.
    """
    cls = type(fc)
    if name == '_shapes' and '_pending' in fc.__dict__:
        from geostructures._pipe import resolve  # pylint: disable=import-outside-toplevel,cyclic-import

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
        missing += f". The frame's own methods run through pipe, as in fc.pipe(lambda d: {use}){_points_note(source)}"
    elif name in rows.columns:
        missing += f'. Read a column with fc[{name!r}]'
    raise AttributeError(missing, name=name, obj=fc)


def _points_note(source: _Source) -> str:
    """What an error that names pipe adds on a collection beside whose frame are shapes pipe does not take"""
    if source.geometries is None or isinstance(source.geometries, PointStore):
        return ''
    return '. (pipe takes points only in this version, all with Z and M or none, and this holds others)'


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
            f'which gives a new collection: fc.pipe(lambda d: {use}){_points_note(source)}'
        )
    use = "d[d['speed'] > 5]" if pandas else "d.filter(pl.col('speed') > 5)"
    return TypeError(
        f"A {cls} holding a frame is indexed by its own keys (a position, a slice...) or one column's "
        f'name, not {kind}. Choose rows or columns with pipe: fc.pipe(lambda d: {use}){_points_note(source)}'
    )

"""
geostructures' own in-place methods on a collection that holds a frame (see
geostructures._pipe): append, extend, insert, pop, remove, clear,
del fc[i], fc[i] = shape, the geoshapes setter, + and +=. Each adds or removes
the same rows in the data, the points and the times, and the collection
keeps holding its frame; no shape is built for the rows already there.

An added shape's properties are matched to the frame's columns by name: a
column the shape lacks is missing in its row, and a property the frame lacks
becomes a new column, missing in every other row. A value a column's type
cannot hold raises the tool's own error, and the collection is unchanged.

A shape the points cannot hold (anything but a GeoPoint with Z and M where
the points have them, and only there) is not added this way: with a
FrameDroppedWarning, the collection builds every shape and becomes a list of
shapes, as one built from shapes is, and holds no frame. A collection
holding a lazy frame refuses every one of these (TypeError), as its rows are
not known until the plan runs.

Each function returns False (or None) for a collection that holds no frame,
which then does what it does today.
"""

__all__ = [
    'FrameDroppedWarning', 'frame_added', 'frame_clear', 'frame_delete', 'frame_extend',
    'frame_insert', 'frame_pop', 'frame_set',
]

from typing import Any, Callable, Iterable, List, Optional, Tuple, Union
import warnings

import numpy as np

from geostructures._base import BaseShape
from geostructures._frame_calls import _calls, _frame, _replace, _state, refuse_in_place
from geostructures._pipe import handed
from geostructures._point_store import PointStore
from geostructures._shapely_io import LazyPoints, _Source
from geostructures.errors import FrameDroppedWarning
from geostructures.structures import GeoPoint
from geostructures.time import _TimeColumns


# The rows a change adds: their points, times and data frame
_Rows = Tuple[PointStore, _TimeColumns, Any]


def _held(fc: Any) -> Optional[_Source]:
    """
    What fc's points and data are, where it holds a frame (TypeError where
    the frame is lazy); None otherwise
    """
    source = _state(fc)
    if source is not None:
        refuse_in_place(fc)
    return source


def _dimensions(points: PointStore) -> str:
    """What the points hold besides longitude and latitude, as the warning says it"""
    if points.has_z and points.has_m:
        return 'with Z and M'
    if points.has_z:
        return 'with Z and without M'
    if points.has_m:
        return 'with M and without Z'
    return 'without Z or M'


def _holdable(shape: BaseShape, points: PointStore) -> bool:
    """Whether points can hold shape: a GeoPoint with Z and M where the points have them, and only there"""
    return (
        type(shape) is GeoPoint  # pylint: disable=unidiomatic-typecheck
        and shape.has_z == points.has_z
        and shape.has_m == points.has_m
    )


def _is_track(fc: Any) -> bool:
    # Imported here: collections imports this module
    from geostructures.collections import Track  # pylint: disable=import-outside-toplevel,cyclic-import

    return isinstance(fc, Track)


def _position(index: Any, n: int, message: str) -> int:
    """index as a position in n rows, as a list reads it; IndexError(message) outside them"""
    i = int(index)
    if i < 0:
        i += n
    if not 0 <= i < n:
        raise IndexError(message)
    return i


def _own(source: _Source, columns: List[str], shape: BaseShape) -> dict:
    """
    shape's properties that are data: not a point or time as pipe hands
    them (their column names, or the datetime_start and
    datetime_end that a shape's properties carry), unless the frame has a
    data column of that name. So a shape built from another's properties
    (GeoPoint(..., properties=fc[0].properties)) adds no columns
    """
    names = {role: x for role, x in handed(source)[1].names.items() if role != 'geometry_type'}
    ours = {*names.values(), 'datetime_start', 'datetime_end'}
    return {
        k: v for k, v in shape._properties.items()  # pylint: disable=protected-access
        if k not in ours or k in columns
    }


def _added(source: _Source, other: Any, stacklevel: int) -> Optional[_Rows]:
    """
    The rows other adds to the collection source belongs to: another
    collection holding a frame of the same tool gives its own rows as they
    are; shapes give a row each. None, after a FrameDroppedWarning, where a
    shape cannot be held
    """
    calls = _calls(source)
    from geostructures.collections import CollectionBase  # pylint: disable=import-outside-toplevel,cyclic-import

    points: PointStore = source.geometries
    theirs = _state(other) if isinstance(other, CollectionBase) else None
    if (
        theirs is not None
        and type(_calls(theirs)) is type(calls)
        and (theirs.geometries.has_z, theirs.geometries.has_m) == (points.has_z, points.has_m)
    ):
        return theirs.geometries, theirs.times, _frame(theirs)

    shapes: List[BaseShape] = list(other)
    if not all(_holdable(x, points) for x in shapes):
        warnings.warn(
            f"A shape was added that the collection's points cannot hold: they hold "
            f'GeoPoints {_dimensions(points)} only, and the shape is not one. Every shape '
            'has been built and the collection holds a list of shapes from now on, so '
            'pipe no longer runs on it.',
            FrameDroppedWarning,
            stacklevel=stacklevel + 1,
        )
        return None

    coords = [x.coordinate for x in shapes]  # type: ignore[attr-defined]
    added = PointStore(
        np.array([x.longitude for x in coords], dtype=np.float64),
        np.array([x.latitude for x in coords], dtype=np.float64),
        np.array([x.z for x in coords], dtype=np.float64) if points.has_z else None,
        np.array([x.m for x in coords], dtype=np.float64) if points.has_m else None,
    )
    times = _TimeColumns.from_intervals([x.dt for x in shapes])
    frame = _frame(source)
    data = calls.rows_frame(frame, [_own(source, calls.columns(frame), x) for x in shapes])
    return added, times, data


def _settle(fc: Any, points: LazyPoints, order: np.ndarray) -> None:
    """fc holds points' rows in order (a Track's then ordered by start time, stably)"""
    if _is_track(fc):
        starts = points._source.times.starts  # pylint: disable=protected-access
        order = order[np.argsort(starts[order], kind='stable')]
    _replace(fc, points.take(order))


def _add(
    fc: Any, other: Any, place: Callable[[int, int], np.ndarray], stacklevel: int
) -> bool:
    """
    Add other's rows to fc, which then holds the rows place(n, k) gives, in
    its order: positions below n are fc's n rows, the rest other's k. False
    where fc holds no frame, or a shape could not be held
    """
    source = _held(fc)
    if source is None:
        return False
    added = _added(source, other, stacklevel + 1)
    if added is None:
        return False

    calls = _calls(source)
    new_points, new_times, new_data = added
    n, k = len(source.geometries), len(new_points)
    order = place(n, k)  # before anything changes, as it may raise as a list would
    frame = calls.concat(_frame(source), n, new_data, k)
    points = LazyPoints._from_stores(  # pylint: disable=protected-access
        source.geometries.concat(new_points),
        source.times.concat(new_times),
        calls.held(frame, n + k),
        source.columns,
        source.crs,
    )
    if calls.columns(frame) == calls.columns(_frame(source)):
        # The shapes already created are still their rows' (a new column
        # would be missing from their properties)
        points._source.shapes = dict(source.shapes)  # pylint: disable=protected-access
    _settle(fc, points, order)
    return True


def _remove(fc: Any, keep: Callable[[int], np.ndarray]) -> bool:
    """fc keeps the rows keep(n) gives. False where it holds no frame"""
    if _held(fc) is None:
        return False
    points = fc._shapes  # pylint: disable=protected-access
    _replace(fc, points.take(keep(len(points))))
    return True


def frame_added(fc: Any, other: Union[BaseShape, Iterable[BaseShape]]) -> Any:
    """
    fc + other on a collection holding a frame: a new collection holding a
    frame, fc's rows then other's (a Track's ordered by start time). None
    where fc holds no frame, or a shape could not be held (after a warning)
    """
    if _held(fc) is None:
        return None
    new = fc._subset(np.arange(len(fc)))  # pylint: disable=protected-access
    if frame_extend(new, [other] if isinstance(other, BaseShape) else other, 3):
        return new
    return None


def frame_clear(fc: Any) -> bool:
    """fc.clear(): every row removed"""
    return _remove(fc, lambda n: np.arange(0))


def frame_delete(fc: Any, index: Any) -> bool:
    """del fc[index], for a position or a slice"""
    if _state(fc) is not None and not isinstance(index, (int, np.integer, slice)):
        raise TypeError(f'list indices must be integers or slices, not {type(index).__name__}')

    def _keep(n: int) -> np.ndarray:
        if isinstance(index, slice):
            return np.delete(np.arange(n), np.arange(n)[index])
        return np.delete(np.arange(n), _position(index, n, 'list assignment index out of range'))

    return _remove(fc, _keep)


def frame_extend(fc: Any, other: Iterable[BaseShape], stacklevel: int = 2) -> bool:
    """fc.append(shape) (as [shape]), fc.extend(shapes) and fc += shapes: added at the end"""
    return _add(fc, other, lambda n, k: np.arange(n + k), stacklevel + 1)


def frame_insert(fc: Any, index: int, shape: BaseShape) -> bool:
    """fc.insert(index, shape): added before index, as list.insert places it"""
    def _place(n: int, k: int) -> np.ndarray:
        i = int(index)
        i = max(i + n, 0) if i < 0 else min(i, n)
        return np.concatenate([np.arange(i), np.arange(n, n + k), np.arange(i, n)])

    return _add(fc, [shape], _place, 3)


def frame_pop(fc: Any, index: Any) -> Optional[BaseShape]:
    """fc.pop(index): the shape at index, its row removed. None where fc holds no frame"""
    if _held(fc) is None:
        return None
    n = len(fc)
    if not n:
        raise IndexError('pop from empty list')
    i = _position(index, n, 'pop index out of range')
    shape = fc._shapes[i]  # pylint: disable=protected-access
    _remove(fc, lambda n: np.delete(np.arange(n), i))
    return shape


def frame_set(fc: Any, index: Union[int, slice], value: Any) -> bool:
    """
    fc[index] = value, for a position and a shape or a slice and a list of
    shapes: the rows replaced, as a list replaces its items (a Track's then
    ordered by start time)
    """
    def _place(n: int, k: int) -> np.ndarray:
        added = np.arange(n, n + k)
        if not isinstance(index, slice):
            i = _position(index, n, 'list assignment index out of range')
            if _is_track(fc):
                # As a Track does it: the shape removed, and the new one
                # placed after any starting at or before it
                return np.append(np.delete(np.arange(n), i), n)
            order = np.arange(n)
            order[i] = n
            return order
        if index.step is None or index.step == 1:
            start, stop, _ = index.indices(n)
            stop = max(stop, start)
            return np.concatenate([np.arange(start), added, np.arange(stop, n)])
        replaced = np.arange(n)[index]
        if len(replaced) != k:
            raise ValueError(
                f'attempt to assign sequence of size {k} to extended slice of size {len(replaced)}'
            )
        order = np.arange(n)
        order[replaced] = added
        return order

    return _add(fc, [value] if isinstance(value, BaseShape) else value, _place, 3)

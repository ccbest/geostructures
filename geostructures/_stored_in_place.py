"""
geostructures' own in-place methods on a collection whose shapes are held in
stores beside a light table: every one a LazyStored holds, and the points of a
LazyPoints that holds no frame (see _frame_in_place, which has the methods and
says which rows go where). The rows added, or left, are worked out here, from
the geometry, the times and the data alike, and no shape is built for the rows
already there.

An added shape goes into the store of its type and layout, or is held as
itself where no store gives it back exactly (see LazyStored.from_shapes), and
is the shape given for its row from then on, as in a list. Nothing already
held is changed, so a collection sharing its stores (a subset, or the one it
was taken from) stays as it was.
"""

__all__ = ['followed', 'stored_joined', 'stored_rows', 'stored_shapes']

from typing import Any, Dict, Iterable, List, Optional, Union, cast

import numpy as np

from geostructures._base import BaseShape
from geostructures._frame_calls import _state
from geostructures._light_table import LightTable
from geostructures._point_store import PointStore
from geostructures._shapely_io import LazyPoints, LazyShapes, ShapesRun
from geostructures._stored_shapes import LazyStored, StoredGeometry
from geostructures.structures import GeoPoint
from geostructures.time import _TimeColumns


def _data(shapes: LazyShapes) -> LightTable:
    """The properties of shapes, as a light table"""
    rows = shapes._source.properties
    return rows if isinstance(rows, LightTable) else LightTable.from_rows([x or {} for x in rows])


def _geometry(shapes: LazyShapes) -> StoredGeometry:
    """The stores of shapes"""
    return StoredGeometry((shapes.points,)) if isinstance(shapes, LazyPoints) else shapes._source.geometries


def _held_with(source: Any, geometry: StoredGeometry, times: _TimeColumns, data: LightTable) -> LazyShapes:
    """
    A LazyPoints where the geometry is one store of points, as every reader
    holds them, under the names and crs of source; a LazyStored otherwise
    """
    if len(geometry.stores) == 1 and isinstance(geometry.stores[0], PointStore):
        points = geometry.compacted().stores[0]
        return LazyPoints._from_stores(points, times, data, source.columns, source.crs)  # type: ignore[arg-type]
    return LazyStored(geometry, times, data)


def _as_changed(shapes: LazyShapes) -> LazyShapes:
    """
    shapes, with the row of any point changed in place (which is deprecated)
    as the point is now. A LazyStored follows its shapes itself.
    """
    changed = shapes.changed() if isinstance(shapes, LazyPoints) else []
    if not changed:
        return shapes
    order = np.arange(len(shapes))
    order[changed] = len(shapes) + np.arange(len(changed))
    new = _joined(shapes, _of_shapes([shapes[row] for row in changed], shapes)).take(order)
    new._source.properties = _data(new).used().narrowed()
    # The rows are the same, so the shapes created so far are shared
    new._source.shapes = shapes._source.shapes
    return new


def _of_shapes(added: List[BaseShape], held: LazyShapes) -> LazyShapes:
    """The shapes to add to those held, as arrays, each still the shape of its row"""
    points = held.points if isinstance(held, LazyPoints) else None
    if points is not None and points.has_z and all(
        type(x) is GeoPoint and x.has_z and x.has_m == points.has_m  # pylint: disable=unidiomatic-typecheck
        for x in added
    ):
        # Points alone may have a NaN Z (or M) in their store
        rows = np.array(
            [x.coordinate.to_float() for x in added], dtype=np.float64  # type: ignore[attr-defined,arg-type]
        ).reshape(len(added), len(points.layout))
        new: LazyShapes = LazyPoints._from_stores(
            PointStore(*rows.T),
            _TimeColumns.from_intervals([x.dt for x in added]),
            LightTable.from_rows([x._properties for x in added]),
            None,
            None,
        )
    else:
        new = LazyStored.from_shapes(added)
    new._source.shapes = dict(enumerate(added))
    return new


def _joined(held: LazyShapes, added: LazyShapes) -> LazyShapes:
    """The rows held followed by those added, with the shapes already created for either"""
    n, source = len(held), held._source
    new = _held_with(
        source,
        _joined_geometry(held, added),
        held.time_columns().concat(added.time_columns()),
        _data(held).concat(_data(added)),
    )
    shapes: Dict[int, BaseShape] = dict(source.shapes)
    shapes.update((n + row, x) for row, x in added._source.shapes.items())
    new._source.shapes = shapes
    if isinstance(new, LazyStored):
        new._changed = [
            first + row for first, x in ((0, held), (n, added)) if isinstance(x, LazyStored) for row in x.changed()
        ]
    elif isinstance(held, LazyStored) or isinstance(added, LazyStored):
        # (See stored_rows)
        new._looked = None  # type: ignore[attr-defined]
    return new


def _joined_geometry(held: LazyShapes, added: LazyShapes) -> StoredGeometry:
    """The stores of the rows held followed by those added"""
    if isinstance(held, LazyPoints) and isinstance(added, LazyPoints) and held.points.layout == added.points.layout:
        # As one store, which a LazyPoints is held in
        return StoredGeometry((held.points.concat(added.points),))
    return _geometry(held).joined(_geometry(added))


def stored_joined(held: LazyShapes, other: Iterable[BaseShape]) -> LazyShapes:
    """
    The rows held (see stored_shapes) followed by other's: those of another
    collection held in stores as they are there, and any other shapes put
    into arrays
    """
    theirs = stored_shapes(other)
    held = _as_changed(held)
    return _joined(held, _of_shapes(list(other), held) if theirs is None else _as_changed(theirs))


def _run(shapes: LazyShapes, first: int, last: int) -> LazyShapes:
    """
    The rows of shapes from first up to last, as views of the arrays, so
    removing rows from either end one at a time copies nothing. They are
    copied, letting the rest go, once under half of the arrays is used.
    """
    source = shapes._source
    made = ShapesRun.of(source.shapes, len(shapes), first, last)
    if made is None:
        return shapes.take(np.arange(first, last))
    rows, changed = slice(first, last), cast(Union[LazyPoints, LazyStored], shapes).changed()
    geometry, times, data = source.geometries.take(rows), source.times.take(rows), _data(shapes).take(rows)
    new: Union[LazyPoints, LazyStored] = (
        LazyPoints._from_stores(geometry, times, data, source.columns, source.crs)
        if isinstance(shapes, LazyPoints) else LazyStored(geometry, times, data)
    )
    new._source.shapes = made
    new._changed = [row - first for row in changed if first <= row < last]
    return new


def followed(fc: Any) -> Any:
    """
    The shapes of fc, once it holds points changed in place (which is
    deprecated) as they are now, where it holds points and no frame: what is
    read from their arrays and table is then what the points say
    """
    shapes = stored_shapes(fc)
    if isinstance(shapes, LazyPoints) and shapes.changed():
        fc.__dict__['_shapes'] = _as_changed(shapes)
    return fc._shapes


def stored_rows(shapes: LazyShapes, order: Union[np.ndarray, slice]) -> LazyShapes:
    """
    The rows of shapes that order gives (positions, or a slice from one row up
    to another), holding nothing of the others: no column of the data that
    none of the rows has, and no more in the stores than StoredGeometry.tidied
    leaves
    """
    if len(range(len(shapes))[order] if isinstance(order, slice) else order) == 0:
        return LazyStored.from_shapes([])
    if isinstance(order, slice):
        shapes = _run(_as_changed(shapes), order.start, order.stop)
    elif not np.array_equal(order, np.arange(len(shapes))):
        shapes = _as_changed(shapes).take(order)
    source = shapes._source
    data, geometry = _data(shapes).used(), source.geometries
    if isinstance(shapes, LazyStored):
        geometry = geometry.tidied()
    if data is source.properties and geometry is source.geometries:
        return shapes
    new: Any = _held_with(source, _geometry(shapes) if isinstance(shapes, LazyPoints) else geometry, source.times, data)
    new._source.shapes = source.shapes
    if type(new) is type(shapes):  # pylint: disable=unidiomatic-typecheck
        new._changed, new._looked = shapes._changed, shapes._looked  # type: ignore[attr-defined]
    else:
        # A LazyStored follows its shapes where they are, so its arrays and
        # table may not say what a point changed in place does
        new._looked = None
    return new


def stored_shapes(fc: Any) -> Optional[LazyShapes]:
    """The shapes of fc where it is a collection holding them in stores and no frame; None otherwise"""
    shapes = getattr(fc, '__dict__', {}).get('_shapes')
    return shapes if isinstance(shapes, (LazyPoints, LazyStored)) and _state(fc) is None else None

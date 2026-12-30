"""
Shapely geometries of any types into the array stores, creating no shape but
those no array holds exactly (see CollectionBase.from_shapely). Points alone
are a LazyPoints instead (see _geopandas_io).
"""

__all__ = ['stored_from_shapely']

from typing import Any, Dict, List, Tuple

import numpy as np

from geostructures._line_store import LineStore
from geostructures._multi_stores import MultiLineStore, MultiPointStore, MultiPolygonStore
from geostructures._object_store import ObjectStore
from geostructures._point_store import PointStore
from geostructures._polygon_store import PolygonStore
from geostructures._ragged_io import _GeometryType, shapes_of, side_by_side
from geostructures._shapely_io import LazyShapes, _shapely, shape_from_shapely
from geostructures._stored_shapes import LazyStored
from geostructures._vertex_storage import layout_of

# The store of each geometry type (each equals its shapely.get_type_id)
_STORES: Dict[int, Any] = {
    _GeometryType.POINT: PointStore,
    _GeometryType.LINESTRING: LineStore,
    _GeometryType.POLYGON: PolygonStore,
    _GeometryType.MULTIPOINT: MultiPointStore,
    _GeometryType.MULTILINESTRING: MultiLineStore,
    _GeometryType.MULTIPOLYGON: MultiPolygonStore,
}

# Geometries of about this many vertices are read, and their rings put right, at
# a time. Shapely makes an object of every ring and part on the way, and rings
# are reversed in a copy, which would otherwise all be in memory at once
_BLOCK = 1 << 20


def _ragged(geometries: np.ndarray, layout: str) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    The vertices of geometries, all of one type and layout, and their
    offsets, innermost first (see shapely.to_ragged_array)
    """
    shapely = _shapely()
    # (Shapely 2.0 has no M, and does not know include_m)
    kwargs = {'include_z': 'z' in layout, **({'include_m': True} if 'm' in layout else {})}
    kind, coords, offsets = shapely.to_ragged_array(geometries, **kwargs)
    if kind == _GeometryType.MULTIPOINT:
        # Shapely counts the empty points of one, which have no coordinates
        offsets = (np.concatenate([[0], np.cumsum(shapely.get_num_coordinates(geometries))]),)
    levels: List[np.ndarray] = []
    expected = len(geometries)
    for level in reversed(offsets):
        # (Shapely 2.0 leaves out the empty parts at the end)
        levels.insert(0, np.pad(level, (0, expected + 1 - len(level)), mode='edge').astype(np.int64))
        expected = int(level[-1])
    return coords, levels


def _inexact(coords: np.ndarray, levels: List[np.ndarray], rings: bool) -> np.ndarray:
    """
    The positions of the shapes that a store would not give back as
    shape_from_shapely makes them: with a NaN Z or M, a part with nothing in
    it, or a ring of two distinct vertices (to which a store adds another).
    rings is whether the innermost offsets mark rings.
    """
    found = [shapes_of(np.flatnonzero(np.isnan(coords[:, 2:]).any(axis=1)), levels)]
    for k, offsets in enumerate(levels):
        lengths = np.diff(offsets)
        wrong = lengths == 0
        if rings and k == 0:
            few = np.flatnonzero((lengths > 0) & (lengths < 4))
            wrong[few] = (coords[offsets[few]] == coords[offsets[few + 1] - 1]).all(axis=1)
        found.append(shapes_of(np.flatnonzero(wrong), levels[k + 1:]))
    return np.unique(np.concatenate(found))


def _point_group(geometries: np.ndarray, layout: str) -> Tuple[np.ndarray, Any]:
    """As _group, for points"""
    coords, levels = _ragged(geometries, layout)
    wrong = _inexact(coords, levels, False)
    return wrong, PointStore.from_arrays(np.delete(coords, wrong, axis=0), layout)


def _group(geometries: np.ndarray, kind: int, layout: str) -> Tuple[np.ndarray, Any]:
    """
    The positions of the geometries, all of one type and layout, that a store
    would not give back exactly (see _inexact), and a store of the others
    """
    store, rings = _STORES[kind], kind in (_GeometryType.POLYGON, _GeometryType.MULTIPOLYGON)
    ends = np.cumsum(_shapely().get_num_coordinates(geometries), dtype=np.int64)
    # A ring (of three vertices or more) closed at another Z or M is given one more
    room = int(ends[-1]) // 3 if rings and layout != 'xy' else 0
    coords = np.empty((int(ends[-1]) + room, len(layout)))
    wrongs: List[np.ndarray] = []
    blocks: List[Tuple[np.ndarray, ...]] = []
    first = done = size = 0
    while first < len(geometries):
        last = max(first + 1, int(np.searchsorted(ends, done + _BLOCK, side='right')))
        block, levels = _ragged(geometries[first:last], layout)
        wrong = _inexact(block, levels, rings)
        wrongs.append(wrong + first)
        if len(wrong) < last - first:
            if len(wrong):
                held = store(block, *levels, layout=layout).take(np.delete(np.arange(last - first), wrong))
                block, levels = held.coords, held.levels
            held = store.from_arrays(block, *levels, layout=layout)
            coords[size:size + len(held.coords)] = held.coords
            size += len(held.coords)
            blocks.append(held.levels)
        first, done = last, int(ends[last - 1])

    offsets = []
    for parts in zip(*blocks):
        shifts = np.cumsum([0, *(x[-1] for x in parts[:-1])], dtype=np.int64)
        offsets.append(np.concatenate([[0], *(x[1:] + shift for x, shift in zip(parts, shifts))]))
    for array in (coords, *offsets):
        # Not only the store's views of them, so no view can be made writable
        array.flags.writeable = False
    # (Every block's are checked and put right already)
    return np.concatenate(wrongs), store(coords[:size], *offsets, layout=layout) if blocks else None


def stored_from_shapely(geometries: np.ndarray) -> LazyShapes:
    """
    The shapes of Shapely geometries (already checked and in WGS84, see
    as_geometry_array), each held in the store of its type and layout. Each
    equals the one shape_from_shapely makes, though rings are closed and
    reversed without its warnings. Those a store would not give back exactly
    (see _inexact) are made now, with any warnings, and held as they are.

    The geometries are not changed or kept, unless one cannot be made into a
    shape (a multipolygon with an empty part): then all are kept, so that
    the error is raised when that shape is asked for, and the others can be read.
    """
    if len(geometries) == 0:
        return LazyStored.from_shapes([])
    shapely = _shapely()
    kinds, has_z = shapely.get_type_id(geometries), shapely.has_z(geometries)
    # M support arrived in shapely 2.1
    has_m = shapely.has_m(geometries) if hasattr(shapely, 'has_m') else np.zeros(len(geometries), dtype=bool)
    keys = kinds * 4 + has_z * 2 + has_m

    groups: List[Tuple[np.ndarray, Any]] = []
    objects: List[int] = []
    for key in np.unique(keys).tolist():
        kind, layout = key // 4, layout_of(bool(key & 2), bool(key & 1))
        rows = np.flatnonzero(keys == key)
        wrong, store = (
            _point_group(geometries[rows], layout) if kind == _GeometryType.POINT
            else _group(geometries[rows], kind, layout)
        )
        objects += rows[wrong].tolist()
        groups.append((np.delete(rows, wrong), store))
    objects.sort()
    try:
        made = ObjectStore([shape_from_shapely(geometries[i]) for i in objects])
    except IndexError:
        return LazyShapes(geometries)
    return LazyStored(side_by_side([*groups, (np.array(objects, dtype=np.intp), made)]))

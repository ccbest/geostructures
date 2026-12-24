"""
Ragged arrays of lines, polygons and multi-shapes straight into their stores,
and out of them, without Shapely (see CollectionBase.from_ragged_array and
to_ragged_array). Points go through Shapely.
"""

__all__ = ['lines_from_ragged', 'polygons_from_ragged', 'stored_from_ragged', 'stored_to_ragged']

from enum import IntEnum
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, Type

import numpy as np

from geostructures._crs import WGS84, is_wgs84, project_xy
from geostructures._line_store import LineStore
from geostructures._multi_stores import MultiLineStore, MultiPointStore, MultiPolygonStore
from geostructures._parameter_stores import BoxStore, CircleStore, EllipseStore, RingStore
from geostructures._point_store import PointStore, _read_only
from geostructures._polygon_store import PolygonStore
from geostructures._stored_shapes import LazyStored, StoredGeometry
from geostructures.utils.conditional_imports import import_optional


class _GeometryType(IntEnum):
    """
    What to_ragged_array names the geometry type with where Shapely is not
    installed; each equals shapely.GeometryType's
    """

    POINT = 0
    LINESTRING = 1
    POLYGON = 3
    MULTIPOINT = 4
    MULTILINESTRING = 5
    MULTIPOLYGON = 6


# What each store's shapes are as ragged arrays
_TYPES: Dict[type, _GeometryType] = {
    PointStore: _GeometryType.POINT,
    LineStore: _GeometryType.LINESTRING,
    PolygonStore: _GeometryType.POLYGON,
    MultiPointStore: _GeometryType.MULTIPOINT,
    MultiLineStore: _GeometryType.MULTILINESTRING,
    MultiPolygonStore: _GeometryType.MULTIPOLYGON,
    BoxStore: _GeometryType.POLYGON,
    CircleStore: _GeometryType.POLYGON,
    EllipseStore: _GeometryType.POLYGON,
    RingStore: _GeometryType.POLYGON,
}

# The type that shapes of a type and its multi-shapes are together
_TOGETHER: Dict[FrozenSet[_GeometryType], _GeometryType] = {
    frozenset(pair): pair[1] for pair in (
        (_GeometryType.POINT, _GeometryType.MULTIPOINT),
        (_GeometryType.LINESTRING, _GeometryType.MULTILINESTRING),
        (_GeometryType.POLYGON, _GeometryType.MULTIPOLYGON),
    )
}

# What each array of offsets marks in a store of more than one, outermost
# first, and the fewest vertices each of the last may have
_LEVELS: Dict[type, Tuple[Tuple[str, ...], int, str]] = {
    PolygonStore: (('polygons', 'rings'), 3, "A polygon's ring must have at least three vertices"),
    MultiLineStore: (('multilinestrings', 'lines'), 2, 'A line must have at least two vertices'),
    MultiPolygonStore: (
        ('multipolygons', 'polygons', 'rings'), 3, "A polygon's ring must have at least three vertices"
    ),
}
_COUNTS = {2: 'two', 3: 'three'}


def _geometry_type(kind: _GeometryType) -> Any:
    """shapely.GeometryType's member for kind, or its stand-in"""
    try:
        return import_optional('shapely').GeometryType(int(kind))
    except ImportError:
        return kind


def _coordinates(coords: Any) -> np.ndarray:
    """The coordinates of a ragged array as float64, their shape checked"""
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] not in (2, 3):
        raise ValueError('Coordinates must be an (N, 2) or (N, 3) array')
    return coords


def _has_nan_z(coords: np.ndarray) -> bool:
    """Whether a Z value is NaN, which a store cannot hold exactly"""
    return coords.shape[1] == 3 and len(coords) > 0 and bool(np.isnan(coords[:, 2].min()))


def _to_wgs84(coords: np.ndarray, crs: Optional[str]) -> np.ndarray:
    """The coordinates projected from crs, in an array of their own"""
    out = np.column_stack([*project_xy(coords[:, 0], coords[:, 1], crs, WGS84), *coords[:, 2:].T])
    out.flags.writeable = False
    return out


def _held(array: np.ndarray) -> np.ndarray:
    """
    array where nothing can write to its memory through numpy (it, and any
    array it is a view of, is read-only); otherwise a read-only copy, so a
    later write by the caller does not reach the shapes
    """
    owner: Any = array
    while isinstance(owner, np.ndarray):
        if owner.flags.writeable:
            array = np.array(array, order='C')
            array.flags.writeable = False
            return array
        owner = owner.base
    return array


def _layout(coords: np.ndarray) -> str:
    """The layout of a ragged array's coordinates"""
    return 'xyz' if coords.shape[1] == 3 else 'xy'


def _line_offsets(offsets: Any, n: int, multipoints: bool = False) -> np.ndarray:
    """The one offset array of a ragged array of lines (or multipoints) with n vertices, checked"""
    what = 'multipoints' if multipoints else 'lines'
    if offsets is None or len(offsets) != 1:
        raise ValueError(f"'offsets' must hold one array of offsets for {what}")
    array = np.asarray(offsets[0])
    if array.ndim != 1 or array.dtype.kind not in 'iu' or len(array) == 0:
        raise ValueError(f'Offsets must be a one-dimensional array of integers, one more than the {what}')
    array = array.astype(np.int64, copy=False)
    if array[0] < 0 or array[-1] != n:
        raise ValueError(f'Offsets must start at 0 or later and end at the number of coordinates ({n})')
    lengths = np.diff(array)
    if (lengths < 0).any():
        raise ValueError('Offsets must not decrease')
    if (lengths == 0).any():
        raise ValueError('Empty geometries cannot be converted to shapes')
    if not multipoints and (lengths == 1).any():
        raise ValueError('A line must have at least two vertices')
    return array


def _nested_offsets(store_type: type, offsets: Any, n: int) -> List[np.ndarray]:
    """
    The offset arrays of a ragged array of the store's shapes with n vertices,
    innermost first, checked: the outermost, and of each other only the part
    the shapes have, all but the innermost from 0. (As Shapely reads them,
    parts and vertices may be left over before the first and after the last)
    """
    names, fewest, too_few = _LEVELS[store_type]
    if offsets is None or len(offsets) != len(names):
        raise ValueError(
            f"'offsets' must hold {_COUNTS[len(names)]} arrays of offsets for {names[0]}: "
            + ', then '.join(f"the {name}'" for name in reversed(names))
        )
    arrays = [np.asarray(x) for x in reversed(offsets)]
    if any(x.ndim != 1 or x.dtype.kind not in 'iu' or len(x) == 0 for x in arrays):
        raise ValueError(
            'Offsets must be one-dimensional arrays of integers, one more than the '
            f'{", ".join(names[:0:-1])} or {names[0]}'
        )
    arrays = [x.astype(np.int64, copy=False) for x in arrays]
    out: List[np.ndarray] = []
    lengths = np.empty(0, dtype=np.int64)
    empty = False
    for k, name in enumerate(names):
        array = arrays[k]
        below, limit = (names[k + 1], len(arrays[k + 1]) - 1) if k + 1 < len(names) else ('coordinates', n)
        if array[0] < 0 or array[-1] > limit:
            raise ValueError(f"The {name}' offsets must stay within the number of {below} ({limit})")
        lengths = np.diff(array)
        if (lengths < 0).any():
            raise ValueError('Offsets must not decrease')
        empty = empty or bool((lengths == 0).any())
        if k + 1 < len(names):
            first = int(array[0])
            arrays[k + 1] = arrays[k + 1][first:int(array[-1]) + 1]
            array = array - first if first else array
        out.insert(0, array)
    if empty:
        raise ValueError('Empty geometries cannot be converted to shapes')
    if (lengths < fewest).any():
        raise ValueError(too_few)
    return out


def _not_finite(coords: np.ndarray, first: int) -> str:
    """
    The error for coords, which hold a NaN or infinite longitude or latitude:
    it names the first; first is the caller's number for row 0
    """
    rows, columns = np.nonzero(~np.isfinite(coords[:, :2]))
    row, column = int(rows[0]), int(columns[0])
    return (
        f'Longitudes and latitudes may not be NaN or infinite; row {first + row} (counting from 0) of the '
        f'coordinates has {("longitude", "latitude")[column]} {float(coords[row, column])}'
    )


def lines_from_ragged(
    coords: Any, offsets: Any, crs: Optional[str] = None, store_type: Type[LineStore] = LineStore
) -> Optional[LazyStored]:
    """
    The lines of a ragged array, held in a line store. None for lines with a
    NaN Z, which a store cannot hold exactly.

    The arrays given are not changed, and are copied unless they are
    read-only (float64 and int64), when they are shared.

    Args:
        coords:
            An (n, 2) or (n, 3) array of every line's vertices

        offsets:
            A sequence of one array: where each line starts in coords, and
            the last one's end

        crs: (Optional)
            The CRS of the coordinates; None for WGS84

        store_type: (Optional)
            MultiPointStore for multipoints, which have the same arrays, each
            row of coords a point

    Raises:
        ValueError: for coordinates or offsets that are not such arrays, a
            line of fewer than two vertices (or a multipoint without a point),
            or a NaN or infinite longitude or latitude
    """
    wgs84 = is_wgs84(crs)
    coords = _coordinates(coords)
    offsets = _line_offsets(offsets, len(coords), store_type is MultiPointStore)
    first = int(offsets[0])
    coords = coords[first:]
    if first:
        offsets = offsets - first

    if _has_nan_z(coords):
        return None
    coords = _held(coords) if wgs84 else _to_wgs84(coords, crs)
    try:
        store = store_type.from_arrays(coords, _held(offsets), _layout(coords))
    except ValueError:
        # Everything else a store refuses is ruled out above. The value is
        # looked for only now, so good input is not read twice
        raise ValueError(_not_finite(coords, first)) from None
    return LazyStored(StoredGeometry((store,)))


def polygons_from_ragged(
    coords: Any, offsets: Any, crs: Optional[str] = None, store_type: Any = PolygonStore
) -> Optional[LazyStored]:
    """
    The polygons of a ragged array, held in a polygon store, as
    lines_from_ragged holds lines. Open rings are closed and clockwise ones,
    holes among them, reversed (see PolygonStore.from_arrays).

    Multilinestrings and multipolygons too, whose arrays have more levels.

    Args:
        coords:
            An (n, 2) or (n, 3) array of every ring's vertices

        offsets:
            A sequence of two arrays: where each ring starts in coords, and
            the last one's end; and which ring each polygon starts with, and
            the last one's end. A polygon's first ring is its outline. For
            multipolygons, then which polygon each starts with; for
            multilinestrings, the lines' and the multilinestrings'

        crs: (Optional)
            As for lines_from_ragged

        store_type: (Optional)
            MultiLineStore or MultiPolygonStore for those

    Raises:
        ValueError: for coordinates or offsets that are not such arrays, a
            shape or part with nothing in it, a ring of fewer than three
            vertices or a line of fewer than two, or a NaN or infinite
            longitude or latitude
    """
    wgs84 = is_wgs84(crs)
    coords = _coordinates(coords)
    innermost, *outer = _nested_offsets(store_type, offsets, len(coords))
    first = int(innermost[0])
    coords, innermost = coords[first:int(innermost[-1])], innermost - first if first else innermost
    if _has_nan_z(coords):
        return None
    if not wgs84:
        coords = _to_wgs84(coords, crs)
    try:
        store = store_type.from_arrays(coords, innermost, *outer, layout=_layout(coords))
    except ValueError:
        # As for lines
        raise ValueError(_not_finite(coords, first)) from None
    # Copied only now, where it is still the caller's: a store that had to
    # close, reverse or wrap has arrays of its own
    store = store_type(_held(store.coords), *map(_held, store.levels), layout=store.layout)
    return LazyStored(StoredGeometry((store,)))


def stored_from_ragged(
    geometry_type: Any, coords: Any, offsets: Any, crs: Optional[str] = None
) -> Optional[LazyStored]:
    """
    The shapes of a ragged array held in a store; None for a geometry type
    that has none, or values it cannot hold exactly
    """
    if geometry_type == _GeometryType.LINESTRING:
        return lines_from_ragged(coords, offsets, crs)
    if geometry_type == _GeometryType.POLYGON:
        return polygons_from_ragged(coords, offsets, crs)
    if geometry_type == _GeometryType.MULTIPOINT:
        return lines_from_ragged(coords, offsets, crs, MultiPointStore)
    if geometry_type == _GeometryType.MULTILINESTRING:
        return polygons_from_ragged(coords, offsets, crs, MultiLineStore)
    if geometry_type == _GeometryType.MULTIPOLYGON:
        return polygons_from_ragged(coords, offsets, crs, MultiPolygonStore)
    return None


def stored_to_ragged(
    shapes: Any, include_z: Optional[bool] = None, crs: Optional[str] = None
) -> Optional[Tuple[Any, np.ndarray, Tuple[np.ndarray, ...]]]:
    """
    What shapely.to_ragged_array gives for the shapes of a collection (its
    _shapes), read from their stores: only the collection's own, in order.
    Boxes and curved shapes are polygons, and shapes of a type among its
    multi-shapes are multi-shapes too. None where they cannot be read from
    there: shapes not held in stores, no shapes, one changed in place, or
    types that no one ragged array holds.

    The coordinates are read-only, and cannot be made writable: those of a
    collection holding exactly its store's shapes are the store's own, unless
    they are (multi)polygons with holes, or drawn (boxes and curved shapes).

    Args:
        shapes:
            The shapes of a collection

        include_z: (Optional)
            Whether to include Z values, NaN for shapes without; by default,
            where any shape has them

        crs: (Optional)
            The CRS to project the coordinates to; None for WGS84
    """
    if not isinstance(shapes, LazyStored) or len(shapes) == 0 or shapes.changed():
        return None
    kinds = frozenset(_TYPES[x] for x in shapes.geometry.types())
    kind = next(iter(kinds)) if len(kinds) == 1 else _TOGETHER.get(kinds)
    if kind is None:
        return None
    wgs84 = is_wgs84(crs)
    coords, offsets = shapes.geometry.ragged(include_z)
    if not wgs84:
        projected = coords.copy()
        projected[:, 0], projected[:, 1] = project_xy(coords[:, 0], coords[:, 1], WGS84, crs)
        coords = projected
    if coords.base is None:
        # Made for this call (a store holds views), so not to be copied below
        coords.flags.writeable = False
    # The type shapely.to_ragged_array gives each of its offsets
    limit = np.iinfo(np.int32).max
    return (
        _geometry_type(kind),
        _read_only(_held(coords)),
        tuple(x.astype(np.int64 if x[-1] > limit else np.int32) for x in offsets),
    )

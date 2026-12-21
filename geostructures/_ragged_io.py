"""
Ragged arrays of lines straight into the line store, and out of it, without
Shapely (see CollectionBase.from_ragged_array and to_ragged_array). Every
other geometry type goes through Shapely.
"""

__all__ = ['LINESTRING', 'lines_from_ragged', 'lines_to_ragged']

from enum import IntEnum
from typing import Any, Optional, Tuple

import numpy as np

from geostructures._crs import WGS84, is_wgs84, project_xy
from geostructures._line_store import LineStore
from geostructures._point_store import _read_only
from geostructures._stored_shapes import LazyStored, StoredGeometry
from geostructures.utils.conditional_imports import import_optional

# shapely.GeometryType.LINESTRING, which equals it
LINESTRING = 1


class _GeometryType(IntEnum):
    """What to_ragged_array names the geometry type with where Shapely is not installed"""

    LINESTRING = LINESTRING


def _geometry_type() -> Any:
    """shapely.GeometryType.LINESTRING, or its stand-in"""
    try:
        return import_optional('shapely').GeometryType.LINESTRING
    except ImportError:
        return _GeometryType.LINESTRING


def _held(array: np.ndarray) -> np.ndarray:
    """
    array where nothing can write to its memory through numpy (it, and any
    array it is a view of, is read-only); otherwise a read-only copy, so a
    later write by the caller does not reach the lines
    """
    owner: Any = array
    while isinstance(owner, np.ndarray):
        if owner.flags.writeable:
            array = np.array(array, order='C')
            array.flags.writeable = False
            return array
        owner = owner.base
    return array


def _line_offsets(offsets: Any, n: int) -> np.ndarray:
    """The one offset array of a ragged array of lines with n vertices, checked"""
    if offsets is None or len(offsets) != 1:
        raise ValueError("'offsets' must hold one array of offsets for lines")
    array = np.asarray(offsets[0])
    if array.ndim != 1 or array.dtype.kind not in 'iu' or len(array) == 0:
        raise ValueError('Offsets must be a one-dimensional array of integers, one more than the lines')
    array = array.astype(np.int64, copy=False)
    if array[0] < 0 or array[-1] != n:
        raise ValueError(f'Offsets must start at 0 or later and end at the number of coordinates ({n})')
    lengths = np.diff(array)
    if (lengths < 0).any():
        raise ValueError('Offsets must not decrease')
    if (lengths == 0).any():
        raise ValueError('Empty geometries cannot be converted to shapes')
    if (lengths == 1).any():
        raise ValueError('A line must have at least two vertices')
    return array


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


def lines_from_ragged(coords: Any, offsets: Any, crs: Optional[str] = None) -> Optional[LazyStored]:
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

    Raises:
        ValueError: for coordinates or offsets that are not such arrays, a
            line of fewer than two vertices, or a NaN or infinite longitude
            or latitude
    """
    wgs84 = is_wgs84(crs)
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] not in (2, 3):
        raise ValueError('Coordinates must be an (N, 2) or (N, 3) array')
    offsets = _line_offsets(offsets, len(coords))
    first = int(offsets[0])
    coords = coords[first:]
    if first:
        offsets = offsets - first

    has_z = coords.shape[1] == 3
    if has_z and len(coords) and np.isnan(coords[:, 2].min()):
        return None
    if wgs84:
        coords = _held(coords)
    else:
        coords = np.column_stack([
            *project_xy(coords[:, 0], coords[:, 1], crs, WGS84), *([coords[:, 2]] if has_z else [])
        ])
        coords.flags.writeable = False
    try:
        store = LineStore.from_arrays(coords, _held(offsets), 'xyz' if has_z else 'xy')
    except ValueError:
        # Everything else a store refuses is ruled out above. The value is
        # looked for only now, so good input is not read twice
        raise ValueError(_not_finite(coords, first)) from None
    return LazyStored(StoredGeometry((store,)))


def lines_to_ragged(
    shapes: Any, include_z: Optional[bool] = None, crs: Optional[str] = None
) -> Optional[Tuple[Any, np.ndarray, Tuple[np.ndarray]]]:
    """
    What shapely.to_ragged_array gives for the lines of a collection (its
    _shapes), read from their stores: only the collection's own lines, in
    order. None where they cannot be read from there: shapes not held in
    stores, no lines, or a line changed in place.

    The coordinates are read-only, and cannot be made writable: those of a collection holding exactly its
    store's lines are the store's own.

    Args:
        shapes:
            The shapes of a collection

        include_z: (Optional)
            Whether to include Z values, NaN for lines without; by default,
            where any line has them

        crs: (Optional)
            The CRS to project the coordinates to; None for WGS84
    """
    if not isinstance(shapes, LazyStored) or len(shapes) == 0 or shapes.changed():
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
    # The type shapely.to_ragged_array gives its offsets
    kind = np.int64 if len(coords) > np.iinfo(np.int32).max else np.int32
    return _geometry_type(), _read_only(_held(coords)), (offsets.astype(kind),)

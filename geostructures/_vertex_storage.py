"""
Vertices kept as one read-only float array, with the tuple of Coordinates
built from it only when first read.

A shape created from an array holds two entries in its __dict__: '_coords',
an (n, d) float64 array, and '_coords_layout', which names its columns in
Coordinate.to_float() order. The shape's coordinate attribute (for example
GeoLineString.vertices) is an ArrayCoordinates descriptor, which builds the
tuple on first read and stores it in the __dict__, where every later read
finds it.
"""

from __future__ import annotations

__all__ = [
    'ArrayCoordinates', 'ArrayStorageMixin', 'checked_array', 'coords_from_array', 'layout_of',
    'lon_lat_lists', 'position_view', 'prepare_array', 'read_geometry',
    'ring_is_counter_clockwise', 'value_rows',
]

import math
from typing import (
    Any, Dict, Iterable, List, Optional, Tuple, Type, TypeVar, cast, overload
)

import numpy as np

from geostructures._base import BaseShape, _coordinate_arrays
from geostructures.coordinates import Coordinate

_SHAPE = TypeVar('_SHAPE', bound=BaseShape)

# Columns of each layout, in to_float() order: (width, has_z, has_m)
_LAYOUTS: Dict[str, Tuple[int, bool, bool]] = {
    'xy': (2, False, False),
    'xyz': (3, True, False),
    'xym': (3, False, True),
    'xyzm': (4, True, True),
}

_VALUE_ROW = Tuple[float, float, Optional[float], Optional[float]]

# Rings of at least this many rows are oriented with numpy terms; shorter ones
# on Python floats (see ring_is_counter_clockwise)
_NUMPY_ORIENTATION_ROWS = 220

# Arrays of fewer rows than this are first checked on Python floats, which is
# quicker than numpy's reductions on so few (see prepare_array)
_PYTHON_CHECK_ROWS = 32


def _layout(layout: str) -> Tuple[int, bool, bool]:
    try:
        return _LAYOUTS[layout]
    except KeyError:
        raise ValueError(f'Unknown coordinate layout: {layout!r}') from None


def _plainly_in_range(array: np.ndarray) -> bool:
    """
    True when no value is NaN and every longitude and latitude is already in
    Coordinate's range, so prepare_array has nothing to wrap or refuse.
    False sends the array through prepare_array's numpy checks, which decide
    every case exactly.
    """
    columns = array.T.tolist()
    # Any NaN (or infinities of both signs) makes a column's sum NaN
    if any(math.isnan(sum(column)) for column in columns):
        return False
    lons, lats = columns[0], columns[1]
    return -180 <= min(lons) and max(lons) < 180 and -90 <= min(lats) and max(lats) <= 90


def _stored_form(array: np.ndarray) -> np.ndarray:
    """The array C-contiguous (copied only if it is not) and marked read-only"""
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    array.flags.writeable = False
    return array


def layout_of(has_z: bool, has_m: bool) -> str:
    """The layout of rows with or without Z and M"""
    return 'xy' + ('z' if has_z else '') + ('m' if has_m else '')


def prepare_array(array: Any, layout: str) -> Optional[np.ndarray]:
    """
    The array as a shape stores it: read-only, C-contiguous float64, with
    longitudes and latitudes wrapped exactly as Coordinate wraps them (Z and M
    untouched). Marks the given array read-only when it needs no copy.

    Returns None when the rows cannot be stored exactly: no rows, a NaN or
    infinite longitude or latitude (Coordinate cannot hold them), a NaN in a
    Z or M column (Coordinate equality on NaN depends on object identity), or
    a longitude that Coordinate would wrap to the int -180 (as it does with
    180, 540 and some pole crossings), which a float array cannot hold.

    Raises ValueError for anything that is not a float64 array of rank 2 with
    the layout's width.
    """
    width, _, _ = _layout(layout)
    if not isinstance(array, np.ndarray) or array.dtype != np.float64:
        raise ValueError('Vertex arrays must be float64 numpy arrays')
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(
            f'A {layout!r} vertex array must have shape (n, {width}); got {array.shape}'
        )
    if array.shape[0] == 0:
        return None
    if array.shape[0] < _PYTHON_CHECK_ROWS and _plainly_in_range(array):
        return _stored_form(array)

    # NaN in any column makes its minimum NaN, and every comparison below
    # False; infinities fail the range test and are then caught by isfinite
    low = array.min(axis=0).tolist()
    high = array.max(axis=0).tolist()
    if any(math.isnan(value) for value in low[2:]):
        return None
    if not (-180 <= low[0] and high[0] < 180 and -90 <= low[1] and high[1] <= 90):
        if not np.isfinite(array[:, :2]).all():
            return None
        lons, lats, _ = _coordinate_arrays(array[:, 0], array[:, 1])
        for i in np.flatnonzero(lons == -180).tolist():
            if isinstance(Coordinate(float(array[i, 0]), float(array[i, 1])).longitude, int):
                return None
        array = array.copy()
        array[:, 0] = lons
        array[:, 1] = lats

    return _stored_form(array)


def read_geometry(geometry: Any, has_z: bool, has_m: bool) -> Optional[Tuple[np.ndarray, str]]:
    """
    A shapely geometry's coordinates as a stored array and its layout, read
    as shape_from_shapely reads them, or None when they cannot be stored
    exactly (see prepare_array)
    """
    import shapely  # pylint: disable=import-outside-toplevel

    kwargs = {'include_m': True} if has_m else {}
    layout = layout_of(has_z, has_m)
    array = prepare_array(
        shapely.get_coordinates(geometry, include_z=has_z, **kwargs), layout
    )
    if array is None:
        return None
    return array, layout


def checked_array(array: Any, layout: str) -> np.ndarray:
    """prepare_array, raising ValueError where it would return None"""
    stored = prepare_array(array, layout)
    if stored is None:
        raise ValueError(
            'Vertex arrays must have at least one row, finite longitudes and '
            'latitudes, and no NaN Z or M values'
        )
    return stored


def coords_from_array(array: np.ndarray, layout: str) -> Tuple[Coordinate, ...]:
    """The rows as Coordinates"""
    rows = array.tolist()
    if layout == 'xy':
        return tuple(Coordinate(x, y) for x, y in rows)
    if layout == 'xyz':
        return tuple(Coordinate(x, y, z) for x, y, z in rows)
    if layout == 'xym':
        return tuple(Coordinate(x, y, m=m) for x, y, m in rows)
    _layout(layout)
    return tuple(Coordinate(x, y, z, m) for x, y, z, m in rows)


def value_rows(array: np.ndarray, layout: str) -> List[_VALUE_ROW]:
    """
    The rows as (longitude, latitude, z, m) tuples, None where a column is
    absent: the values a Coordinate built from each row hashes
    """
    rows = array.tolist()
    if layout == 'xy':
        return [(x, y, None, None) for x, y in rows]
    if layout == 'xyz':
        return [(x, y, z, None) for x, y, z in rows]
    if layout == 'xym':
        return [(x, y, None, m) for x, y, m in rows]
    _layout(layout)
    return [cast(_VALUE_ROW, tuple(row)) for row in rows]


def ring_is_counter_clockwise(array: np.ndarray) -> bool:
    """
    geometry.is_counter_clockwise for the ring of Coordinates the rows hold,
    decided identically: each term is the same IEEE operations on the same
    floats, over the same edges (including the one from the last row back to
    the first, with ensure_edge_bounds' adjustment), and the terms are added
    by the built-in sum in the same order
    """
    if len(array) < _NUMPY_ORIENTATION_ROWS:
        # numpy's fixed cost per call outweighs its speed on few rows
        lons, lats = array[:, :2].T.tolist()
        next_lons, next_lats = lons[1:] + lons[:1], lats[1:] + lats[:1]
        # No edge can span more than 180 degrees unless the ring does (a
        # rounded difference never exceeds the rounded range)
        if max(lons) - min(lons) > 180:
            next_lons = [
                (lon_b - 360 if lon_a < 0 else lon_b + 360) if abs(lon_a - lon_b) > 180 else lon_b
                for lon_a, lon_b in zip(lons, next_lons)
            ]
        return sum(
            (lon_b - lon_a) * (lat_b + lat_a)
            for lon_a, lon_b, lat_a, lat_b in zip(lons, next_lons, lats, next_lats)
        ) <= 0

    starts_lon, starts_lat = array[:, 0], array[:, 1]
    ends_lon, ends_lat = np.roll(starts_lon, -1), np.roll(starts_lat, -1)
    crosses = np.abs(starts_lon - ends_lon) > 180
    ends_lon = np.where(
        crosses, np.where(starts_lon < 0, ends_lon - 360, ends_lon + 360), ends_lon
    )
    return sum(((ends_lon - starts_lon) * (ends_lat + starts_lat)).tolist()) <= 0


def lon_lat_lists(array: np.ndarray) -> Tuple[List[float], List[float]]:
    """The longitude and latitude columns as lists of Python floats"""
    return array[:, 0].tolist(), array[:, 1].tolist()


def position_view(array: np.ndarray, layout: str) -> np.ndarray:
    """
    The position columns (longitude, latitude, and Z when present; never M),
    without copying. Views of a read-only array are read-only.
    """
    if layout in ('xy', 'xyz'):
        return array
    if layout == 'xym':
        return array[:, :2]
    _layout(layout)
    return array[:, :3]


class ArrayCoordinates:  # pylint: disable=too-few-public-methods
    """
    The coordinate attribute of an array-backed shape. A non-data descriptor:
    once the tuple has been built and stored in the instance's __dict__ (or
    whenever the shape was created with Coordinates, or unpickled), the
    __dict__ entry is found first and this is never reached.
    """

    name: str

    def __set_name__(self, owner: type, name: str):
        self.name = name

    @overload
    def __get__(self, instance: None, owner: Optional[type] = None) -> 'ArrayCoordinates':
        ...  # pragma: no cover

    @overload
    def __get__(self, instance: object, owner: Optional[type] = None) -> Tuple[Coordinate, ...]:
        ...  # pragma: no cover

    def __get__(self, instance, owner=None):
        if instance is None:
            return self

        state = instance.__dict__
        if '_coords' not in state:
            raise AttributeError(
                f'{type(instance).__name__!r} object has no attribute {self.name!r}'
            )

        built = coords_from_array(state['_coords'], state['_coords_layout'])
        # setdefault keeps one tuple if two threads build at once
        return state.setdefault(self.name, built)


class ArrayStorageMixin(BaseShape):
    """
    Pickling and assignment for a shape whose coordinate attribute (named by
    _coordinate_attr) may be backed by an array. Pickles are written exactly
    as for a shape created with Coordinates.
    """

    _coordinate_attr: str

    def __getstate__(self):
        state = super().__getstate__()
        if '_coords' not in state:
            return state

        # Put the coordinates where the array was, so the state's key order
        # matches a shape created with Coordinates in the same read state
        out = {}
        for key, value in state.items():
            if key == '_coords':
                coords = state.get(self._coordinate_attr)
                if coords is None:
                    coords = coords_from_array(value, state['_coords_layout'])
                out[self._coordinate_attr] = coords
            elif key not in ('_coords_layout', self._coordinate_attr):
                out[key] = value
        return out

    def _before_assign(self, names: Iterable[str]) -> None:
        if self._coordinate_attr in names:
            # The assigned value replaces the array as the coordinates
            self.__dict__.pop('_coords', None)
            self.__dict__.pop('_coords_layout', None)
        super()._before_assign(names)

    def _stored_array(self) -> Optional[Tuple[np.ndarray, str]]:
        """The stored array and its layout, or None for a shape without one"""
        array = self.__dict__.get('_coords')
        if array is None:
            return None
        return array, self.__dict__['_coords_layout']

    @classmethod
    def _new_with_array(
        cls: Type[_SHAPE], stored: np.ndarray, layout: str, **init_kwargs: Any
    ) -> _SHAPE:
        """
        A new instance holding the array, initialised through BaseShape's
        constructor chain with init_kwargs (but not cls.__init__). The array
        must come from prepare_array (or read_geometry) with this layout, or
        be another shape's stored array; it is not checked again.
        """
        shape = cls.__new__(cls)
        super(ArrayStorageMixin, shape).__init__(**init_kwargs)  # type: ignore[misc]
        shape.__dict__['_coords'] = stored
        shape.__dict__['_coords_layout'] = layout
        return shape

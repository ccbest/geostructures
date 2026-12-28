"""
The point store: the coordinates of a collection's points held as arrays, one
value per point in each, matched by position.
"""

__all__ = ['PointStore']

from typing import Any, Dict, Optional, Tuple, Type, Union

import numpy as np

from geostructures._base import BaseShape
from geostructures._vertex_storage import checked_array, layout_of
from geostructures.coordinates import Coordinate
from geostructures.structures import GeoPoint
from geostructures.time import GEOTIME_TYPE
from geostructures.utils.conditional_imports import import_optional


def _read_only(array: np.ndarray) -> np.ndarray:
    """A read-only view of array: the same memory, and the caller's array left as it was"""
    view = array.view()
    view.flags.writeable = False
    return view


def _joined(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Two arrays as one, read-only: not only a store's view of it, so no view can be made writable"""
    out = np.concatenate([first, second])
    out.flags.writeable = False
    return out


class PointStore:
    """
    The longitude and latitude of each point, and its Z and M where the points
    have them, as float64 arrays matched by position: point i is element i of
    each. Each array is held as a read-only view of the array given, so a view
    of a source column stays one; a store without Z or M holds nothing for them.

    The arrays are expected to be already checked and stored as Coordinate
    stores them (see stored_coordinates in _shapely_io); from_arrays makes a
    store from an array that may not be.

    A collection of points alone (LazyPoints) reads the arrays. In one that
    also holds other shapes this is one more of its stores (see
    _stored_shapes), and answers what each of those does: bounds, envelopes,
    geometries, ragged and shape.

    Args:
        longitudes:
            The longitude of each point

        latitudes:
            The latitude of each point

        z: (Optional)
            The Z value of each point, if the points have Z

        m: (Optional)
            The M value of each point, if the points have M
    """

    __slots__ = ('_lons', '_lats', '_z', '_m')

    # The class of the shapes held
    shape_type: Type[BaseShape] = GeoPoint

    def __init__(
        self,
        longitudes: np.ndarray,
        latitudes: np.ndarray,
        z: Optional[np.ndarray] = None,
        m: Optional[np.ndarray] = None,
    ):
        n = len(longitudes)
        if any(x is not None and len(x) != n for x in (latitudes, z, m)):
            raise ValueError('Every array of a point store must have one value per point')
        self._lons = _read_only(longitudes)
        self._lats = _read_only(latitudes)
        self._z = None if z is None else _read_only(z)
        self._m = None if m is None else _read_only(m)

    def __len__(self) -> int:
        return len(self._lons)

    def __setstate__(self, state: Tuple[None, Dict[str, Optional[np.ndarray]]]) -> None:
        # Read-only once more (numpy does not pickle that)
        for name, array in state[1].items():
            if array is not None:
                array.flags.writeable = False
            setattr(self, name, array)

    @property
    def has_m(self) -> bool:
        """Whether the points have M values"""
        return self._m is not None

    @property
    def has_z(self) -> bool:
        """Whether the points have Z values"""
        return self._z is not None

    @property
    def latitudes(self) -> np.ndarray:
        """The latitude of each point (read-only)"""
        return self._lats

    @property
    def layout(self) -> str:
        """The values of each point: 'xy', 'xyz', 'xym' or 'xyzm'"""
        return layout_of(self.has_z, self.has_m)

    @property
    def longitudes(self) -> np.ndarray:
        """The longitude of each point (read-only)"""
        return self._lons

    @property
    def m(self) -> Optional[np.ndarray]:
        """The M value of each point (read-only), or None where the points have none"""
        return self._m

    @property
    def z(self) -> Optional[np.ndarray]:
        """The Z value of each point (read-only), or None where the points have none"""
        return self._z

    def bounds(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The bounds of each point, or of the points at positions, as an (n, 4)
        array equal to each GeoPoint.bounds: its own longitude and latitude
        """
        lons, lats = self._lons, self._lats
        if positions is not None:
            lons, lats = lons[positions], lats[positions]
        return np.column_stack([lons, lats, lons, lats])

    def concat(self, other: 'PointStore') -> 'PointStore':
        """
        This store's points followed by other's. Both must have Z, or neither,
        and the same for M.
        """
        if (self.has_z, self.has_m) != (other.has_z, other.has_m):
            raise ValueError('Only point stores with the same Z and M can be joined')
        return PointStore(
            _joined(self._lons, other._lons),
            _joined(self._lats, other._lats),
            None if self._z is None else _joined(self._z, other._z),  # type: ignore[arg-type]
            None if self._m is None else _joined(self._m, other._m),  # type: ignore[arg-type]
        )

    def coordinate(self, i: int) -> Coordinate:
        """The Coordinate of point i, with its Z and M where the points have them"""
        z, m = self._z, self._m
        return Coordinate(
            float(self._lons[i]),
            float(self._lats[i]),
            None if z is None else float(z[i]),
            None if m is None else float(m[i]),
        )

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The envelope of each point, or of the points at positions, equal to
        each one's shape_envelope(point, pad=False): its bounds
        """
        return self.bounds(positions)

    @classmethod
    def from_arrays(cls, coords: Any, layout: str = 'xy') -> 'PointStore':
        """
        A store of the points in an (n, d) array that has not been checked,
        one row each, copied. Longitudes and latitudes out of range are
        wrapped as Coordinate wraps them.

        Args:
            coords:
                Every point's values, the columns in the layout's order

            layout:
                'xy', 'xyz', 'xym' or 'xyzm'

        Raises:
            ValueError: for a longitude or latitude that is not finite, or a
                NaN Z or M, which the point could not be held exactly with
        """
        # (A view, since checked_array marks the array it is given read-only)
        held = np.asarray(coords, dtype=np.float64).view()
        columns = (checked_array(held, layout) if len(held) else held).T.copy()
        columns.flags.writeable = False
        return cls(*columns[:2], **dict(zip(layout[2:], columns[2:])))

    def geometries(self) -> np.ndarray:
        """Every point as a Shapely Point, each its GeoPoint.to_shapely() (which has no M)"""
        shapely = import_optional('shapely')
        return shapely.points(self._lons, self._lats, self._z)

    def ragged(self) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        """The points' positions (never M), as ragged arrays have them: with no offsets"""
        return np.column_stack([x for x in (self._lons, self._lats, self._z) if x is not None]), ()

    def shape(
        self, i: int, dt: Optional[GEOTIME_TYPE] = None, properties: Optional[Dict] = None
    ) -> GeoPoint:
        """Point i as a GeoPoint"""
        return GeoPoint(self.coordinate(i), dt=dt, properties=properties)

    def take(self, idx: Union[np.ndarray, slice]) -> 'PointStore':
        """
        The points idx selects (positions, which may repeat or be negative, or
        a slice, whose points are a view of these), from every array
        """
        taken = [None if x is None else x[idx] for x in (self._lons, self._lats, self._z, self._m)]
        for array in taken:
            if array is not None:
                # Not only the store's views of them, so no view can be made writable
                array.flags.writeable = False
        return PointStore(*taken)  # type: ignore[arg-type]

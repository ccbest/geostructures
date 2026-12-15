"""
The point store: the coordinates of a collection's points held as arrays, one
value per point in each, matched by position.
"""

__all__ = ['PointStore']

from typing import Optional

import numpy as np

from geostructures.coordinates import Coordinate


def _read_only(array: np.ndarray) -> np.ndarray:
    """A read-only view of array: the same memory, and the caller's array left as it was"""
    view = array.view()
    view.flags.writeable = False
    return view


class PointStore:
    """
    The longitude and latitude of each point, and its Z and M where the points
    have them, as float64 arrays matched by position: point i is element i of
    each. Each array is held as a read-only view of the array given, so a view
    of a source column stays one; a store without Z or M holds nothing for them.

    The arrays are expected to be already checked and stored as Coordinate
    stores them (see stored_coordinates in _shapely_io).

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

    def concat(self, other: 'PointStore') -> 'PointStore':
        """
        This store's points followed by other's. Both must have Z, or neither,
        and the same for M.
        """
        if (self.has_z, self.has_m) != (other.has_z, other.has_m):
            raise ValueError('Only point stores with the same Z and M can be joined')
        return PointStore(
            np.concatenate([self._lons, other._lons]),
            np.concatenate([self._lats, other._lats]),
            None if self._z is None else np.concatenate([self._z, other._z]),  # type: ignore[list-item]
            None if self._m is None else np.concatenate([self._m, other._m]),  # type: ignore[list-item]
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

    def take(self, idx: np.ndarray) -> 'PointStore':
        """The points idx selects (positions, which may repeat or be negative), from every array"""
        z, m = self._z, self._m
        return PointStore(
            self._lons[idx],
            self._lats[idx],
            None if z is None else z[idx],
            None if m is None else m[idx],
        )

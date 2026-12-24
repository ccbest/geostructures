"""
The object store: the shapes of a collection that arrays cannot hold exactly,
kept as they are beside those that are held as arrays.
"""

__all__ = ['ObjectStore']

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from geostructures._base import BaseShape
from geostructures._shapely_io import shapes_to_shapely
from geostructures.structures import GeoPoint
from geostructures.time import GEOTIME_TYPE


class ObjectStore:
    """
    Shapes of any type, held as themselves: those with a NaN Z or M, of a
    user's own subclass, or that otherwise no array gives back as they are.
    The shape given for a row is always the one held, and every answer is the
    shape's own, asked each time.

    Args:
        shapes:
            The shapes
    """

    __slots__ = ('_shapes',)

    # Their bounds may, so are not to be kept once it changes
    bounds_follow_algorithm = True
    # (The shapes have one each, if any)
    layout = ''

    def __init__(self, shapes: Sequence[BaseShape]):
        self._shapes = tuple(shapes)

    def __len__(self) -> int:
        return len(self._shapes)

    def __reduce__(self):
        return ObjectStore, (self._shapes,)

    @property
    def has_m(self) -> np.ndarray:
        """Whether each shape has M values"""
        return np.array([x.has_m for x in self._shapes], dtype=bool)

    def _at(self, positions: Optional[np.ndarray]) -> Sequence[BaseShape]:
        """The shapes at positions, or every one"""
        return self._shapes if positions is None else [self._shapes[i] for i in positions.tolist()]

    def bounds(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """The bounds of each shape, or of those at positions, in an (n, 4) array"""
        return np.array([x.bounds for x in self._at(positions)], dtype=np.float64).reshape(-1, 4)

    def concat(self, other: 'ObjectStore') -> 'ObjectStore':
        """This store's shapes followed by other's"""
        return ObjectStore(self._shapes + other._shapes)

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """The shape_envelope(shape, pad=False) of each shape, or of those at positions, in an (n, 4) array"""
        from geostructures._columnar import shape_envelope  # which imports the stores

        return np.array(
            [shape_envelope(x, pad=False) for x in self._at(positions)], dtype=np.float64
        ).reshape(-1, 4)

    def geometries(self) -> np.ndarray:
        """Each shape's to_shapely()"""
        return shapes_to_shapely(self._shapes)

    def point_columns(self, positions: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Whether each shape (or each at positions) is a GeoPoint, and their longitudes and latitudes, or NaN"""
        shapes = self._at(positions)
        # (Not of a subclass, which may have its own idea of what it is within)
        is_point = np.array([type(x) is GeoPoint for x in shapes], dtype=bool)  # pylint: disable=unidiomatic-typecheck
        coords = np.full((len(shapes), 2), np.nan)
        for i in np.flatnonzero(is_point).tolist():
            coords[i] = shapes[i].coordinate.to_float()[:2]  # type: ignore[attr-defined]
        return is_point, coords[:, 0], coords[:, 1]

    def shape(
        self, i: int, dt: Optional[GEOTIME_TYPE] = None, properties: Optional[Dict] = None
    ) -> BaseShape:
        """Shape i itself, with the time and properties it has"""
        return self._shapes[i]

    def take(self, idx: np.ndarray) -> 'ObjectStore':
        """The shapes idx selects (positions, which may repeat or be negative)"""
        return ObjectStore(self._at(np.asarray(idx)))

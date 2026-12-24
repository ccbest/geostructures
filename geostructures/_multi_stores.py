"""
The multi-shape stores: the parts of a collection's multi-shapes held as one
coordinate array, as the line and polygon stores hold lines and polygons, with
one more array of offsets marking which parts are each multi-shape's (the
layout ragged arrays and GeoArrow use). Multipolygons with parts of other types
have those in stores of their own instead.
"""

__all__ = ['MixedMultiPolygonStore', 'MultiLineStore', 'MultiPointStore', 'MultiPolygonStore']

from typing import Any, Dict, Optional, Tuple, Type, TypeVar, Union

import numpy as np

from geostructures._line_store import _FEW, LineStore, _joined_bounds, _rows_of
from geostructures._point_store import _read_only
from geostructures._polygon_store import PolygonStore
from geostructures._shape_table import ShapeTable, polygon_geometries
from geostructures._shapely_io import _shapely
from geostructures._vertex_storage import coords_from_array
from geostructures.multistructures import MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon
from geostructures.structures import GeoLineString, GeoPoint
from geostructures.time import GEOTIME_TYPE

_MULTI = TypeVar('_MULTI', bound='_MultiStore')


class MultiPointStore(LineStore):
    """
    The points of every multipoint, held as a LineStore holds the vertices of
    lines: multipoint i is rows offsets[i] to offsets[i + 1] of coords, one
    for each point. Only what is made of them differs.
    """

    __slots__ = ()

    shape_type = MultiGeoPoint
    _geometry_type = 'MULTIPOINT'

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The envelope of each multipoint, or of those at positions, equal to
        each one's shape_envelope(multipoint, pad=False): its bounds, since no
        edge joins its points across the antimeridian
        """
        return self.bounds(positions)

    def shape(  # type: ignore[override]
        self, i: int, dt: Optional[GEOTIME_TYPE] = None, properties: Optional[Dict] = None
    ) -> MultiGeoPoint:
        """Multipoint i as a MultiGeoPoint"""
        rows = self._coords[self._offsets[i]:self._offsets[i + 1]]
        return MultiGeoPoint(
            [GeoPoint(x) for x in coords_from_array(rows, self._layout)], dt=dt, properties=properties
        )


def _unpickled(cls: Type[_MULTI], parts: Any, offsets: np.ndarray) -> _MULTI:
    """A store made again from its pickled parts and offsets, which nothing else holds"""
    offsets.flags.writeable = False
    return cls._of(parts, offsets)  # pylint: disable=protected-access


class _MultiStore:
    """
    The parts of every multi-shape, in a store of their own (a LineStore or a
    PolygonStore), and the offsets marking which are each multi-shape's: the
    parts of multi-shape i are offsets[i] to offsets[i + 1]. Every multi-shape
    has the same layout; those with and without Z (or M) go in stores of their
    own.

    The arrays are held as read-only views of those given, and are expected
    to be already checked and put right; from_arrays makes a store from arrays
    that may not be.

    Args:
        coords:
            The vertices of every part, one part after another, the columns
            in the layout's order

        offsets:
            The offsets of the store of the parts, then one more int64 than
            there are multi-shapes, from 0 to the number of parts

        layout:
            'xy', 'xyz', 'xym' or 'xyzm'
    """

    __slots__ = ('_parts', '_offsets', '_envelopes')

    # The class of the shapes held, that of the store of their parts, and the
    # name of their shapely.GeometryType
    # pylint: disable=declare-non-slot
    shape_type: Type[Union[MultiGeoLineString, MultiGeoPolygon]]
    _part_store: Any
    _geometry_type: str

    _parts: Any
    _offsets: np.ndarray
    _envelopes: Optional[np.ndarray]

    def __init__(self, coords: np.ndarray, *offsets: np.ndarray, layout: str = 'xy'):
        self._set(self._part_store(coords, *offsets[:-1], layout=layout), offsets[-1])

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def __reduce__(self):
        # As LineStore's
        return _unpickled, (type(self), self._parts, self._offsets)

    @property
    def coords(self) -> np.ndarray:
        """The vertices of every part, one part after another (read-only)"""
        return self._parts.coords

    @property
    def has_m(self) -> bool:
        """Whether the multi-shapes have M values"""
        return self._parts.has_m

    @property
    def layout(self) -> str:
        """The columns of coords: 'xy', 'xyz', 'xym' or 'xyzm'"""
        return self._parts.layout

    @property
    def levels(self) -> Tuple[np.ndarray, ...]:
        """Every array of offsets, innermost first (read-only)"""
        return (*self._parts.levels, self._offsets)

    @property
    def offsets(self) -> np.ndarray:
        """Each multi-shape's first part, and the last one's end (read-only)"""
        return self._offsets

    def _lines(self) -> Tuple[LineStore, np.ndarray]:
        """Every line (or ring) of the parts, and the offsets marking which are each multi-shape's"""
        return self._parts, self._offsets

    @classmethod
    def _of(cls: Type[_MULTI], parts: Any, offsets: np.ndarray) -> _MULTI:
        """A store of the parts another store holds"""
        new = cls.__new__(cls)
        new._set(parts, offsets)
        return new

    def _part(self, i: int) -> Any:
        """Part i, whose vertices are slices of this store's memory"""
        return self._parts.shape(i)

    def _set(self, parts: Any, offsets: np.ndarray) -> None:
        self._parts, self._offsets, self._envelopes = parts, _read_only(offsets), None

    def bounds(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The bounds of each multi-shape, or of those at positions, as an (n, 4)
        array equal to each one's bounds: those of its parts together, which
        are kept once worked out (see LineStore.bounds)
        """
        if positions is not None and len(positions) * _FEW < len(self):
            return self.take(positions).bounds()
        bounds = _joined_bounds(self._parts.bounds(), self._offsets)
        return bounds if positions is None else bounds[positions]

    def concat(self: _MULTI, other: _MULTI) -> _MULTI:
        """This store's multi-shapes followed by other's. Both must have the same layout."""
        return self._of(
            self._parts.concat(other._parts),
            np.concatenate([self._offsets, other._offsets[1:] + len(self._parts)]),
        )

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The envelope of each multi-shape, or of those at positions, as an
        (n, 4) array equal to each one's shape_envelope(shape, pad=False):
        that of its parts together, with every longitude where one crosses the
        antimeridian. Every one's are kept once worked out; no geodesic
        algorithm changes them.
        """
        if self._envelopes is None:
            if positions is not None and len(positions) * _FEW < len(self):
                return self.take(positions).envelopes()
            lines, offsets = self._lines()
            self._envelopes = _read_only(lines.joined_envelopes(offsets))
        return self._envelopes if positions is None else self._envelopes[positions]

    @classmethod
    def from_arrays(cls: Type[_MULTI], coords: Any, *offsets: Any, layout: str = 'xy') -> _MULTI:
        """
        A store of the multi-shapes held in arrays that have not been checked.
        Their parts are put right as the from_arrays of the store of those
        does, in a copy; otherwise a C-contiguous float64 array is kept, not
        copied. The arrays given are not changed.

        Args:
            coords, layout:
                As for this class

            offsets:
                As for this class, of any integer type. Each may start after 0
                or end before the last of what it marks; only what the
                multi-shapes cover is held

        Raises:
            ValueError: for offsets that are not in increasing order within
                what they count (a multi-shape must have a part), or parts
                their store does not take
        """
        *inner, part_offsets, outer = map(np.asarray, offsets)
        if outer.ndim != 1 or outer.dtype.kind not in 'iu' or len(outer) == 0 or part_offsets.ndim != 1:
            raise ValueError('Offsets must be one-dimensional arrays of integers, one more than what they mark')
        outer = outer.astype(np.int64, copy=False)
        first, last = int(outer[0]), int(outer[-1])
        if first < 0 or last >= len(part_offsets) or not (outer[1:] > outer[:-1]).all():
            raise ValueError('Offsets must increase, giving every multi-shape a part, and stay within the parts')
        parts = cls._part_store.from_arrays(coords, *inner, part_offsets[first:last + 1], layout=layout)
        return cls._of(parts, outer - first if first else outer)

    def geometries(self) -> np.ndarray:
        """Every multi-shape as a Shapely geometry, each its to_shapely() (which has no M)"""
        shapely = _shapely()
        coords, offsets = self.ragged()
        # As for polygons, Shapely takes no positions from among M values
        return shapely.from_ragged_array(
            shapely.GeometryType[self._geometry_type], np.ascontiguousarray(coords), offsets
        )

    def ragged(self) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        """
        The parts' positions (never M) and every array of offsets, innermost
        first, as ragged arrays have them (see the ragged of their store)
        """
        coords, offsets = self._parts.ragged()
        return coords, (*offsets, self._offsets)

    def shape(
        self, i: int, dt: Optional[GEOTIME_TYPE] = None, properties: Optional[Dict] = None
    ) -> Union[MultiGeoLineString, MultiGeoPolygon]:
        """Multi-shape i, whose parts' vertices are slices of this store's memory"""
        parts = [self._part(k) for k in range(int(self._offsets[i]), int(self._offsets[i + 1]))]
        return self.shape_type(parts, dt=dt, properties=properties)

    def take(self: _MULTI, idx: np.ndarray) -> _MULTI:
        """
        The multi-shapes idx selects (positions, which may repeat or be
        negative), in a store holding a copy of their parts alone
        """
        parts, offsets = _rows_of(self._offsets, np.arange(len(self))[idx])
        # As LineStore.take
        offsets.flags.writeable = False
        return self._of(self._parts.take(parts), offsets)


class MultiLineStore(_MultiStore):
    """
    Multilinestrings (see _MultiStore for what is held), with two arrays of
    offsets: where each line starts in coords, and which line each
    multilinestring starts with.
    """

    __slots__ = ()

    shape_type = MultiGeoLineString
    _part_store = LineStore
    _geometry_type = 'MULTILINESTRING'

    def _part(self, i: int) -> GeoLineString:
        lines = self._parts
        # Not checked again, as the store has
        return GeoLineString._new_with_array(  # pylint: disable=protected-access
            lines.coords[lines.offsets[i]:lines.offsets[i + 1]], lines.layout
        )


class MultiPolygonStore(_MultiStore):
    """
    Multipolygons whose parts are all GeoPolygons (see _MultiStore for what is
    held), with three arrays of offsets: where each ring starts in coords,
    which ring each polygon starts with, and which polygon each multipolygon
    starts with. Rings are held, and put right, as PolygonStore does.
    """

    __slots__ = ()

    shape_type = MultiGeoPolygon
    _part_store = PolygonStore
    _geometry_type = 'MULTIPOLYGON'

    def _lines(self) -> Tuple[LineStore, np.ndarray]:
        polygons = self._parts
        return polygons.rings, polygons.offsets[self._offsets]


class MixedMultiPolygonStore:
    """
    Multipolygons with any part that a MultiPolygonStore cannot hold: a box or
    curved shape, or a polygon with a hole that is one, or of another layout
    than the rest. The parts are in stores of their own, as holes are (see
    ShapeTable).

    Args:
        parts:
            The parts of each multipolygon, which has at least one
    """

    __slots__ = ('_parts',)

    # The class of the shapes held. (Their parts have layouts of their own)
    shape_type = MultiGeoPolygon
    layout = ''

    def __init__(self, parts: ShapeTable):
        self._parts = parts

    def __len__(self) -> int:
        return len(self._parts)

    def __reduce__(self):
        return MixedMultiPolygonStore, (self._parts,)

    @property
    def bounds_follow_algorithm(self) -> bool:
        """Whether the bounds of any may depend on the geodesic algorithm"""
        return self._parts.shapes.bounds_follow_algorithm

    @property
    def has_m(self) -> np.ndarray:
        """Whether each multipolygon has M values: any of its parts does"""
        with_m = np.concatenate([[0], np.cumsum(self._parts.shapes.has_m())])[self._parts.offsets]
        return with_m[1:] > with_m[:-1]

    @property
    def parts(self) -> ShapeTable:
        """The parts of each multipolygon"""
        return self._parts

    def bounds(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """As _MultiStore.bounds. (Those of the parts are kept, where that saves work, by their stores)"""
        return self._parts.bounds(positions)

    def concat(self, other: 'MixedMultiPolygonStore') -> 'MixedMultiPolygonStore':
        """This store's multipolygons followed by other's"""
        return MixedMultiPolygonStore(self._parts.concat(other._parts))

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """As _MultiStore.envelopes: those of the parts together, with their holes"""
        return self._parts.envelopes(positions)

    def geometries(self) -> np.ndarray:
        """Every multipolygon as a Shapely MultiPolygon, each its to_shapely()"""
        coords, (rings, polygons, offsets) = self.ragged()
        parts = polygon_geometries(coords, (rings, polygons))
        return _shapely().multipolygons(parts, indices=np.repeat(np.arange(len(self)), np.diff(offsets)))

    def ragged(self) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        """As _MultiStore.ragged. Boxes and curved shapes are drawn, anew for each call"""
        coords, offsets = self._parts.shapes.ragged()
        return coords, (*offsets, self._parts.offsets)

    def shape(
        self, i: int, dt: Optional[GEOTIME_TYPE] = None, properties: Optional[Dict] = None
    ) -> MultiGeoPolygon:
        """Multipolygon i, made of its parts, each made first"""
        return MultiGeoPolygon(self._parts.of_row(i), dt=dt, properties=properties)

    def take(self, idx: np.ndarray) -> 'MixedMultiPolygonStore':
        """
        The multipolygons idx selects (positions, which may repeat or be
        negative), in a store holding a copy of their parts alone
        """
        return MixedMultiPolygonStore(self._parts.take(np.arange(len(self))[idx]))

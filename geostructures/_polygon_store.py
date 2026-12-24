"""
The polygon store: the rings of a collection's polygons held as one
coordinate array, with offsets marking where each ring starts and which rings
are each polygon's (the layout ragged arrays and GeoArrow use), and each
polygon's bounds and envelope worked out from it in array steps.
"""

__all__ = ['PolygonStore']

import sys
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np

from geostructures._line_store import _FEW, LineStore, _rows_of
from geostructures._point_store import _read_only
from geostructures._shape_table import ShapeTable, joined_holes, polygon_geometries, taken_holes
from geostructures._shapely_io import _shapely
from geostructures._vertex_storage import position_view, ring_is_counter_clockwise
from geostructures.structures import GeoPolygon
from geostructures.time import GEOTIME_TYPE

# Rings are oriented this many vertices at a time (or a ring at a time, if
# longer), so the arrays worked with stay small
_BLOCK = 1 << 17


def _blocks(offsets: np.ndarray) -> Iterator[Tuple[int, int]]:
    """The rings from each first up to each last that make up about _BLOCK vertices, in order"""
    first, n = 0, len(offsets) - 1
    while first < n:
        last = int(np.searchsorted(offsets, offsets[first] + _BLOCK, side='right')) - 1
        last = max(last, first + 1)
        yield first, last
        first = last


def _clockwise(coords: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """
    The positions of the closed rings that ring_is_counter_clockwise says are
    not, decided as it decides them. Its terms are added here in another order,
    so a ring whose sum is within rounding of zero is given to it.
    """
    found = []
    for first, last in _blocks(offsets):
        start = offsets[first]
        starts = offsets[first:last] - start
        block = coords[start:offsets[last]]
        lons, lats = block[:, 0], block[:, 1]
        steps = lons[1:] - lons[:-1]
        crossing = np.flatnonzero(np.abs(steps) > 180)
        if len(crossing):
            # As ensure_edge_bounds has an edge that crosses the antimeridian
            west = lons[crossing]
            steps[crossing] = lons[crossing + 1] + np.where(west < 0, -360., 360.) - west
        terms = np.empty(len(block))
        np.multiply(steps, lats[1:] + lats[:-1], out=terms[:-1])
        # From a ring's last vertex to the next ring's first is no edge. (The
        # one back to its own first adds nothing, as the ring is closed)
        terms[starts[1:] - 1] = terms[-1] = 0.
        sums = np.add.reduceat(terms, starts)
        # More than any order of adding them can be out by
        margins = (
            np.add.reduceat(np.abs(terms, out=terms), starts)
            * np.diff(offsets[first:last + 1]) * (4 * sys.float_info.epsilon)
        )
        clockwise = sums > 0
        for i in np.flatnonzero(np.abs(sums) <= margins).tolist():
            clockwise[i] = not ring_is_counter_clockwise(
                coords[offsets[first + i]:offsets[first + i + 1]]
            )
        found.append(np.flatnonzero(clockwise) + first)
    return np.concatenate(found) if found else np.empty(0, dtype=np.intp)


def _closed(coords: np.ndarray, offsets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    The rings and their offsets with the first vertex of each open ring
    repeated at its end, as GeoPolygon closes them; also of a ring of three
    vertices, as Shapely makes one, since it takes none of fewer than four.
    The arrays given where there is no such ring.
    """
    starts, ends = offsets[:-1], offsets[1:]
    open_rings = (ends - starts == 3) | (
        coords.take(starts, axis=0) != coords.take(ends - 1, axis=0)
    ).any(axis=1)
    if not open_rings.any():
        return coords, offsets
    coords = np.insert(coords, ends[open_rings], coords[starts[open_rings]], axis=0)
    offsets = offsets.copy()
    offsets[1:] += np.cumsum(open_rings)
    coords.flags.writeable = offsets.flags.writeable = False
    return coords, offsets


def _with_reversed(coords: np.ndarray, offsets: np.ndarray, rings: np.ndarray) -> np.ndarray:
    """coords with the vertices of the rings at these positions in reverse, in a copy; coords where there are none"""
    if len(rings) == 0:
        return coords
    rows, _ = _rows_of(offsets, rings)
    starts, ends = offsets[rings], offsets[rings + 1]
    order = np.arange(len(coords))
    order[rows] = np.repeat(starts + ends - 1, ends - starts) - rows
    # (take is quicker than indexing for rows of so few columns)
    out = coords.take(order, axis=0)
    out.flags.writeable = False
    return out


def _unpickled(
    coords: np.ndarray, ring_offsets: np.ndarray, offsets: np.ndarray, layout: str, holes: Optional[ShapeTable] = None
) -> 'PolygonStore':
    """A store made again from its pickled arrays, which nothing else holds"""
    coords.flags.writeable = ring_offsets.flags.writeable = offsets.flags.writeable = False
    return PolygonStore(coords, ring_offsets, offsets, layout, holes)


class PolygonStore:
    """
    The rings of every polygon, as one (n, d) float64 array, the offsets
    marking where each ring starts and ends in it, and the offsets marking
    which rings are each polygon's: polygon i has rings offsets[i] to
    offsets[i + 1], its outline and then its holes. Every polygon has the same
    layout; polygons with and without Z (or M) go in stores of their own.

    Rings are held as GeoPolygon holds them: closed, and counter-clockwise,
    holes included. Shapely and ragged arrays have holes clockwise, so those
    are reversed on the way in (from_arrays) and out (ragged, geometries).

    Holes that cannot be rings here (a circle, say, or one of another layout)
    are in a table of their own, and come after a polygon's rings.

    The arrays are held as read-only views of those given, and are expected
    to be already checked and put right; from_arrays makes a store from arrays
    that may not be.

    Args:
        coords:
            Every ring's vertices, one ring after another, the columns in
            the layout's order

        ring_offsets:
            One more int64 than there are rings, from 0 to len(coords)

        offsets:
            One more int64 than there are polygons, from 0 to the number of
            rings

        layout:
            'xy', 'xyz', 'xym' or 'xyzm'

        holes: (Optional)
            Each polygon's holes that are not among its rings; None where no
            polygon has any
    """

    __slots__ = ('_rings', '_offsets', '_envelopes', '_table')

    # The class of the shapes held
    shape_type = GeoPolygon

    def __init__(
        self,
        coords: np.ndarray,
        ring_offsets: np.ndarray,
        offsets: np.ndarray,
        layout: str = 'xy',
        holes: Optional[ShapeTable] = None,
    ):
        # Every ring, outlines and holes alike, as a line: a ring's bounds,
        # and whether it crosses the antimeridian, are a line's
        self._rings = LineStore(coords, ring_offsets, layout)
        self._offsets = _read_only(offsets)
        self._envelopes: Optional[np.ndarray] = None
        self._table = holes

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def __reduce__(self):
        # As LineStore's
        arrays = self.coords, self.ring_offsets, self._offsets, self.layout
        return _unpickled, arrays if self._table is None else (*arrays, self._table)

    @property
    def coords(self) -> np.ndarray:
        """Every ring's vertices, one ring after another (read-only)"""
        return self._rings.coords

    @property
    def has_m(self) -> bool:
        """Whether the polygons have M values"""
        return self._rings.has_m

    @property
    def holes(self) -> Optional[ShapeTable]:
        """Each polygon's holes that are not among its rings; None where no polygon has any"""
        return self._table

    @property
    def layout(self) -> str:
        """The columns of coords: 'xy', 'xyz', 'xym' or 'xyzm'"""
        return self._rings.layout

    @property
    def levels(self) -> Tuple[np.ndarray, ...]:
        """Every array of offsets, innermost first (read-only)"""
        return self.ring_offsets, self._offsets

    @property
    def offsets(self) -> np.ndarray:
        """Each polygon's first ring, and the last one's end (read-only)"""
        return self._offsets

    @property
    def ring_offsets(self) -> np.ndarray:
        """Where each ring starts in coords, and the last one's end (read-only)"""
        return self._rings.offsets

    @property
    def rings(self) -> LineStore:
        """Every ring, one polygon's after another's, as a line"""
        return self._rings

    @property
    def _has_holes(self) -> bool:
        """Whether any polygon has a hole"""
        return len(self._rings) != len(self)

    def _holes(self) -> np.ndarray:
        """The positions of the rings that are holes"""
        holes = np.ones(len(self._rings), dtype=bool)
        holes[self._offsets[:-1]] = False
        return np.flatnonzero(holes)

    def bounds(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The bounds of each polygon, or of the polygons at positions, as an
        (n, 4) array equal to each GeoPolygon.bounds: its outline's. The
        rings' are kept once worked out (see LineStore.bounds).
        """
        if not self._has_holes:
            return self._rings.bounds(positions)
        outlines = self._offsets[:-1]
        return self._rings.bounds(outlines if positions is None else outlines[positions])

    def concat(self, other: 'PolygonStore') -> 'PolygonStore':
        """This store's polygons followed by other's. Both must have the same layout."""
        if self.layout != other.layout:
            raise ValueError('Only polygon stores with the same layout can be joined')
        rings = self._rings.concat(other._rings)
        return PolygonStore(
            rings.coords,
            rings.offsets,
            np.concatenate([self._offsets, other._offsets[1:] + len(self._rings)]),
            self.layout,
            joined_holes(self._table, len(self), other._table, len(other)),
        )

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The envelope of each polygon, or of the polygons at positions, as an
        (n, 4) array equal to each polygon's shape_envelope(polygon,
        pad=False): that of its outline and holes together, with every
        longitude where one crosses the antimeridian. Every polygon's are kept
        once worked out; no geodesic algorithm changes them.
        """
        if self._envelopes is None:
            if positions is not None and len(positions) * _FEW < len(self):
                return self.take(positions).envelopes()
            envelopes = self._rings.joined_envelopes(self._offsets)
            if self._table is not None:
                envelopes = self._table.widened(envelopes)
            self._envelopes = _read_only(envelopes)
        return self._envelopes if positions is None else self._envelopes[positions]

    @classmethod
    def from_arrays(
        cls, coords: Any, ring_offsets: Any, offsets: Any, layout: str = 'xy', holes: Optional[ShapeTable] = None
    ) -> 'PolygonStore':
        """
        A store of the polygons held in arrays that have not been checked.
        Longitudes and latitudes out of range are wrapped, open rings closed
        and clockwise ones (outlines and holes alike) reversed, as GeoPolygon
        does, but without its warnings and in a copy. Otherwise a C-contiguous
        float64 array is kept, not copied. The arrays given are not changed.

        Args:
            coords, ring_offsets, layout, holes:
                As for PolygonStore; the offsets as LineStore.from_arrays
                takes them

            offsets:
                As for PolygonStore, of any integer type. They may start
                after 0 or end before the last ring; only the rings they
                cover are held

        Raises:
            ValueError: for offsets that are not in increasing order within
                what they count (a polygon must have a ring, and a ring three
                vertices), or vertices a polygon could not hold exactly (see
                GeoPolygon._from_array)
        """
        ring_offsets, offsets = np.asarray(ring_offsets), np.asarray(offsets)
        if offsets.ndim != 1 or offsets.dtype.kind not in 'iu' or len(offsets) == 0 or ring_offsets.ndim != 1:
            raise ValueError('Offsets must be one-dimensional arrays of integers, one more than what they mark')
        offsets = offsets.astype(np.int64, copy=False)
        first, last = int(offsets[0]), int(offsets[-1])
        if first < 0 or last >= len(ring_offsets) or not (offsets[1:] > offsets[:-1]).all():
            raise ValueError('Offsets must increase, giving every polygon a ring, and stay within the rings')
        if first:
            offsets = offsets - first
        rings = LineStore.from_arrays(coords, ring_offsets[first:last + 1], layout)
        if (np.diff(rings.offsets) < 3).any():
            raise ValueError('A ring must have at least three vertices')
        held, ring_offsets = _closed(rings.coords, rings.offsets)
        held = _with_reversed(held, ring_offsets, _clockwise(held, ring_offsets))
        return cls(held, ring_offsets, offsets, layout, holes)

    def geometries(self) -> np.ndarray:
        """Every polygon as a Shapely Polygon, each its GeoPolygon.to_shapely() (which has no M)"""
        shapely = _shapely()
        coords, offsets = self.ragged()
        if self._table is not None:
            return polygon_geometries(coords, offsets)
        # Shapely takes no polygons' positions from among M values
        return shapely.from_ragged_array(shapely.GeometryType.POLYGON, np.ascontiguousarray(coords), offsets)

    def ragged(self) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        """
        The polygons' positions (never M) and offsets (the rings', then the
        polygons'), as ragged arrays have them: with holes clockwise, those
        that are not rings here drawn. The store's own arrays where there are
        no holes.
        """
        coords = position_view(self.coords, self.layout)
        if self._has_holes:
            coords = _with_reversed(coords, self.ring_offsets, self._holes())
        offsets = self.ring_offsets, self._offsets
        return (coords, offsets) if self._table is None else self._table.with_outlines(coords, offsets)

    def shape(
        self, i: int, dt: Optional[GEOTIME_TYPE] = None, properties: Optional[Dict] = None
    ) -> GeoPolygon:
        """Polygon i as a GeoPolygon, whose outline and own rings are slices of this store's memory"""
        coords = self.coords
        ends = self.ring_offsets[self._offsets[i]:self._offsets[i + 1] + 1].tolist()
        return GeoPolygon._from_store(  # pylint: disable=protected-access
            [coords[start:end] for start, end in zip(ends, ends[1:])], self.layout, dt, properties,
            () if self._table is None else self._table.of_row(i),
        )

    def take(self, idx: np.ndarray) -> 'PolygonStore':
        """
        The polygons idx selects (positions, which may repeat or be
        negative), in a store holding a copy of their rings alone
        """
        idx = np.arange(len(self))[idx]
        rings, offsets = _rows_of(self._offsets, idx)
        taken = self._rings.take(rings)
        # As LineStore.take
        offsets.flags.writeable = False
        return PolygonStore(taken.coords, taken.offsets, offsets, self.layout, taken_holes(self._table, idx))

"""
The line store: the vertices of a collection's lines held as one coordinate
array, with offsets marking where each line starts (the layout ragged arrays
and GeoArrow use), and each line's bounds and envelope worked out from it in
array steps.
"""

__all__ = ['LineStore']

from functools import lru_cache
from typing import Any, Dict, Optional, Tuple, Type, TypeVar

import numpy as np

from geostructures._base import BaseShape
from geostructures._point_store import _read_only
from geostructures._shapely_io import _shapely
from geostructures._vertex_storage import checked_array, position_view
from geostructures.geodesic import _active_algorithm
from geostructures.structures import GeoLineString
from geostructures.time import GEOTIME_TYPE

# Where fewer than one line in this many is asked for, their vertices alone
# are read, rather than working every line out to keep
_FEW = 4

_LINES = TypeVar('_LINES', bound='LineStore')


def _bounds_by_array(coords: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Each line's (min_lon, min_lat, max_lon, max_lat), as GeoLineString.bounds, in array steps"""
    out = np.empty((len(offsets) - 1, 4))
    if len(out):
        starts = offsets[:-1]
        out[:, 0] = np.minimum.reduceat(coords[:, 0], starts)
        out[:, 1] = np.minimum.reduceat(coords[:, 1], starts)
        out[:, 2] = np.maximum.reduceat(coords[:, 0], starts)
        out[:, 3] = np.maximum.reduceat(coords[:, 1], starts)
    return out


def _bounds_by_floats(coords: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """_bounds_by_array on Python floats, one line at a time, as GeoLineString.bounds works"""
    out = np.empty((len(offsets) - 1, 4))
    for i, (start, end) in enumerate(zip(offsets[:-1].tolist(), offsets[1:].tolist())):
        lons, lats = coords[start:end, :2].T.tolist()
        out[i] = min(lons), min(lats), max(lons), max(lats)
    return out


def _crossing_by_array(coords: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """
    Whether each line has an edge of more than 180 degrees of longitude, which
    crosses the antimeridian (see ensure_edge_bounds), in array steps
    """
    out = np.zeros(len(offsets) - 1, dtype=bool)
    lons = coords[:, 0]
    # Vertices whose step to the next is that long; the step from a line's
    # last vertex to the next line's first is no edge
    hits = np.flatnonzero(np.abs(lons[:-1] - lons[1:]) > 180)
    rows = np.searchsorted(offsets, hits, side='right') - 1
    out[rows[hits + 1 < offsets[rows + 1]]] = True
    return out


def _crossing_by_floats(coords: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """_crossing_by_array on Python floats, one line at a time"""
    out = np.zeros(len(offsets) - 1, dtype=bool)
    for i, (start, end) in enumerate(zip(offsets[:-1].tolist(), offsets[1:].tolist())):
        lons = coords[start:end, 0].tolist()
        out[i] = any(abs(a - b) > 180 for a, b in zip(lons, lons[1:]))
    return out


def _joined_bounds(bounds: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """The bounds of each group of rows offsets marks, given each row's"""
    out = np.empty((len(offsets) - 1, 4))
    if len(out):
        for column, work_out in enumerate((np.minimum, np.minimum, np.maximum, np.maximum)):
            out[:, column] = work_out.reduceat(bounds[:, column], offsets[:-1])
    return out


def _probe_lines() -> Tuple[np.ndarray, np.ndarray]:
    """
    The lines _arrays_match_floats compares the two versions on: 1 to 70
    vertices (so every width numpy reads at once is used, with and without a
    remainder), over the globe, with steps of just under, exactly and just
    over 180 degrees, and vertices at the poles and the antimeridian
    """
    rng = np.random.default_rng(42)
    lengths = np.repeat(np.arange(1, 71), 4)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    coords = np.column_stack([
        rng.uniform(-180, 180, offsets[-1]), rng.uniform(-90, 90, offsets[-1])
    ])
    # Half the lines within a few degrees, so not every one crosses
    near = np.repeat(np.arange(len(lengths)) % 2 == 0, lengths)
    coords[near] /= 60
    steps = [
        (-90., 0.), (90., 90.), (-90., -90.), (np.nextafter(180., 181.) - 90., 0.),
        (-180., 0.), (np.nextafter(180., 0.), 0.), (0., -0.), (-0., 0.),
        (np.nextafter(90., 0.), 1.), (-90., 1.),
    ]
    coords = np.concatenate([coords, steps])
    pairs = offsets[-1] + np.arange(2, len(steps) + 1, 2)
    return coords, np.concatenate([offsets, pairs])


@lru_cache(maxsize=None)
def _arrays_match_floats() -> bool:
    """
    Whether numpy gives, on this machine, exactly the values Python's floats
    do for _probe_lines. Checked once, the first time a store works out
    bounds; where it is False every store works them out on Python floats, a
    line at a time, so they are always those the lines themselves give.
    """
    coords, offsets = _probe_lines()
    return (
        np.array_equal(_bounds_by_array(coords, offsets), _bounds_by_floats(coords, offsets))
        and np.array_equal(_crossing_by_array(coords, offsets), _crossing_by_floats(coords, offsets))
    )


def _rows_of(offsets: np.ndarray, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    The positions of everything in the groups offsets marks that idx selects
    (whole positions, none negative), group after group, and the offsets
    marking those groups
    """
    starts = offsets[idx]
    lengths = offsets[idx + 1] - starts
    new = np.zeros(len(idx) + 1, dtype=np.int64)
    np.cumsum(lengths, out=new[1:])
    return np.repeat(starts - new[:-1], lengths) + np.arange(new[-1]), new


def _unpickled(cls: Type[_LINES], coords: np.ndarray, offsets: np.ndarray, layout: str) -> _LINES:
    """A store made again from its pickled arrays, which nothing else holds"""
    coords.flags.writeable = offsets.flags.writeable = False
    return cls(coords, offsets, layout)


class LineStore:
    """
    The vertices of every line, as one (n, d) float64 array, and the offsets
    marking where each line's start and end: line i is rows offsets[i] to
    offsets[i + 1]. Every line has the same layout; lines with and without Z
    (or M) go in stores of their own.

    The arrays are held as read-only views of those given, and are expected
    to be already checked and stored as Coordinate stores them, with at least
    one vertex a line; from_arrays makes a store from arrays that may not be.

    Args:
        coords:
            Every line's vertices, one line after another, the columns in
            the layout's order

        offsets:
            One more int64 than there are lines, from 0 to len(coords)

        layout:
            'xy', 'xyz', 'xym' or 'xyzm'
    """

    __slots__ = ('_coords', '_offsets', '_layout', '_bounds', '_envelopes')

    # The class of the shapes held, and the name of their shapely.GeometryType
    shape_type: Type[BaseShape] = GeoLineString
    _geometry_type = 'LINESTRING'

    def __init__(self, coords: np.ndarray, offsets: np.ndarray, layout: str = 'xy'):
        self._coords = _read_only(coords)
        self._offsets = _read_only(offsets)
        self._layout = layout
        # Every line's bounds, with the geodesic algorithm they are for
        self._bounds: Optional[Tuple[object, np.ndarray]] = None
        self._envelopes: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def __reduce__(self):
        # Made again from its arrays, so they are read-only once more (numpy
        # does not pickle that), and without the values worked out from them
        return _unpickled, (type(self), self._coords, self._offsets, self._layout)

    @property
    def coords(self) -> np.ndarray:
        """Every line's vertices, one line after another (read-only)"""
        return self._coords

    @property
    def has_m(self) -> bool:
        """Whether the lines have M values"""
        return 'm' in self._layout

    @property
    def layout(self) -> str:
        """The columns of coords: 'xy', 'xyz', 'xym' or 'xyzm'"""
        return self._layout

    @property
    def levels(self) -> Tuple[np.ndarray, ...]:
        """Every array of offsets, innermost first (read-only)"""
        return (self._offsets,)

    @property
    def offsets(self) -> np.ndarray:
        """Where each line starts in coords, and the last one's end (read-only)"""
        return self._offsets

    def _few(self, positions: Optional[np.ndarray]) -> bool:
        """Whether positions are few enough to read alone"""
        return positions is not None and len(positions) * _FEW < len(self)

    def bounds(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The bounds of each line, or of the lines at positions, as an (n, 4)
        array equal to each GeoLineString.bounds. Every line's are kept once
        worked out, for the geodesic algorithm active then. (A line's do not
        depend on it, but a curved shape's do, and every store keeps the rule.)
        """
        algorithm = _active_algorithm()
        if self._bounds is None or self._bounds[0] is not algorithm:
            if self._few(positions):
                return self.take(positions).bounds()  # type: ignore[arg-type]
            work_out = _bounds_by_array if _arrays_match_floats() else _bounds_by_floats
            self._bounds = algorithm, _read_only(work_out(self._coords, self._offsets))
        bounds = self._bounds[1]
        return bounds if positions is None else bounds[positions]

    def concat(self: _LINES, other: _LINES) -> _LINES:
        """This store's lines followed by other's. Both must have the same layout."""
        if self._layout != other._layout:
            raise ValueError('Only line stores with the same layout can be joined')
        return type(self)(
            np.concatenate([self._coords, other._coords]),
            np.concatenate([self._offsets, other._offsets[1:] + len(self._coords)]),
            self._layout,
        )

    def crossing(self) -> np.ndarray:
        """The positions of the lines that cross the antimeridian (see ensure_edge_bounds)"""
        bounds = self.bounds()
        # No edge is longer than its line is wide (a rounded difference
        # never exceeds the rounded width), so few lines need a look
        wide = np.flatnonzero(bounds[:, 2] - bounds[:, 0] > 180)
        if len(wide) == 0:
            return wide
        work_out = _crossing_by_array if _arrays_match_floats() else _crossing_by_floats
        lines = self.take(wide)
        return wide[work_out(lines.coords, lines.offsets)]

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The envelope of each line, or of the lines at positions, as an (n, 4)
        array equal to each line's shape_envelope(line, pad=False): its
        bounds, or every longitude where it crosses the antimeridian. Every
        line's are kept once worked out; no geodesic algorithm changes them.
        """
        if self._envelopes is None:
            if self._few(positions):
                return self.take(positions).envelopes()  # type: ignore[arg-type]
            envelopes = self.bounds().copy()
            crossing = self.crossing()
            envelopes[crossing, 0], envelopes[crossing, 2] = -np.inf, np.inf
            self._envelopes = _read_only(envelopes)
        return self._envelopes if positions is None else self._envelopes[positions]

    @classmethod
    def from_arrays(cls: Type[_LINES], coords: Any, offsets: Any, layout: str = 'xy') -> _LINES:
        """
        A store of the lines held in arrays that have not been checked.
        Longitudes and latitudes out of range are wrapped as Coordinate wraps
        them, in a copy. Otherwise a C-contiguous float64 array is kept, not
        copied. The arrays given are not changed.

        Args:
            coords:
                As for LineStore

            offsets:
                As for LineStore, of any integer type. They may start after
                0 or end before len(coords) (a slice of a larger array's);
                only the vertices they cover are held

            layout:
                As for LineStore

        Raises:
            ValueError: for offsets that are not in increasing order within
                coords (a line must have a vertex), or vertices a line could
                not hold exactly (see GeoLineString._from_array)
        """
        coords, offsets = np.asarray(coords), np.asarray(offsets)
        if offsets.ndim != 1 or offsets.dtype.kind not in 'iu' or len(offsets) == 0:
            raise ValueError('Offsets must be a one-dimensional array of integers, one more than the lines')
        offsets = offsets.astype(np.int64, copy=False)
        first, last = int(offsets[0]), int(offsets[-1])
        if first < 0 or last > len(coords) or not (offsets[1:] > offsets[:-1]).all():
            raise ValueError('Offsets must increase, giving every line a vertex, and stay within the coordinates')
        if first:
            offsets = offsets - first
        # A view, since checked_array marks the array it is given read-only
        held = coords[first:last].astype(np.float64, copy=False).view()
        return cls(checked_array(held, layout) if len(held) else held, offsets, layout)

    def geometries(self) -> np.ndarray:
        """Every line as a Shapely LineString, each its GeoLineString.to_shapely() (which has no M)"""
        shapely = _shapely()
        return shapely.from_ragged_array(shapely.GeometryType[self._geometry_type], *self.ragged())

    def joined_envelopes(self, groups: np.ndarray) -> np.ndarray:
        """
        The envelope of each group of lines (a polygon's rings, say) that the
        offsets groups mark: that of its lines together, with every longitude
        where one crosses the antimeridian
        """
        envelopes = _joined_bounds(self.bounds(), groups)
        crossing = np.searchsorted(groups, self.crossing(), side='right') - 1
        envelopes[crossing, 0], envelopes[crossing, 2] = -np.inf, np.inf
        return envelopes

    def ragged(self) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        """The lines' positions (never M) and offsets, as ragged arrays have them: this store's own"""
        return position_view(self._coords, self._layout), (self._offsets,)

    def shape(
        self, i: int, dt: Optional[GEOTIME_TYPE] = None, properties: Optional[Dict] = None
    ) -> GeoLineString:
        """Line i as a GeoLineString, whose vertices are a slice of this store's memory"""
        return GeoLineString._from_array(  # pylint: disable=protected-access
            self._coords[self._offsets[i]:self._offsets[i + 1]], self._layout, dt, properties
        )

    def take(self: _LINES, idx: np.ndarray) -> _LINES:
        """
        The lines idx selects (positions, which may repeat or be negative), in
        a store holding a copy of their vertices alone
        """
        rows, offsets = _rows_of(self._offsets, np.arange(len(self))[idx])
        coords = self._coords[rows]
        # Not only the store's views of them, so no view can be made writable
        coords.flags.writeable = offsets.flags.writeable = False
        return type(self)(coords, offsets, self._layout)

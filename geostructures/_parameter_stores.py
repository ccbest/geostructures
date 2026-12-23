"""
The parameter stores: boxes held as their two corners, and circles, ellipses
and rings as their centre, radii and angles, an array for each value, matched
by position. Their envelopes, bounds and outlines are worked out from those,
in array steps where that is quicker, and are exactly the ones the shapes
themselves give.
"""

__all__ = ['BoxStore', 'CircleStore', 'CurvedStore', 'EllipseStore', 'ParameterStore', 'RingStore']

from functools import lru_cache
import math
from typing import Any, Callable, Dict, Iterator, Optional, Tuple, Type, TypeVar, Union

import numpy as np

from geostructures._base import BaseShape, _coordinate_arrays
from geostructures._bounds import (
    _CAP_RADIUS_FACTOR, _cap_envelope, circle_bounds, ellipse_bounds, ring_bounds
)
from geostructures._const import EARTH_RADIUS_METERS
from geostructures._line_store import _FEW
from geostructures._point_store import _read_only
from geostructures._shapely_io import _shapely
from geostructures.coordinates import Coordinate
from geostructures.geodesic import _active_algorithm, _active_is_haversine
from geostructures.structures import (
    GeoBox, GeoCircle, GeoEllipse, GeoRing, _circle_bearings, _outline_array, _outline_points
)
from geostructures.time import GEOTIME_TYPE

_STORE = TypeVar('_STORE', bound='ParameterStore')
_FUNCTION = Callable[[np.ndarray], np.ndarray]
_BOUNDS = Tuple[float, float, float, float]
_OFFSETS = Tuple[np.ndarray, np.ndarray]

# Outlines are drawn for this many circles at a time, so the arrays worked with stay small
_BLOCK = 1 << 12
# or, for shapes drawn with differing numbers of points, for this many points
_BLOCK_POINTS = 36 * _BLOCK


# ------------------------------------------------- numpy against Python's math

# numpy's name for each function a curved shape's envelope, bounds or outline takes, and math's
_MATH: Dict[str, Callable[[float], float]] = {
    'arcsin': math.asin,
    'cos': math.cos,
    'degrees': math.degrees,
    'radians': math.radians,
    'sin': math.sin,
}


def _probe_values(name: str) -> np.ndarray:
    """
    The values _exact compares numpy's function and math's on: over all of the
    range curved shapes give it (bearings, as far as two turns), close to zero,
    close to where it turns or ends, and those places themselves
    """
    rng = np.random.default_rng(42)
    end = {'arcsin': 1., 'degrees': 4 * math.pi, 'radians': 720.}.get(name, math.pi)
    small = 10 ** rng.uniform(-12, 0, 4_000)
    edges = np.array([0., end / 2, end, np.nextafter(end, 0), np.nextafter(end / 2, 0)])
    values = np.concatenate([
        rng.uniform(0, end, 12_000), end * small, end * (1 - small), end / 2 * (1 - small), edges
    ])
    return np.concatenate([values, -values])


@lru_cache(maxsize=None)
def _exact(name: str) -> _FUNCTION:
    """
    numpy's function of this name where it gives, on this machine, exactly the
    values math's does for _probe_values, bit for bit; otherwise math's, one
    value at a time. (With AVX-512, numpy's arcsin is out in the last bit for
    one value in twenty.) So what a store works out is what the shapes
    themselves give. Checked once, the first time it is needed.
    """
    by_array, by_float = getattr(np, name), _MATH[name]
    values = _probe_values(name)
    expected = np.array([by_float(x) for x in values.tolist()])
    # Arrays too short to fill what numpy reads at once, as well
    if by_array(values).tobytes() == expected.tobytes() and all(
        by_array(values[-n:]).tobytes() == expected[-n:].tobytes() for n in range(1, 34)
    ):
        return by_array
    return lambda array: np.fromiter(map(by_float, array.tolist()), np.float64, len(array))


def _wrapped(lons: np.ndarray) -> np.ndarray:
    """Longitudes in [-180, 180), as Coordinate wraps them"""
    return _coordinate_arrays(lons, np.zeros(len(lons)))[0]


def _circle_envelopes(lons: np.ndarray, lats: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Each circle's _cap_envelope, in array steps"""
    sin, cos, arcsin = _exact('sin'), _exact('cos'), _exact('arcsin')
    radians, degrees = _exact('radians'), _exact('degrees')
    delta = degrees(radii * _CAP_RADIUS_FACTOR / EARTH_RADIUS_METERS)
    out = np.empty((len(lons), 4))
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = -np.inf, lats - delta, np.inf, lats + delta

    # A circle that covers a pole has every longitude, as one across the antimeridian does
    clear = (out[:, 1] > -90) & (out[:, 3] < 90)
    np.clip(out[:, 1::2], -90., 90., out=out[:, 1::2])
    # A negative radius (which GeoCircle takes) is left to the function itself
    rows = np.flatnonzero(clear & (radii >= 0))
    half_width = degrees(arcsin(np.minimum(1., sin(radians(delta[rows])) / cos(radians(lats[rows])))))
    west, east = lons[rows] - half_width, lons[rows] + half_width
    within = (west >= -180) & (east <= 180)
    out[rows[within], 0], out[rows[within], 2] = west[within], east[within]
    for i in np.flatnonzero(radii < 0).tolist():
        out[i] = _cap_envelope(Coordinate(float(lons[i]), float(lats[i])), float(radii[i]))
    return out


def _circle_bounds(lons: np.ndarray, lats: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Each circle's circle_bounds under Haversine, in array steps"""
    sin, cos, arcsin = _exact('sin'), _exact('cos'), _exact('arcsin')
    radians, degrees = _exact('radians'), _exact('degrees')
    ang_dist = radii / EARTH_RADIUS_METERS
    # Circles that may reach a pole need its distance; they, and any of
    # negative radius, are left to the function itself
    alone = (np.abs(lats) + 1.01 * degrees(ang_dist) >= 90) | (radii < 0)
    out = np.empty((len(lons), 4))
    for i in np.flatnonzero(alone).tolist():
        out[i] = circle_bounds(Coordinate(float(lons[i]), float(lats[i])), float(radii[i]))

    rows = np.flatnonzero(~alone)
    lons, ang_dist, lat_rad = lons[rows], ang_dist[rows], radians(lats[rows])
    half_width = degrees(arcsin(np.minimum(sin(ang_dist) / cos(lat_rad), 1.)))
    out[rows, 0] = _wrapped(lons - half_width)
    out[rows, 1] = degrees(lat_rad - ang_dist)
    out[rows, 2] = _wrapped(lons + half_width)
    out[rows, 3] = degrees(lat_rad + ang_dist)
    return out


def _outlines_by_array(lons: np.ndarray, lats: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """
    The closed outline _outline_array draws for each circle under Haversine,
    one circle's positions after another's. As there, the centre's sines and
    cosines are math's, and every other is numpy's.
    """
    bearings = np.radians(np.asarray(_circle_bearings()))
    size = len(bearings) + 1
    out = np.empty((len(lons) * size, 2))
    for first in range(0, len(lons), _BLOCK):
        rows = slice(first, first + _BLOCK)
        lon1, lat1 = _exact('radians')(lons[rows])[:, None], _exact('radians')(lats[rows])
        sin_lat, cos_lat = _exact('sin')(lat1)[:, None], _exact('cos')(lat1)[:, None]
        ang_dist = radii[rows] / EARTH_RADIUS_METERS
        sin_dist, cos_dist = np.sin(ang_dist)[:, None], np.cos(ang_dist)[:, None]

        lat2 = np.arcsin(sin_lat * cos_dist + cos_lat * sin_dist * np.cos(bearings))
        lon2 = lon1 + np.arctan2(
            np.sin(bearings) * sin_dist * cos_lat, cos_dist - sin_lat * np.sin(lat2)
        )
        drawn_lons, drawn_lats = np.degrees(lon2), np.degrees(lat2)
        if not (drawn_lons.min() >= -180 and drawn_lons.max() < 180):
            drawn_lons = _wrapped(drawn_lons.ravel()).reshape(drawn_lons.shape)

        block = out[first * size:(first + len(lat1)) * size].reshape(-1, size, 2)
        block[:, :-1, 0], block[:, :-1, 1] = drawn_lons, drawn_lats
        block[:, -1] = block[:, 0]
        # Rounding at a pole can leave a position without a value, and
        # _outline_array does not wrap that circle
        for i in np.flatnonzero(np.isnan(drawn_lats).any(axis=1)).tolist():
            block[i] = _outlines_by_circle(*(x[rows][i:i + 1] for x in (lons, lats, radii)))
    return out


def _outlines_by_circle(
    lons: np.ndarray, lats: np.ndarray, radii: np.ndarray, zs: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Each circle's closed outline under any geodesic algorithm, drawn one
    circle at a time. Given the centres' Z, any drawn with it (one of radius 0
    under Vincenty, whose outline is the centre itself) has it as a third
    column, NaN for the others; where none is, there is no such column.
    """
    bearings, haversine = _circle_bearings(), _active_is_haversine()
    centers = zip(lons.tolist(), lats.tolist(), *([] if zs is None else [zs.tolist()]))
    out, drawn_z = [], []
    for center, radius in zip(centers, radii.tolist()):
        given = Coordinate(*center), bearings, [radius] * len(bearings)
        if haversine:
            out.append(_outline_array(*given, closed=True))
        else:
            points = _outline_points(*given)
            out.append(np.array([(x.longitude, x.latitude) for x in (*points, points[0])]))
            drawn_z.append(points[0].z)
    coords = np.concatenate(out) if out else np.empty((0, 2))
    if any(z is not None for z in drawn_z):
        # (As floats, None is NaN)
        coords = np.column_stack([coords, np.repeat(np.array(drawn_z, dtype=np.float64), len(bearings) + 1)])
    return coords


@lru_cache(maxsize=None)
def _outlines_match() -> bool:
    """
    Whether many circles drawn at once are, on this machine, exactly those
    drawn one at a time; where not, they are drawn one at a time. Asked only
    under Haversine, and checked once.
    """
    rng = np.random.default_rng(42)
    n = 400
    lons, lats = rng.uniform(-180, 180, n), rng.uniform(-90, 90, n)
    lons[:50], lats[50:100] = rng.uniform(179, 180, 50), rng.uniform(89, 90, 50)
    circles = lons, lats, 10 ** rng.uniform(0, 7, n)
    return np.array_equal(_outlines_by_array(*circles), _outlines_by_circle(*circles), equal_nan=True)


# ------------------------------------------ outlines of differing numbers of points

def _starts(counts: np.ndarray) -> np.ndarray:
    """Where each shape's things start, and the last's end, given how many each has"""
    return np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])


def _within(counts: np.ndarray) -> np.ndarray:
    """0, 1, 2... for the things of each shape, given how many each has"""
    starts = _starts(counts)
    return np.arange(starts[-1]) - np.repeat(starts[:-1], counts)


def _blocks(counts: np.ndarray) -> Iterator[slice]:
    """The shapes in turn, as many at a time as have _BLOCK_POINTS points between them, and at least one"""
    starts, first = _starts(counts), 0
    while first < len(counts):
        last = int(np.searchsorted(starts, starts[first] + _BLOCK_POINTS, side='right')) - 1
        last = max(last, first + 1)
        yield slice(first, last)
        first = last


def _points_by_array(
    lons: np.ndarray, lats: np.ndarray, bearings: np.ndarray, distances: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """
    The positions _outline_array gives under Haversine for each centre and the
    bearings and distances of its points (counts says how many each has), one
    centre's after another's. As there, the centre's sines and cosines are
    math's, and every other is numpy's.
    """
    lon1, lat1 = _exact('radians')(lons), _exact('radians')(lats)
    lon1, sin_lat, cos_lat = (np.repeat(x, counts) for x in (lon1, _exact('sin')(lat1), _exact('cos')(lat1)))
    bearings_rad, ang_dist = np.radians(bearings), distances / EARTH_RADIUS_METERS
    sin_dist, cos_dist = np.sin(ang_dist), np.cos(ang_dist)

    lat2 = np.arcsin(sin_lat * cos_dist + cos_lat * sin_dist * np.cos(bearings_rad))
    lon2 = lon1 + np.arctan2(
        np.sin(bearings_rad) * sin_dist * cos_lat, cos_dist - sin_lat * np.sin(lat2)
    )
    out = np.column_stack([np.degrees(lon2), np.degrees(lat2)])
    if not (out[:, 0].min() >= -180 and out[:, 0].max() < 180):
        out[:, 0] = _wrapped(out[:, 0])
    # Rounding at a pole can leave a position without a value, and
    # _outline_array does not wrap that shape
    starts = _starts(counts)
    for i in np.unique(np.searchsorted(starts, np.flatnonzero(np.isnan(out[:, 1])), side='right') - 1).tolist():
        own = slice(starts[i], starts[i + 1])
        out[own] = _outline_array(
            Coordinate(float(lons[i]), float(lats[i])), bearings[own], distances[own]  # type: ignore[arg-type]
        )
    return out


def _points_by_shape(  # pylint: disable=too-many-arguments
    lons: np.ndarray, lats: np.ndarray, bearings: np.ndarray, distances: np.ndarray, counts: np.ndarray,
    zs: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    The positions _points_by_array gives, under any geodesic algorithm, worked
    out one shape at a time. Given the centres' Z, each position has a third
    column: that Z where the point is drawn with it (at a distance of 0 under
    Vincenty, which gives the centre itself), and NaN elsewhere.
    """
    haversine, starts = _active_is_haversine(), _starts(counts).tolist()
    centers = zip(lons.tolist(), lats.tolist(), *([] if zs is None else [zs.tolist()]))
    out = np.empty((starts[-1], 2 if zs is None else 3))
    for center, first, last in zip(centers, starts, starts[1:]):
        given = Coordinate(*center), bearings[first:last].tolist(), distances[first:last].tolist()
        if haversine:
            out[first:last, :2] = _outline_array(*given)
            out[first:last, 2:] = np.nan
        else:
            # (As floats, a Z of None is NaN)
            out[first:last] = np.array(
                [(x.longitude, x.latitude, x.z)[:out.shape[1]] for x in _outline_points(*given)], dtype=np.float64
            )
    return out


@lru_cache(maxsize=None)
def _points_match() -> bool:
    """
    Whether the points of many shapes worked out at once are, on this machine,
    exactly those worked out one shape at a time, as for _outlines_match
    """
    rng = np.random.default_rng(42)
    n = 400
    lons, lats, counts = rng.uniform(-180, 180, n), rng.uniform(-90, 90, n), rng.integers(1, 80, n)
    lons[:50], lats[50:100] = rng.uniform(179, 180, 50), rng.uniform(89, 90, 50)
    points = int(counts.sum())
    given = lons, lats, rng.uniform(-720, 720, points), 10 ** rng.uniform(0, 7, points), counts
    return np.array_equal(_points_by_array(*given), _points_by_shape(*given), equal_nan=True)


# ------------------------------------------------------------------- the stores

def _one_ring_each(n: int, size: int) -> _OFFSETS:
    """The offsets of n shapes of one ring each, all of this many positions"""
    shapes = np.arange(n + 1, dtype=np.int64)
    return shapes * size, shapes


def _unpickled(cls: Type[_STORE], columns: Tuple[np.ndarray, ...], layout: str) -> _STORE:
    """A store made again from its pickled arrays, which nothing else holds"""
    for column in columns:
        column.flags.writeable = False
    return cls(*columns, layout=layout)


class ParameterStore:
    """
    The values that define each shape, a float64 array for each value: shape i
    is element i of every one. First come those of the shape's coordinates,
    each in the layout's order, then its sizes. Every shape has the same
    layout; those with and without Z (or M) go in stores of their own.

    The arrays are held as read-only views of those given, and are expected
    to be already checked and stored as the shape stores them; from_arrays
    makes a store from arrays that may not be.

    Args:
        columns:
            The arrays, all of one length

        layout:
            'xy', 'xyz', 'xym' or 'xyzm'
    """

    __slots__ = ('_columns', '_layout')

    # The class of the shapes held, how many coordinates and sizes define one,
    # and whether its bounds depend on the geodesic algorithm
    # pylint: disable=declare-non-slot
    shape_type: Type[BaseShape]
    bounds_follow_algorithm = False
    _coordinates: int
    _sizes: int

    # As the shapes say: what is drawn from a coordinate has no M
    has_m = False

    def __init__(self, *columns: np.ndarray, layout: str = 'xy'):
        if len(columns) != self._coordinates * len(layout) + self._sizes:
            raise ValueError(f'Not the number of arrays that define a {self.shape_type.__name__} ({layout})')
        if len({len(x) for x in columns}) != 1:
            raise ValueError('Every array of a store must have one value per shape')
        self._columns = tuple(_read_only(x) for x in columns)
        self._layout = layout

    def __len__(self) -> int:
        return len(self._columns[0])

    def __reduce__(self):
        # Made again from its arrays, so they are read-only once more, and
        # without the values worked out from them
        return _unpickled, (type(self), self._columns, self._layout)

    @property
    def columns(self) -> Tuple[np.ndarray, ...]:
        """The arrays (read-only)"""
        return self._columns

    @property
    def layout(self) -> str:
        """The values of each coordinate: 'xy', 'xyz', 'xym' or 'xyzm'"""
        return self._layout

    def _coordinate(self, i: int, number: int = 0) -> Coordinate:
        """The coordinate of this number of shape i"""
        first = number * len(self._layout)
        values = [float(x[i]) for x in self._columns[first:first + len(self._layout)]]
        return Coordinate(**dict(zip(('longitude', 'latitude', *self._layout[2:]), values)))  # type: ignore[arg-type]

    def _outlines(self) -> Tuple[np.ndarray, _OFFSETS]:
        """Every shape's closed rings, one after another, and the offsets of the rings and of the shapes"""
        raise NotImplementedError  # pragma: no cover

    def bounds(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """The bounds of each shape, or of those at positions, as an (n, 4) array equal to each one's bounds"""
        raise NotImplementedError  # pragma: no cover

    def concat(self: _STORE, other: _STORE) -> _STORE:
        """This store's shapes followed by other's. Both must have the same layout."""
        if self._layout != other._layout:
            raise ValueError('Only stores with the same layout can be joined')
        columns = [np.concatenate(pair) for pair in zip(self._columns, other._columns)]
        return type(self)(*columns, layout=self._layout)

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The envelope of each shape, or of those at positions, as an (n, 4)
        array equal to each one's shape_envelope(shape, pad=False). No
        geodesic algorithm changes them.
        """
        raise NotImplementedError  # pragma: no cover

    @classmethod
    def from_arrays(cls: Type[_STORE], *columns: Any, layout: str = 'xy') -> _STORE:
        """
        A store of the shapes held in arrays that have not been checked.
        Longitudes and latitudes out of range are wrapped as Coordinate wraps
        them, in a copy. Otherwise a float64 array is kept, not copied. The
        arrays given are not changed.

        Args:
            columns, layout:
                As for this class

        Raises:
            ValueError: for arrays that are not one-dimensional and of one
                length, a value that is NaN or infinite (which the shape could
                not be held exactly with, or drawn), or shapes their
                constructor refuses
        """
        arrays = [np.asarray(x, dtype=np.float64) for x in columns]
        if any(x.ndim != 1 for x in arrays):
            raise ValueError('The arrays of a store must be one-dimensional')
        store = cls(*arrays, layout=layout)
        if not all(np.isfinite(x).all() for x in arrays):
            raise ValueError(f'The values that define a stored {cls.shape_type.__name__} must be finite')
        wrapped = False
        for first in range(0, cls._coordinates * len(layout), len(layout)):
            lons, lats = arrays[first:first + 2]
            if len(lons) and not (
                lons.min() >= -180 and lons.max() < 180 and lats.min() >= -90 and lats.max() <= 90
            ):
                arrays[first:first + 2] = _coordinate_arrays(lons, lats)[:2]
                wrapped = True
        if wrapped:
            store = cls(*arrays, layout=layout)
        store._check()
        return store

    def _check(self) -> None:
        """Raises ValueError where the shape's constructor would refuse the values"""

    def geometries(self) -> np.ndarray:
        """Every shape as a Shapely Polygon, each its to_shapely()"""
        shapely = _shapely()
        return shapely.from_ragged_array(shapely.GeometryType.POLYGON, *self.ragged())

    def ragged(self) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        """
        The shapes' outlines (never with M) and offsets (the rings', then the
        polygons'), as ragged arrays have them. Drawn anew for each call.
        """
        coords, offsets = self._outlines()
        # Made for this call, so given as it is rather than copied
        coords.flags.writeable = False
        return coords, offsets

    def shape(
        self, i: int, dt: Optional[GEOTIME_TYPE] = None, properties: Optional[Dict] = None
    ) -> BaseShape:
        """Shape i, made by its constructor"""
        raise NotImplementedError  # pragma: no cover

    def take(self: _STORE, idx: np.ndarray) -> _STORE:
        """
        The shapes idx selects (positions, which may repeat or be negative),
        in a store holding a copy of their values alone
        """
        columns = [x[idx] for x in self._columns]
        for column in columns:
            # Not only the store's views of them, so no view can be made writable
            column.flags.writeable = False
        return type(self)(*columns, layout=self._layout)


class BoxStore(ParameterStore):
    """
    Boxes without holes, as GeoBox holds them: the longitude and latitude (and
    Z and M, where the layout has them) of the north-west corner, then those
    of the south-east one. Four floats a box.
    """

    __slots__ = ()

    shape_type = GeoBox
    _coordinates = 2
    _sizes = 0

    def _corners(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The west, south, east and north of each box"""
        second = len(self._layout)
        west, north = self._columns[:2]
        east, south = self._columns[second:second + 2]
        return west, south, east, north

    def _check(self) -> None:
        west, south, east, north = self._corners()
        if (west > east).any():
            raise ValueError(
                'The northwest corner must lie west of the southeast corner; boxes '
                'spanning the antimeridian are not supported'
            )
        if (north < south).any():
            raise ValueError('The northwest corner must lie north of the southeast corner')

    def _outlines(self) -> Tuple[np.ndarray, _OFFSETS]:
        # As GeoBox.bounding_coords. A drawn corner has the north-west one's Z
        west, south, east, north = self._corners()
        lons, lats = (west, west, east, east, west), (north, south, south, north, north)
        has_z = 'z' in self._layout
        out = np.empty((len(self) * 5, 3 if has_z else 2))
        for k in range(5):
            out[k::5, 0], out[k::5, 1] = lons[k], lats[k]
            if has_z:
                out[k::5, 2] = self._columns[2 + (len(self._layout) if k == 2 else 0)]
        return out, _one_ring_each(len(self), 5)

    def bounds(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        # Nothing to work out, so not kept
        return np.column_stack([
            x if positions is None else x[positions] for x in self._corners()
        ])

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        envelopes = self.bounds(positions)
        # An edge this long is taken to cross the antimeridian (see ensure_edge_bounds)
        wide = envelopes[:, 2] - envelopes[:, 0] > 180
        envelopes[wide, 0], envelopes[wide, 2] = -np.inf, np.inf
        return envelopes

    def shape(
        self, i: int, dt: Optional[GEOTIME_TYPE] = None, properties: Optional[Dict] = None
    ) -> GeoBox:
        return GeoBox(self._coordinate(i), self._coordinate(i, 1), dt=dt, properties=properties)


class CurvedStore(ParameterStore):
    """
    Curved shapes without holes: the longitude and latitude (and Z and M, where
    the layout has them) of each one's centre, then its sizes. What follows
    from those (envelopes, and bounds with the geodesic algorithm they are for)
    is kept once worked out.
    """

    __slots__ = ('_bounds', '_envelopes')

    bounds_follow_algorithm = True
    _coordinates = 1

    # Whether _new_bounds works out many shapes at once under Haversine
    _together = False

    def __init__(self, *columns: np.ndarray, layout: str = 'xy'):
        super().__init__(*columns, layout=layout)
        # The bounds worked out so far, the geodesic algorithm they are for,
        # and which shapes have them
        self._bounds: Optional[Tuple[object, np.ndarray, np.ndarray]] = None
        self._envelopes: Optional[np.ndarray] = None

    @property
    def _numbers(self) -> Tuple[np.ndarray, ...]:
        """The longitude and latitude of each centre, and each size"""
        return self._columns[0], self._columns[1], *self._columns[len(self._layout):]

    def _bounds_of(self, center: Coordinate, *sizes: float) -> _BOUNDS:
        """The bounds of the shape with these values, as its own bounds gives them"""
        raise NotImplementedError  # pragma: no cover

    def _check_drawn(self, coords: np.ndarray, rings: np.ndarray, polygons: np.ndarray) -> None:
        """Raises ValueError where a ring's first position has no value"""
        undrawn = np.flatnonzero(np.isnan(coords[rings[:-1], :2]).any(axis=1))
        if len(undrawn):
            # Shapely refuses the ring the shape's to_shapely gives it here too
            row = int(np.searchsorted(polygons, undrawn[0], side='right')) - 1
            raise ValueError(
                f'The outline of {self.shape(row)} cannot be drawn: it starts at a pole, '
                'where rounding leaves it without a position'
            )

    def _draw(
        self,
        counts: np.ndarray,
        lengths: np.ndarray,
        points: Callable[[slice], Tuple[np.ndarray, np.ndarray]],
        order: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """
        Every shape's outline, one after another, under the active geodesic
        algorithm. Any point drawn with its centre's Z has it as a third
        column, NaN for the others; where none is, there is no such column.

        Args:
            counts, lengths:
                How many points each shape is drawn with, and how many
                positions its rings have (some points are there twice)

            points:
                Gives the bearings and the distances of the points of some shapes

            order:
                Given some of counts and lengths, which of its shape's points
                each position is
        """
        haversine = _active_is_haversine()
        zs = None if haversine or 'z' not in self._layout else self._columns[2]
        lons, lats = self._columns[:2]
        starts = _starts(lengths)
        out = np.empty((starts[-1], 2 if zs is None else 3))
        for rows in _blocks(counts):
            own = counts[rows], lengths[rows]
            given = lons[rows], lats[rows], *points(rows), counts[rows]
            if haversine and _points_match():
                drawn = _points_by_array(*given)
            else:
                drawn = _points_by_shape(*given, None if zs is None else zs[rows])
            out[starts[rows.start]:starts[rows.stop]] = drawn[
                np.repeat(_starts(own[0])[:-1], own[1]) + order(*own)
            ]
        if zs is not None and np.isnan(out[:, 2]).all():
            out = out[:, :2].copy()
        return out

    def _few(self, positions: Optional[np.ndarray]) -> bool:
        """Whether positions are few enough to read alone"""
        return positions is not None and len(positions) * _FEW < len(self)

    def _new_bounds(self, positions: Union[np.ndarray, slice]) -> np.ndarray:
        """The bounds of each shape at positions, worked out one at a time"""
        rows = zip(*(x[positions].tolist() for x in self._numbers))
        return np.array([
            self._bounds_of(Coordinate(lon, lat), *sizes) for lon, lat, *sizes in rows
        ], dtype=np.float64).reshape(-1, 4)

    def _reach(self) -> np.ndarray:
        """The radius of the circle that holds each shape"""
        raise NotImplementedError  # pragma: no cover

    def bounds(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The bounds of each shape, or of those at positions, as an (n, 4) array
        equal to each one's bounds under the active geodesic algorithm, for
        which they are kept. Circles' under Haversine are worked out together;
        any others one at a time (40 microseconds and up), so only those asked
        for are.
        """
        algorithm = _active_algorithm()
        held = self._bounds
        if held is None or held[0] is not algorithm:
            if self._together and _active_is_haversine():
                if positions is not None and self._few(positions):
                    return self._new_bounds(positions)
                held = algorithm, self._new_bounds(slice(None)), np.ones(len(self), dtype=bool)
            else:
                held = algorithm, np.empty((len(self), 4)), np.zeros(len(self), dtype=bool)
            self._bounds = held
        _, bounds, known = held
        missing = ~known if positions is None else ~known[positions]
        if missing.any():
            rows = np.flatnonzero(missing) if positions is None else np.unique(positions[missing])
            bounds[rows], known[rows] = self._new_bounds(rows), True
        return _read_only(bounds) if positions is None else bounds[positions]

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """As ParameterStore.envelopes; every shape's are kept once worked out"""
        if self._envelopes is None:
            circles = self._columns[0], self._columns[1], self._reach()
            if self._few(positions):
                return _circle_envelopes(*(x[positions] for x in circles))
            self._envelopes = _read_only(_circle_envelopes(*circles))
        return self._envelopes if positions is None else self._envelopes[positions]

    def geometries(self) -> np.ndarray:
        shapely = _shapely()
        coords, (rings, polygons) = self.ragged()
        if coords.shape[1] == 2:
            return shapely.from_ragged_array(shapely.GeometryType.POLYGON, coords, (rings, polygons))
        # Only some may be drawn with Z, and the others' polygons are 2D
        with_z = np.logical_or.reduceat(~np.isnan(coords[:, 2]), rings[polygons[:-1]])
        out = np.empty(len(self), dtype=object)
        for rows, width in ((with_z, 3), (~with_z, 2)):
            of_rings = np.repeat(rows, np.diff(polygons))
            of_positions = np.repeat(of_rings, np.diff(rings))
            out[rows] = shapely.from_ragged_array(
                shapely.GeometryType.POLYGON,
                np.ascontiguousarray(coords[of_positions, :width]),
                (_starts(np.diff(rings)[of_rings]), _starts(np.diff(polygons)[rows])),
            )
        # A ring of a polygon with Z may have none itself. NaN in its place
        # would have Shapely take that ring for an open one
        flat = np.isnan(coords[rings[:-1], 2])
        for row in np.flatnonzero(with_z & np.logical_or.reduceat(flat, polygons[:-1])).tolist():
            shell, *holes = [
                shapely.linearrings(coords[rings[i]:rings[i + 1], :2 if flat[i] else 3])
                for i in range(polygons[row], polygons[row + 1])
            ]
            out[row] = shapely.polygons(shell, holes=holes)
        return out

    def shape(
        self, i: int, dt: Optional[GEOTIME_TYPE] = None, properties: Optional[Dict] = None
    ) -> BaseShape:
        make: Any = self.shape_type
        sizes = [float(x[i]) for x in self._columns[len(self._layout):]]
        return make(self._coordinate(i), *sizes, dt=dt, properties=properties)


class CircleStore(CurvedStore):
    """
    Circles without holes, as GeoCircle holds them: the longitude and latitude
    (and Z and M, where the layout has them) of the centre, then the radius in
    meters. Three floats a circle.
    """

    __slots__ = ()

    shape_type = GeoCircle
    _sizes = 1
    _together = True

    def _bounds_of(self, center: Coordinate, *sizes: float) -> _BOUNDS:
        return circle_bounds(center, *sizes)

    def _new_bounds(self, positions: Union[np.ndarray, slice]) -> np.ndarray:
        if _active_is_haversine():
            return _circle_bounds(*(x[positions] for x in self._numbers))
        return super()._new_bounds(positions)

    def _outlines(self) -> Tuple[np.ndarray, _OFFSETS]:
        lons, lats, radii = self._numbers
        if _active_is_haversine() and _outlines_match():
            coords = _outlines_by_array(lons, lats, radii)
        else:
            coords = _outlines_by_circle(lons, lats, radii, self._columns[2] if 'z' in self._layout else None)
        offsets = _one_ring_each(len(self), len(_circle_bearings()) + 1)
        self._check_drawn(coords, *offsets)
        return coords, offsets

    def _reach(self) -> np.ndarray:
        return self._columns[-1]


def _whole(counts: np.ndarray, fewest: int, store: CurvedStore) -> np.ndarray:
    """How many points to draw each shape with, as integers; ValueError where one has too few, or no end of them"""
    undrawn = np.flatnonzero(~((counts >= fewest) & (counts < 2 ** 53)))
    if len(undrawn):
        raise ValueError(
            f'The outline of {store.shape(int(undrawn[0]))} cannot be drawn: '
            'its sizes do not give a number of points to draw it with'
        )
    return counts.astype(np.int64)


class EllipseStore(CurvedStore):
    """
    Ellipses without holes, as GeoEllipse holds them: the longitude and
    latitude (and Z and M, where the layout has them) of the centre, then the
    semi-major and semi-minor axes in meters, and the rotation in degrees.
    Five floats an ellipse.
    """

    __slots__ = ()

    shape_type = GeoEllipse
    _sizes = 3

    def _bounds_of(self, center: Coordinate, *sizes: float) -> _BOUNDS:
        return ellipse_bounds(center, *sizes)

    def _outlines(self) -> Tuple[np.ndarray, _OFFSETS]:
        # As GeoEllipse._outline_arguments, value for value. The longer an
        # ellipse for its width, the more points it is drawn with
        major, minor, rotation = self._columns[-3:]
        with np.errstate(all='ignore'):
            counts = _whole(np.ceil(36 * major / minor), 2, self)
        # The angles an ellipse is drawn at depend only on how many there are
        sizes, kind = np.unique(counts, return_inverse=True)
        first = _starts(sizes)
        angles = math.pi * 2 / np.repeat(sizes, sizes) * (np.repeat(sizes, sizes) - _within(sizes))
        # Always Python's **: numpy's square is out in the last bit for one value in a thousand
        sin_squared = np.fromiter((math.sin(x) ** 2 for x in angles.tolist()), np.float64, len(angles))
        cos_squared = np.fromiter((math.cos(x) ** 2 for x in angles.tolist()), np.float64, len(angles))

        def points(rows: slice) -> Tuple[np.ndarray, np.ndarray]:
            own = counts[rows]
            at = np.repeat(first[kind[rows]], own) + _within(own)
            squared = [np.repeat(np.array([x ** 2 for x in axis[rows].tolist()]), own) for axis in (major, minor)]
            turned = np.repeat(_exact('radians')(rotation[rows]), own)
            with np.errstate(all='ignore'):
                distances = np.repeat(major[rows] * minor[rows], own) / np.sqrt(
                    squared[0] * sin_squared[at] + squared[1] * cos_squared[at]
                )
            return _exact('degrees')(angles[at] + turned), distances

        # The first point again at the end; twice for an ellipse of two
        # points, as Shapely makes the four positions a ring must have
        lengths = np.maximum(counts + 1, 4)

        def order(count: np.ndarray, length: np.ndarray) -> np.ndarray:
            at = _within(length)
            return np.where(at < np.repeat(count, length), at, 0)

        coords = self._draw(counts, lengths, points, order)
        rings, polygons = _starts(lengths), np.arange(len(self) + 1, dtype=np.int64)
        self._check_drawn(coords, rings, polygons)
        return coords, (rings, polygons)

    def _reach(self) -> np.ndarray:
        return np.maximum(self._columns[-3], self._columns[-2])


class RingStore(CurvedStore):
    """
    Rings and wedges without holes, as GeoRing holds them: the longitude and
    latitude (and Z and M, where the layout has them) of the centre, then the
    inner and outer radius in meters, and the minimum and maximum angle in
    degrees. Six floats a ring.
    """

    __slots__ = ()

    shape_type = GeoRing
    _sizes = 4

    def _bounds_of(self, center: Coordinate, *sizes: float) -> _BOUNDS:
        return ring_bounds(center, *sizes)

    def _check_wedges(self, coords: np.ndarray, starts: np.ndarray, full: np.ndarray) -> None:
        """Raises ValueError for a wedge with one arc drawn with Z and the other without: no ring can mix them"""
        drawn = np.add.reduceat(~np.isnan(coords[:, 2]), starts[:-1], dtype=np.int64)
        mixed = np.flatnonzero(~full & (drawn > 0) & (drawn < np.diff(starts)))
        if len(mixed):
            # GeoRing.to_shapely refuses it too
            raise ValueError(
                f'The outline of {self.shape(int(mixed[0]))} cannot be drawn: Vincenty gives the '
                "arc of radius 0 its centre's Z, and the other arc has none"
            )

    def _outlines(self) -> Tuple[np.ndarray, _OFFSETS]:
        # As GeoRing._arc_bearings and _compute_ring_arrays, value for value. A
        # ring from 0 to 360 degrees has a second ring, its inner circle
        inner, outer, angle_min, angle_max = self._columns[-4:]
        steps = _whole(np.maximum(np.ceil((angle_max - angle_min) / 10), 10), 10, self)
        full = (angle_min == 0) & (angle_max == 360)
        # The outer arc's points, then the inner one's, each from the maximum angle back
        counts = 2 * (steps + 1)

        def points(rows: slice) -> Tuple[np.ndarray, np.ndarray]:
            own, arcs = counts[rows], np.repeat(steps[rows] + 1, 2)
            low, span = angle_min[rows], angle_max[rows] - angle_min[rows]
            at = np.repeat(arcs - 1, arcs) - _within(arcs)
            bearings = _exact('degrees')(
                math.pi * (np.repeat(low, own) + np.repeat(span / steps[rows], own) * at) / 180
            )
            return bearings, np.repeat(np.column_stack([outer[rows], inner[rows]]).ravel(), arcs)

        # A wedge: the outer arc, the inner one backwards, and the first point
        # again. A full ring: the outer circle and its first point, then the
        # inner circle's first point and that circle backwards
        lengths = counts + 1 + full

        def order(count: np.ndarray, length: np.ndarray) -> np.ndarray:
            # (A full ring's points are there twice for two of them, a wedge's for one)
            at, whole = _within(length), np.repeat(length - count == 2, length)
            arc = np.repeat(count // 2, length)
            return np.where(
                at < arc, at,
                np.where(whole, np.where(at < arc + 2, (at - arc) * arc, 3 * arc + 1 - at),
                         np.where(at < 2 * arc, 3 * arc - 1 - at, 0))
            )

        coords = self._draw(counts, lengths, points, order)
        of_rings = 1 + full
        rings = _starts(np.repeat(lengths // of_rings, of_rings))
        polygons = _starts(of_rings)
        self._check_drawn(coords, rings, polygons)
        if coords.shape[1] == 3:
            self._check_wedges(coords, rings[polygons], full)
        return coords, (rings, polygons)

    def _reach(self) -> np.ndarray:
        return self._columns[-3]

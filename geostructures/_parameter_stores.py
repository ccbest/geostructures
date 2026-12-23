"""
The parameter stores: boxes held as their two corners and circles as their
centre and radius, an array for each value, matched by position. Their
envelopes, bounds and outlines are worked out from those in array steps, and
are exactly the ones the shapes themselves give.
"""

__all__ = ['BoxStore', 'CircleStore', 'ParameterStore']

from functools import lru_cache
import math
from typing import Any, Callable, Dict, Optional, Tuple, Type, TypeVar

import numpy as np

from geostructures._base import BaseShape, _coordinate_arrays
from geostructures._bounds import _CAP_RADIUS_FACTOR, _cap_envelope, circle_bounds
from geostructures._const import EARTH_RADIUS_METERS
from geostructures._line_store import _FEW
from geostructures._point_store import _read_only
from geostructures._shapely_io import _shapely
from geostructures.coordinates import Coordinate
from geostructures.geodesic import _active_algorithm, _active_is_haversine
from geostructures.structures import (
    GeoBox, GeoCircle, _circle_bearings, _outline_array, _outline_points
)
from geostructures.time import GEOTIME_TYPE

_STORE = TypeVar('_STORE', bound='ParameterStore')
_FUNCTION = Callable[[np.ndarray], np.ndarray]

# Outlines are drawn for this many circles at a time, so the arrays worked with stay small
_BLOCK = 1 << 12


# ------------------------------------------------- numpy against Python's math

# numpy's name for each function a circle's envelope, bounds or outline takes, and math's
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
    range circles give it, close to zero, close to where it turns or ends, and
    those places themselves
    """
    rng = np.random.default_rng(42)
    end = {'arcsin': 1., 'radians': 180.}.get(name, math.pi)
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


# ------------------------------------------------------------------- the stores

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

    def _outlines(self) -> Tuple[np.ndarray, int]:
        """Every shape's closed outline, one after another, and the number of positions in each"""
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
        coords, size = self._outlines()
        # Made for this call, so given as it is rather than copied
        coords.flags.writeable = False
        rings = np.arange(len(self) + 1, dtype=np.int64)
        return coords, (rings * size, rings)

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

    def _outlines(self) -> Tuple[np.ndarray, int]:
        # As GeoBox.bounding_coords. A drawn corner has the north-west one's Z
        west, south, east, north = self._corners()
        lons, lats = (west, west, east, east, west), (north, south, south, north, north)
        has_z = 'z' in self._layout
        out = np.empty((len(self) * 5, 3 if has_z else 2))
        for k in range(5):
            out[k::5, 0], out[k::5, 1] = lons[k], lats[k]
            if has_z:
                out[k::5, 2] = self._columns[2 + (len(self._layout) if k == 2 else 0)]
        return out, 5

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


class CircleStore(ParameterStore):
    """
    Circles without holes, as GeoCircle holds them: the longitude and latitude
    (and Z and M, where the layout has them) of the centre, then the radius in
    meters. Three floats a circle.
    """

    __slots__ = ('_bounds', '_envelopes')

    shape_type = GeoCircle
    bounds_follow_algorithm = True
    _coordinates = 1
    _sizes = 1

    def __init__(self, *columns: np.ndarray, layout: str = 'xy'):
        super().__init__(*columns, layout=layout)
        # The bounds worked out so far, the geodesic algorithm they are for,
        # and which circles have them
        self._bounds: Optional[Tuple[object, np.ndarray, np.ndarray]] = None
        self._envelopes: Optional[np.ndarray] = None

    def _circles(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The longitude and latitude of each centre, and each radius"""
        return self._columns[0], self._columns[1], self._columns[-1]

    def _few(self, positions: Optional[np.ndarray]) -> bool:
        """Whether positions are few enough to read alone"""
        return positions is not None and len(positions) * _FEW < len(self)

    def _outlines(self) -> Tuple[np.ndarray, int]:
        if _active_is_haversine() and _outlines_match():
            coords = _outlines_by_array(*self._circles())
        else:
            coords = _outlines_by_circle(*self._circles(), self._columns[2] if 'z' in self._layout else None)
        size = len(_circle_bearings()) + 1
        undrawn = np.flatnonzero(np.isnan(coords[::size, :2]).any(axis=1))
        if len(undrawn):
            # Shapely refuses the ring GeoCircle.to_shapely gives it here too
            raise ValueError(
                f'The outline of {self.shape(int(undrawn[0]))} cannot be drawn: it starts at a pole, '
                'where rounding leaves it without a position'
            )
        return coords, size

    def bounds(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The bounds of each circle, or of those at positions, as an (n, 4)
        array equal to each GeoCircle.bounds under the active geodesic
        algorithm, for which they are kept. Under Haversine every circle's are
        worked out together; the others search for each circle's (about 0.2 ms),
        so only those asked for are.
        """
        algorithm = _active_algorithm()
        held = self._bounds
        if held is None or held[0] is not algorithm:
            if _active_is_haversine():
                if self._few(positions):
                    return _circle_bounds(*(x[positions] for x in self._circles()))
                held = algorithm, _circle_bounds(*self._circles()), np.ones(len(self), dtype=bool)
            else:
                held = algorithm, np.empty((len(self), 4)), np.zeros(len(self), dtype=bool)
            self._bounds = held
        _, bounds, known = held
        missing = ~known if positions is None else ~known[positions]
        if missing.any():
            rows = np.flatnonzero(missing) if positions is None else np.unique(positions[missing])
            lons, lats, radii = self._circles()
            for i in rows.tolist():
                bounds[i] = circle_bounds(Coordinate(float(lons[i]), float(lats[i])), float(radii[i]))
                known[i] = True
        return _read_only(bounds) if positions is None else bounds[positions]

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """As ParameterStore.envelopes; every circle's are kept once worked out"""
        if self._envelopes is None:
            if self._few(positions):
                return _circle_envelopes(*(x[positions] for x in self._circles()))
            self._envelopes = _read_only(_circle_envelopes(*self._circles()))
        return self._envelopes if positions is None else self._envelopes[positions]

    def geometries(self) -> np.ndarray:
        shapely = _shapely()
        coords, (rings, polygons) = self.ragged()
        if coords.shape[1] == 2:
            return shapely.from_ragged_array(shapely.GeometryType.POLYGON, coords, (rings, polygons))
        # Only some may be drawn with Z, and the others' polygons are 2D
        size = len(_circle_bearings()) + 1
        with_z = ~np.isnan(coords[::size, 2])
        out = np.empty(len(self), dtype=object)
        for rows, width in ((with_z, 3), (~with_z, 2)):
            count = np.arange(rows.sum() + 1)
            out[rows] = shapely.from_ragged_array(
                shapely.GeometryType.POLYGON,
                np.ascontiguousarray(coords[np.repeat(rows, size), :width]), (count * size, count)
            )
        return out

    def shape(
        self, i: int, dt: Optional[GEOTIME_TYPE] = None, properties: Optional[Dict] = None
    ) -> GeoCircle:
        return GeoCircle(self._coordinate(i), float(self._columns[-1][i]), dt=dt, properties=properties)

# geostructures/structures.py
# pylint: disable=C0302
"""
Geospatial shape representations, for use with earth-surface calculations
"""

from __future__ import annotations

__all__ = [
    'GeoBox', 'GeoCircle', 'GeoEllipse', 'GeoLineString', 'GeoPoint', 'GeoPolygon',
    'GeoRing', 'PolygonBase'
]

from abc import ABC
import copy
from functools import cached_property
import math
import statistics
from typing import cast, Any, Callable, Dict, Iterable, List, Optional, Tuple, Sequence, TYPE_CHECKING

import numpy as np
from pydantic import validate_call

from geostructures import LOGGER
from geostructures._const import COORDINATE_TOLERANCE
from geostructures._base import (
    _RE_COORD, _RE_LINEAR_RING, _RE_POINT_WKT, _RE_POLYGON_WKT,
    _RE_LINESTRING_WKT, BaseShape, LineLikeMixin, PointLikeMixin, PolygonLikeMixin,
    SingleShapeBase, SimpleShapeMixin, _coordinate_arrays
)
from geostructures._bounds import circle_bounds, ellipse_bounds, ring_bounds
from geostructures._vertex_storage import (
    ArrayCoordinates, ArrayStorageMixin, checked_array, lon_lat_lists, position_view,
    ring_is_counter_clockwise, value_rows,
)
from geostructures.time import GEOTIME_TYPE
from geostructures.coordinates import Coordinate
from geostructures.geodesic import (
    _active_algorithm, _active_is_haversine, _haversine_destination_array, bearing_degrees,
    destination_point,
    distance_meters,
)
from geostructures._geometry import (
    convert_trig_angle, do_edges_intersect, ensure_edge_bounds,
    is_counter_clockwise, minimum_bounding_circle, polygon_centroid,
)
from geostructures.utils.functions import get_dt_from_geojson_props, is_sub_list
from geostructures.utils.logging import warn_once
from geostructures.utils.conditional_imports import import_optional


if TYPE_CHECKING:  # pragma: no cover
    import shapefile


def _circle_bearings(k: int = 36) -> List[float]:
    """The bearings (degrees) of the k points a circle's outline is drawn with"""
    return [math.degrees(math.pi * 2 / k * i) for i in range(k, 0, -1)]


def _outline_points(
    center: Coordinate, bearings: List[float], distances: List[float]
) -> List[Coordinate]:
    """
    The points at each bearing (degrees) and distance (meters) from center.
    Every curved outline is drawn here, so bounding_coords(), to_shapely()
    and bulk conversion all get the same coordinates. Under Haversine the
    points come from one numpy call.
    """
    if _active_is_haversine():
        lons, lats = _haversine_destination_array(
            center, np.asarray(bearings, dtype=float), np.asarray(distances, dtype=float)
        )
        return [Coordinate(lon, lat) for lon, lat in zip(lons.tolist(), lats.tolist())]

    return [
        destination_point(center, bearing, distance)
        for bearing, distance in zip(bearings, distances)
    ]


def _counter_clockwise(ring: List[Coordinate]) -> List[Coordinate]:
    """
    A ring read from a shapefile, turned counter-clockwise as GeoPolygon
    holds it. Esri draws an outer ring clockwise, the opposite of GeoJSON's
    right hand rule, so it is reversed here rather than with a warning.
    """
    return ring if is_counter_clockwise(ring) else ring[::-1]


def _pyshp_polygons(shape: shapefile.Shape, polygons: List[Any]) -> List[List[List[Coordinate]]]:
    """
    The rings of a pyshp shape's polygons as Coordinates, counter-clockwise and
    each vertex with its own Z and M. polygons is what the shape's
    __geo_interface__ gives. It groups the rings into polygons, so they may not
    be in the order of the file, which is the order of shape.z and shape.m.
    """
    z, m = getattr(shape, 'z', None), getattr(shape, 'm', None)
    if z is None and m is None:
        return [
            [_counter_clockwise([Coordinate(*xy) for xy in ring]) for ring in polygon]
            for polygon in polygons
        ]

    # Where each ring starts in the file. Rings with the same positions are
    # grouped in the order of the file, so the first one left is the right one.
    starts: Dict[Tuple, List[int]] = {}
    ends = [*shape.parts[1:], len(shape.points)]
    for start, end in zip(shape.parts, ends):
        starts.setdefault(tuple(tuple(x) for x in shape.points[start:end]), []).append(start)

    def ring_coordinates(ring: List[Tuple[float, float]]) -> List[Coordinate]:
        start = starts[tuple(ring)].pop(0)
        zs, ms = (iter(() if x is None else x[start:start + len(ring)]) for x in (z, m))
        return _counter_clockwise(
            [Coordinate(*xy, z=next(zs, None), m=next(ms, None)) for xy in ring]
        )

    return [[ring_coordinates(ring) for ring in polygon] for polygon in polygons]


def _pyshp_rings(shape: PolygonLikeMixin, has_z: bool, has_m: bool) -> List[List[List[float]]]:
    """
    The rings of a polygon-like shape as pyshp's poly (neither has_z nor
    has_m), polym (has_m only) and polyz take them: each vertex's Z and M in
    the place the record has for it, and left out where it has none.

    A vertex without a Z is given 0 in a record with Z, as pyshp would. The
    vertices drawn around a circle, ellipse or full ring carry no Z, so they
    are given its center's, also where that shape is a hole.
    """
    def missing_z(polygon: PolygonLikeMixin) -> float:
        if not has_z or not isinstance(polygon, (GeoCircle, GeoEllipse, GeoRing)):
            return 0.
        z = polygon.centroid.z
        return 0. if z is None else z

    def vertex(coord: Coordinate, no_z: float) -> List[float]:
        out = [coord.longitude, coord.latitude]
        if has_z:
            out.append(no_z if coord.z is None else coord.z)
        if (has_z or has_m) and coord.m is not None:
            out.append(coord.m)
        return out

    rings = shape.linear_rings()
    # A full ring's inner circle comes between its outline and its holes
    owners = [shape] * (len(rings) - len(shape.holes)) + list(shape.holes)
    # Note: ESRI defines right hand rule as opposite of GeoJSON
    return [
        [vertex(coord, no_z) for coord in ring[::-1]]
        for ring, no_z in zip(rings, map(missing_z, owners))
    ]


def _outline_array(
    center: Coordinate, bearings: List[float], distances: List[float], closed: bool = False
) -> np.ndarray:
    """
    The positions of _outline_points(center, bearings, distances) under
    Haversine, as an (n, 2) float array, without creating Coordinates. Values
    are wrapped exactly as Coordinate wraps them. With closed, the first
    position is repeated at the end.
    """
    lons, lats = _haversine_destination_array(
        center, np.asarray(bearings, dtype=float), np.asarray(distances, dtype=float)
    )
    if lons.min() < -180 or lons.max() >= 180 or lats.min() < -90 or lats.max() > 90:
        # Some need wrapping, as Coordinate would wrap them
        lons, lats, _ = _coordinate_arrays(lons, lats)

    n = len(lons)
    out = np.empty((n + 1 if closed else n, 2))
    out[:n, 0] = lons
    out[:n, 1] = lats
    if closed:
        out[n] = out[0]
    return out


def _position_array(coords: Sequence[Coordinate]) -> Optional[np.ndarray]:
    """
    The positions of coords (see Coordinate.to_position) as a float array, or
    None if they are empty or mix 2D and 3D
    """
    if not coords:
        return None

    # One flat list is cheaper to convert than a list of positions. Its length
    # is the count times the first position's length only when every position
    # has that length
    dim = 2 if coords[0].z is None else 3
    values: List[float] = []
    for coord in coords:
        values += coord.to_position()
    if len(values) != len(coords) * dim:
        return None
    return np.array(values, dtype=np.float64).reshape(-1, dim)


def _read_only_rings(rings: Sequence[Optional[np.ndarray]]) -> Optional[List[np.ndarray]]:
    """
    The rings, marked read-only, if every ring exists and all share one
    dimension; otherwise None
    """
    first = rings[0] if rings else None
    if first is None:
        return None
    for ring in rings:
        if ring is None or ring.shape[1] != first.shape[1]:
            return None
        ring.flags.writeable = False
    return cast(List[np.ndarray], list(rings))


def _cached_vertex_arrays(shape: BaseShape, compute: Callable[[], Any]) -> Any:
    """
    The shape's cached vertex arrays, computed with compute() when absent or
    drawn under a different geodesic algorithm. Written to __dict__ directly;
    this is a cache, not a mutation.
    """
    algorithm = _active_algorithm()
    cached = shape.__dict__.get('_vertex_arrays')
    if cached is not None and cached[0] is algorithm:
        return cached[1]
    arrays = compute()
    shape.__dict__['_vertex_arrays'] = (algorithm, arrays)
    return arrays


class PolygonBase(SingleShapeBase, PolygonLikeMixin, ABC):

    def __init__(
        self,
        holes: Optional[Sequence[PolygonLikeMixin]] = None,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
    ):
        super().__init__(dt=dt, properties=properties)
        self.__dict__['holes'] = tuple(holes or ())
        if any(x.holes for x in self.holes):
            raise ValueError('Holes cannot themselves contain holes.')

    @property
    def __geo_interface__(self):
        return {
            'type': 'Polygon',
            'coordinates': [
                [coord.to_position() for coord in ring]
                for ring in self.linear_rings()
            ]
        }

    @cached_property
    def area(self):
        import_optional('pyproj')
        from pyproj import Geod

        geod = Geod(ellps="WGS84")
        area, _ = geod.geometry_area_perimeter(self.to_shapely())
        return abs(area)

    @property
    def has_m(self) -> bool:
        # Default behavior - derived coordinates do not inherit M. Overriden in GeoPolygon
        return False

    @property
    def has_z(self) -> bool:
        # If the centroid has a Z value, any derived coordinates should as well
        return self.centroid.z is not None

    def bounding_edges(self, **kwargs) -> List[Tuple[Coordinate, Coordinate]]:
        # bounding_coords is self-closing, so zipping it against its own tail
        # produces the whole ring - appending the first coordinate again would
        # tack on a zero-length edge
        bounding_coords = self.bounding_coords(**kwargs)
        return list(zip(bounding_coords, bounding_coords[1:]))

    def _compute_ring_arrays(self, k: Optional[int]) -> Optional[List[np.ndarray]]:
        """The rings for _ring_arrays, built from linear_rings()"""
        rings = self.linear_rings(k=k) if k is not None else self.linear_rings()
        return _read_only_rings([_position_array(ring) for ring in rings])

    def contains_shape(self, shape: BaseShape, **kwargs) -> bool:
        from geostructures.typing import MultiShape, PointLike, PolygonLike, LineLike

        if isinstance(shape, MultiShape):
            for subshape in shape.geoshapes:
                if not self.contains_shape(subshape):
                    return False
            return True

        if isinstance(shape, PointLike):
            return self.contains_coordinate(shape.centroid)

        s_edges = self.edges(**kwargs)
        o_edges = shape.edges(**kwargs) if isinstance(shape, PolygonLike) else [cast(LineLike, shape).segments]
        if do_edges_intersect(
            [x for edge_ring in s_edges for x in edge_ring],
            [x for edge_ring in o_edges for x in edge_ring]
        ):
            # At least one edge pair intersects - cannot be contained
            return False

        # No edges intersect, so make sure one point along the boundary is
        # contained
        return o_edges[0][0][0] in self

    def edges(self, **kwargs) -> List[List[Tuple[Coordinate, Coordinate]]]:
        """
        Returns lists of edges, defined as a 2-tuple (start and end) of coordinates, for the
        outer boundary as well as holes in the polygon.

        Operates similar to the `bounding_edges` method but includes information about holes
        in the shape.

        Using discrete coordinates to represent a continuous curve implies some level of data
        loss. You can minimize this loss by specifying k, which represents the number of
        points drawn.

        Does not include information about holes - see the edges method.

        Keyword Args:
            k: (int)
                For shapes with smooth curves, increasing k increases the number of
                points generated along the curve

        Returns:
            Lists of 2-tuples representing edges. The first list will always represent
            the shape's boundary, and any following lists will represent holes.
        """
        rings = self.linear_rings(**kwargs)
        return [
            list(zip(ring, ring[1:]))
            for ring in rings
        ]

    def _hole_arrays(self, k: Optional[int]) -> List[Optional[np.ndarray]]:
        """The holes' rings as linear_rings() orders them, as position arrays"""
        kwargs = {'k': k} if k is not None else {}
        return [
            _position_array(list(reversed(shape.bounding_coords(**kwargs))))
            for shape in self.holes
        ]

    def intersects_shape(self, shape: BaseShape, **kwargs) -> bool:
        from geostructures.typing import MultiShape, PointLike, PolygonLike, LineLike

        if isinstance(shape, MultiShape):
            for subshape in shape.geoshapes:
                if self.intersects_shape(subshape, **kwargs):
                    return True

            return False

        if isinstance(shape, PointLike):
            return shape in self

        s_edges = self.edges(**kwargs)
        o_edges = shape.edges(**kwargs) if isinstance(shape, PolygonLike) else [cast(LineLike, shape).segments]
        if do_edges_intersect(
            [x for edge_ring in s_edges for x in edge_ring],
            [x for edge_ring in o_edges for x in edge_ring]
        ):
            # At least one edge pair intersects
            return True

        # If no edges intersect, one shape could still contain the other
        # which counts as intersection. Have to use a point from the boundary
        # because the centroid may fall in a hole
        return o_edges[0][0][0] in self or s_edges[0][0][0] in shape

    def linear_rings(self, **kwargs) -> List[List[Coordinate]]:
        return [
            self.bounding_coords(**kwargs),
            *[list(reversed(shape.bounding_coords(**kwargs))) for shape in self.holes]
        ]

    def _ring_arrays(self, k: Optional[int] = None) -> Optional[List[np.ndarray]]:
        """
        The rings of linear_rings(), outer ring first, each a read-only float
        array holding exactly its coordinates' positions (longitude, latitude,
        and Z when present; never M). None when the positions are empty or
        mix 2D and 3D.

        The default outline is cached, and redrawn if the geodesic algorithm
        has changed since; with k given, the rings are drawn fresh and not
        cached.
        """
        if k is not None:
            return self._compute_ring_arrays(k)
        return _cached_vertex_arrays(self, lambda: self._compute_ring_arrays(None))

    def to_geo_interface(self, **kwargs):
        return {
            'type': 'Polygon',
            'coordinates': [
                [coord.to_position() for coord in ring]
                for ring in self.linear_rings(k=kwargs.get('k'))
            ],
            **({'bbox': self.bounds} if kwargs.get('include_bbox') else {})
        }

    def to_pyshp(self, writer):
        has_z, has_m = self.has_z, self.has_m
        formatted = _pyshp_rings(self, has_z, has_m)
        if has_m and not has_z:
            return writer.polym(formatted)
        if has_z:
            return writer.polyz(formatted)
        return writer.poly(formatted)

    def _to_shapely(self):
        """
        Converts the geoshape into a Shapely shape.
        """
        import_optional('shapely')
        import shapely
        arrays = self._ring_arrays()
        if arrays is not None:
            # What shapely.geometry.Polygon(shell, holes) does with non-empty
            # numeric arrays, without its checks on the input's type
            return shapely.polygons(
                shapely.linearrings(arrays[0]),
                holes=[shapely.linearrings(ring) for ring in arrays[1:]] or None,
            )

        rings = self.linear_rings()
        holes = []
        if len(rings) > 1:
            holes = rings[1:]

        return shapely.geometry.Polygon(
            [x.to_position() for x in rings[0]],
            holes=[[x.to_position() for x in ring] for ring in holes]
        )

    def to_wkt(self, **kwargs) -> str:
        """
        Converts the shape to its WKT string representation

        Keyword Args:
            Arguments to be passed to the .bounding_coords() method. Reference
            that method for a list of corresponding kwargs.

        Returns:
            str
        """
        rings = self.linear_rings(**kwargs)
        zm = self._wkt_zm_designator(coord for ring in rings for coord in ring)
        bbox_str = ', '.join(
            [self._linear_ring_to_wkt(ring) for ring in rings]
        )
        return f'POLYGON{zm}({bbox_str})'


class GeoPolygon(ArrayStorageMixin, PolygonBase, SimpleShapeMixin):

    """
    A Polygon, as expressed by an ordered list of Coordinates. The final Coordinate
    must be identical to the first Coordinate.

    Args:
        outline: (List[Coordinate])
            A list of coordinates that define the outside edges of the polygon

        holes: (List[Coordinate])
            Additional lists of coordinates representing holes in the polygon

        dt: (datetime | TimeInterval | None)


        properties: dict
            Additional properties that describe this geoshape.

    """

    # A tuple of Coordinates. Polygons read from arrays (see _from_array) build
    # it on first read; others hold it from creation
    outline = ArrayCoordinates()
    _coordinate_attr = 'outline'

    @validate_call(config={'arbitrary_types_allowed': True})
    def __init__(
        self,
        outline: List[Coordinate],
        holes: Optional[Sequence[PolygonLikeMixin]] = None,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
        _is_hole: bool = False,
    ):
        super().__init__(holes=holes, dt=dt, properties=properties)

        if not outline[0] == outline[-1]:
            LOGGER.warning(
                'Polygon outlines must be self-closing; your final point will be '
                'connected to your starting point.'
            )
            outline = [*outline, outline[0]]

        if not is_counter_clockwise(outline) ^ _is_hole:
            warn_once(
                'Polygon violates the right hand rule. Inverting coordinate '
                'order; this warning will not repeat.'
            )
            outline = outline[::-1]

        self.__dict__['outline'] = tuple(outline)

    def __eq__(self, other):
        if not isinstance(other, GeoPolygon):
            return False

        if not self.dt == other.dt:
            return False

        # Determine if self.outline matches any (forward or backward) rotation of
        # other.outline
        if self._outline_length() != other._outline_length():
            return False  # Can't match if not the same number of points

        if self._canonical() != other._canonical():
            return False

        # holes – treat each as its own canonical ring
        return {h.to_polygon()._canonical() for h in self.holes} == \
            {h.to_polygon()._canonical() for h in other.holes}

    def __hash__(self):
        # Hash the canonical form so that equal polygons (which __eq__
        # treats as rotation- and orientation-invariant) hash identically
        return hash((self._canonical(), self.dt))

    def __repr__(self):
        return f'<GeoPolygon of {self._outline_length() - 1} coordinates>'

    @cached_property
    def bounds(self) -> Tuple[float, float, float, float]:
        lons, lats = self._lon_lat_lists()
        return min(lons), min(lats), max(lons), max(lats)

    @cached_property
    def centroid(self):
        # has_z is True when *any* coordinate carries a Z value, so take the first
        # one present - the first coordinate's Z may be None
        stored = self._stored_array()
        if stored is not None:
            # Every row of a stored array has a Z value, or none does
            z = float(stored[0][0, 2]) if 'z' in stored[1] else None
        else:
            z = next((x.z for x in self.outline if x.z is not None), None)
        return Coordinate(*polygon_centroid([self.bounding_coords()]), z=z)

    @property
    def has_m(self) -> bool:
        stored = self._stored_array()
        if stored is not None:
            return 'm' in stored[1]
        return any(x.m is not None for x in self.outline)

    @property
    def has_z(self) -> bool:
        stored = self._stored_array()
        if stored is not None:
            return 'z' in stored[1]
        return any(x.z is not None for x in self.outline)

    def _before_assign(self, names: Iterable[str]) -> None:
        if 'holes' in names and '_coords' in self.__dict__:
            # A polygon holding an array is taken to be as its store made it
            # (see LazyStored.changed), so one given other holes keeps its
            # outline as Coordinates instead
            self.outline  # pylint: disable=pointless-statement
            del self.__dict__['_coords'], self.__dict__['_coords_layout']
        super()._before_assign(names)

    def _canonical(self):
        """Return rotation- & orientation-invariant tuple of (lon,lat,z?) tuples."""
        stored = self._stored_array()
        if stored is not None:
            # The rows are the values of to_float(), in its order
            coords = [tuple(row) for row in stored[0][:-1].tolist()]
        else:
            coords = [c.to_float() for c in self.bounding_coords()[:-1]]  # drop duplicate last
        n = len(coords)
        i0 = min(range(n), key=lambda i: coords[i])  # lexicographically min
        fwd = tuple(coords[(i0 + k) % n] for k in range(n))
        rev = tuple(coords[(i0 - k) % n] for k in range(n))
        return min(fwd, rev)  # now compares plain tuples

    @staticmethod
    def _point_in_polygon(
            coord: Coordinate,
            polygon: Sequence[Coordinate],
            include_boundary: bool = False,
    ) -> bool:
        """
        Tests whether a point is in the polygon. From the point, draws
        a straight line along the latitude and determines how many sides
        of the polygon intersect with it. If there are an odd number of
        intersections, the point is in the polygon.

        Notes:
            Use __contains__ instead of calling this function directly,
            because it handles common-sense methods to filter out points
            that are definitely not in the polygon.

        Args:
            coord:
                A Coordinate

            polygon:
                A list of coordinates (self-closing) representing a linear ring

            include_boundary:
                Whether points lying exactly on the polygon boundary count
                as contained

        Returns:
            bool
        """
        test_lat = coord.latitude
        _intersections = 0
        for edge in zip(polygon, [*polygon[1:], polygon[0]]):
            # Adjust edges if they cross the antimeridian
            start, end = ensure_edge_bounds(edge[0], edge[1])
            lat_a, lat_b = start.latitude, end.latitude
            lon_a, lon_b = start.longitude, end.longitude

            # Shift the test point into the edge's longitudinal frame, in case
            # the edge was unbounded across the antimeridian
            p_lon = coord.longitude
            mid_lon = (lon_a + lon_b) / 2
            if p_lon - mid_lon > 180:
                p_lon -= 360
            elif mid_lon - p_lon > 180:
                p_lon += 360

            if lat_a == lat_b:
                # Horizontal edge; the ray can only lie along it, never cross it
                if lat_a == test_lat and min(lon_a, lon_b) <= p_lon <= max(lon_a, lon_b):
                    # Test point lies on this edge
                    return include_boundary
                continue

            # Longitude at which the edge's line crosses the test latitude
            lon_cross = lon_a + (test_lat - lat_a) * (lon_b - lon_a) / (lat_b - lat_a)

            if (
                min(lat_a, lat_b) <= test_lat <= max(lat_a, lat_b)
                and math.isclose(lon_cross, p_lon, abs_tol=COORDINATE_TOLERANCE)
            ):
                # Test point lies on this edge
                return include_boundary

            # Count edges crossed by the eastward ray using a half-open rule,
            # so an edge endpoint exactly at the test latitude is attributed
            # to only one of its two adjacent edges
            if (lat_a > test_lat) != (lat_b > test_lat) and lon_cross > p_lon:
                _intersections += 1

        return _intersections % 2 != 0

    def bounding_coords(self, **kwargs) -> List[Coordinate]:
        return list(self.outline)

    def circumscribing_circle(self) -> 'GeoCircle':
        return GeoCircle(*minimum_bounding_circle(self.outline[:-1]), dt=self.dt)

    def _compute_ring_arrays(self, k: Optional[int]) -> Optional[List[np.ndarray]]:
        stored = self._stored_array()
        if stored is None:
            return super()._compute_ring_arrays(k)

        # Views of the stored arrays, so nothing is copied; holes are reversed,
        # as linear_rings() reverses them
        kwargs = {'k': k} if k is not None else {}
        rings: List[Optional[np.ndarray]] = [position_view(*stored)]
        for hole in self.holes:
            hole_stored = hole._stored_array() if isinstance(hole, GeoPolygon) else None
            rings.append(
                position_view(*hole_stored)[::-1] if hole_stored is not None
                else _position_array(list(reversed(hole.bounding_coords(**kwargs))))
            )
        return _read_only_rings(rings)

    def contains_coordinate(self, coord: Coordinate) -> bool:
        # First see if the point even falls inside the circumscribing rectangle
        min_lon, min_lat, max_lon, max_lat = self.bounds
        if not (
            min_lon <= coord.longitude <= max_lon and
            min_lat <= coord.latitude <= max_lat
        ):
            # Falls outside rectangle - not in polygon
            return False

        # If not inside outline, no need to continue
        if not self._point_in_polygon(coord, self.outline):
            return False

        for hole in self.holes:
            if coord in hole:
                return False

        return True

    def copy(self):
        stored = self._stored_array()
        if stored is not None:
            # Closed and oriented again, without _is_hole, as the constructor
            # does below
            return GeoPolygon._from_array(
                *stored,
                holes=self.holes,
                dt=self.dt.copy() if self.dt else None,
                properties=copy.deepcopy(self._properties)
            )
        return GeoPolygon(
            list(self.outline),
            holes=self.holes,
            dt=self.dt.copy() if self.dt else None,
            properties=copy.deepcopy(self._properties)
        )

    @classmethod
    def _from_array(
        cls,
        array: np.ndarray,
        layout: str,
        holes: Optional[Sequence[PolygonLikeMixin]] = None,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
        _is_hole: bool = False,
    ) -> 'GeoPolygon':
        """
        Creates a polygon that stores its outline as the array and builds its
        Coordinates only when outline is first read. The outline is closed and
        oriented exactly as the constructor closes and orients it, with the
        same warnings. For use inside the package only.

        Args:
            array:
                An (n, d) float64 array of the outline's vertices, its columns
                named by layout. Values outside Coordinate's range are wrapped
                as Coordinate wraps them. Its values are never changed: the
                array is marked read-only, and kept when it needs no wrapping,
                closing, reversing or copying.

            layout:
                'xy', 'xyz', 'xym' or 'xyzm'

            holes, dt, properties, _is_hole:
                As for GeoPolygon

        Raises:
            ValueError: for an array that is not float64 of shape (n, d) with
                the layout's width, or whose rows a Coordinate could not hold
                exactly (none, non-finite longitudes or latitudes, NaN Z or M);
                and for holes that contain holes
        """
        return cls._from_stored(
            checked_array(array, layout), layout,
            holes=holes, dt=dt, properties=properties, _is_hole=_is_hole
        )

    @classmethod
    def _from_store(
        cls,
        rings: List[np.ndarray],
        layout: str,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
        others: Sequence[PolygonLikeMixin] = (),
    ) -> 'GeoPolygon':
        """
        A polygon of the rings of a PolygonStore, its outline first, kept as
        they are and not checked: the store has already put every one in the
        form _from_array would. others are the holes that are not among the
        rings, which come after those that are. For its use only.
        """
        holes = [*(cls._new_with_array(ring, layout) for ring in rings[1:]), *others]
        return cls._new_with_array(rings[0], layout, holes=holes, dt=dt, properties=properties)

    @classmethod
    def _from_stored(
        cls,
        stored: np.ndarray,
        layout: str,
        holes: Optional[Sequence[PolygonLikeMixin]] = None,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
        _is_hole: bool = False,
    ) -> 'GeoPolygon':
        """
        _from_array, for an array prepare_array (or read_geometry) has
        already prepared with this layout; it is not checked again
        """
        # Created first, so its checks run before the warnings below, as in
        # the constructor
        shape = cls._new_with_array(stored, layout, holes=holes, dt=dt, properties=properties)

        if stored[0].tolist() != stored[-1].tolist():
            LOGGER.warning(
                'Polygon outlines must be self-closing; your final point will be '
                'connected to your starting point.'
            )
            stored = np.concatenate([stored, stored[:1]])

        if not ring_is_counter_clockwise(stored) ^ _is_hole:
            warn_once(
                'Polygon violates the right hand rule. Inverting coordinate '
                'order; this warning will not repeat.'
            )
            stored = np.ascontiguousarray(stored[::-1])

        stored.flags.writeable = False
        shape.__dict__['_coords'] = stored
        return shape

    @classmethod
    def from_geojson(
        cls,
        gjson: Dict[str, Any],
        time_start_property: str = 'datetime_start',
        time_end_property: str = 'datetime_end',
        time_format: Optional[str] = None,
    ):
        """
        Creates a GeoPolygon from a GeoJSON polygon.

        Args:
            gjson:
                A geojson dictionary

            time_start_property:
                The geojson property containing the start time, if available

            time_end_property:
                The geojson property containing hte ned time, if available

            time_format: (Optional)
                The format of the timestamps in the above time fields.

        Returns:
            GeoPolygon
        """
        from geostructures.typing import PolygonLike

        if 'coordinates' in gjson:
            geom = gjson
        else:
            geom = gjson.get('geometry', {})

        if not geom.get('type') == 'Polygon':
            raise ValueError(
                f'Geometry represents a {geom.get("type")}; expected Polygon.'
            )

        rings = []
        for ring in geom.get('coordinates', []):
            rings.append(
                [Coordinate(**dict(zip(('longitude', 'latitude', 'z'), x))) for x in ring]
            )

        holes: List[PolygonLike] = []
        if len(rings) > 1:
            holes = [GeoPolygon(ring) for ring in rings[1:]]

        # A copy, so taking the time keys out leaves the caller's dict as it was
        properties = dict(gjson.get('properties') or {})
        dt = get_dt_from_geojson_props(
            properties,
            time_start_property,
            time_end_property,
            time_format
        )

        return GeoPolygon(rings[0], holes=holes, dt=dt, properties=properties)

    @classmethod
    def from_h3_geohash(
        cls,
        geohash: str,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None
    ) -> 'GeoPolygon':
        """
        Create a GeoPolygon from a H3 geohash

        Args:
            geohash:
                An H3 geohash, e.g. "88754e6499fffff"

            dt:
                Optional time bounds (presented as a datetime or geostructures.TimeInterval)

            properties:
                Optional additional properties to associate to the shape

        Returns:
            GeoPolygon
        """
        from geostructures.geohash import h3_to_geopolygon

        return h3_to_geopolygon(geohash, dt, properties)

    @classmethod
    def from_niemeyer_geohash(
        cls,
        geohash: str,
        base: int,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None
    ):
        """
        Convert a Niemeyer geohash to its representative rectangle (a centroid with
        a corresponding error margin).

        Args:
            geohash:
                A Niemeyer geohash

            base:
                the base of the geohash; one of 16, 32, 64

            dt: (Default None)
                The time bound to assign to the GeoPolygon. Use datetime for a time instant
                or TimeInterval (from geostructures.time) for a span of time

            properties: (Default None)
                Any additional properties to assign to the resulting GeoPolygon

        Returns:
            GeoPolygon
        """
        from geostructures.geohash import niemeyer_to_geobox

        return niemeyer_to_geobox(geohash, base, dt, properties).to_polygon()

    @classmethod
    def from_pyshp(
        cls,
        shape: shapefile.Shape,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None
    ):
        """
        Create a GeoPolygon from a pyshyp polygon.

        Args:
            shape:
                A polygon from the pyshp library

            dt:
                Optional time bounds (presented as a datetime or geostructures.TimeInterval)

            properties:
                Optional additional properties to associate to the shape

        Returns:
            GeoPolygon
        """
        linear_rings, = _pyshp_polygons(shape, [shape.__geo_interface__.get('coordinates', [])])
        holes = None if len(linear_rings) == 1 else [GeoPolygon(x) for x in linear_rings[1:]]
        return GeoPolygon(
            linear_rings[0],
            holes=holes,
            dt=dt,
            properties=properties
        )

    @classmethod
    def from_wkt(
        cls,
        wkt_str: str,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None
    ) -> 'GeoPolygon':
        """Create a GeoPolygon from a wkt string"""
        if not _RE_POLYGON_WKT.match(wkt_str):
            raise ValueError(f'Invalid WKT Polygon: {wkt_str}')

        linear_rings = _RE_LINEAR_RING.findall(wkt_str)
        coords = cls._parse_wkt_linear_ring(wkt_str, linear_rings[0])

        holes = []
        if len(linear_rings) > 1:
            holes = [
                GeoPolygon(cls._parse_wkt_linear_ring(wkt_str, linear_ring))
                for linear_ring in linear_rings[1:]
            ]

        return GeoPolygon(coords, holes=holes or None, dt=dt, properties=properties)

    def _lon_lat_lists(self) -> Tuple[List[float], List[float]]:
        """The outline's longitudes and latitudes, as lists of floats"""
        stored = self._stored_array()
        if stored is not None:
            return lon_lat_lists(stored[0])
        # Slice to lon/lat; to_float() may also carry Z/M values
        lons, lats = cast(
            Tuple[Tuple[float, ...], Tuple[float, ...]],
            zip(*[y.to_float()[:2] for y in self.outline])
        )
        return list(lons), list(lats)

    def _outline_length(self) -> int:
        """The number of coordinates in the outline"""
        stored = self._stored_array()
        return len(stored[0]) if stored is not None else len(self.outline)

    def to_polygon(self, **_):
        return self


class GeoBox(PolygonBase):

    """
    A Box (or Square), as expressed by the Northwest and Southeast corners.

    Args:
        nw_bound: (Coordinate)
            The Northwest corner of the box

        se_bound: (Coordinate)
            The Southeast corner of the box

    """

    nw_bound: Coordinate
    se_bound: Coordinate

    @validate_call(config={'arbitrary_types_allowed': True})
    def __init__(
        self,
        nw_bound: Coordinate,
        se_bound: Coordinate,
        holes: Optional[Sequence[PolygonLikeMixin]] = None,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
    ):
        super().__init__(holes=holes, dt=dt, properties=properties)
        if nw_bound.longitude > se_bound.longitude:
            raise ValueError(
                'The northwest corner must lie west of the southeast corner; boxes '
                'spanning the antimeridian are not supported'
            )
        if nw_bound.latitude < se_bound.latitude:
            raise ValueError('The northwest corner must lie north of the southeast corner')

        self.__dict__['nw_bound'] = nw_bound
        self.__dict__['se_bound'] = se_bound

    def __eq__(self, other):
        if not isinstance(other, GeoBox):
            return False

        return (
            self.nw_bound == other.nw_bound
            and self.se_bound == other.se_bound
            and self.dt == other.dt
        )

    def __hash__(self):
        return hash((self.nw_bound, self.se_bound, self.dt))

    def __repr__(self):
        return f'<GeoBox {self.nw_bound.to_float()} - {self.se_bound.to_float()}>'

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        return (
            self.nw_bound.longitude, self.se_bound.latitude,
            self.se_bound.longitude, self.nw_bound.latitude
        )

    @property
    def centroid(self) -> Coordinate:
        _nw = self.nw_bound.to_float()
        _se = self.se_bound.to_float()
        z = self.nw_bound.z if self.nw_bound.z is not None else self.se_bound.z
        return Coordinate(
            statistics.mean([_nw[0], _se[0]]),
            statistics.mean([_nw[1], _se[1]]),
            z=z
        )

    def bounding_coords(self, **kwargs) -> List[Coordinate]:
        _nw = self.nw_bound.to_float()
        _se = self.se_bound.to_float()
        z = self.nw_bound.z if self.nw_bound.z is not None else self.se_bound.z

        # Is self-closing
        return [
            self.nw_bound,
            Coordinate(_nw[0], _se[1], z=z),
            self.se_bound,
            Coordinate(_se[0], _nw[1], z=z),
            self.nw_bound,
        ]

    def circumscribing_rectangle(self) -> 'GeoBox':
        return self

    def circumscribing_circle(self) -> 'GeoCircle':
        return GeoCircle(*minimum_bounding_circle(self.bounding_coords()[:-1]), dt=self.dt)

    def contains_coordinate(self, coord: Coordinate) -> bool:
        if not (
            self.nw_bound.longitude <= coord.longitude <= self.se_bound.longitude and
            self.se_bound.latitude <= coord.latitude <= self.nw_bound.latitude
        ):
            return False

        for hole in self.holes:
            if coord in hole:
                return False

        return True

    def copy(self) -> 'GeoBox':
        return GeoBox(
            self.nw_bound,
            self.se_bound,
            holes=self.holes,
            dt=self.dt.copy() if self.dt else None,
            properties=copy.deepcopy(self._properties)
        )

    @classmethod
    def from_niemeyer_geohash(
            cls,
            geohash: str,
            base: int,
            dt: Optional[GEOTIME_TYPE] = None,
            properties: Optional[Dict] = None
    ):
        """
        Convert a Niemeyer geohash to its representative rectangle (a centroid with
        a corresponding error margin).

        Args:
            geohash:
                A Niemeyer geohash

            base:
                the base of the geohash; one of 16, 32, 64

            dt: (Default None)
                The time bound to assign to the GeoPolygon. Use datetime for a time instant
                or TimeInterval (from geostructures.time) for a span of time

            properties: (Default None)
                Any additional properties to assign to the resulting GeoPolygon

        Returns:
            GeoPolygon
        """
        from geostructures.geohash import niemeyer_to_geobox

        return niemeyer_to_geobox(geohash, base, dt, properties)

    def to_polygon(self, **kwargs) -> GeoPolygon:
        return GeoPolygon(
            self.bounding_coords(**kwargs),
            holes=self.holes,
            dt=self.dt,
            properties=copy.deepcopy(self._properties),
        )


class GeoCircle(PolygonBase):

    """
    A circle shape, as expressed by:
        * A Coordinate center
        * A radius

    Args:
        center: (Coordinate)
            The circle centroid

        radius: (float)
            The length of the circle's radius, in meters
    """

    center: Coordinate
    radius: float

    @validate_call(config={'arbitrary_types_allowed': True})
    def __init__(
        self,
        center: Coordinate,
        radius: float,
        holes: Optional[Sequence[PolygonLikeMixin]] = None,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
    ):
        super().__init__(holes=holes, dt=dt, properties=properties)
        self.__dict__['center'] = center
        self.__dict__['radius'] = float(radius)

    def __eq__(self, other) -> bool:
        if not isinstance(other, GeoCircle):
            return False

        return (
            self.center == other.center
            and self.radius == other.radius
            and self.dt == other.dt
        )

    def __hash__(self) -> int:
        return hash((self.centroid, self.radius, self.dt))

    def __repr__(self) -> str:
        return f'<GeoCircle at {self.centroid.to_float()}; radius {self.radius} meters>'

    @cached_property
    def bounds(self) -> tuple[float, float, float, float]:
        return circle_bounds(self.center, self.radius)

    @property
    def centroid(self) -> Coordinate:
        return self.center

    def _compute_ring_arrays(self, k: Optional[int]) -> Optional[List[np.ndarray]]:
        # Subclasses may draw their own outline, so only GeoCircle itself skips it
        if type(self) is not GeoCircle or not _active_is_haversine():  # pylint: disable=unidiomatic-typecheck
            return super()._compute_ring_arrays(k)

        outline = _outline_array(self.center, *self._outline_arguments(k), closed=True)
        return _read_only_rings([outline, *self._hole_arrays(k)])

    def contains_coordinate(self, coord: Coordinate) -> bool:
        if not distance_meters(coord, self.center) <= self.radius:
            return False

        for hole in self.holes:
            if coord in hole:
                return False

        return True

    def _outline_arguments(self, k: Optional[int]) -> Tuple[List[float], List[float]]:
        """The bearings and distances of the outline's points"""
        k = k or 36
        return _circle_bearings(k), [self.radius] * k

    def bounding_coords(self, **kwargs) -> List[Coordinate]:
        coords = _outline_points(self.center, *self._outline_arguments(kwargs.get('k')))

        return [*coords, coords[0]]

    def circumscribing_circle(self) -> 'GeoCircle':
        return self

    def copy(self) -> 'GeoCircle':
        return GeoCircle(
            self.center,
            self.radius,
            holes=self.holes,
            dt=self.dt.copy() if self.dt else None,
            properties=copy.deepcopy(self._properties)
        )

    def to_polygon(self, **kwargs) -> GeoPolygon:
        return GeoPolygon(
            self.bounding_coords(**kwargs),
            holes=self.holes,
            dt=self.dt,
            properties=copy.deepcopy(self._properties),
        )


class GeoEllipse(PolygonBase):

    """
    An ellipsoid shape (or oval), represented by:
        * a Coordinate center
        * a semi major axis (the radius at its greatest value)
        * a semi minor axis (the radius at its least value)
        * rotation (the major axis's degree offset from North)

    Args:
        center: (Coordinate)
            The centroid of the ellipse

        semi_major: (float)
            The maximum radius value

        semi_minor: (float)
            The minimum radius value

        rotation: (float)
            The major axis's degree offset from North (expressed as East of North)

    """

    center: Coordinate
    semi_major: float
    semi_minor: float
    rotation: float

    @validate_call(config={'arbitrary_types_allowed': True})
    def __init__(
        self,
        center: Coordinate,
        semi_major: float,
        semi_minor: float,
        rotation: float,
        holes: Optional[Sequence[PolygonLikeMixin]] = None,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
    ):
        super().__init__(holes=holes, dt=dt, properties=properties)

        self.__dict__['center'] = center
        self.__dict__['semi_major'] = float(semi_major)
        self.__dict__['semi_minor'] = float(semi_minor)
        self.__dict__['rotation'] = float(rotation)

    def __eq__(self, other) -> bool:
        if not isinstance(other, GeoEllipse):
            return False

        return (
            self.center == other.center
            and self.semi_major == other.semi_major
            and self.semi_minor == other.semi_minor
            and self.rotation == other.rotation
            and self.dt == other.dt
        )

    def __hash__(self) -> int:
        return hash(
            (self.centroid, self.semi_minor, self.semi_major, self.rotation, self.dt)
        )

    def __repr__(self) -> str:
        return (
            f'<GeoEllipse at {self.center.to_float()}; '
            f'radius {self.semi_major}/{self.semi_minor}; '
            f'rotation {self.rotation}>'
        )

    @cached_property
    def bounds(self) -> Tuple[float, float, float, float]:
        return ellipse_bounds(self.center, self.semi_major, self.semi_minor, self.rotation)

    @property
    def centroid(self) -> Coordinate:
        return self.center

    def _compute_ring_arrays(self, k: Optional[int]) -> Optional[List[np.ndarray]]:
        # Subclasses may draw their own outline, so only GeoEllipse itself skips it
        if type(self) is not GeoEllipse or not _active_is_haversine():  # pylint: disable=unidiomatic-typecheck
            return super()._compute_ring_arrays(k)

        outline = _outline_array(self.center, *self._outline_arguments(k), closed=True)
        return _read_only_rings([outline, *self._hole_arrays(k)])

    def _outline_arguments(self, k: Optional[int]) -> Tuple[List[float], List[float]]:
        """The bearings and distances of the outline's points"""
        k = k or math.ceil(36 * self.semi_major / self.semi_minor)
        rotation = math.radians(self.rotation)
        angles = [(math.pi * 2 / k) * i for i in range(k, 0, -1)]
        return (
            [math.degrees(angle + rotation) for angle in angles],
            [self._radius_at_angle(angle) for angle in angles],
        )

    def _radius_at_angle(self, angle: float) -> float:
        """
        Returns the ellipse radius length at a given angle.

        Args:
            angle:
                The angle of direction from the ellipse center

        Returns:
            float
        """
        return (
            self.semi_major
            * self.semi_minor
            / math.sqrt(
                (self.semi_major**2) * (math.sin(angle) ** 2)
                + (self.semi_minor**2) * (math.cos(angle) ** 2)
            )
        )

    def bounding_coords(self, **kwargs) -> List[Coordinate]:
        coords = _outline_points(self.center, *self._outline_arguments(kwargs.get('k')))

        # Close the ring with the exact first coordinate; recomputing it at
        # angle zero produces float noise and a not-quite-closed ring
        return [*coords, coords[0]]

    def circumscribing_circle(self) -> GeoCircle:
        return GeoCircle(self.center, self.semi_major, dt=self.dt)

    def contains_coordinate(self, coord: Coordinate) -> bool:
        bearing = bearing_degrees(self.center, coord)
        radius = self._radius_at_angle(math.radians(bearing - self.rotation))
        if not distance_meters(self.center, coord) <= radius:
            return False

        for hole in self.holes:
            if coord in hole:
                return False

        return True

    def copy(self) -> 'GeoEllipse':
        return GeoEllipse(
            self.center,
            self.semi_major,
            self.semi_minor,
            self.rotation,
            holes=self.holes,
            dt=self.dt.copy() if self.dt else None,
            properties=copy.deepcopy(self._properties)
        )

    def covariance_matrix(self, to_trigonometric_rotation: bool = True) -> np.ndarray:
        """
        Produces the covariance matrix corresponding to this GeoEllipse.

        Args:
            to_trigonometric_rotation: (bool) (Default True)
                Convert degrees rotation from their trigonometric definition (measured from the
                position x-axis in a counterclockwise direction) to their navigational definition
                (measure as angles clockwise from north).

        Returns:
            np.array
        """
        rotation = self.rotation
        if to_trigonometric_rotation:
            rotation = convert_trig_angle(rotation)

        rotation = np.radians(rotation)
        scaled_major, minor_axis = self.semi_major, self.semi_minor
        cos_phi, sin_phi = np.cos(rotation), np.sin(rotation)

        varx1 = scaled_major**2 * cos_phi**2 + minor_axis**2 * sin_phi**2
        varx2 = scaled_major**2 * sin_phi**2 + minor_axis**2 * cos_phi**2
        cov = (scaled_major**2 - minor_axis**2) * sin_phi * cos_phi
        return np.array([
            [varx1, cov],
            [cov, varx2],
        ])

    @classmethod
    def from_covariance_matrix(
        cls,
        matrix: np.ndarray,
        mean_value: Coordinate,
        from_trigonometric_rotation: bool = True,
        **kwargs
    ) -> 'GeoEllipse':
        """
        Creates a GeoEllipse from a covariance matrix and mean values (as a Coordinate).

        Args:
            matrix: (np.array)
                A numpy array of shape (2, 2)

            mean_value: (Coordinate)
                The mean values, representing the centroid of the ellipse

            from_trigonometric_rotation: (bool) (Default True)
                Convert degrees rotation from their trigonometric definition (measured from the
                position x-axis in a counterclockwise direction) to their navigational definition
                (measure as angles clockwise from north).

        Keyword Args:
              Any additional keyword arguments are passed to GeoEllipse's __init__ method

        Returns:
            GeoEllipse
        """
        # Use eigvalsh (for symmetric matrices) rather than eig, which can
        # return complex values on some numpy versions
        eigenvalues = np.linalg.eigvalsh(matrix)
        l1, l2 = eigenvalues.max(), eigenvalues.min()

        a: float
        b: float
        c: float
        (a, b), (b, c) = matrix
        if b == 0:
            rotation = 0. if a >= c else 90.
        else:
            rotation = np.degrees(np.arctan2(l1 - a, b))

        if from_trigonometric_rotation:
            rotation = convert_trig_angle(rotation)

        return GeoEllipse(
            mean_value,
            semi_major=np.sqrt(l1),
            semi_minor=np.sqrt(l2),
            rotation=rotation,
            **kwargs
        )

    def to_polygon(self, **kwargs) -> GeoPolygon:
        return GeoPolygon(
            self.bounding_coords(**kwargs),
            holes=self.holes,
            dt=self.dt,
            properties=copy.deepcopy(self._properties),
        )


class GeoRing(PolygonBase):

    """
    A ring shape consisting of the area between two concentric circles, represented by:
        * A Coordinate centroid
        * The radius length of the inner circle
        * The radius length of the outer circle

    Optionally, you may also specify minimum and maximum angles, creating a wedge shape.

    Args:
        center: (Coordinate)
            The center coordinate of the shape.

        inner_radius: (float)
            The length of the inner circle's radius, in meters

        outer_radius: (float)
            The length of the outer circle's radius, in meters

        angle_min: (float) (Optional)
            The minimum angle (expressed as degrees East of North) from which to create a
            wedge shape. If not provided, an angle of 0 degrees will be inferred.

        angle_max: (float) (Optional)
            The maximum angle (expressed as degrees East of North) from which to create a
            wedge shape. If not provided, an angle of 360 degrees will be inferred.

    """

    center: Coordinate
    inner_radius: float
    outer_radius: float
    angle_min: float
    angle_max: float

    @validate_call(config={'arbitrary_types_allowed': True})
    def __init__(
        self,
        center: Coordinate,
        inner_radius: float,
        outer_radius: float,
        angle_min: float = 0.0,
        angle_max: float = 360.0,
        holes: Optional[Sequence[PolygonLikeMixin]] = None,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
    ):
        super().__init__(holes=holes, dt=dt, properties=properties)
        self.__dict__['center'] = center
        self.__dict__['inner_radius'] = float(inner_radius)
        self.__dict__['outer_radius'] = float(outer_radius)
        self.__dict__['angle_min'] = float(angle_min)
        self.__dict__['angle_max'] = float(angle_max)

    def __eq__(self, other) -> bool:
        if not isinstance(other, GeoRing):
            return False

        return (
            self.center == other.center
            and self.inner_radius == other.inner_radius
            and self.outer_radius == other.outer_radius
            and self.angle_min == other.angle_min
            and self.angle_max == other.angle_max
            and self.dt == other.dt
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.centroid,
                self.inner_radius,
                self.outer_radius,
                self.angle_min,
                self.angle_max,
                self.dt,
            )
        )

    def __repr__(self) -> str:
        is_wedge = self.angle_max - self.angle_min < 360
        return (
            f'<GeoRing at {self.center.to_float()}; '
            f'radii {self.inner_radius}/{self.outer_radius}'
            f'{f"; {self.angle_min}-{self.angle_max} degrees" if is_wedge else ""}>'
        )

    @cached_property
    def bounds(self) -> Tuple[float, float, float, float]:
        return ring_bounds(
            self.center, self.inner_radius, self.outer_radius, self.angle_min, self.angle_max
        )

    @property
    def centroid(self) -> Coordinate:
        if self.angle_max - self.angle_min < 360:
            # Is a wedge; centroid is not the ring center
            return self.to_polygon().centroid

        return self.center

    def _arc_bearings(self, k: Optional[int]) -> List[float]:
        """The bearings of the k + 1 points drawn along each radius"""
        k = k or max(math.ceil((self.angle_max - self.angle_min) / 10), 10)
        return [
            math.degrees(
                math.pi
                * (self.angle_min + (self.angle_max - self.angle_min) / k * i)
                / 180
            )
            for i in range(k, -1, -1)
        ]

    def _compute_ring_arrays(self, k: Optional[int]) -> Optional[List[np.ndarray]]:
        # Subclasses may draw their own outline, so only GeoRing itself skips it
        if type(self) is not GeoRing or not _active_is_haversine():  # pylint: disable=unidiomatic-typecheck
            return super()._compute_ring_arrays(k)

        bearings = self._arc_bearings(k)
        n = len(bearings)
        points = _outline_array(
            self.center, bearings * 2, [self.outer_radius] * n + [self.inner_radius] * n
        )
        outer, inner = points[:n], points[n:]

        if self.angle_min == 0 and self.angle_max == 360:
            # The same rings as linear_rings(): a circle with the inner circle as a hole
            rings = [
                np.vstack((outer, outer[:1])),
                np.ascontiguousarray(np.vstack((inner, inner[:1]))[::-1]),
            ]
        else:
            rings = [np.vstack((outer, inner[::-1], outer[:1]))]

        return _read_only_rings([*rings, *self._hole_arrays(k)])

    def _draw_bounds(self, **kwargs) -> Tuple[List[Coordinate], List[Coordinate]]:
        """Draws points along the inner and outer radii of the ring/wedge"""
        bearings = self._arc_bearings(kwargs.get('k'))
        n = len(bearings)
        # One call for both radii
        coords = _outline_points(
            self.center,
            bearings * 2,
            [self.outer_radius] * n + [self.inner_radius] * n,
        )

        return coords[:n], coords[n:]

    def bounding_coords(self, **kwargs) -> List[Coordinate]:
        outer_bounds, inner_bounds = self._draw_bounds(**kwargs)

        # Is a ring
        if self.angle_min == 0 and self.angle_max == 360:
            return [*outer_bounds, outer_bounds[0]]

        # Is a wedge
        return [*outer_bounds, *inner_bounds[::-1], outer_bounds[0]]

    def circumscribing_circle(self) -> GeoCircle:
        if self.angle_max - self.angle_min < 360:
            return GeoCircle(*minimum_bounding_circle(self.bounding_coords()), dt=self.dt)

        return GeoCircle(self.centroid, self.outer_radius, dt=self.dt)

    def contains_coordinate(self, coord: Coordinate) -> bool:
        # Make sure bearing within wedge, if a wedge
        if self.angle_max - self.angle_min < 360:
            bearing = bearing_degrees(self.center, coord)
            # Compare modularly so wedges spanning due north (e.g. 315-405
            # degrees) test bearings correctly
            if not (bearing - self.angle_min) % 360 <= self.angle_max - self.angle_min:
                return False

        radius = distance_meters(self.center, coord)
        if not self.inner_radius <= radius <= self.outer_radius:
            return False

        for hole in self.holes:
            if coord in hole:
                return False

        return True

    def copy(self) -> 'GeoRing':
        return GeoRing(
            self.center,
            self.inner_radius,
            self.outer_radius,
            self.angle_min,
            self.angle_max,
            holes=self.holes,
            dt=self.dt.copy() if self.dt else None,
            properties=copy.deepcopy(self._properties)
        )

    def linear_rings(self, **kwargs) -> List[List[Coordinate]]:
        outer_bounds, inner_bounds = self._draw_bounds(**kwargs)

        if self.angle_min == 0 and self.angle_max == 360:
            # Shape is really a circle with hole
            return [
                [*outer_bounds, outer_bounds[0]],
                list(reversed([*inner_bounds, inner_bounds[0]])),
                *[list(reversed(shape.bounding_coords(**kwargs))) for shape in self.holes]
            ]

        # Is self-closing
        return [
            [*outer_bounds, *inner_bounds[::-1], outer_bounds[0]],
            *[list(reversed(shape.bounding_coords(**kwargs))) for shape in self.holes]
        ]

    def to_polygon(self, **kwargs) -> GeoPolygon:
        rings = self.linear_rings(**kwargs)
        # rings[1:] already contains this shape's holes in addition to the
        # inner ring (when present), so build the polygon's holes from it
        # rather than from self.holes, which would double-count them
        holes = [GeoPolygon(x) for x in rings[1:]]

        return GeoPolygon(
            rings[0],
            holes=holes,
            dt=self.dt,
            properties=copy.deepcopy(self._properties),
        )

    def to_wkt(self, **kwargs) -> str:
        if self.angle_min == 0 and self.angle_max == 360:
            # Return as a polygon with hole
            outer_circle = GeoCircle(self.center, self.outer_radius).bounding_coords(**kwargs)
            outer_bbox_str = ",".join(
                " ".join(x.to_str()) for x in outer_circle
            )
            inner_circle = GeoCircle(self.center, self.inner_radius).bounding_coords(**kwargs)
            inner_bbox_str = ",".join(
                " ".join(x.to_str()) for x in inner_circle
            )
            zm = self._wkt_zm_designator([*outer_circle, *inner_circle])
            return f'POLYGON{zm}(({outer_bbox_str}), ({inner_bbox_str}))'

        return super().to_wkt(**kwargs)


class GeoLineString(ArrayStorageMixin, SingleShapeBase, LineLikeMixin, SimpleShapeMixin):

    """
    A LineString (or more colloquially, a path) consisting of a series of
    """

    # A tuple of Coordinates. Lines read from arrays (see _from_array) build
    # it on first read; others hold it from creation
    vertices = ArrayCoordinates()
    _coordinate_attr = 'vertices'

    @validate_call(config={'arbitrary_types_allowed': True})
    def __init__(
        self,
        vertices: List[Coordinate],
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
    ):
        super().__init__(dt=dt, properties=properties)
        self.__dict__['vertices'] = tuple(vertices)

    def __eq__(self, other) -> bool:
        if not isinstance(other, GeoLineString):
            return False

        mine, theirs = self._stored_array(), other._stored_array()
        if mine is not None and theirs is not None:
            # Coordinates are equal exactly when their values are, and stored
            # arrays hold no NaN
            same = mine[1] == theirs[1] and np.array_equal(mine[0], theirs[0])
            return same and self.dt == other.dt

        return self.vertices == other.vertices and self.dt == other.dt

    @property
    def __geo_interface__(self):
        return {
            'type': 'LineString',
            'coordinates': [x.to_position() for x in self.vertices],
        }

    def __hash__(self) -> int:
        stored = self._stored_array()
        if stored is not None:
            # A Coordinate hashes as its (longitude, latitude, z, m) tuple, so
            # this is the same value as hashing the tuple of Coordinates
            return hash((tuple(value_rows(*stored)), self.dt))
        return hash((tuple(self.vertices), self.dt))

    def __repr__(self) -> str:
        stored = self._stored_array()
        count = len(stored[0]) if stored is not None else len(self.vertices)
        return f'<GeoLineString with {count} points>'

    @cached_property
    def bounds(self) -> Tuple[float, float, float, float]:
        lons, lats = self._lon_lat_lists()
        return min(lons), min(lats), max(lons), max(lats)

    @cached_property
    def centroid(self) -> Coordinate:
        lon, lat = [statistics.mean(x) for x in self._lon_lat_lists()]
        return Coordinate(lon, lat)

    @property
    def has_m(self) -> bool:
        stored = self._stored_array()
        if stored is not None:
            return 'm' in stored[1]
        return any(x.m is not None for x in self.vertices)

    @property
    def has_z(self) -> bool:
        stored = self._stored_array()
        if stored is not None:
            return 'z' in stored[1]
        return any(x.z is not None for x in self.vertices)

    @property
    def segments(self) -> List[Tuple[Coordinate, Coordinate]]:
        return list(zip(self.vertices, self.vertices[1:]))

    @cached_property
    def length(self) -> float:
        """
        Calculates the total length of the LineString in meters.
        """
        return sum(
            distance_meters(p1, p2)
            for p1, p2 in self.segments
        )

    def circumscribing_circle(self) -> GeoCircle:
        return GeoCircle(*minimum_bounding_circle(self.vertices), dt=self.dt)

    def circumscribing_rectangle(self) -> GeoBox:
        lons, lats = self._lon_lat_lists()
        return GeoBox(
            Coordinate(min(lons), max(lats)),
            Coordinate(max(lons), min(lats)),
            dt=self.dt,
        )

    def contains_shape(self, shape: BaseShape, **kwargs) -> bool:
        from geostructures.typing import MultiShape, PolygonLike, PointLike, LineLike

        if isinstance(shape, MultiShape):
            for subshape in shape.geoshapes:
                if not self.contains_shape(subshape):
                    return False
            return True

        if isinstance(shape, PolygonLike):
            return False

        if isinstance(shape, PointLike):
            return self.contains_coordinate(shape.centroid)

        return is_sub_list(cast(LineLike, shape).vertices, self.vertices)

    def contains_coordinate(self, coord: Coordinate) -> bool:
        # For now, just check for exact match. Will need update if buffering
        # becomes a feature
        return coord in self.vertices

    def copy(self) -> 'GeoLineString':
        stored = self._stored_array()
        if stored is not None:
            # The array is read-only, so the copy can share it
            return GeoLineString._new_with_array(
                *stored,
                dt=self.dt.copy() if self.dt else None,
                properties=copy.deepcopy(self._properties)
            )
        return GeoLineString(
            list(self.vertices),
            dt=self.dt.copy() if self.dt else None,
            properties=copy.deepcopy(self._properties)
        )

    @classmethod
    def _from_array(
        cls,
        array: np.ndarray,
        layout: str,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
    ) -> 'GeoLineString':
        """
        Creates a line that stores its vertices as the array and builds their
        Coordinates only when vertices is first read. For use inside the
        package only.

        Args:
            array:
                An (n, d) float64 array of vertices, its columns named by
                layout. Values outside Coordinate's range are wrapped as
                Coordinate wraps them. The array is marked read-only and kept
                when it needs no wrapping or copying.

            layout:
                'xy', 'xyz', 'xym' or 'xyzm'

            dt:
                As for GeoLineString

            properties:
                As for GeoLineString

        Raises:
            ValueError: for an array that is not float64 of shape (n, d) with
                the layout's width, or whose rows a Coordinate could not hold
                exactly (none, non-finite longitudes or latitudes, NaN Z or M)
        """
        return cls._new_with_array(
            checked_array(array, layout), layout, dt=dt, properties=properties
        )

    @classmethod
    def from_geojson(
        cls,
        gjson: Dict[str, Any],
        time_start_property: str = 'datetime_start',
        time_end_property: str = 'datetime_end',
        time_format: Optional[str] = None,
    ) -> 'GeoLineString':
        """
        Creates a GeoLineString from a GeoJSON LineString.

        Args:
            gjson:
                A geojson object, representing a linestring

            time_start_property:
                The geojson property containing the start time, if available

            time_end_property:
                The geojson property containing hte ned time, if available

            time_format: (Optional)
                The format of the timestamps in the above time fields.

        Returns:
            GeoLineString
        """
        if 'coordinates' in gjson:
            geom = gjson
        else:
            geom = gjson.get('geometry', {})

        if not geom.get('type') == 'LineString':
            raise ValueError(
                f'Geometry represents a {geom.get("type")}; expected LineString.'
            )

        coords = [
            Coordinate(**dict(zip(('longitude', 'latitude', 'z'), x)))
            for x in geom.get('coordinates', [])
        ]
        # A copy, so taking the time keys out leaves the caller's dict as it was
        properties = dict(gjson.get('properties') or {})
        dt = get_dt_from_geojson_props(
            properties,
            time_start_property,
            time_end_property,
            time_format
        )
        return GeoLineString(coords, dt=dt, properties=properties)

    @classmethod
    def from_pyshp(
        cls,
        shape: shapefile.Shape,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None
    ):
        """
        Create a GeoLineString from a pyshyp linestring.

        Args:
            shape:
                A linestring from the pyshp library

            dt:
                Optional time bounds (presented as a datetime or geostructures.TimeInterval)

            properties:
                Optional additional properties to associate to the shape

        Returns:
            GeoLineString
        """
        # Iterate rather than pop so the caller's pyshp shape is not mutated
        z = iter(shape.z) if hasattr(shape, 'z') else None
        m = iter(shape.m) if hasattr(shape, 'm') else None
        return GeoLineString(
            [
                Coordinate(
                    *cast(Tuple[float, float], x),
                    z=next(z, None) if z else None,
                    m=next(m, None) if m else None,
                ) for x in shape.__geo_interface__.get('coordinates', [])
            ],
            dt=dt,
            properties=properties
        )

    @classmethod
    def from_wkt(
        cls,
        wkt_str: str,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None
    ) -> 'GeoLineString':
        """Create a GeoLineString from a wkt string"""
        if not _RE_LINESTRING_WKT.match(wkt_str):
            raise ValueError(f'Invalid WKT LineString: {wkt_str}')

        linear_rings = _RE_LINEAR_RING.findall(wkt_str)
        return GeoLineString(
            cls._parse_wkt_linear_ring(wkt_str, linear_rings[0]),
            dt=dt,
            properties=properties,
        )

    def intersects_shape(self, shape: BaseShape, **kwargs) -> bool:
        from geostructures.typing import MultiShape, PolygonLike, PointLike, LineLike

        if isinstance(shape, MultiShape):
            for subshape in shape.geoshapes:
                if self.intersects_shape(subshape, **kwargs):
                    return True

            return False

        if isinstance(shape, PointLike):
            return shape in self

        s_edges = [self.segments]
        o_edges = shape.edges(**kwargs) if isinstance(shape, PolygonLike) else [cast(LineLike, shape).segments]
        if do_edges_intersect(
            [x for edge_ring in s_edges for x in edge_ring],
            [x for edge_ring in o_edges for x in edge_ring]
        ):
            # At least one edge pair intersects
            return True

        # If no edges intersect, one shape could still contain the other
        # which counts as intersection. Have to use a point from the boundary
        # because the centroid may fall in a hole
        return o_edges[0][0][0] in self or s_edges[0][0][0] in shape

    def _lon_lat_lists(self) -> Tuple[List[float], List[float]]:
        """The vertices' longitudes and latitudes, as lists of floats"""
        stored = self._stored_array()
        if stored is not None:
            return lon_lat_lists(stored[0])
        # Slice to lon/lat; to_float() may also carry Z/M values
        lons, lats = cast(
            Tuple[Tuple[float, ...], Tuple[float, ...]],
            zip(*[y.to_float()[:2] for y in self.vertices])
        )
        return list(lons), list(lats)

    def to_geo_interface(self, **kwargs):
        return {
            **self.__geo_interface__,
            **({'bbox': self.bounds} if kwargs.get('include_bbox') else {})
        }

    def to_polygon(self, **_):
        return GeoPolygon(
            [*self.vertices, self.vertices[0]],
            properties=copy.deepcopy(self._properties),
            dt=self.dt
        )

    def split_by_length(self, meters: float) -> List['GeoLineString']:
        """
        Splits the GeoLineString into smaller GeoLineStrings of the specified length.
        The final segment will contain the remainder if the total length is not
        evenly divisible.

        Args:
            meters:
                The length of each segment in meters.

        Returns:
            List[GeoLineString]
        """
        if meters <= 0:
            raise ValueError("Split length must be greater than 0.")

        results = []
        # Start the pending segment with the first vertex
        current_chunk_coords = [self.vertices[0]]
        current_chunk_len = 0.0

        for start, end in self.segments:
            edge_dist = distance_meters(start, end)

            # only calculate bearing if we know we need to cut this edge
            bearing = None

            # While the current edge + accumulated length is enough to form a full chunk
            while current_chunk_len + edge_dist >= meters:
                needed = meters - current_chunk_len

                if bearing is None:
                    bearing = bearing_degrees(start, end)

                # Find the cut point along the path
                cut_point = destination_point(start, bearing, needed)

                # Close off the current chunk
                current_chunk_coords.append(cut_point)
                results.append(
                    GeoLineString(
                        current_chunk_coords,
                        dt=self.dt,
                        properties=copy.deepcopy(self._properties)
                    )
                )

                # Reset for the next chunk, starting from the cut point
                current_chunk_coords = [cut_point]
                current_chunk_len = 0.0

                # Advance our "start" to the cut point and reduce remaining edge distance
                start = cut_point
                edge_dist -= needed

            # Add the end of the current edge to the pending chunk
            current_chunk_coords.append(end)
            current_chunk_len += edge_dist

        # If there's any remainder (more than just the start point), return it
        if len(current_chunk_coords) > 1:
            results.append(
                GeoLineString(
                    current_chunk_coords,
                    dt=self.dt,
                    properties=copy.deepcopy(self._properties)
                )
            )

        return results

    def to_pyshp(self, writer):
        formatted = [[list(x.to_float()) for x in self.vertices]]
        if self.has_m and not self.has_z:
            return writer.linem(formatted)
        if self.has_z:
            return writer.linez(formatted)
        return writer.line(formatted)

    def _to_shapely(self):
        import_optional('shapely')
        import shapely
        array = self._vertex_array()
        if array is not None:
            return shapely.LineString(array)
        return shapely.LineString([x.to_position() for x in self.vertices])

    def _vertex_array(self) -> Optional[np.ndarray]:
        """
        The vertices as a read-only float array holding exactly their
        positions (longitude, latitude, and Z when present; never M), cached.
        None when the positions are empty or mix 2D and 3D. For a line that
        stores an array, a view of it.
        """
        stored = self._stored_array()
        if stored is not None:
            return position_view(*stored)

        def compute() -> Optional[np.ndarray]:
            array = _position_array(self.vertices)
            if array is not None:
                array.flags.writeable = False
            return array

        return _cached_vertex_arrays(self, compute)

    def to_wkt(self, **kwargs) -> str:
        bbox_str = self._linear_ring_to_wkt(self.vertices)
        return f'LINESTRING{self._wkt_zm_designator(self.vertices)}{bbox_str}'


class GeoPoint(SingleShapeBase, PointLikeMixin, SimpleShapeMixin):

    """
    A Coordinate with an associated timestamp. This is the only shape which
    actually requires a timestamp; if your points are time-less you should just
    use the Coordinate object.

    Args:

    """

    coordinate: Coordinate

    @validate_call(config={'arbitrary_types_allowed': True})
    def __init__(
        self,
        coordinate: Coordinate,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None,
    ):
        super().__init__(dt=dt, properties=properties)
        self.__dict__['coordinate'] = coordinate

    def __eq__(self, other) -> bool:
        if not isinstance(other, GeoPoint):
            return False

        return self.coordinate == other.coordinate and self.dt == other.dt

    @property
    def __geo_interface__(self):
        return {
            'type': 'Point',
            'coordinates': self.coordinate.to_position(),
        }

    def __hash__(self) -> int:
        return hash((self.coordinate, self.dt))

    def __repr__(self) -> str:
        return f'<GeoPoint at {self.coordinate.to_float()}>'

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        return (
            self.coordinate.longitude, self.coordinate.latitude,
            self.coordinate.longitude, self.coordinate.latitude
        )

    @property
    def centroid(self) -> Coordinate:
        return self.coordinate

    @property
    def has_m(self) -> bool:
        return self.centroid.m is not None

    @property
    def has_z(self) -> bool:
        return self.centroid.z is not None

    def contains_coordinate(self, coord: Coordinate) -> bool:
        return coord == self.centroid

    def contains_shape(self, shape: BaseShape, **kwargs) -> bool:
        from geostructures.typing import MultiShape, PointLike

        if isinstance(shape, MultiShape):
            for subshape in shape.geoshapes:
                if not self.contains_shape(subshape):
                    return False
            return True

        if isinstance(shape, PointLike):
            return self.contains_coordinate(shape.centroid)

        return False

    def copy(self) -> 'GeoPoint':
        return GeoPoint(
            self.coordinate,
            dt=self.dt.copy() if self.dt else None,
            properties=copy.deepcopy(self._properties)
        )

    def intersects_shape(self, shape: BaseShape, **kwargs) -> bool:
        if isinstance(shape, GeoPoint):
            return self == shape
        return self in shape

    @classmethod
    def from_geojson(
        cls,
        gjson: Dict[str, Any],
        time_start_property: str = 'datetime_start',
        time_end_property: str = 'datetime_end',
        time_format: Optional[str] = None,
    ) -> 'GeoPoint':
        """
        Creates a GeoPoint from a GeoJSON point.

        Args:
            gjson:
                A geojson dictionary

            time_start_property:
                The geojson property containing the start time, if available

            time_end_property:
                The geojson property containing hte ned time, if available

            time_format: (Optional)
                The format of the timestamps in the above time fields.

        Returns:
            GeoPoint
        """
        if 'coordinates' in gjson:
            geom = gjson
        else:
            geom = gjson.get('geometry', {})

        if not geom.get('type') == 'Point':
            raise ValueError(
                f'Geometry represents a {geom.get("type")}; expected Point.'
            )

        coord = Coordinate(**dict(zip(('longitude', 'latitude', 'z'), geom['coordinates'])))
        # A copy, so taking the time keys out leaves the caller's dict as it was
        properties = dict(gjson.get('properties') or {})
        dt = get_dt_from_geojson_props(
            properties,
            time_start_property,
            time_end_property,
            time_format
        )

        return GeoPoint(coord, dt=dt, properties=properties)

    @classmethod
    def from_pyshp(
        cls,
        shape: shapefile.Shape,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None
    ):
        """
        Create a GeoPoint from a pyshyp point.

        Args:
            shape:
                A point from the pyshp library

            dt:
                Optional time bounds (presented as a datetime or geostructures.TimeInterval)

            properties:
                Optional additional properties to associate to the shape

        Returns:
            GeoPoint
        """
        return GeoPoint(
            Coordinate(
                *cast(Tuple[float, float], shape.__geo_interface__.get('coordinates', [])),
                z=shape.z[0] if hasattr(shape, 'z') else None,
                m=shape.m[0] if hasattr(shape, 'm') else None,
            ),
            dt=dt,
            properties=properties
        )

    @classmethod
    def from_wkt(
        cls,
        wkt_str: str,
        dt: Optional[GEOTIME_TYPE] = None,
        properties: Optional[Dict] = None
    ) -> 'GeoPoint':
        """Create a GeoPoint from a wkt string"""
        _match = _RE_POINT_WKT.match(wkt_str)
        if not _match:
            raise ValueError(f'Invalid WKT Point: {wkt_str}')

        coords = cls._parse_wkt_linear_ring(wkt_str, _RE_COORD.findall(wkt_str)[0])
        return GeoPoint(
            coords[0],
            dt=dt,
            properties=properties,
        )

    def to_geo_interface(self, **kwargs):
        return {
            **self.__geo_interface__,
            **({'bbox': self.bounds} if kwargs.get('include_bbox') else {})
        }

    def to_pyshp(self, writer):
        if self.has_m and not self.has_z:
            return writer.pointm(*self.centroid.to_float())
        if self.has_z:
            return writer.pointz(*self.centroid.to_float())
        return writer.point(*self.centroid.to_float())

    def _to_shapely(self):
        import_optional('shapely')
        import shapely
        return shapely.Point(*self.coordinate.to_position())

    def to_wkt(self, **_) -> str:
        zm = self._wkt_zm_designator([self.coordinate])
        return f'POINT{zm}({" ".join(self.coordinate.to_str())})'

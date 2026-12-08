"""
Conversion between shapes and arrays of shapely geometries.

Collections read from shapely or geopandas keep the source geometries and
create each shape only when it is first accessed (see LazyShapes), so filters
and exports that work from arrays never need to create most of them. Shapes
are built from coordinates read directly from the geometries rather than via
WKT text, which GEOS doesn't always write precisely enough to round-trip a
float.
"""

__all__ = ['LazyPoints', 'LazyShapes', 'as_geometry_array', 'shape_from_shapely', 'shapes_to_shapely']

from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union, cast

import numpy as np

from geostructures._base import BaseShape
from geostructures.coordinates import Coordinate
from geostructures.multistructures import MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon
from geostructures.structures import (
    GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPoint, GeoPolygon, GeoRing, PolygonBase
)
from geostructures.time import GEOTIME_TYPE, _TimeColumns
from geostructures._vertex_storage import read_geometry
from geostructures.utils.conditional_imports import import_optional

# shapely.get_type_id values for the geometry types geostructures represents
_POINT, _LINESTRING, _POLYGON, _MULTIPOINT, _MULTILINESTRING, _MULTIPOLYGON = 0, 1, 3, 4, 5, 6
_SUPPORTED_TYPE_IDS = (_POINT, _LINESTRING, _POLYGON, _MULTIPOINT, _MULTILINESTRING, _MULTIPOLYGON)
# The class shape_from_shapely creates for each
_TYPE_NAMES = {
    _POINT: 'GeoPoint',
    _LINESTRING: 'GeoLineString',
    _POLYGON: 'GeoPolygon',
    _MULTIPOINT: 'MultiGeoPoint',
    _MULTILINESTRING: 'MultiGeoLineString',
    _MULTIPOLYGON: 'MultiGeoPolygon',
}


def _shapely():
    import_optional('shapely')
    import shapely  # pylint: disable=import-outside-toplevel
    return shapely


def _has_m(geometry) -> bool:
    # M support arrived in shapely 2.1
    return bool(getattr(geometry, 'has_m', False))


def as_geometry_array(geometries: Any) -> np.ndarray:
    """
    Converts shapely geometries (a GeometryCollection, GeoSeries, array, or any
    iterable) into a 1-D object array, rejecting anything that can't become a
    shape: unsupported or missing geometries, empty geometries, and NaN or
    infinite coordinates.
    """
    shapely = _shapely()
    if isinstance(geometries, shapely.GeometryCollection):
        geometries = shapely.get_parts(geometries)

    if hasattr(geometries, '__array__'):
        # numpy arrays, and geopandas' GeometryArray/GeoSeries
        arr = np.asarray(geometries, dtype=object)
    else:
        arr = np.empty(len(geometries), dtype=object)
        arr[:] = list(geometries)
    if arr.ndim != 1:
        raise ValueError('Expected a one-dimensional sequence of geometries')

    type_ids = shapely.get_type_id(arr)
    unsupported = ~np.isin(type_ids, _SUPPORTED_TYPE_IDS)
    if unsupported.any():
        bad = arr[np.flatnonzero(unsupported)[0]]
        raise ValueError(
            f'Unrecognized geometry type: {bad.geom_type if bad is not None else None}'
        )

    if shapely.is_empty(arr).any():
        raise ValueError('Empty geometries cannot be converted to shapes')

    if not np.isfinite(shapely.get_coordinates(arr)).all():
        raise ValueError('Geometries may not contain NaN or infinite coordinates')

    return arr


def _coordinates(geometry, has_z: bool, has_m: bool) -> List[Coordinate]:
    kwargs = {'include_m': True} if has_m else {}
    coords = _shapely().get_coordinates(geometry, include_z=has_z, **kwargs).tolist()
    if has_z and has_m:
        return [Coordinate(x, y, z, m) for x, y, z, m in coords]
    if has_z:
        return [Coordinate(x, y, z) for x, y, z in coords]
    if has_m:
        return [Coordinate(x, y, m=m) for x, y, m in coords]
    return [Coordinate(x, y) for x, y in coords]


def _line(geometry, has_z: bool, has_m: bool, **kwargs) -> GeoLineString:
    read = read_geometry(geometry, has_z, has_m)
    if read is not None:
        # read_geometry has already prepared the array
        return GeoLineString._new_with_array(*read, **kwargs)  # pylint: disable=protected-access
    return GeoLineString(_coordinates(geometry, has_z, has_m), **kwargs)


def _polygon(geometry, has_z: bool, has_m: bool, **kwargs) -> GeoPolygon:
    exterior = read_geometry(geometry.exterior, has_z, has_m)
    interiors = [read_geometry(ring, has_z, has_m) for ring in geometry.interiors]
    if exterior is not None and all(x is not None for x in interiors):
        # read_geometry has already prepared the arrays. Holes are oriented
        # counter-clockwise, as GeoPolygon(ring) orients them
        array_holes = [
            GeoPolygon._from_stored(*x)  # pylint: disable=protected-access
            for x in cast(List[Tuple[np.ndarray, str]], interiors)
        ]
        return GeoPolygon._from_stored(  # pylint: disable=protected-access
            *exterior, holes=array_holes or None, **kwargs
        )

    holes = [GeoPolygon(_coordinates(ring, has_z, has_m)) for ring in geometry.interiors]
    return GeoPolygon(
        _coordinates(geometry.exterior, has_z, has_m),
        holes=holes or None,
        **kwargs
    )


def shape_from_shapely(
    geometry: Any,
    dt: Optional[GEOTIME_TYPE] = None,
    properties: Optional[Dict] = None,
) -> BaseShape:
    """
    Creates the shape corresponding to a shapely geometry. Shapes are assembled
    exactly as the from_wkt constructors assemble them (holes as separate
    polygons, multishapes from untimed parts), so the two only differ where
    WKT text would have lost precision.
    """
    geom_type = geometry.geom_type
    has_z, has_m = geometry.has_z, _has_m(geometry)

    if geom_type == 'Point':
        return GeoPoint(_coordinates(geometry, has_z, has_m)[0], dt=dt, properties=properties)

    if geom_type == 'LineString':
        return _line(geometry, has_z, has_m, dt=dt, properties=properties)

    if geom_type == 'Polygon':
        return _polygon(geometry, has_z, has_m, dt=dt, properties=properties)

    if geom_type == 'MultiPoint':
        return MultiGeoPoint(
            [GeoPoint(coord) for coord in _coordinates(geometry, has_z, has_m)],
            dt=dt,
            properties=properties
        )

    if geom_type == 'MultiLineString':
        return MultiGeoLineString(
            [_line(part, has_z, has_m) for part in geometry.geoms],
            dt=dt,
            properties=properties
        )

    if geom_type == 'MultiPolygon':
        return MultiGeoPolygon(
            [_polygon(part, has_z, has_m) for part in geometry.geoms],
            dt=dt,
            properties=properties
        )

    raise ValueError(f'Unrecognized geometry type: {geom_type}')


def _in_coordinate_range(coords: np.ndarray) -> np.ndarray:
    """Rows of (lon, lat) that Coordinate would store unchanged"""
    return (
        (-180 <= coords[:, 0]) & (coords[:, 0] < 180)
        & (-90 <= coords[:, 1]) & (coords[:, 1] <= 90)
    )


class _Source:  # pylint: disable=too-few-public-methods
    """
    The data a LazyShapes (and every subset taken from it) creates its shapes
    from. For a LazyPoints, geometries is an (N, 2) array of longitudes and
    latitudes.
    """

    __slots__ = ('geometries', 'times', 'properties', 'shapes')

    def __init__(
        self, geometries: np.ndarray, times: _TimeColumns, properties: Sequence, shapes: List
    ):
        self.geometries = geometries
        self.times = times
        self.properties = properties
        self.shapes = shapes


class LazyShapes(Sequence[BaseShape]):
    """
    A sequence of shapes created on demand from shapely geometries. Each shape
    is created the first time it is accessed and then kept, and subsets taken
    with take() share those shapes, so a given row is always the same object.

    Args:
        geometries:
            An object array of supported, non-empty shapely geometries (see
            as_geometry_array)

        times: (Optional)
            The time each shape is constructed with

        properties: (Optional)
            The properties to construct each shape with
    """

    def __init__(
        self,
        geometries: np.ndarray,
        times: Optional[_TimeColumns] = None,
        properties: Optional[Sequence[Optional[Dict]]] = None,
    ):
        n = len(geometries)
        self._source = _Source(
            geometries,
            times if times is not None else _TimeColumns.from_intervals([None] * n),
            list(properties) if properties is not None else [None] * n,
            [None] * n,
        )
        self._rows = np.arange(n)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, item):  # type: ignore[override]
        if isinstance(item, slice):
            return self.take(np.arange(len(self._rows))[item])
        return self._shape(int(self._rows[item]))

    def __iter__(self) -> Iterator[BaseShape]:
        for row in self._rows.tolist():
            yield self._shape(row)

    def _shape(self, row: int) -> BaseShape:
        source = self._source
        shape = source.shapes[row]
        if shape is None:
            shape = shape_from_shapely(
                source.geometries[row], source.times.interval(row), source.properties[row]
            )
            source.shapes[row] = shape
        return shape

    def take(self, idx: np.ndarray) -> 'LazyShapes':
        """A subset of these shapes, sharing any already created"""
        new = type(self).__new__(type(self))
        new._source = self._source
        new._rows = self._rows[idx]
        return new

    @property
    def geometries(self) -> np.ndarray:
        """The source geometries"""
        return self._source.geometries[self._rows]

    def time_columns(self) -> _TimeColumns:
        """The time each shape is (or will be) constructed with"""
        return self._source.times.take(self._rows)

    def created(self) -> np.ndarray:
        """Whether each shape has been created yet"""
        shapes = self._source.shapes
        return np.array([shapes[row] is not None for row in self._rows.tolist()], dtype=bool)

    def properties_at(self, i: int) -> Dict:
        """
        What shape.properties would return for row i, without creating the
        shape (see BaseShape.properties)
        """
        row = int(self._rows[i])
        props = dict(self._source.properties[row] or {})
        dt = self._source.times.interval(row)
        if dt is not None:
            props['datetime_start'], props['datetime_end'] = dt.start, dt.end
        return props

    def type_names(self) -> List[str]:
        """The class name of each shape, without creating it"""
        type_ids = _shapely().get_type_id(self.geometries).tolist()
        return [_TYPE_NAMES[type_id] for type_id in type_ids]

    def point_columns(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Whether each row is a GeoPoint, and (N, 2) arrays of their longitudes and
        latitudes (NaN for other rows), read from the geometries where they
        already match what the shape would store.
        """
        shapely = _shapely()
        geometries = self.geometries
        is_point = shapely.get_type_id(geometries) == _POINT
        coords = np.full((len(geometries), 2), np.nan)

        point_idx = np.flatnonzero(is_point)
        if len(point_idx):
            coords[point_idx] = shapely.get_coordinates(geometries[point_idx])
            # Coordinate wraps values outside its range; read those from the shape
            for i in point_idx[~_in_coordinate_range(coords[point_idx])]:
                # pylint: disable-next=no-member
                coordinate = self[int(i)].coordinate  # type: ignore[attr-defined]
                coords[i] = coordinate.longitude, coordinate.latitude

        return is_point, coords

    def unchanged_geometries(self) -> np.ndarray:
        """
        Rows whose source geometry is exactly what shape.to_shapely() would
        return: points and linestrings (whose coordinates the shape keeps in
        order) within Coordinate's range and without M values. Polygons are
        excluded because shapes normalize their ring orientation.
        """
        shapely = _shapely()
        geometries = self.geometries
        candidates = np.isin(shapely.get_type_id(geometries), (_POINT, _LINESTRING))
        if hasattr(shapely, 'has_m'):
            candidates &= ~shapely.has_m(geometries)

        idx = np.flatnonzero(candidates)
        if len(idx):
            coords, coord_geom = shapely.get_coordinates(geometries[idx], return_index=True)
            out_of_range = ~_in_coordinate_range(coords)
            candidates[idx[np.unique(coord_geom[out_of_range])]] = False

        return candidates


class LazyPoints(LazyShapes):
    """
    A sequence of GeoPoints created on demand from arrays of longitudes and
    latitudes. Behaves as LazyShapes does, but needs shapely only to export
    (see geometries).

    Args:
        longitudes:
            The longitude of each point

        latitudes:
            The latitude of each point

        times: (Optional)
            The time each point is constructed with

        properties: (Optional)
            The properties to construct each point with, indexed by row. Kept
            as given, so may build each row's dict only when it's asked for.
    """

    def __init__(  # pylint: disable=super-init-not-called
        self,
        longitudes: np.ndarray,
        latitudes: np.ndarray,
        times: Optional[_TimeColumns] = None,
        properties: Optional[Sequence[Optional[Dict]]] = None,
    ):
        coords = np.column_stack(
            (np.asarray(longitudes, dtype=np.float64), np.asarray(latitudes, dtype=np.float64))
        )
        if not np.isfinite(coords).all():
            raise ValueError('Longitudes and latitudes may not be missing, NaN or infinite')

        # Store what Coordinate would; it wraps values outside its range
        for i in np.flatnonzero(~_in_coordinate_range(coords)).tolist():
            coordinate = Coordinate(*coords[i].tolist())
            coords[i] = coordinate.longitude, coordinate.latitude

        n = len(coords)
        self._source = _Source(
            coords,
            times if times is not None else _TimeColumns.from_intervals([None] * n),
            properties if properties is not None else [None] * n,
            [None] * n,
        )
        self._rows = np.arange(n)

    def _shape(self, row: int) -> BaseShape:
        source = self._source
        shape = source.shapes[row]
        if shape is None:
            shape = GeoPoint(
                Coordinate(*source.geometries[row].tolist()),
                dt=source.times.interval(row),
                properties=source.properties[row],
            )
            source.shapes[row] = shape
        return shape

    @property
    def geometries(self) -> np.ndarray:
        """Shapely points, built from the coordinates each time they're asked for"""
        return _shapely().points(self._source.geometries[self._rows])

    def type_names(self) -> List[str]:
        return ['GeoPoint'] * len(self)

    def point_columns(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.ones(len(self), dtype=bool), self._source.geometries[self._rows]

    def unchanged_geometries(self) -> np.ndarray:
        # The coordinates are stored as the shapes store them, without M values
        return np.ones(len(self), dtype=bool)


def _positions(coords: Sequence[Coordinate]) -> Optional[Tuple[List[List[float]], int]]:
    """Coordinate positions and their shared dimension, or None if mixed 2D/3D"""
    positions = [coord.to_position() for coord in coords]
    dims = {len(x) for x in positions}
    if len(dims) != 1:
        return None
    return positions, dims.pop()


def _closed_rings(rings: Optional[List[np.ndarray]]) -> Optional[List[np.ndarray]]:
    """
    A polygon's ring arrays (see PolygonBase._ring_arrays), or None if there
    are none or one is a ring shapely's Polygon constructor would have to
    repair; those are left to the shape's own conversion
    """
    if rings is None:
        return None
    for ring in rings:
        # Compared as lists of floats: cheaper than numpy on two positions
        if len(ring) < 4 or ring[0].tolist() != ring[-1].tolist():
            return None
    return rings


class _RaggedBuilder:
    """Accumulates one geometry type and dimension in shapely's ragged array layout"""

    def __init__(self, geometry_type, levels: int):
        self.geometry_type = geometry_type
        self.rows: List[int] = []
        # Positions from coordinates, or blocks of them from shapes' vertex
        # arrays; any one builder only ever receives one of the two
        self.coords: List[List[float]] = []
        self.blocks: List[np.ndarray] = []
        self.size = 0
        # Offsets from innermost (coordinates) to outermost (geometries)
        self.offsets: List[List[int]] = [[0] for _ in range(levels)]

    def add(self, coords: Union[List[List[float]], np.ndarray]) -> None:
        """Appends positions, or a block of them, and closes the innermost part"""
        if isinstance(coords, np.ndarray):
            self.blocks.append(coords)
        else:
            self.coords += coords
        self.size += len(coords)
        self.offsets[0].append(self.size)

    def build(self) -> np.ndarray:
        offsets = tuple(np.array(x, dtype=np.int64) for x in self.offsets) or None
        coords = (
            np.concatenate(self.blocks) if self.blocks
            else np.array(self.coords, dtype=np.float64)
        )
        return _shapely().from_ragged_array(self.geometry_type, coords, offsets)


# Shapes converted with PolygonBase._to_shapely. Exact types, so that a subclass
# overriding _to_shapely is converted with its own implementation
_POLYGON_TYPES = (GeoPolygon, GeoBox, GeoCircle, GeoEllipse, GeoRing)


def shapes_to_shapely(shapes: Sequence[BaseShape]) -> np.ndarray:
    """
    Converts shapes into an object array of shapely geometries, each identical
    to shape.to_shapely(), building each geometry type in a single
    vectorized call. Results are stored as each shape's to_shapely() cache.
    """
    shapely = _shapely()
    gtype = shapely.GeometryType
    out = np.empty(len(shapes), dtype=object)

    rows: Sequence[int] = range(len(shapes))
    if isinstance(shapes, LazyShapes):
        unchanged = shapes.unchanged_geometries()
        out[unchanged] = shapes.geometries[unchanged]
        rows = np.flatnonzero(~unchanged).tolist()

    builders: Dict[Tuple[Any, int], _RaggedBuilder] = {}

    def builder(geometry_type, dim: int, levels: int) -> _RaggedBuilder:
        key = (geometry_type, dim)
        if key not in builders:
            builders[key] = _RaggedBuilder(geometry_type, levels)
        return builders[key]

    fallback: List[int] = []
    for row in rows:
        shape = shapes[row]
        if shape.__dict__.get('_shapely') is not None:
            out[row] = shape.__dict__['_shapely']
            continue

        if type(shape) is GeoPoint:  # pylint: disable=unidiomatic-typecheck
            position = shape.coordinate.to_position()
            target = builder(gtype.POINT, len(position), 0)
            target.rows.append(row)
            target.coords.append(position)
            continue

        if type(shape) is GeoLineString:  # pylint: disable=unidiomatic-typecheck
            line = shape._vertex_array()  # pylint: disable=protected-access
            if line is not None:
                target = builder(gtype.LINESTRING, line.shape[1], 1)
                target.rows.append(row)
                target.add(line)
                continue

        elif type(shape) is MultiGeoPoint:  # pylint: disable=unidiomatic-typecheck
            result = _positions([x.centroid for x in shape.geoshapes])
            if result is not None:
                target = builder(gtype.MULTIPOINT, result[1], 1)
                target.rows.append(row)
                target.add(result[0])
                continue

        elif type(shape) is MultiGeoLineString:  # pylint: disable=unidiomatic-typecheck
            lines = [x._vertex_array() for x in shape.geoshapes]  # pylint: disable=protected-access
            dims = {x.shape[1] for x in lines if x is not None}
            if all(x is not None for x in lines) and len(dims) == 1:
                target = builder(gtype.MULTILINESTRING, dims.pop(), 2)
                target.rows.append(row)
                for line in cast(List[np.ndarray], lines):
                    target.add(line)
                target.offsets[1].append(len(target.offsets[0]) - 1)
                continue

        elif type(shape) is MultiGeoPolygon:  # pylint: disable=unidiomatic-typecheck
            polygons = [
                _closed_rings(x._ring_arrays())  # pylint: disable=protected-access
                for x in shape.geoshapes
            ]
            dims = {x[0].shape[1] for x in polygons if x is not None}
            if all(x is not None for x in polygons) and len(dims) == 1:
                target = builder(gtype.MULTIPOLYGON, dims.pop(), 3)
                target.rows.append(row)
                for polygon in cast(List[List[np.ndarray]], polygons):
                    for ring in polygon:
                        target.add(ring)
                    target.offsets[1].append(len(target.offsets[0]) - 1)
                target.offsets[2].append(len(target.offsets[1]) - 1)
                continue

        elif type(shape) in _POLYGON_TYPES:
            rings = _closed_rings(
                cast(PolygonBase, shape)._ring_arrays()  # pylint: disable=protected-access
            )
            if rings is not None:
                target = builder(gtype.POLYGON, rings[0].shape[1], 2)
                target.rows.append(row)
                for ring in rings:
                    target.add(ring)
                target.offsets[1].append(len(target.offsets[0]) - 1)
                continue

        fallback.append(row)

    for target in builders.values():
        out[target.rows] = target.build()

    for row in fallback:
        out[row] = shapes[row].to_shapely()

    # Keep each shape's to_shapely() consistent with what was returned here
    for row in rows:
        shape = shapes[row]
        if shape.__dict__.get('_shapely') is None:
            shape.__dict__['_shapely'] = out[row]

    return out

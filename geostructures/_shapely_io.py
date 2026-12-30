"""
Conversion between shapes and arrays of shapely geometries.

Collections read from geopandas (other than of points) keep the source
geometries and create each shape only when it is first accessed (see
LazyShapes), so filters and exports that work from arrays never need to create
most of them. from_shapely copies the coordinates into arrays instead (see
_shapely_stores), as every reader does with points (LazyPoints). Shapes
are built from coordinates read directly from the geometries rather than via
WKT text, which GEOS doesn't always write precisely enough to round-trip a
float.
"""

__all__ = [
    'LazyPoints', 'LazyShapes', 'ShapesRun', 'as_geometry_array', 'checked_coordinates', 'in_batches',
    'index_among',
    'shape_from_shapely', 'shapes_to_shapely', 'stored_coordinates', 'times_followed',
]

from typing import Any, Callable, Dict, Iterator, List, MutableMapping, Optional, Sequence, Tuple, Union, cast

import numpy as np

from geostructures._base import BaseShape, in_place_changes
from geostructures._point_store import PointStore
from geostructures.coordinates import Coordinate
from geostructures.multistructures import MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon
from geostructures.structures import (
    GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPoint, GeoPolygon, GeoRing, PolygonBase
)
from geostructures.time import GEOTIME_TYPE, TimeInterval, _TimeColumns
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

# The number of shapes a LazyPoints creates together when every one is asked
# for (see LazyPoints.__iter__)
_BATCH = 10_000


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
            for x in interiors if x is not None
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
    return _lon_lat_in_range(coords[:, 0], coords[:, 1])


def _lon_lat_in_range(lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """Pairs that Coordinate would store unchanged"""
    return (-180 <= lons) & (lons < 180) & (-90 <= lats) & (lats <= 90)


def checked_coordinates(
    longitudes: Any, latitudes: Any, strict: bool = False, names: Optional[Tuple[str, str]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Longitudes and latitudes as float64 arrays, once checked: the one policy
    on what may be read as a point, with nothing changed (see
    stored_coordinates for that). Raises ValueError for a missing, NaN or
    infinite value, and, where strict, for a latitude past 90 (which
    Coordinate carries over the pole, to another longitude). A longitude past
    180 is the same point written another way, so it is never refused. names,
    for the error, are the columns the values were in.
    """
    lons = np.asarray(longitudes, dtype=np.float64)
    lats = np.asarray(latitudes, dtype=np.float64)
    if lons.ndim != 1 or lats.shape != lons.shape:
        raise ValueError('Expected one longitude and one latitude per point')
    for values, name in zip((lons, lats), names or (None, None)):
        finite = np.isfinite(values)
        if not finite.all():
            if name is None:
                raise ValueError('Longitudes and latitudes may not be missing, NaN or infinite')
            row = int(np.flatnonzero(~finite)[0])
            raise ValueError(f"row {row}'s {name!r} is {values[row]}, and a coordinate may not be NaN or infinite")
    if strict and len(lats) and (lats.min() < -90 or lats.max() > 90):
        row = int(np.flatnonzero((lats < -90) | (lats > 90))[0])
        name = 'latitude' if names is None else names[1]
        raise ValueError(f"row {row}'s {name!r} is {lats[row]}, and a latitude is from -90 to 90")
    return lons, lats


def stored_coordinates(
    longitudes: Any, latitudes: Any, strict: bool = False, names: Optional[Tuple[str, str]] = None
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Longitudes and latitudes as float64 arrays holding what Coordinate would
    store, and whether they had to be copied to get there: checked (see
    checked_coordinates, which strict and names are for), then kept as given
    (so a view of a source column stays one) unless a value is outside
    Coordinate's range, when both are copied and those values wrapped
    """
    lons, lats = checked_coordinates(longitudes, latitudes, strict, names)
    wrap = np.flatnonzero(~_lon_lat_in_range(lons, lats)).tolist()
    if not wrap:
        return lons, lats, False

    lons, lats = lons.copy(), lats.copy()
    for i in wrap:
        coordinate = Coordinate(float(lons[i]), float(lats[i]))
        lons[i], lats[i] = coordinate.longitude, coordinate.latitude
    return lons, lats, True


def _carried_shapes(shapes: MutableMapping[int, BaseShape], idx: np.ndarray) -> Dict[int, BaseShape]:
    """The shapes already created for the rows idx takes, keyed by their new positions"""
    if not shapes:
        return {}
    made = np.fromiter(shapes, dtype=np.intp, count=len(shapes))
    return {int(i): shapes[int(idx[i])] for i in np.flatnonzero(np.isin(idx, made))}


def index_among(
    shapes: Sequence[BaseShape], value: Any, maybe: np.ndarray, start: int = 0, stop: Optional[int] = None
) -> int:
    """shapes.index(value, start, stop), comparing only the shapes that may equal it (maybe, a mask)"""
    for i in np.arange(len(shapes))[start:stop][maybe[start:stop]].tolist():
        shape = shapes[i]
        if shape is value or shape == value:
            return i
    raise ValueError(f'{value!r} is not in the collection')


def times_followed(times: _TimeColumns, shapes: Dict[int, BaseShape]) -> _TimeColumns:
    """times, with the time each of shapes (by row) has now where that is another"""
    rows, dts = [], []
    for row, shape in shapes.items():
        # (One given something else, a datetime say, has no interval to hold)
        if (shape.dt is None or isinstance(shape.dt, TimeInterval)) and not times.holds(row, shape.dt):
            rows.append(row)
            dts.append(shape.dt)
    if not rows:
        return times
    order = np.arange(len(times))
    order[rows] = len(times) + np.arange(len(rows))
    return times.concat(_TimeColumns.from_intervals(dts)).take(order)


def _same_values(first: Dict, second: Dict) -> bool:
    """Whether two rows' properties are the same, types and all, a NaN being the same as another"""
    try:
        return first.keys() == second.keys() and all(
            x is y or (type(x) is type(y) and (bool(x == y) or (x != x and y != y)))  # pylint: disable=comparison-with-itself
            for x, y in ((x, second[name]) for name, x in first.items())
        )
    except ValueError:
        # Values that do not compare as one (arrays)
        return False


def in_batches(shapes: Any, bulk: Callable[[List[int]], List[Dict]]) -> Iterator[BaseShape]:
    """
    Every one of shapes (a LazyPoints or LazyStored), those not created yet
    created a batch at a time from the properties bulk gives for some rows
    """
    created = shapes._source.shapes
    for first in range(0, len(shapes), _BATCH):
        batch = range(first, min(first + _BATCH, len(shapes)))
        missing = [row for row in batch if row not in created]
        if missing:
            shapes._create(missing, bulk(missing))
        for row in batch:
            yield created[row]


class ShapesRun(MutableMapping[int, BaseShape]):
    """
    The shapes created for one run of rows (first up to last) of a larger
    mapping, by their position in the run. Rows removed from either end of a
    collection leave such a run, so no shape is looked at for them. size is
    the number of rows in the arrays the run's are views of.
    """

    __slots__ = ('_shapes', '_first', '_last', '_size')

    def __init__(self, shapes: MutableMapping[int, BaseShape], first: int, last: int, size: int):
        self._shapes, self._first, self._last, self._size = shapes, first, last, size

    def __delitem__(self, row: int) -> None:
        del self._shapes[row + self._first]

    def __getitem__(self, row: int) -> BaseShape:
        if not 0 <= row < self._last - self._first:
            raise KeyError(row)
        return self._shapes[row + self._first]

    def __iter__(self) -> Iterator[int]:
        first, last = self._first, self._last
        return iter([row - first for row in self._shapes if first <= row < last])

    def __len__(self) -> int:
        return sum(self._first <= row < self._last for row in self._shapes)

    def __reduce__(self) -> Tuple[type, Tuple[Dict[int, BaseShape]]]:
        # (The run's own, and none of the rows beside it)
        return dict, (dict(self),)

    def __setitem__(self, row: int, shape: BaseShape) -> None:
        self._shapes[row + self._first] = shape

    @classmethod
    def of(
        cls, shapes: MutableMapping[int, BaseShape], n: int, first: int, last: int
    ) -> Optional['ShapesRun']:
        """
        The run first up to last of the shapes of n rows; None where it is
        under half of the rows the arrays have, which are then to be copied
        """
        base, start, size = (
            (shapes._shapes, shapes._first, shapes._size) if isinstance(shapes, cls) else (shapes, 0, n)
        )
        return cls(base, start + first, start + last, size) if 2 * (last - first) >= size else None


class _Source:  # pylint: disable=too-few-public-methods
    """
    The data a LazyShapes (and every subset taken from it) creates its shapes
    from. For a LazyPoints, geometries is a PointStore. shapes maps a source
    row to its shape, once created. columns, for a collection read from a
    frame, maps each role ('longitude', 'latitude',
    'datetime_start', 'datetime_end') to the source column that filled it,
    series holds each source column a store is a view of, and crs is the CRS
    the source's coordinates were projected from (None for WGS84).
    """

    __slots__ = ('geometries', 'times', 'properties', 'shapes', 'columns', 'series', 'crs')

    def __init__(  # pylint: disable=too-many-arguments
        self,
        geometries: Any,
        times: _TimeColumns,
        properties: Sequence,
        columns: Optional[Dict[str, str]] = None,
        series: Optional[Dict[str, Any]] = None,
        crs: Optional[str] = None,
    ):
        self.geometries = geometries
        self.times = times
        self.properties = properties
        self.shapes: MutableMapping[int, BaseShape] = {}
        self.columns = columns
        self.series = series
        self.crs = crs


class LazyShapes(Sequence[BaseShape]):
    """
    A sequence of shapes created on demand from shapely geometries. Each shape
    is created the first time it is accessed and then kept, and subsets taken
    with take() share those shapes, so a given row is always the same object.

    Rows are the source's rows, in order, until a subset is taken; only then
    is an index into the source kept.

    Args:
        geometries:
            An object array of supported, non-empty shapely geometries (see
            as_geometry_array)

        times: (Optional)
            The time each shape is constructed with

        properties: (Optional)
            The properties to construct each shape with
    """

    _source: _Source
    _rows: Optional[np.ndarray]
    _n: int

    def __init__(
        self,
        geometries: np.ndarray,
        times: Optional[_TimeColumns] = None,
        properties: Optional[Sequence[Optional[Dict]]] = None,
    ):
        n = len(geometries)
        self._source = _Source(
            geometries,
            times if times is not None else _TimeColumns.untimed(n),
            list(properties) if properties is not None else [None] * n,
        )
        self._rows, self._n = None, n

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, item):  # type: ignore[override]
        if isinstance(item, slice):
            return self.take(np.arange(self._n)[item])
        return self._shape(self._row(item))

    def __iter__(self) -> Iterator[BaseShape]:
        rows = range(self._n) if self._rows is None else self._rows.tolist()
        for row in rows:
            yield self._shape(row)

    def _row(self, i: int) -> int:
        """The source row of position i (negative counts from the end)"""
        rows = self._rows
        if rows is None:
            return range(self._n)[i]
        return int(rows[i])  # pylint: disable=unsubscriptable-object

    def _shape(self, row: int) -> BaseShape:
        source = self._source
        shape = source.shapes.get(row)
        if shape is None:
            shape = shape_from_shapely(
                source.geometries[row], source.times.interval(row), source.properties[row]
            )
            source.shapes[row] = shape
        return shape

    def _taken(self, array: np.ndarray) -> np.ndarray:
        """A per-source-row array for these rows; the array itself if they're all, in order"""
        rows = self._rows
        return array if rows is None else array[rows]

    def take(self, idx: np.ndarray) -> 'LazyShapes':
        """A subset of these shapes, sharing any already created"""
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        new = type(self).__new__(type(self))
        new._source = self._source
        new._rows = idx.astype(np.intp, copy=False) if self._rows is None else self._rows[idx]  # pylint: disable=unsubscriptable-object
        new._n = len(new._rows)
        return new

    @property
    def geometries(self) -> np.ndarray:
        """The source geometries"""
        return self._taken(self._source.geometries)

    def time_columns(self) -> _TimeColumns:
        """The time each shape is (or will be) constructed with"""
        times = self._source.times
        return times if self._rows is None else times.take(self._rows)

    def created(self) -> np.ndarray:
        """Whether each shape has been created yet"""
        made = np.fromiter(self._source.shapes, dtype=np.intp, count=len(self._source.shapes))
        if self._rows is None:
            out = np.zeros(self._n, dtype=bool)
            out[made] = True
            return out
        return np.isin(self._rows, made)

    def properties_at(self, i: int) -> Dict:
        """
        What shape.properties would return for row i, without creating the
        shape (see BaseShape.properties)
        """
        row = self._row(i)
        props = dict(self._source.properties[row] or {})
        dt = self._source.times.interval(row)
        if dt is not None:
            props['datetime_start'], props['datetime_end'] = dt.start, dt.end
        return props

    def type_names(self) -> List[str]:
        """The class name of each shape, without creating it"""
        type_ids = _shapely().get_type_id(self.geometries).tolist()
        return [_TYPE_NAMES[type_id] for type_id in type_ids]

    def point_columns(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Whether each row is a GeoPoint, and arrays of their longitudes and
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

        return is_point, coords[:, 0], coords[:, 1]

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

    Its three parts (properties, coordinates and times) are matched by
    position: row i of each belongs to point i. A subset (take) takes its rows
    from all three, so it never keeps an index into its parent.

    The two arrays are kept as given (so a view of a source column stays one)
    unless a value is outside Coordinate's range, when they are copied and
    those values wrapped as Coordinate would store them.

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
            An object with a take(idx) method (a frame's rows) takes a
            subset's rows with it; a plain sequence is taken row by row. One
            with a match_points(lons, lats) method is given the stored
            coordinates, to check against the rows it reads later.

        columns: (Optional)
            For points read from a frame: the source column of each role
            ('longitude', 'latitude', 'datetime_start', 'datetime_end')

        series: (Optional)
            For points read from a frame: each source column a store is a view of

        crs: (Optional)
            For points read from a frame: the CRS their coordinates were
            projected from, if not WGS84

        z: (Optional)
            The Z value of each point, if the points have Z

        m: (Optional)
            The M value of each point, if the points have M
    """

    def __init__(  # pylint: disable=super-init-not-called,too-many-arguments
        self,
        longitudes: np.ndarray,
        latitudes: np.ndarray,
        times: Optional[_TimeColumns] = None,
        properties: Optional[Sequence[Optional[Dict]]] = None,
        columns: Optional[Dict[str, str]] = None,
        series: Optional[Dict[str, Any]] = None,
        crs: Optional[str] = None,
        z: Optional[np.ndarray] = None,
        m: Optional[np.ndarray] = None,
    ):
        # Store what Coordinate would; it wraps values outside its range
        lons, lats, wrapped = stored_coordinates(longitudes, latitudes)
        if wrapped and series and columns:
            # The coordinate stores are no longer views of those columns
            series = {
                k: v for k, v in series.items()
                if k not in (columns.get('longitude'), columns.get('latitude'))
            }

        n = len(lons)
        self._set_source(
            _Source(
                PointStore(
                    lons,
                    lats,
                    None if z is None else np.asarray(z, dtype=np.float64),
                    None if m is None else np.asarray(m, dtype=np.float64),
                ),
                times if times is not None else _TimeColumns.untimed(n),
                properties if properties is not None else [None] * n,
                columns,
                series,
                crs,
            ),
            n,
        )

    @classmethod
    def _from_stores(  # pylint: disable=too-many-arguments
        cls,
        points: PointStore,
        times: _TimeColumns,
        properties: Sequence,
        columns: Optional[Dict[str, str]],
        crs: Optional[str],
    ) -> 'LazyPoints':
        """Points from stores already checked and wrapped (taken from another LazyPoints)"""
        new = cls.__new__(cls)
        new._set_source(
            _Source(points, times, properties, columns, crs=crs),
            len(points),
        )
        return new

    def __getstate__(self) -> Dict[str, Any]:
        # The count of changes is this process's own, so another looks again
        return {**self.__dict__, '_changed': [], '_looked': None}

    def __iter__(self) -> Iterator[BaseShape]:
        # Where the data can give many rows at once (rows(idx)), the shapes
        # not yet created are made a batch at a time, their rows taken together
        bulk = getattr(self._source.properties, 'rows', None)
        if bulk is None:
            yield from super().__iter__()
            return
        yield from in_batches(self, bulk)

    def _create(self, rows: List[int], properties: List[Dict]) -> None:
        """Creates the shapes of the source rows given, with their properties"""
        source = self._source
        points, times = source.geometries, source.times
        for row, props in zip(rows, properties):
            source.shapes[row] = GeoPoint(
                points.coordinate(row), dt=times.interval(row), properties=props,
            )

    def _set_source(self, source: _Source, n: int) -> None:
        self._source, self._rows, self._n = source, None, n
        match = getattr(source.properties, 'match_points', None)
        if match is not None:
            points = source.geometries
            match(points.longitudes, points.latitudes)
        # Rows whose point was changed in place, and in_place_changes() when
        # they were looked for; None to look the next time they are needed
        self._changed: List[int] = []
        self._looked: Optional[int] = in_place_changes()

    def _differs(self, row: int, shape: Any) -> bool:
        """Whether shape, created for row, has been given another place, time or properties since"""
        source = self._source
        return (
            shape.coordinate != source.geometries.coordinate(row)
            or (isinstance(shape.dt, (TimeInterval, type(None))) and not source.times.holds(row, shape.dt))
            or not _same_values(shape._properties, source.properties[row] or {})
        )

    def _shape(self, row: int) -> BaseShape:
        source = self._source
        shape = source.shapes.get(row)
        if shape is None:
            shape = GeoPoint(
                source.geometries.coordinate(row),
                dt=source.times.interval(row),
                properties=source.properties[row],
            )
            source.shapes[row] = shape
        return shape

    def take(self, idx: np.ndarray) -> 'LazyPoints':
        """
        A subset of these points: the rows idx selects, in its order, taken
        from the properties, the coordinates and the times alike. Shapes
        already created for those rows are carried over. Taking every row in
        order shares this object's parts rather than copying them.
        """
        idx = np.asarray(idx)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        idx = idx.astype(np.intp, copy=False)

        source = self._source
        new = type(self).__new__(type(self))
        n = len(idx)
        if n == self._n and bool((idx == np.arange(n)).all()):
            new._set_source(source, n)
            new._changed, new._looked = self._changed, self._looked
            return new

        properties = source.properties
        take = getattr(properties, 'take', None)
        new_source = _Source(
            source.geometries.take(idx),
            source.times.take(idx),
            take(idx) if take is not None else [properties[i] for i in idx.tolist()],
            source.columns,
            crs=source.crs,
        )
        new_source.shapes = _carried_shapes(source.shapes, idx)
        new._set_source(new_source, n)
        new._looked = None if self._changed else self._looked
        return new

    def changed(self) -> List[int]:
        """
        The rows whose point has been changed in place (which is deprecated),
        so the arrays and the table no longer say what it holds. Looked for
        once after each change of any shape. None beside a frame, which has
        the data whatever is done to a point.
        """
        count = in_place_changes()
        if self._looked != count:
            source = self._source
            # pylint: disable=attribute-defined-outside-init
            self._changed = [] if hasattr(source.properties, 'frame_calls') else [
                row for row, shape in source.shapes.items() if self._differs(row, shape)
            ]
            self._looked = count
        return self._changed

    @property
    def geometries(self) -> np.ndarray:
        """
        Shapely points, built from the coordinates (and Z, where the points
        have it) each time they're asked for. Shapely points carry no M, as
        GeoPoint.to_shapely gives none.
        """
        points = self._source.geometries
        z = points.z
        return _shapely().points(
            self._taken(points.longitudes),
            self._taken(points.latitudes),
            None if z is None else self._taken(z),
        )

    @property
    def points(self) -> PointStore:
        """The point store: every point's coordinates, in order"""
        return self._source.geometries

    def index(self, value: Any, start: int = 0, stop: Optional[int] = None) -> int:
        """As a list's index, creating only the points where value is"""
        if type(value) is not GeoPoint:  # pylint: disable=unidiomatic-typecheck
            return super().index(value, start, stop)  # type: ignore[arg-type]
        points, coordinate = self._source.geometries, value.coordinate
        maybe = (points.longitudes == coordinate.longitude) & (points.latitudes == coordinate.latitude)
        # A point created may have been given another place since
        return index_among(self, value, maybe | self.created(), start, stop)

    def type_names(self) -> List[str]:
        return ['GeoPoint'] * len(self)

    def point_columns(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        points, changed = self._source.geometries, self.changed()
        lons, lats = points.longitudes, points.latitudes
        if changed:
            places = [cast(GeoPoint, self[row]).coordinate for row in changed]
            lons, lats = lons.copy(), lats.copy()
            lons[changed], lats[changed] = [x.longitude for x in places], [x.latitude for x in places]
        return np.ones(len(self), dtype=bool), lons, lats

    def time_columns(self) -> _TimeColumns:
        return times_followed(self._source.times, {row: self[row] for row in self.changed()})

    def unchanged_geometries(self) -> np.ndarray:
        # The coordinates are stored as the shapes store them, without M
        # values, unless changed in place
        unchanged = np.ones(len(self), dtype=bool)
        unchanged[self.changed()] = False
        return unchanged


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

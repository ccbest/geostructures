"""
Reading and writing zipped shapefiles (from_shapefile, to_shapefile).

An archive whose layers all hold points (Point, PointZ or PointM) is read
straight into the three parts, building no shape: the coordinates into a
point store (with Z and M where the layers have them), the times parsed in
one pass, and the records' other fields into a light table. Any other archive
is read shape by shape, as it always was. Either way a layer's .prj is read,
and coordinates in any CRS other than WGS84 are projected to it.

An all-point collection held as points (LazyPoints) is written from its
stores without building shapes; any other is written shape by shape.
"""

__all__ = ['read_shapefile', 'write_shapefile']

from collections import defaultdict
from datetime import date, datetime, tzinfo
import math
import os
from pathlib import Path
import tempfile
from typing import (
    Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple, Union, cast,
)
from zipfile import ZipFile

import numpy as np

from geostructures import LOGGER
from geostructures._as_frame import check_tool
from geostructures._base import BaseShape, LineLikeMixin, PolygonLikeMixin
from geostructures._crs import WGS84, is_wgs84, project_xy
from geostructures._light_table import _MISSING, LightTable, _fast_column
from geostructures._shapely_io import LazyPoints
from geostructures._stored_in_place import followed
from geostructures.coordinates import Coordinate
from geostructures.multistructures import (
    MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon,
)
from geostructures.structures import GeoLineString, GeoPoint, GeoPolygon
from geostructures.time import TimeInterval, _endpoint, _TimeColumns, _to_datetime, _zones
from geostructures.utils.conditional_imports import import_optional
from geostructures.utils.functions import default_to_zulu
from geostructures.utils.logging import warn_once

# Shape types (the shapefile specification's numbers) of the point layers
_POINT, _POINTZ, _POINTM = 1, 11, 21
# The width and decimals of a float property's dbf field: the width is pyshp's
# default, and the decimals the most it holds beside a sign, a leading digit
# and the point. pyshp writes a value with this many decimals and cuts it to
# the width, keeping 17 or more significant digits (so float64's exact value)
# for any value from 1e-30 to just under 1e48. A value whose whole part is
# wider than the field raises rather than being cut
_FLOAT_WIDTH, _FLOAT_DECIMALS = 50, 47
# M values below this are "no data" (the specification; pyshp reads them as None)
_NODATA = -10e38

# The .prj texts of WGS84 recognised without pyproj, with whitespace removed:
# geostructures' own, Esri's (also pyproj's WKT1_ESRI), and GDAL's WKT1 with
# and without the axis order
_GS_PRJ = (
    'GEOGCS["WGS 84",'
    'DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],'
    'UNIT["degree",0.0174532925199433]]'
)
_GDAL_WGS84 = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
    'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,'
    'AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
    '{axis}AUTHORITY["EPSG","4326"]]'
)
_WGS84_PRJ = frozenset(
    ''.join(x.split()) for x in (
        _GS_PRJ,
        'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
        'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]',
        _GDAL_WGS84.format(axis=''),
        _GDAL_WGS84.format(axis='AXIS["Latitude",NORTH],AXIS["Longitude",EAST],'),
    )
)

# The largest longitude and latitude, either side of 0, taken as degrees where a
# layer's CRS is not known: longitudes may run to 360, and the margin is for a
# value rounded just past a pole
_DEGREE_LIMITS = np.array([360., 90.]) + 1e-6

# The geostructures class built for each GeoJSON type pyshp gives a shape
_CONV_MAP = {
    'Point': GeoPoint,
    'LineString': GeoLineString,
    'Polygon': GeoPolygon,
    'MultiPoint': MultiGeoPoint,
    'MultiLineString': MultiGeoLineString,
    'MultiPolygon': MultiGeoPolygon,
}


def _shapefile():
    import_optional('shapefile')
    import shapefile  # pylint: disable=import-outside-toplevel
    return shapefile


# ------------------------------------------------------------------ the .prj


def _prj_crs(prj: str, layer: str, crs: Optional[str]) -> Tuple[Optional[Any], bool]:
    """
    The CRS a .prj's text names, or None where it is WGS84, and whether it is
    known (from the .prj or crs) rather than assumed. The common WGS84
    texts are recognised without pyproj; any other is read by pyproj. Where
    pyproj cannot read it, the layer is in crs (the caller's), with a one-time
    warning; so too where pyproj is not installed, but any crs other than
    WGS84 then raises ImportError. Without crs, both are taken as WGS84 (as
    before .prj files were read)
    """
    if ''.join(prj.split()) in _WGS84_PRJ:
        return None, True
    try:
        import_optional('pyproj')
    except ImportError:
        is_wgs84(crs)  # Raises ImportError for any crs but WGS84, which needs pyproj too
        warn_once(
            'A shapefile .prj could not be checked because pyproj is not installed; '
            'its coordinates are read as WGS84 longitude and latitude. Install '
            'geostructures[proj] to read files in other CRSs. (this warning will not repeat)'
        )
        return None, crs is not None
    from pyproj import CRS  # pylint: disable=import-outside-toplevel
    from pyproj.exceptions import CRSError  # pylint: disable=import-outside-toplevel

    try:
        read = CRS.from_wkt(prj)
    except CRSError:
        taken = 'as WGS84 longitude and latitude' if is_wgs84(crs) else f'in the crs given, {crs!r}'
        warn_once(
            f'The .prj of shapefile layer {layer!r} could not be read; its coordinates '
            f'are read {taken}. (this warning will not repeat)'
        )
        return (None if is_wgs84(crs) else crs), crs is not None
    return (None if is_wgs84(read) else read), True  # type: ignore[arg-type]


def _layer_crs(
    archive: ZipFile, names: Sequence[str], file_name: str, crs: Optional[str]
) -> Tuple[Optional[Any], bool]:
    """
    The CRS a layer's coordinates are in, or None for WGS84: its .prj's where
    the archive has one for it that can be read (an empty one counts as none),
    else crs (the caller's). Then whether that is known, or WGS84 is assumed
    for want of either
    """
    stem = os.path.splitext(file_name)[0]
    for ext in ('.prj', '.PRJ'):
        if stem + ext in names:
            data = archive.read(stem + ext)
            try:
                text = data.decode('utf-8-sig')
            except UnicodeDecodeError:
                text = data.decode('latin-1')
            if text.strip():
                return _prj_crs(text, file_name, crs)
    return (None if is_wgs84(crs) else crs), crs is not None


def _prj_text(crs: Optional[str]) -> str:
    """The .prj written for crs: geostructures' own for WGS84, else the CRS as WKT1_ESRI"""
    if is_wgs84(crs):
        return _GS_PRJ
    from pyproj import CRS  # pylint: disable=import-outside-toplevel

    text = CRS.from_user_input(crs).to_wkt('WKT1_ESRI')
    if text is None:
        raise ValueError(f'{crs!r} cannot be written as a .prj (WKT1_ESRI)')
    return text


# ------------------------------------------------------------------ reading


class _Layer(NamedTuple):
    """One layer of an archive, as pyshp opens it"""

    name: str
    reader: Any
    # The layer's .shp file, as bytes
    shp: bytes
    # The CRS its coordinates are in; None for WGS84
    crs: Optional[Any]
    # Whether a .prj or the caller named that CRS; if not, WGS84 is assumed
    crs_known: bool = True


class _Points(NamedTuple):
    """The points of one point layer, one value per shape"""

    lons: np.ndarray
    lats: np.ndarray
    z: Optional[np.ndarray]
    # The M values, and whether each has one (pyshp's None where it has not);
    # None where the layer's type holds no M
    m: Optional[np.ndarray]
    has_m: Optional[np.ndarray]


def _shape_count(layer: _Layer) -> Optional[int]:
    """
    The shapes in a layer's .shp, as pyshp counts them (from the .shx where it
    has a count, else to the end of the file); None where the file cannot be
    read as equal-length records with no space between them
    """
    shp = layer.shp
    if len(shp) < 100:
        return None
    num_shapes = layer.reader.numShapes
    if num_shapes:
        return num_shapes
    if len(shp) == 100:
        return 0
    content = int(np.frombuffer(shp, dtype='>i4', count=1, offset=104)[0]) * 2
    size, rest = divmod(len(shp) - 100, 8 + content)
    return None if rest else size


def _uniform_points(layer: _Layer, n: int, shape_type: int) -> Optional[_Points]:
    """
    The points of a layer whose n records are all its shape type and all the
    same length, read from its .shp as arrays; None for any other layer
    """
    shp = layer.shp
    if n == 0:
        return None
    content = int(np.frombuffer(shp, dtype='>i4', count=1, offset=104)[0]) * 2
    size = 8 + content
    if len(shp) < 100 + n * size:
        return None
    records = np.frombuffer(shp, dtype=np.uint8, count=n * size, offset=100).reshape(n, size)
    lengths = records[:, 4:8].copy().view('>i4')[:, 0]
    types = records[:, 8:12].copy().view('<i4')[:, 0]
    if not ((lengths * 2 == content).all() and (types == shape_type).all()):
        return None

    def doubles(offset: int) -> np.ndarray:
        return records[:, offset:offset + 8].copy().view('<f8')[:, 0]

    # Content: shape type (4 bytes), x and y; then z, then m, where present
    z = m = has_m = None
    if shape_type == _POINTZ:
        if content < 28:
            return None
        z = doubles(28)
        m_at = 36
    else:
        m_at = 28
    if shape_type in (_POINTZ, _POINTM):
        if content >= m_at:
            m = doubles(m_at)
            has_m = m > _NODATA
        else:
            m, has_m = np.zeros(n), np.zeros(n, dtype=bool)
    return _Points(doubles(12), doubles(20), z, m, has_m)


def _each_point(layer: _Layer) -> _Points:
    """
    The points of a layer read shape by shape through pyshp, for a layer that
    is not equal-length records: each must be a point (pyshp raises for a
    null shape, as it always has)
    """
    shapes = layer.reader.shapes()
    for shape in shapes:
        arc_type = shape.__geo_interface__.get('type')
        if arc_type != 'Point':  # pragma: no cover
            # A point layer's shapes are points or null shapes, which raise above
            raise ValueError(f'Shapefile contains unsupported shape type: {layer.reader.shapeTypeName}')
    shape_type = layer.reader.shapeType
    n = len(shapes)
    lons = np.fromiter((x.points[0][0] for x in shapes), dtype=np.float64, count=n)
    lats = np.fromiter((x.points[0][1] for x in shapes), dtype=np.float64, count=n)
    z = m = has_m = None
    if shape_type == _POINTZ:
        z = np.fromiter((x.z[0] for x in shapes), dtype=np.float64, count=n)
    if shape_type in (_POINTZ, _POINTM):
        values = [x.m[0] for x in shapes]
        has_m = np.fromiter((x is not None for x in values), dtype=bool, count=n)
        m = np.fromiter((0. if x is None else x for x in values), dtype=np.float64, count=n)
    return _Points(lons, lats, z, m, has_m)


def _check_coordinates(layer: _Layer, xy: np.ndarray, counts: Optional[np.ndarray] = None) -> None:
    """
    Raise ValueError naming the layer and record of the first coordinate pair
    that is NaN or infinite (a Coordinate never stores one) or, where the
    layer is only assumed to be WGS84, that cannot be degrees. counts holds
    each record's number of pairs, where a record may hold more than one
    """
    def _record(bad: np.ndarray) -> int:
        first = int(np.flatnonzero(bad)[0])
        return first if counts is None else int(np.searchsorted(np.cumsum(counts), first, side='right'))

    bad = ~np.isfinite(xy).all(axis=1)
    if bad.any():
        raise ValueError(
            f'Shapefile layer {layer.name!r}, record {_record(bad)}: coordinates may not be NaN or infinite'
        )
    if layer.crs_known:
        return
    bad = (np.abs(xy) > _DEGREE_LIMITS).any(axis=1)
    if bad.any():
        x, y = xy[np.flatnonzero(bad)[0]].tolist()
        raise ValueError(
            f'Shapefile layer {layer.name!r}, record {_record(bad)}: ({x}, {y}) cannot be a longitude and '
            "latitude, and the layer has no .prj that can be read to say what CRS it is in. Pass crs, e.g. "
            "crs='EPSG:32633', to name it (crs='EPSG:4326' reads the values as degrees whatever their size)."
        )


def _point_times(starts: Sequence[Any], ends: Sequence[Any]) -> _TimeColumns:
    """
    The times of each record from its start and end fields' values, with the
    rules from_shapefile has always had: an empty value is no time; each value
    is read by datetime.fromisoformat; one time, or a start equal to its end,
    is that instant (a naive one taken as UTC, with the one-time warning);
    otherwise an interval, which raises ValueError for an end before its
    start. Each distinct value is read once.
    """
    n = len(starts)
    s_micros, e_micros = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    s_tz, e_tz = np.full(n, None, dtype=object), np.full(n, None, dtype=object)
    has = np.zeros(n, dtype=bool)
    read: Dict[Tuple[type, Any], Tuple[datetime, int, tzinfo, bool]] = {}
    warned = False

    def parse(value: Any) -> Tuple[datetime, int, tzinfo, bool]:
        key = (type(value), value)
        out = read.get(key)
        if out is None:
            dt = datetime.fromisoformat(value)
            micros, tz = _endpoint(dt)
            out = read[key] = (dt, micros, tz, dt.tzinfo is None)
        return out

    for i, (start, end) in enumerate(zip(starts, ends)):
        start, end = start or None, end or None
        if start is None and end is None:
            continue
        first = parse(start) if start else None
        last = parse(end) if end else None
        if first is None or last is None or (first[3] == last[3] and first[1] == last[1]):
            # One instant: the start where there is one (datetime equality)
            dt, micros, tz, naive = first or last  # type: ignore[misc]
            if naive and not warned:
                default_to_zulu(dt)
                warned = True
            s_micros[i] = e_micros[i] = micros
            s_tz[i] = e_tz[i] = tz
        else:
            if last[1] < first[1]:
                TimeInterval(first[0], last[0])  # raises, with its own message
            s_micros[i], s_tz[i] = first[1], first[2]
            e_micros[i], e_tz[i] = last[1], last[2]
        has[i] = True

    return _TimeColumns(s_micros, e_micros, None if has.all() else has, _zones(s_tz), _zones(e_tz))


def _layers(archive: ZipFile, zip_fpath: Union[str, Path], read_layers: Optional[List[str]],
            crs: Optional[str]) -> Iterator[_Layer]:
    """The archive's layers to read, in its order, each opened by pyshp as it always was"""
    shapefile = _shapefile()
    names = archive.namelist()
    for file_name in names:
        if read_layers and file_name.split('.')[0] not in read_layers:
            continue
        if not file_name.endswith('.shp'):
            continue
        reader = shapefile.Reader(Path(zip_fpath) / file_name)
        reader.shp.seek(0)
        shp = reader.shp.read()
        yield _Layer(file_name, reader, shp, *_layer_crs(archive, names, file_name, crs))


def _point_layers(layers: List[_Layer]) -> Optional[List[Tuple[_Layer, _Points]]]:
    """
    The points of each layer that holds any, where every layer holds only
    points and they all have Z or all lack it, and the same for M; None for
    any other archive
    """
    out = []
    for layer in layers:
        shape_type = layer.reader.shapeType
        if shape_type not in (_POINT, _POINTZ, _POINTM):
            if layer.reader.shapes():
                return None
            continue
        n = _shape_count(layer)
        points = None if n is None else _uniform_points(layer, n, shape_type)
        if points is None:
            if n == 0:
                continue
            points = _each_point(layer)
            if len(points.lons) == 0:
                continue
        out.append((layer, points))

    def same(flags: List[Optional[np.ndarray]]) -> bool:
        every = [x is not None and bool(x.all()) for x in flags]
        return all(every) or not any(x is not None and bool(x.any()) for x in flags)

    if not same([None if p.z is None else np.ones(1, dtype=bool) for _, p in out]):
        return None
    if not same([p.has_m for _, p in out]):
        return None
    return out


def _projected(layer: _Layer, lons: np.ndarray, lats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    _check_coordinates(layer, np.column_stack([lons, lats]))
    if layer.crs is None:
        return lons, lats
    return project_xy(lons, lats, layer.crs, WGS84)


def _read_points(cls: Any, read: List[Tuple[_Layer, _Points]], time_fields: Tuple[str, str]) -> Any:
    """A collection of cls holding the points of an all-point archive's layers, building no shape"""
    lons, lats, zs, ms = [], [], [], []
    columns: Dict[str, List[Any]] = {}
    starts: List[Any] = []
    ends: List[Any] = []
    total = 0
    for layer, points in read:
        records = layer.reader.records()
        # Shapes and records are paired in order, as zip pairs them
        n = min(len(points.lons), len(records))
        x, y = _projected(layer, points.lons[:n], points.lats[:n])
        lons.append(x)
        lats.append(y)
        if points.z is not None:
            zs.append(points.z[:n])
        if points.m is not None and points.has_m is not None and points.has_m.all():
            ms.append(points.m[:n])

        # Each field's values, as record.as_dict() names them (a repeated
        # name takes its last field's value, in its first field's place)
        positions = {field[0]: i for i, field in enumerate(layer.reader.fields[1:])}
        none = [None] * n
        for role, values in zip(time_fields, (starts, ends)):
            at = positions.get(role)
            values.extend(none if at is None else [r[at] for r in records[:n]])
        for name, at in positions.items():
            if name in time_fields:
                continue
            column = columns.get(name)
            if column is None:
                column = columns[name] = [_MISSING] * total
            column.extend(r[at] for r in records[:n])
        total += n
        for column in columns.values():
            column.extend([_MISSING] * (total - len(column)))

    table_columns, present, nan_is_none = {}, {}, set()
    for name, values in columns.items():
        array, mask, nan_none = _fast_column(values)
        table_columns[name] = array
        if mask is not None:
            present[name] = mask
        if nan_none:
            nan_is_none.add(name)
    table = LightTable(table_columns, present, total, frozenset(nan_is_none))

    held = LazyPoints(
        np.concatenate(lons) if lons else np.zeros(0),
        np.concatenate(lats) if lats else np.zeros(0),
        _point_times(starts, ends),
        table,
        z=np.concatenate(zs) if zs else None,
        m=np.concatenate(ms) if ms else None,
    )
    return cls._from_lazy(held)  # pylint: disable=protected-access


def _get_dt(rec: Dict[str, Any], time_start_field: str, time_end_field: str) -> Any:
    """Grabs datetime data and returns appropriate struct"""
    # Convert empty strings to None
    dt_start = rec.get(time_start_field) or None
    dt_end = rec.get(time_end_field) or None
    if dt_start is None and dt_end is None:
        return None

    if dt_start:
        dt_start = datetime.fromisoformat(dt_start)

    if dt_end:
        dt_end = datetime.fromisoformat(dt_end)

    if not (dt_start and dt_end) or dt_start == dt_end:
        return dt_start or dt_end

    return TimeInterval(dt_start, dt_end)


def _ready_shapes(layer: _Layer, shapes: List[Any]) -> None:
    """
    Check a layer's pyshp shapes for coordinates that cannot be read,
    and project them to WGS84 where the layer is in another CRS, before any
    is built
    """
    counts = np.fromiter((len(x.points) for x in shapes), dtype=np.intp, count=len(shapes))
    if not counts.sum():
        return
    xy = np.array([point[:2] for shape in shapes for point in shape.points], dtype=np.float64)
    _check_coordinates(layer, xy, counts)
    if layer.crs is None:
        return
    x, y = project_xy(xy[:, 0], xy[:, 1], layer.crs, WGS84)
    projected = list(zip(x.tolist(), y.tolist()))
    first = 0
    for shape, count in zip(shapes, counts.tolist()):
        shape.points = projected[first:first + count]
        first += count


def _read_shapes(cls: Any, layers: List[_Layer], time_fields: Tuple[str, str], as_frame: str) -> Any:
    """A collection of cls built shape by shape from an archive's layers, as always"""
    shapes = []
    for layer in layers:
        reader = layer.reader
        layer_shapes = reader.shapes()
        if not layer_shapes:  # pragma: no cover
            # Layer is empty
            continue

        _ready_shapes(layer, layer_shapes)
        for shape, record in zip(layer_shapes, reader.records()):
            arc_type = shape.__geo_interface__.get('type')
            if arc_type not in _CONV_MAP:  # pragma: no cover
                raise ValueError(
                    f'Shapefile contains unsupported shape type: {reader.shapeTypeName}'
                )

            geostructs_type = _CONV_MAP[arc_type]

            props = record.as_dict()
            dt = _get_dt(props, *time_fields)
            props = {
                k: v for k, v in props.items() if k not in time_fields
            }

            shapes.append(
                geostructs_type.from_pyshp(shape, dt=dt, properties=props)  # type: ignore
            )

    return cls(shapes, as_frame=as_frame)


def read_shapefile(  # pylint: disable=too-many-arguments
    cls: Any,
    zip_fpath: Union[str, Path],
    time_start_field: str,
    time_end_field: str,
    read_layers: Optional[List[str]],
    as_frame: str,
    crs: Optional[str],
) -> Any:
    """See CollectionBase.from_shapefile"""
    check_tool(as_frame)
    time_fields = (time_start_field, time_end_field)
    with ZipFile(zip_fpath, 'r') as archive:
        layers = list(_layers(archive, zip_fpath, read_layers, crs))

    try:
        points = _point_layers(layers)
        if points is None:
            return _read_shapes(cls, layers, time_fields, as_frame)
        fc = _read_points(cls, points, time_fields)
        return fc if as_frame == 'light' else fc.as_frame(as_frame)
    finally:
        for layer in layers:
            layer.reader.close()


# ------------------------------------------------------------------ writing


def _iter_coords(geom) -> Iterable[Coordinate]:
    """Yield every Coordinate contained in *geom* (recursively)."""
    if isinstance(geom, GeoPoint):
        yield geom.centroid

    elif isinstance(geom, MultiGeoPoint):
        for pt in geom.geoshapes:
            yield pt.centroid

    elif isinstance(geom, GeoLineString):
        yield from geom.vertices

    elif isinstance(geom, MultiGeoLineString):
        for line in geom.geoshapes:
            yield from line.vertices

    elif isinstance(geom, PolygonLikeMixin):
        for ring in geom.linear_rings():
            yield from ring

    # Unrecognized shape types yield nothing


def _dimensionality(geom) -> str:
    """Return 'XYZ' (has Z), 'XYM' (has M, no Z) or 'XY'."""
    has_z = has_m = False
    for c in _iter_coords(geom):
        has_z |= getattr(c, "z", None) is not None
        has_m |= getattr(c, "m", None) is not None
        if has_z:  # once True the result cannot change
            break
    if has_z:
        return "XYZ"
    if has_m:
        return "XYM"
    return "XY"


def _convert_dt(val: Any) -> Any:
    """Convert date / datetime to ISO strings so dBASE does not choke."""
    return val.isoformat() if isinstance(val, (date, datetime)) else val


class _ProjectingWriter:  # pylint: disable=too-few-public-methods
    """
    A pyshp writer for a shape's to_pyshp, which passes each call on with the
    x and y of every coordinate projected from WGS84 to another CRS
    """

    _ONE = frozenset(('point', 'pointz', 'pointm'))
    _MANY = frozenset((
        'line', 'linez', 'linem', 'poly', 'polyz', 'polym',
        'multipoint', 'multipointz', 'multipointm',
    ))

    def __init__(self, writer: Any, crs: str):
        self._writer = writer
        self._crs = crs

    def __getattr__(self, name: str) -> Callable:
        method = getattr(self._writer, name)
        if name in self._ONE:
            def one(x, y, *rest):
                (px,), (py,) = self._xy([x], [y])
                return method(px, py, *rest)
            return one
        if name in self._MANY:  # pragma: no branch
            def many(parts):
                return method(self._parts(parts))
            return many
        return method  # pragma: no cover

    def _parts(self, parts: List[Any]) -> List[Any]:
        """Coordinates (a list of them, or a list of lists) with x and y projected"""
        if not parts or not isinstance(parts[0][0], (list, tuple)):
            xs, ys = self._xy([p[0] for p in parts], [p[1] for p in parts])
            return [[x, y, *p[2:]] for x, y, p in zip(xs, ys, parts)]
        return [self._parts(part) for part in parts]

    def _xy(self, xs: List[float], ys: List[float]) -> Tuple[List[float], List[float]]:
        x, y = project_xy(np.array(xs), np.array(ys), WGS84, self._crs)
        return x.tolist(), y.tolist()


class _StoredPoints(NamedTuple):
    """An all-point collection's points, read from its stores"""

    # Each point's properties, as its shape's properties would give them
    properties: List[Dict[str, Any]]
    # Each point's coordinates as its shape's to_pyshp writes them
    coordinates: List[Tuple[float, ...]]
    dimensionality: str


def _stored_points(shapes: LazyPoints, crs: Optional[str]) -> Optional[_StoredPoints]:
    """
    The points of a collection held as points, read from its stores; the
    properties and time of a point already built (and so possibly changed in
    place) are read from itself. None where a built point's coordinate
    differs from the store's
    """
    source = shapes._source  # pylint: disable=protected-access
    store, times, built = source.geometries, source.times, source.shapes
    n = len(store)
    dims = 'XYZ' if store.has_z else 'XYM' if store.has_m else 'XY'
    if any(x.centroid != store.coordinate(i) for i, x in built.items()):
        return None

    data = source.properties
    bulk = getattr(data, 'rows', None)
    rows: List[Dict[str, Any]] = bulk(range(n)) if bulk is not None else [data[i] for i in range(n)]
    has = times.has_dt
    zones = (times._start_zones, times._end_zones)  # pylint: disable=protected-access
    starts, ends = times.starts.tolist(), times.ends.tolist()
    properties = []
    for i, row in enumerate(rows):
        shape = built.get(i)
        if shape is not None:
            properties.append(shape.properties)
            continue
        props = dict(row or {})
        if has[i]:
            # As BaseShape.properties gives them
            props['datetime_start'] = _to_datetime(starts[i], cast(tzinfo, zones[0].at(i)))
            props['datetime_end'] = _to_datetime(ends[i], cast(tzinfo, zones[1].at(i)))
        properties.append(props)

    lons, lats = store.longitudes, store.latitudes
    if not is_wgs84(crs):
        lons, lats = project_xy(lons, lats, WGS84, crs)
    arrays = [lons, lats] + [x for x in (store.z, store.m) if x is not None]
    coordinates = list(zip(*(x.tolist() for x in arrays)))
    return _StoredPoints(properties, coordinates, dims)


def _missing(value: Any) -> bool:
    """A value written to a numeric field as a null: None or NaN"""
    return value is None or (isinstance(value, float) and math.isnan(value))


def _float_fits(field: str, value: Any) -> Any:
    """
    A float field's value, checked to fit the field's width of 50 (pyshp
    would cut its digits silently, writing another number)
    """
    if abs(value) >= 1e48 and len(format(value, '.0f')) > _FLOAT_WIDTH:
        raise ValueError(
            f"Property '{field}' has the value {value!r}, which is too large for a shapefile's "
            f"numeric field of {_FLOAT_WIDTH} characters"
        )
    return value


def _field_type(types: Set[type], seen: Set[type]) -> type:
    """
    The type a field is declared for, from the types of its values that are
    not missing (types) and of all its values (seen): an int and float mix
    is a float; any other mix is text, which holds every value; a field of
    missing values only is a float if a NaN was among them
    """
    if _is_numbers(types):
        return float
    if len(types) == 1:
        return next(iter(types))
    if types:
        return str
    return float if float in seen else type(None)


def _is_numbers(types: Set[type]) -> bool:
    """Whether types are ints and floats only, with at least one float"""
    numbers = {x for x in types if issubclass(x, (int, float)) and not issubclass(x, bool)}
    return numbers == types and any(issubclass(x, float) for x in numbers)


def _write_layer(  # pylint: disable=too-many-arguments
    writer: Any,
    properties: List[Dict[str, Any]],
    include_properties: Optional[List[str]],
    write: Callable[[int], None],
) -> None:
    """The fields and records of one layer, each record's shape written by write(i)"""
    # Collect properties & declare dBASE fields, in the order their names
    # first appear
    seen: Dict[str, Set[type]] = {}
    present: Dict[str, Set[type]] = defaultdict(set)
    for props in properties:
        for k, v in props.items():
            if include_properties is None or k in include_properties:
                seen.setdefault(k, set()).add(type(v))
                if not _missing(v):
                    present[k].add(type(v))
    dtype_map = {k: _field_type(present[k], v) for k, v in seen.items()}

    numeric, floats = [], []
    for field, dtype in dtype_map.items():
        if issubclass(dtype, bool):
            writer.field(field, "L")
        elif issubclass(dtype, float):
            writer.field(field, "N", size=_FLOAT_WIDTH, decimal=_FLOAT_DECIMALS)
        elif issubclass(dtype, int) and not issubclass(dtype, datetime):
            writer.field(field, "N")
        else:
            writer.field(field, "C")
        numeric.append(issubclass(dtype, (int, float)) and not issubclass(dtype, (bool, datetime)))
        floats.append(issubclass(dtype, float))
    writer.field("ID", "N")

    # Warn about inconsistent property types
    if any(len(x) > 1 and not _is_numbers(x) for x in present.values()):
        LOGGER.warning(
            "Conflicting data types found in properties; "
            "your shapefile may not be written correctly."
        )

    # Write features (a missing number as a null)
    for idx, props in enumerate(properties):
        writer.record(*[
            None if number and _missing(value) else _float_fits(k, value) if is_float else _convert_dt(value)
            for k, number, is_float, value in zip(dtype_map, numeric, floats, (props.get(k) for k in dtype_map))
        ], idx)
        write(idx)


def _add_to_zip(zip_file: ZipFile, tmpdir_path: Path, base: Path, prj_text: str) -> None:
    """Add the four components to the zip"""
    for ext in (".shp", ".shx", ".dbf"):
        comp_path = f"{base}{ext}"
        zip_file.write(comp_path, f"{base.name}{ext}")

    prj = tmpdir_path / f"{base.name}.prj"
    prj.write_text(prj_text)
    zip_file.write(prj, prj.name)


def _write_points(zip_file: ZipFile, points: _StoredPoints, include_properties: Optional[List[str]],
                  prj_text: str) -> None:
    """An all-point collection's one layer, written from its stores"""
    shapefile = _shapefile()
    method = {'XY': 'point', 'XYZ': 'pointz', 'XYM': 'pointm'}[points.dimensionality]
    coordinates = points.coordinates
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        base = tmpdir_path / f"points_{points.dimensionality.lower()}"
        with shapefile.Writer(base) as w:
            write = getattr(w, method)
            _write_layer(w, points.properties, include_properties, lambda i: write(*coordinates[i]))
        _add_to_zip(zip_file, tmpdir_path, base, prj_text)


def _write_shapes(zip_file: ZipFile, shapes: Sequence[BaseShape], include_properties: Optional[List[str]],
                  crs: Optional[str], prj_text: str) -> None:
    """Every shape, written shape by shape (see CollectionBase.to_shapefile)"""
    shapefile = _shapefile()
    families: Dict[str, List[BaseShape]] = {
        "points": [],
        "multipoints": [],
        "lines": [],
        "shapes": [],
    }
    for g in shapes:
        if isinstance(g, GeoPoint):
            families["points"].append(g)
        elif isinstance(g, MultiGeoPoint):
            families["multipoints"].append(g)
        elif isinstance(g, LineLikeMixin):
            families["lines"].append(g)
        elif isinstance(g, PolygonLikeMixin):
            families["shapes"].append(g)
        else:
            raise ValueError(f"Unrecognised geometry type: {type(g)}")

    # 2. Work in a temp directory so we can zip afterwards
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)

        for fam_name, geoms in families.items():
            # 2a. Further split by dimensionality
            dims = defaultdict(list)  # key: 'XY' / 'XYM' / 'XYZ'
            for g in geoms:
                dims[_dimensionality(g)].append(g)

            for dim_key, sublist in dims.items():
                # 2b. Create writer for this (family, dimensionality)
                base = tmpdir_path / f"{fam_name}_{dim_key.lower()}"
                with shapefile.Writer(base) as w:
                    target = w if crs is None else _ProjectingWriter(w, crs)

                    def write(i: int, sub: List[BaseShape] = sublist, to: Any = target) -> None:
                        sub[i].to_pyshp(to)  # type: ignore[attr-defined]

                    _write_layer(w, [geom.properties for geom in sublist], include_properties, write)
                _add_to_zip(zip_file, tmpdir_path, base, prj_text)


def write_shapefile(
    fc: Any,
    zip_file: ZipFile,
    include_properties: Optional[List[str]],
    crs: Optional[str],
) -> None:
    """See CollectionBase.to_shapefile"""
    _shapefile()
    crs = None if is_wgs84(crs) else crs
    prj_text = _prj_text(crs)
    shapes = followed(fc)
    if isinstance(shapes, LazyPoints) and len(shapes):
        points = _stored_points(shapes, crs)
        if points is not None:
            _write_points(zip_file, points, include_properties, prj_text)
            return
    _write_shapes(zip_file, fc.geoshapes, include_properties, crs, prj_text)

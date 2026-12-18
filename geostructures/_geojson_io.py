"""
GeoJSON into and out of a collection's three parts (data, points, time).

A FeatureCollection whose every feature is a Point is read straight into the
point store, the time store and the light table, building no shape; any other
file is read as before, shape by shape. A collection holding its points in the
stores writes its GeoJSON from them, building no shape; the output is the one
its shapes would write.
"""

__all__ = ['points_to_geojson', 'read_geojson']

from datetime import datetime
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from geostructures._as_frame import as_frame as frame_holder, check_tool
from geostructures._crs import WGS84, is_wgs84, project_xy
from geostructures._light_table import LightTable
from geostructures._shapely_io import _BATCH, LazyPoints
from geostructures.time import _endpoint, _TimeColumns, _to_datetime
from geostructures.utils.functions import default_to_zulu, sanitize_json

# Values sanitize_json gives back as they are
_PLAIN = frozenset({str, int, float, bool, type(None)})

# The names a legacy GeoJSON 'crs' member gives WGS84 longitude and latitude,
# known without pyproj (upper case)
_WGS84_NAMES = frozenset({
    'EPSG:4326',
    'URN:OGC:DEF:CRS:EPSG::4326',
    'URN:OGC:DEF:CRS:OGC:1.3:CRS84',
    'URN:OGC:DEF:CRS:OGC::CRS84',
    'OGC:CRS84',
    'CRS84',
})


# ---------------------------------------------------------------- reading


def _file_crs(gjson: Dict[str, Any]) -> Optional[str]:
    """The CRS a legacy top-level 'crs' member names ({'type': 'name', ...}), if any"""
    member = gjson.get('crs')
    if not isinstance(member, dict) or member.get('type') != 'name':
        return None
    name = (member.get('properties') or {}).get('name')
    return name if isinstance(name, str) and name else None


def _is_wgs84(crs: Any) -> bool:
    """is_wgs84, knowing the legacy member's names for WGS84 without pyproj"""
    return crs is None or (isinstance(crs, str) and crs.upper() in _WGS84_NAMES) or is_wgs84(crs)


def _naming(error: Exception, index: int) -> Exception:
    """
    error's own type and message, with the feature's index added (the errors
    caught here, ValueError, TypeError, AttributeError and OverflowError, all
    take a message alone)
    """
    return type(error)(f'{error} (feature {index})')


def _missing(index: int) -> ValueError:
    return ValueError(f'Feature {index} has no coordinates')


def _not_finite(index: int) -> ValueError:
    return ValueError(
        f'Feature {index} has a longitude or latitude that is NaN or infinite'
    )


def _parse_time(value: Any, time_format: Optional[str]) -> Optional[datetime]:
    """One time property, by get_dt_from_geojson_props' rules: a falsy value is no time"""
    if not value:
        return None
    if time_format:
        return datetime.strptime(value, time_format)
    if value.endswith('Z'):
        # datetime.fromisoformat can't parse the Z suffix until py3.11
        value = value[:-1] + '+00:00'
    return datetime.fromisoformat(value)


def _time_column(
    values: List[Any], time_format: Optional[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    One time property for every row, parsed in one pass (each distinct string
    once): microseconds, whether each row has a time, each row's timezone, and
    whether each row's time was naive (it is then UTC)
    """
    n = len(values)
    micros = np.zeros(n, dtype=np.int64)
    present = np.zeros(n, dtype=bool)
    zones = np.full(n, None, dtype=object)
    naive = np.zeros(n, dtype=bool)
    seen: Dict[str, Any] = {}
    for i, value in enumerate(values):
        if isinstance(value, str) and value in seen:
            got = seen[value]
        else:
            try:
                dt = _parse_time(value, time_format)
                got = None if dt is None else (*_endpoint(dt), dt.tzinfo is None)
            except (TypeError, ValueError, AttributeError, OverflowError) as error:
                raise _naming(error, i) from error
            if isinstance(value, str):
                seen[value] = got
        if got is not None:
            micros[i], zones[i], naive[i] = got
            present[i] = True
    return micros, present, zones, naive


def _times(
    rows: List[Dict[str, Any]],
    start: str,
    end: str,
    time_format: Optional[str],
) -> _TimeColumns:
    """
    The time store, from each row's start and end properties. A naive time
    is UTC; as when a shape is built from one alone, a row with only one
    naive time gives the one-time warning.
    """
    s_micros, has_start, s_zones, s_naive = _time_column([x.get(start) for x in rows], time_format)
    if end == start:
        # Main reads the property once, as the start
        e_values: List[Any] = [None] * len(rows)
    else:
        e_values = [x.get(end) for x in rows]
    e_micros, has_end, e_zones, e_naive = _time_column(e_values, time_format)

    late = np.flatnonzero(has_start & has_end & (e_micros < s_micros))
    if len(late):
        try:
            _TimeColumns.from_endpoints(s_micros, has_start, s_zones, e_micros, has_end, e_zones)
        except ValueError as error:
            raise _naming(error, int(late[0])) from error
    if ((s_naive & ~has_end) | (e_naive & ~has_start)).any():
        # A shape given one naive time warns that UTC is assumed (once)
        default_to_zulu(datetime(1970, 1, 1))
    return _TimeColumns.from_endpoints(
        s_micros, has_start, s_zones, e_micros, has_end, e_zones
    )


def _is_point_feature(feature: Any) -> bool:
    """Whether a feature is a Point Feature whose properties are a dict or null"""
    if type(feature) is not dict:  # pylint: disable=unidiomatic-typecheck
        return False
    geometry, props = feature.get('geometry'), feature.get('properties')
    return (
        type(geometry) is dict  # pylint: disable=unidiomatic-typecheck
        and feature.get('type') == 'Feature'
        and 'coordinates' not in feature
        and geometry.get('type') == 'Point'
        and (props is None or type(props) is dict)  # pylint: disable=unidiomatic-typecheck
    )


def _point_positions(features: Sequence[Any]) -> Optional[List[Any]]:
    """
    Each feature's position, where every feature is a Point Feature whose
    properties are a dict or null and whose positions all have two values,
    or all three or more; else None (the file is read shape by shape).
    Raises ValueError naming the first Point with no coordinates.
    """
    if not features:
        return None
    positions = []
    for i, feature in enumerate(features):
        if not _is_point_feature(feature):
            return None
        position = feature['geometry'].get('coordinates')
        if position is None:
            raise _missing(i)
        positions.append(position)

    if not all(isinstance(x, (list, tuple)) for x in positions):
        return None
    lengths = set(map(len, positions))
    if min(lengths) < 2 or (2 in lengths and len(lengths) > 1):
        return None
    if 2 not in lengths and any(x[2] is None for x in positions):
        # Main's Coordinate reads a null Z as none: some points 2D, so as mixed Z
        return None
    return positions


def _coordinate_arrays(positions: List[Any]) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Longitudes, latitudes and Z (None where the positions have two values), as
    float64. A value Coordinate would refuse raises its error, and a longitude
    or latitude that is NaN or infinite raises ValueError naming its feature.
    """
    width = 2 if len(positions[0]) == 2 else 3
    try:
        values = np.array(
            positions if width == 2 else [x[:3] for x in positions], dtype=np.float64
        )
        bad = ~np.isfinite(values[:, :2]).all(axis=1)
    except (TypeError, ValueError, OverflowError):
        values, bad = None, None
    if values is None or bad.any():  # type: ignore[union-attr]
        # Find the feature, raising as Coordinate would for a value it refuses
        for i, position in enumerate(positions):
            try:
                numbers = [float(x) for x in position[:width]]
            except (TypeError, ValueError, OverflowError) as error:
                raise _naming(error, i) from error
            if not np.isfinite(numbers[:2]).all():
                raise _not_finite(i)
        raise ValueError('Point coordinates could not be read')  # pragma: no cover
    return values[:, 0], values[:, 1], values[:, 2] if width == 3 else None


def _read_points(
    cls: Any,
    features: Sequence[Dict[str, Any]],
    positions: List[Any],
    times: Tuple[str, str, Optional[str]],
    crs: Optional[str],
) -> Any:
    """An all-point file into the three parts: a collection of cls building no shape"""
    lons, lats, z = _coordinate_arrays(positions)
    if crs is not None:
        lons, lats = project_xy(lons, lats, crs, WGS84)

    empty: Dict[str, Any] = {}
    rows = [x.get('properties') or empty for x in features]
    start, end, time_format = times
    time_store = _times(rows, start, end, time_format)
    table = LightTable.from_rows(rows)
    table = table.select([x for x in table.columns if x not in (start, end)])
    return cls._from_lazy(  # pylint: disable=protected-access
        LazyPoints(lons, lats, time_store, table, z=z)
    )


def _position_lists(coordinates: Any, out: List[Any]) -> None:
    """Every position (a list of numbers) in nested GeoJSON coordinates, in order"""
    # A stack rather than recursion: one call per geometry, not per part
    stack = [coordinates]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)) and item:
            if isinstance(item[0], (list, tuple)):
                stack.extend(reversed(item))
            else:
                out.append(item)


def _feature_geometry(feature: Any) -> Optional[Dict[str, Any]]:
    """The geometry parse_geojson reads from a feature, where it is a dict"""
    if not isinstance(feature, dict):
        return None
    geometry = feature if 'coordinates' in feature else feature.get('geometry')
    return geometry if isinstance(geometry, dict) else None


def _checked_positions(features: Sequence[Any], keep: bool = True) -> List[Tuple[int, Any]]:
    """
    Each feature's positions, as (feature index, position); none unless
    keep. Raises ValueError for a geometry parse_geojson reads that has no
    coordinates, and for a longitude or latitude that is NaN or infinite (a
    Coordinate never finishes wrapping one). A value that is not a number is
    left for the shape to refuse, as before.
    """
    from geostructures.parsers import _PARSER_MAP  # pylint: disable=import-outside-toplevel

    isfinite = math.isfinite
    out = []
    for i, feature in enumerate(features):
        geometry = _feature_geometry(feature)
        if geometry is None:
            continue
        kind = geometry.get('type')
        if isinstance(kind, str) and kind.upper() in _PARSER_MAP and geometry.get('coordinates') is None:
            raise _missing(i)
        found: List[Any] = []
        _position_lists(geometry.get('coordinates'), found)
        for position in found:
            try:
                numbers = [float(x) for x in position[:2]]
            except (TypeError, ValueError, OverflowError):
                continue
            if not all(map(isfinite, numbers)):
                raise _not_finite(i)
            if keep:
                out.append((i, position))
    return out


def _projected(coordinates: Any, projected: Dict[int, List[float]]) -> Any:
    """A copy of nested coordinates, each position replaced by its projection (by id)"""
    replaced = projected.get(id(coordinates))
    if replaced is not None:
        return replaced
    if isinstance(coordinates, (list, tuple)):
        return [_projected(x, projected) for x in coordinates]
    return coordinates  # pragma: no cover


def _features_as_read(features: Sequence[Any], crs: Optional[str]) -> List[Any]:
    """
    Copies of the features for parse_geojson, so the caller's dicts are left
    as they are: each one's properties copied (null read as none) and, with a
    crs, its coordinates projected to WGS84
    """
    # The positions are kept only where they are projected
    checked = _checked_positions(features, keep=crs is not None)
    projected: Dict[int, List[float]] = {}
    if crs is not None and checked:
        xs, ys = project_xy(
            np.array([float(p[0]) for _, p in checked]),
            np.array([float(p[1]) for _, p in checked]),
            crs, WGS84,
        )
        for (_, position), x, y in zip(checked, xs.tolist(), ys.tolist()):
            projected[id(position)] = [x, y, *position[2:]]

    out = []
    for feature in features:
        if not isinstance(feature, dict):
            out.append(feature)
            continue
        copied = dict(feature)
        if 'properties' in feature:
            props = feature['properties']
            if props is None:
                del copied['properties']
            elif isinstance(props, dict):
                copied['properties'] = dict(props)
        geometry = _feature_geometry(feature)
        if projected and geometry is not None and 'coordinates' in geometry:
            moved = {**geometry, 'coordinates': _projected(geometry['coordinates'], projected)}
            if geometry is feature:
                copied = {**copied, 'coordinates': moved['coordinates']}
            else:
                copied['geometry'] = moved
        out.append(copied)
    return out


def read_geojson(  # pylint: disable=too-many-arguments
    cls: Any,
    gjson: Dict[str, Any],
    time_start_property: str,
    time_end_property: str,
    time_format: Optional[str],
    as_frame: str,
    crs: Optional[str],
) -> Any:
    """See CollectionBase.from_geojson"""
    from geostructures.parsers import parse_geojson  # pylint: disable=import-outside-toplevel

    if gjson.get('type') != 'FeatureCollection':
        raise ValueError('Malformed GeoJSON; expected FeatureCollection')
    check_tool(as_frame)

    source_crs = _file_crs(gjson) or crs
    from_crs = None if _is_wgs84(source_crs) else source_crs
    features = gjson.get('features', [])

    positions = _point_positions(features)
    if positions is not None:
        collection = _read_points(
            cls, features, positions, (time_start_property, time_end_property, time_format), from_crs
        )
        return collection if as_frame == 'light' else frame_holder(collection, as_frame)

    shapes = [
        parse_geojson(feature, time_start_property, time_end_property, time_format)
        for feature in _features_as_read(features, from_crs)
    ]
    return cls(shapes, as_frame=as_frame)


# ---------------------------------------------------------------- writing


def _json_values(props: Dict[str, Any]) -> Dict[str, Any]:
    """sanitize_json(props), skipping the values it would give back as they are"""
    return {
        key: value if type(value) in _PLAIN else sanitize_json(value)
        for key, value in props.items()
    }


def _time_texts(times: _TimeColumns) -> Tuple[List[Optional[str]], List[Optional[str]]]:
    """Each row's start and end as datetime.isoformat() gives them (None without a time)"""
    texts: Dict[Tuple[int, Any], str] = {}

    def _texts(micros: np.ndarray, zones: Any, has: List[bool]) -> List[Optional[str]]:
        out: List[Optional[str]] = []
        for row, (value, timed) in enumerate(zip(micros.tolist(), has)):
            if not timed:
                out.append(None)
                continue
            zone = zones.at(row)
            text = texts.get((value, zone))
            if text is None:
                text = texts[(value, zone)] = _to_datetime(value, zone).isoformat()
            out.append(text)
        return out

    has = times.has_dt.tolist()
    start_zones, end_zones = times._start_zones, times._end_zones  # pylint: disable=protected-access
    starts = _texts(times.starts, start_zones, has)
    if times.ends is times.starts and (
        end_zones is start_zones
        or (start_zones.shared and end_zones.shared and end_zones.zone is start_zones.zone)
    ):
        return starts, starts
    return starts, _texts(times.ends, end_zones, has)


def points_to_geojson(
    points: LazyPoints, properties: Optional[Dict], kwargs: Dict[str, Any]
) -> Dict[str, Any]:
    """
    What CollectionBase.to_geojson gives for points held in the stores,
    written from them: a shape already built writes itself, and every other
    row writes what its GeoPoint would (see BaseShape.to_geojson)
    """
    source = points._source  # pylint: disable=protected-access
    store, data, built = source.geometries, source.properties, source.shapes
    bulk = getattr(data, 'rows', None)
    n = len(points)
    lons, lats = store.longitudes.tolist(), store.latitudes.tolist()
    zs = None if store.z is None else store.z.tolist()
    starts, ends = _time_texts(source.times)
    # As BaseShape.to_geojson: 'k' and 'include_bbox' are the geometry's, the
    # rest go on the feature after the id (which they may replace)
    rest = {k: v for k, v in kwargs.items() if k not in ('k', 'include_bbox')}
    bbox = kwargs.get('include_bbox')
    extra = properties or {}

    features = []
    for first in range(0, n, _BATCH):
        batch = range(first, min(first + _BATCH, n))
        missing = [row for row in batch if row not in built]
        rows = {}
        if missing:
            rows = dict(zip(missing, bulk(missing) if bulk is not None else [data[x] for x in missing]))
        for row in batch:
            shape = built.get(row)
            if shape is not None:
                features.append(shape.to_geojson(properties=properties, **{'id': row, **kwargs}))
                continue

            lon, lat = lons[row], lats[row]
            geometry: Dict[str, Any] = {
                'type': 'Point',
                'coordinates': [lon, lat] if zs is None else [lon, lat, zs[row]],
            }
            if bbox:
                geometry['bbox'] = (lon, lat, lon, lat)
            props = dict(rows[row] or {})
            if starts[row] is not None:
                props['datetime_start'], props['datetime_end'] = starts[row], ends[row]
            features.append({
                'type': 'Feature',
                'geometry': geometry,
                'properties': {**_json_values(props), **extra},
                'id': row,
                **rest,
            })
    return {'type': 'FeatureCollection', 'features': features}

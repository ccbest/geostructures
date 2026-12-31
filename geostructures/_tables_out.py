"""
What a table output (to_polars, to_pandas) holds, worked out without naming
a frame tool: which data columns go out, then the time columns, then the
geometry, each with its name and values. The tool adapters (_polars_io,
_pandas_io) build their frames from it.

Columns, in order (STEP-3.md section 4.6):

    data        the collection's own columns: a frame-held collection's
                held frame, as it is; any other's properties
    times       when any row has a time: the start and end under the
                source's names (datetime_start and datetime_end where it had
                none), written once where one source column held both
    geometry    geometry_as='geostructures': geometry_type, then the
                coordinates (longitude and latitude under the source's
                names, z and m where the points have them); points only.
                geometry_as='wkt': one 'geometry' column of each shape's
                to_wkt() text

A column geostructures writes whose name a data column has takes 'gs_' and
its name instead, with a ColumnRenamedWarning once a session.
"""

__all__ = [
    'GEOMETRY_AS', 'GEOMETRY_TYPES', 'WKT_POINT', 'WKT_POINT_2D', 'Table', 'TableColumn',
    'check_geometry_as', 'geometry_type_error', 'number_text', 'own_name', 'point_wkt', 'table',
    'wkt_points',
]

import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from geostructures._base import BaseShape
from geostructures._crs import WGS84, is_wgs84, project_xy
from geostructures._frame_calls import _NAIVE, _calls, _state, _zone_name
from geostructures._light_table import LightTable
from geostructures._list_table import table_of
from geostructures._point_store import PointStore
from geostructures._shapely_io import LazyPoints, LazyShapes, _Source, _shapely
from geostructures._stored_in_place import followed
from geostructures._stored_shapes import LazyStored
from geostructures.errors import ColumnRenamedWarning
from geostructures.structures import GeoPoint
from geostructures.time import _TimeColumns
from geostructures.utils.logging import warn_once_as

# Every shape class a geometry_type column can name (a pl.Enum's categories)
GEOMETRY_TYPES = (
    'GeoBox', 'GeoCircle', 'GeoEllipse', 'GeoLineString', 'GeoPoint', 'GeoPolygon', 'GeoRing',
    'MultiGeoLineString', 'MultiGeoPoint', 'MultiGeoPolygon',
)

# The values geometry_as takes
GEOMETRY_AS = ('geostructures', 'wkt')

# The roles a source column fills, as recorded in _Source.columns
_LONGITUDE, _LATITUDE = 'longitude', 'latitude'
_START, _END = 'datetime_start', 'datetime_end'

# The time keys a shape's properties carry (BaseShape.properties)
_TIME_KEYS = (_START, _END)

# One coordinate in to_wkt's text: two to four numbers, between the
# parentheses or commas around it
_WKT_COORDINATE = re.compile(r'(?<=[(,])(\s*)([^(),]+?)(\s*)(?=[),])')


class TableColumn(NamedTuple):
    """
    One column geostructures writes after the data: kind is 'time'
    (microseconds), 'number' (a coordinate), 'type' (geometry_type; values
    is the one class name every row has) or 'text' (WKT)
    """

    name: str
    kind: str
    values: Any
    # Which rows have a value (None when every row does)
    has: Optional[np.ndarray] = None
    # For a time: the zone the column carries (None for a source column without one)
    zone: Optional[str] = 'UTC'


class Table(NamedTuple):
    """
    What a table output holds. source is the collection's _Source where it
    holds a frame; light the light table holding the data of one built from
    a list of shapes (its table) or held in one; rows the properties of each
    row otherwise. data names
    the data columns in order, missing those the data lacks (written as
    missing values), and columns follow them. role maps each column of
    columns to the role its values fill ('longitude', 'datetime_start', 'z',
    'geometry_type'...), and n is the number of rows.
    """

    source: Optional[_Source]
    rows: Optional[List[Dict]]
    data: List[str]
    missing: List[str]
    columns: List[TableColumn]
    role: Dict[str, str]
    n: int
    light: Optional[LightTable] = None
    # For a list's table: its columns already converted, by tool (ListTable.converted)
    converted: Optional[Dict[str, Dict[str, Any]]] = None


def check_geometry_as(geometry_as: str, allowed: Sequence[str], tool: str) -> None:
    """Raise ValueError unless geometry_as is one of allowed (for tool's output)"""
    if geometry_as in allowed:
        return
    if geometry_as in GEOMETRY_AS:
        raise ValueError(
            f"{tool} gets geometry_as='wkt' only: geostructures' own form writes each "
            "shape's coordinates as columns, which pandas has no column type to hold "
            'for lines and polygons, so pandas output is WKT for every shape.'
        )
    raise ValueError(
        f'geometry_as must be {" or ".join(map(repr, allowed))}, not {geometry_as!r}'
    )


def number_text(value: float) -> str:
    """A number as Coordinate.to_str() writes it: fixed-point, twelve places, trailing zeros cut"""
    return f'{value:.12f}'.rstrip('0').rstrip('.')


def point_wkt(
    lons: np.ndarray, lats: np.ndarray, z: Optional[np.ndarray] = None, m: Optional[np.ndarray] = None
) -> List[str]:
    """Each point's GeoPoint.to_wkt() text, from arrays (z and m for every point, or None)"""
    text = number_text
    if z is None and m is None:
        # number_text written out, which saves a call per number
        return [
            f"POINT({f'{x:.12f}'.rstrip('0').rstrip('.')} {f'{y:.12f}'.rstrip('0').rstrip('.')})"
            for x, y in zip(lons.tolist(), lats.tolist())
        ]
    tag = ' ' + ('Z' if z is not None else '') + ('M' if m is not None else '')
    extra = [x for x in (z, m) if x is not None]
    return [
        f'POINT{tag}({text(x)} {text(y)} ' + ' '.join(text(v) for v in more) + ')'
        for x, y, *more in zip(lons.tolist(), lats.tolist(), *(e.tolist() for e in extra))
    ]


def _projected_wkt(texts: List[str], crs: str) -> List[str]:
    """
    to_wkt texts with every coordinate's x and y projected from WGS84 to crs,
    written as to_wkt writes them; Z and M are left as they are
    """
    found: List[Tuple[float, float]] = []
    for text in texts:
        for match in _WKT_COORDINATE.finditer(text):
            parts = match.group(2).split()
            found.append((float(parts[0]), float(parts[1])))
    pairs = np.array(found, dtype=np.float64)
    xs, ys = project_xy(pairs[:, 0], pairs[:, 1], WGS84, crs)
    projected = iter(zip(xs.tolist(), ys.tolist()))

    def _one(match: Any) -> str:
        parts = match.group(2).split()
        x, y = next(projected)
        return match.group(1) + ' '.join([number_text(x), number_text(y), *parts[2:]]) + match.group(3)

    return [_WKT_COORDINATE.sub(_one, text) for text in texts]


def _gs_name(name: str, taken: set) -> str:
    """name with 'gs_' in front (and '_1', '_2'... where that is taken too)"""
    free = 'gs_' + name.strip('_')
    k = 0
    while free in taken:
        k += 1
        free = f'gs_{name.strip("_")}_{k}'
    return free


def own_name(name: str, names: Sequence[str]) -> str:
    """
    The column of names that holds what geostructures writes as name: name
    itself, unless gs_<name> is there too, which it writes only where a data
    column has name (see _named); then the last of gs_<name>, gs_<name>_1...
    there in turn, the ones before it being data columns of those names
    """
    if name not in names:
        return name
    found, free, k = name, 'gs_' + name.strip('_'), 0
    while free in names:
        found = free
        k += 1
        free = f'gs_{name.strip("_")}_{k}'
    return found


def geometry_type_error(name: str, row: int, value: Any) -> ValueError:
    """The error for a geometry_type column (named name) whose row is not a point"""
    if value is None or value in GEOMETRY_TYPES:
        return ValueError(
            f"Only points are read from geostructures' own columns in this version; row "
            f"{row}'s {name} is {value!r}."
        )
    return ValueError(
        f'A text column named {name!r} is read as the geometry_type geostructures '
        f"writes, naming each row's shape class; row {row}'s is {value!r}, which is not a "
        f'shape class geostructures names. Rename or drop the column to read it as data.'
    )


def _named(columns: List[TableColumn], data: List[str], stacklevel: int) -> List[TableColumn]:
    """
    columns, each renamed 'gs_<name>' where a data column has its name, with a
    ColumnRenamedWarning once a session
    """
    taken = set(data)
    renamed: List[str] = []
    out = []
    for column in columns:
        name = column.name
        if name in taken:
            renamed.append(name)
            name = _gs_name(name, taken)
        taken.add(name)
        out.append(column._replace(name=name))
    if renamed:
        warn_once_as(
            f'Data column(s) {", ".join(map(repr, renamed))} have the name of a column '
            'geostructures writes; they keep their names, and geostructures writes its own '
            'as gs_<name>. (this warning will not repeat)',
            ColumnRenamedWarning,
            stacklevel + 1,
        )
    return out


def _timed(times: _TimeColumns) -> bool:
    """Whether any row has a time"""
    has = times._has  # pylint: disable=protected-access
    return has is None or bool(has.any())


def _time_columns(times: _TimeColumns, roles: Dict[str, str]) -> List[Tuple[str, TableColumn]]:
    """
    The time columns and the role each fills: under the source's names, one
    where both endpoints had the same column, none where no row has a time
    """
    if not _timed(times):
        return []
    has = times._has  # pylint: disable=protected-access
    start, end = roles.get(_START, _START), roles.get(_END, _END)
    out = [(_START, TableColumn(
        start, 'time', times.starts, has,
        _zone_name(times.zone(False), _START + _NAIVE in roles),
    ))]
    if end != start:
        out.append((_END, TableColumn(
            end, 'time', times.ends, has,
            _zone_name(times.zone(True), _END + _NAIVE in roles),
        )))
    return out


class _Points(NamedTuple):
    """Every row's point, where every row is a GeoPoint: coordinates, and z and m with their rows"""

    lons: np.ndarray
    lats: np.ndarray
    z: Optional[np.ndarray]
    z_has: Optional[np.ndarray]
    m: Optional[np.ndarray]
    m_has: Optional[np.ndarray]


def _of_shapes(shapes: Sequence[BaseShape]) -> Optional[_Points]:
    """The points of shapes that are all GeoPoints (built where they are lazy); None otherwise"""
    if isinstance(shapes, LazyShapes):
        if any(x != 'GeoPoint' for x in shapes.type_names()):
            return None
        if isinstance(shapes, LazyStored):
            # The points left of a mix of shapes. (Shapely's would have no M)
            return _of_shapes(list(shapes))
        shapely = _shapely()
        _, lons, lats = shapes.point_columns()
        geometries = shapes.geometries
        with_z = shapely.has_z(geometries)
        with_m = shapely.has_m(geometries) if hasattr(shapely, 'has_m') else np.zeros(len(shapes), dtype=bool)
        coords: Dict[int, Any] = {
            int(i): shapes[int(i)].coordinate  # type: ignore[attr-defined]
            for i in np.flatnonzero(with_z | with_m)
        }
    else:
        if not all(type(x) is GeoPoint for x in shapes):  # pylint: disable=unidiomatic-typecheck
            return None
        points = [x.coordinate for x in shapes]  # type: ignore[attr-defined]
        lons = np.array([x.longitude for x in points], dtype=np.float64)
        lats = np.array([x.latitude for x in points], dtype=np.float64)
        coords = {i: x for i, x in enumerate(points) if x.z is not None or x.m is not None}

    def _values(attr: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        rows = [i for i, x in coords.items() if getattr(x, attr) is not None]
        if not rows:
            return None, None
        values = np.zeros(len(lons), dtype=np.float64)
        has = np.zeros(len(lons), dtype=bool)
        values[rows] = [getattr(coords[i], attr) for i in rows]
        has[rows] = True
        return values, (None if has.all() else has)

    z, z_has = _values('z')
    m, m_has = _values('m')
    return _Points(lons, lats, z, z_has, m, m_has)


def _wkt(shapes: Sequence[BaseShape], points: Optional[_Points]) -> List[str]:
    """Each shape's to_wkt() text: from the arrays where they hold every row's whole point"""
    if points is not None and points.z_has is None and points.m_has is None:
        return point_wkt(points.lons, points.lats, points.z, points.m)
    return [x.to_wkt() for x in shapes]


def _data_rows(shapes: LazyShapes) -> Tuple[List[Dict], _TimeColumns]:
    """
    The properties of each row of lazily created shapes held without a
    frame, without the times its shapes' properties carry, and the times;
    shapes not created yet are read from their source and stay uncreated
    """
    created = shapes.created()
    source = shapes._source  # pylint: disable=protected-access
    rows = [
        shapes[i]._properties if created[i]  # pylint: disable=protected-access
        else (source.properties[shapes._row(i)] or {})  # pylint: disable=protected-access
        for i in range(len(shapes))
    ]
    return rows, shapes.time_columns()


def _chosen(
    names: List[str], include_properties: Optional[List[str]], ours: List[str]
) -> Tuple[List[str], List[str]]:
    """
    The data columns written, in order, and those of them the data lacks:
    every one, or those include_properties names. A name the data lacks is
    written as missing values, unless it is one of geostructures' own
    columns (ours), which are written anyway
    """
    if include_properties is None:
        return list(names), []
    have = set(names)
    chosen = list(dict.fromkeys(x for x in include_properties if x in have or x not in ours))
    return chosen, [x for x in chosen if x not in have]


def table(  # pylint: disable=too-many-arguments,too-many-locals
    fc: Any,
    include_properties: Optional[List[str]],
    return_geometry: bool,
    geometry_as: str,
    crs: Optional[str],
    stacklevel: int,
) -> Table:
    """
    What fc's table output holds (see the module docstring). geometry_as is
    already checked. Raises ValueError for geometry_as='geostructures' on a
    collection that is not all points.
    """
    wgs84 = is_wgs84(crs)
    source = _state(fc)
    rows: Optional[List[Dict]] = None
    light: Optional[LightTable] = None
    converted: Optional[Dict[str, Dict[str, Any]]] = None
    shapes: Sequence[BaseShape] = []
    points: Optional[_Points] = None
    if source is not None:
        held: Any = source.properties
        names = list(held.columns)
        roles = source.columns or {}
        times = source.times
        store = source.geometries
        n = len(store)
        if isinstance(store, PointStore):
            points = _Points(store.longitudes, store.latitudes, store.z, None, store.m, None)
        elif return_geometry:
            # The shapes it builds are kept, but not a plan's: their data would run it
            shapes = fc._shapes.bare() if _calls(source).lazy else fc._shapes  # pylint: disable=protected-access
            points = _of_shapes(shapes)
    else:
        shapes = followed(fc)
        if isinstance(shapes, LazyPoints):
            source_rows = shapes._source  # pylint: disable=protected-access
            store = source_rows.geometries
            points = _Points(store.longitudes, store.latitudes, store.z, None, store.m, None)
            if isinstance(source_rows.properties, LightTable):
                light = source_rows.properties
            else:
                rows = [dict(source_rows.properties[i] or {}) for i in range(len(shapes))]
            times, roles = source_rows.times, dict(source_rows.columns or {})
            if source_rows.crs is not None:
                # A source read with a crs holds WGS84 degrees, not its x and
                # y, so they go out as longitude and latitude (as frame-held)
                roles.pop(_LONGITUDE, None)
                roles.pop(_LATITUDE, None)
        elif isinstance(shapes, list):
            # Built from a list: its table, built once and kept
            listed = table_of(fc)
            light, times, roles = listed.data, listed.times, {}
            converted = listed.converted
            if return_geometry:
                kept = listed.store
                points = (
                    _of_shapes(shapes) if kept is None
                    else _Points(kept.longitudes, kept.latitudes, kept.z, None, kept.m, None)
                )
        else:
            rows, times = _data_rows(shapes)  # type: ignore[arg-type]
            if isinstance(shapes, LazyStored):
                # Of the types a list's table has
                light = LightTable.from_rows(rows)
            if not rows:
                # No row has a time
                times = _TimeColumns.untimed(0)
            roles = {}
            rows = rows if light is None else None
            if return_geometry:
                points = _of_shapes(shapes)
        names = (
            light.columns if light is not None
            else list(dict.fromkeys(k for row in rows for k in row))  # type: ignore[union-attr]
        )
        n = len(shapes)

    columns = _time_columns(times, roles)
    if return_geometry:
        if geometry_as == 'geostructures':
            if points is None:
                raise ValueError(
                    "geometry_as='geostructures' writes points only in this version, and "
                    "this collection holds other shapes; use geometry_as='wkt'."
                )
            columns.extend(_geometry_columns(points, roles, source, wgs84, crs))
        else:
            if points is not None and not wgs84:
                lons, lats = project_xy(points.lons, points.lats, WGS84, crs)
                points = points._replace(lons=lons, lats=lats)
            texts = _wkt(shapes, points)
            if points is None and not wgs84:
                texts = _projected_wkt(texts, crs)  # type: ignore[arg-type]
            columns.append(('geometry', TableColumn('geometry', 'text', texts)))

    ours = [column.name for _, column in columns]
    data, missing = _chosen(names, include_properties, ours)
    named = _named([column for _, column in columns], data, stacklevel + 1)
    return Table(
        source, rows, data, missing, named,
        {column.name: role for (role, _), column in zip(columns, named)}, n,
        None if light is None else light.select([x for x in data if x not in missing]),
        converted,
    )


def _geometry_columns(
    points: '_Points', roles: Dict[str, str], source: Optional[_Source], wgs84: bool, crs: Optional[str]
) -> List[Tuple[str, TableColumn]]:
    """geometry_type, then the coordinates: under the source's names, or longitude and latitude"""
    lons, lats = points.lons, points.lats
    if not wgs84:
        lons, lats = project_xy(lons, lats, WGS84, crs)
    if source is not None and source.crs is not None:
        # A source read with a crs holds WGS84 degrees, not its x and y
        lon, lat = _LONGITUDE, _LATITUDE
    else:
        lon, lat = roles.get(_LONGITUDE, _LONGITUDE), roles.get(_LATITUDE, _LATITUDE)
    out = [
        ('geometry_type', TableColumn('geometry_type', 'type', 'GeoPoint')),
        (_LONGITUDE, TableColumn(lon, 'number', lons)),
        (_LATITUDE, TableColumn(lat, 'number', lats)),
    ]
    if points.z is not None:
        out.append(('z', TableColumn(roles.get('z', 'z'), 'number', points.z, points.z_has)))
    if points.m is not None:
        out.append(('m', TableColumn(roles.get('m', 'm'), 'number', points.m, points.m_has)))
    return out


# The WKT of one point, as GeoPoint.to_wkt writes it (and other writers do:
# any letter case, spaces around the parentheses). Groups: the dimension
# tag, then up to four numbers
WKT_POINT = (
    r'(?i)^\s*POINT\s*(?P<tag>ZM|Z|M)?\s*\(\s*(?P<a>[^\s()]+)\s+(?P<b>[^\s()]+)'
    r'(?:\s+(?P<c>[^\s()]+))?(?:\s+(?P<d>[^\s()]+))?\s*\)\s*$'
)


# The WKT of a point without Z or M exactly as GeoPoint.to_wkt writes it,
# read first as it is the quicker pattern
WKT_POINT_2D = r'^POINT\((?P<a>[^\s()]+) (?P<b>[^\s()]+)\)$'


def wkt_points(  # pylint: disable=too-many-arguments
    tag: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    text: Any,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Longitudes, latitudes, and Z and M where the points have them, from the
    groups of WKT_POINT read from a column of WKT text: tag (upper case, ''
    where none) and the four numbers (NaN where missing or not a number).
    text(i) is row i's text, for the error. Raises ValueError for a row that
    is not the WKT of a point, or points that do not all have Z (or M), or
    all lack it.
    """
    bad = np.isnan(a) | np.isnan(b)
    if bad.any():
        row = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"Expected a geometry column of WKT points; row {row}'s geometry is "
            f'{text(row)!r}. Only points are read from WKT in this version.'
        )
    has_c, has_d = ~np.isnan(c), ~np.isnan(d)
    # Without a tag, a third number is Z and a fourth M
    with_z = np.isin(tag, ('Z', 'ZM')) | ((tag == '') & has_c)
    with_m = (tag == 'ZM') | (tag == 'M') | ((tag == '') & has_d)
    z = c
    m = np.where(tag == 'M', c, d)
    complete = (~with_z | has_c) & (~with_m | np.where(tag == 'M', has_c, has_d))

    def _all_or_none(flags: np.ndarray, name: str) -> bool:
        if flags.all() and complete.all():
            return True
        if not flags.any():
            return False
        row = int(np.flatnonzero(~(flags & complete))[0])
        raise ValueError(
            f'Expected every point to have {name}, or none to: row {row} is {text(row)!r}'
        )

    return a, b, (z if _all_or_none(with_z, 'Z') else None), (m if _all_or_none(with_m, 'M') else None)

"""
Projection of collection coordinates between WGS84 and another CRS.

geostructures always works in WGS84 (EPSG:4326). The collection converters
that take a `crs` use these helpers to project coordinates into WGS84 as
they're read, and out of it as they're written. Each projects a whole
collection's coordinates in one transformer call; only x and y are projected,
and Z and M values pass through unchanged.
"""

__all__ = ['WGS84', 'is_wgs84', 'project_geometries', 'project_xy']

from typing import Any, Iterator, List, Optional, Tuple

import numpy as np

from geostructures.coordinates import _transformer
from geostructures.utils.conditional_imports import import_optional

WGS84 = 'EPSG:4326'

# shapely.get_type_id values for the geometry types geostructures represents
_POINT, _LINESTRING, _POLYGON, _MULTIPOINT, _MULTILINESTRING, _MULTIPOLYGON = 0, 1, 3, 4, 5, 6
_WKT_NAMES = {
    _POINT: 'POINT',
    _LINESTRING: 'LINESTRING',
    _POLYGON: 'POLYGON',
    _MULTIPOINT: 'MULTIPOINT',
    _MULTILINESTRING: 'MULTILINESTRING',
    _MULTIPOLYGON: 'MULTIPOLYGON',
}


def _shapely():
    import_optional('shapely')
    import shapely  # pylint: disable=import-outside-toplevel
    return shapely


def is_wgs84(crs: Optional[str]) -> bool:
    """
    Whether a `crs` argument means WGS84. None and 'EPSG:4326' (in any letter
    case) are answered without pyproj; anything else is read by pyproj, which
    raises its own CRSError for a value it cannot read, and compared with
    EPSG:4326 ignoring axis order (coordinates are always longitude first).
    """
    if crs is None or (isinstance(crs, str) and crs.upper() == WGS84):
        return True

    import_optional('pyproj')
    from pyproj import CRS  # pylint: disable=import-outside-toplevel

    return CRS.from_user_input(crs).equals(WGS84, ignore_axis_order=True)


def project_xy(
    x: np.ndarray, y: np.ndarray, from_crs: Any, to_crs: Any
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Projects arrays of x and y (longitude first) from one CRS to another in a
    single transformer call, returning new arrays.

    A pair that is missing, NaN or infinite going in is returned as it was, so
    the caller's own check for such values still applies.

    Raises:
        ValueError: a finite pair projects to NaN or infinity, as a point
            outside the area a CRS covers can
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out_x, out_y = _transformer(from_crs, to_crs).transform(x, y)
    out_x, out_y = np.array(out_x, dtype=np.float64), np.array(out_y, dtype=np.float64)

    finite_in = np.isfinite(x) & np.isfinite(y)
    if not (np.isfinite(out_x[finite_in]).all() and np.isfinite(out_y[finite_in]).all()):
        raise ValueError(
            f'Coordinates could not be projected from {from_crs!r} to {to_crs!r}; '
            'they may lie outside the area the CRS covers'
        )

    out_x[~finite_in], out_y[~finite_in] = x[~finite_in], y[~finite_in]
    return out_x, out_y


def _format(values: np.ndarray) -> str:
    return ' '.join(repr(float(value)) for value in values)


def _wkt_body(shapely, geometry, rows: Iterator[np.ndarray]) -> str:
    """The parenthesised coordinates of a geometry's WKT, taken from rows in order"""
    type_id = int(shapely.get_type_id(geometry))
    if type_id == _POINT:
        return f'({_format(next(rows))})'

    if type_id == _LINESTRING:
        count = int(shapely.get_num_coordinates(geometry))
        return '(' + ', '.join(_format(next(rows)) for _ in range(count)) + ')'

    if type_id == _POLYGON:
        rings = [shapely.get_exterior_ring(geometry)] + [
            shapely.get_interior_ring(geometry, i)
            for i in range(int(shapely.get_num_interior_rings(geometry)))
        ]
        return '(' + ', '.join(
            '(' + ', '.join(
                _format(next(rows)) for _ in range(int(shapely.get_num_coordinates(ring)))
            ) + ')'
            for ring in rings
        ) + ')'

    # Multi-geometries: each part as it would be written alone
    return '(' + ', '.join(
        _wkt_body(shapely, part, rows) for part in shapely.get_parts(geometry)
    ) + ')'


def _project_with_m(shapely, geometry, transformer_args: Tuple[Any, Any]):
    """
    Projects one geometry carrying M values. No bulk shapely function keeps M
    (shapely.transform and set_coordinates drop it), so the geometry is written
    back through WKT with every value written exactly.
    """
    has_z = bool(shapely.has_z(geometry))
    coords = shapely.get_coordinates(geometry, include_z=has_z, include_m=True)
    coords[:, 0], coords[:, 1] = project_xy(coords[:, 0], coords[:, 1], *transformer_args)
    name = _WKT_NAMES[int(shapely.get_type_id(geometry))]
    dims = 'ZM' if has_z else 'M'
    return shapely.from_wkt(f'{name} {dims} {_wkt_body(shapely, geometry, iter(coords))}')


def project_geometries(geometries: np.ndarray, from_crs: Any, to_crs: Any) -> np.ndarray:
    """
    Projects an array of non-empty shapely geometries from one CRS to another,
    returning a new array of new geometries. The geometries' types, parts and
    rings are unchanged, as are their Z and M values; the input array and its
    geometries are left as they were.

    Raises:
        ValueError: a coordinate projects to NaN or infinity
    """
    shapely = _shapely()
    geometries = np.asarray(geometries, dtype=object)
    out = np.empty(len(geometries), dtype=object)
    if len(geometries) == 0:
        return out

    if hasattr(shapely, 'has_m'):
        has_m = shapely.has_m(geometries)
    else:  # pragma: no cover
        # M support arrived in shapely 2.1
        has_m = np.zeros(len(geometries), dtype=bool)
    has_z = shapely.has_z(geometries) & ~has_m

    def _xy(coords: np.ndarray) -> np.ndarray:
        coords = coords.copy()
        coords[:, 0], coords[:, 1] = project_xy(coords[:, 0], coords[:, 1], from_crs, to_crs)
        return coords

    rows: List[Tuple[np.ndarray, bool]] = [(~has_z & ~has_m, False), (has_z, True)]
    for mask, include_z in rows:
        idx = np.flatnonzero(mask)
        if len(idx):
            out[idx] = shapely.transform(geometries[idx], _xy, include_z=include_z)

    for i in np.flatnonzero(has_m).tolist():
        out[i] = _project_with_m(shapely, geometries[i], (from_crs, to_crs))

    return out

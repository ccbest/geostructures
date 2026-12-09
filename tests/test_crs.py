import re
import sys

import numpy as np
import pytest
import shapely
from pyproj import Transformer
from pyproj.exceptions import CRSError

from geostructures._crs import is_wgs84, project_geometries, project_xy


_HAS_M = hasattr(shapely, 'has_m')


def _direct(from_crs, to_crs, x, y):
    """pyproj called directly, independent of geostructures' transformer cache"""
    return Transformer.from_crs(from_crs, to_crs, always_xy=True).transform(x, y)


def test_is_wgs84_without_pyproj(monkeypatch):
    # Every later import of pyproj fails
    monkeypatch.setitem(sys.modules, 'pyproj', None)

    for crs in (None, 'EPSG:4326', 'epsg:4326', 'Epsg:4326'):
        assert is_wgs84(crs)

    with pytest.raises(ImportError, match=r'geostructures\[proj\]'):
        is_wgs84('EPSG:3857')


@pytest.mark.parametrize('crs', ['OGC:CRS84', 'WGS84', 'urn:ogc:def:crs:EPSG::4326'])
def test_is_wgs84_other_spellings(crs):
    assert is_wgs84(crs)


def test_is_wgs84_other_crs():
    assert not is_wgs84('EPSG:3857')
    assert not is_wgs84('EPSG:27700')


def test_is_wgs84_unreadable_crs():
    with pytest.raises(CRSError):
        is_wgs84('not a crs')


@pytest.mark.parametrize('crs, lon_range, lat_range', [
    ('EPSG:3857', (-180, 180), (-85, 85)),
    # Within the British National Grid's area
    ('EPSG:27700', (-7, 1.5), (50, 60)),
])
def test_project_xy_matches_pyproj(crs, lon_range, lat_range):
    rng = np.random.default_rng(0)
    lon = rng.uniform(*lon_range, 10_000)
    lat = rng.uniform(*lat_range, 10_000)
    lon_before, lat_before = lon.copy(), lat.copy()

    x, y = project_xy(lon, lat, 'EPSG:4326', crs)
    expected_x, expected_y = _direct('EPSG:4326', crs, lon, lat)
    np.testing.assert_array_equal(x, expected_x)
    np.testing.assert_array_equal(y, expected_y)

    back_lon, back_lat = project_xy(x, y, crs, 'EPSG:4326')
    expected_lon, expected_lat = _direct(crs, 'EPSG:4326', x, y)
    np.testing.assert_array_equal(back_lon, expected_lon)
    np.testing.assert_array_equal(back_lat, expected_lat)

    # The inputs are left as they were
    np.testing.assert_array_equal(lon, lon_before)
    np.testing.assert_array_equal(lat, lat_before)


def test_project_xy_non_finite_raises():
    # pyproj gives infinity for this point in the British National Grid
    with pytest.raises(ValueError, match='EPSG:27700'):
        project_xy(np.array([0.0, 90.0]), np.array([52.0, 0.0]), 'EPSG:4326', 'EPSG:27700')

    with pytest.raises(ValueError, match='EPSG:27700'):
        project_xy(np.array([1e12]), np.array([1e12]), 'EPSG:27700', 'EPSG:4326')


def test_project_xy_passes_missing_values_through():
    x, y = project_xy(
        np.array([0.0, np.nan, 1.0, np.inf]), np.array([0.0, 1.0, np.nan, 0.0]),
        'EPSG:4326', 'EPSG:3857',
    )
    assert np.isfinite(x[0]) and np.isfinite(y[0])
    np.testing.assert_array_equal(x[1:], [np.nan, 1.0, np.inf])
    np.testing.assert_array_equal(y[1:], [1.0, np.nan, 0.0])


_XY = [
    'POINT (1 2)',
    'LINESTRING (0 0, 1 1, 2 0)',
    'POLYGON ((0 0, 3 0, 3 3, 0 0), (1 0.5, 2 0.5, 2 1, 1 0.5))',
    'MULTIPOINT ((1 2), (3 4))',
    'MULTILINESTRING ((0 0, 1 1), (2 2, 3 3, 4 2))',
    'MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((2 2, 4 2, 4 4, 2 2), (3 2.5, 3.5 2.5, 3.5 3, 3 2.5)))',
]


def _with_dims(wkt, dims):
    """The XY geometry's WKT with Z and/or M values added to each coordinate"""
    name, body = wkt.split(' ', 1)
    extra = {'Z': ' 7', 'M': ' 9.5', 'ZM': ' 7 9.5'}[dims]
    body = re.sub(r'(-?[\d.]+ -?[\d.]+)', lambda m: m.group(1) + extra, body)
    return f'{name} {dims} {body}'


def _cases():
    cases = [pytest.param(wkt, id=wkt.split(' ')[0] + ' XY') for wkt in _XY]
    for dims in ('Z', 'M', 'ZM'):
        marks = [] if dims == 'Z' else [
            pytest.mark.skipif(not _HAS_M, reason='M values need shapely 2.1 or later')
        ]
        cases += [
            pytest.param(_with_dims(wkt, dims), id=f'{wkt.split(" ")[0]} {dims}', marks=marks)
            for wkt in _XY
        ]
    return cases


def _structure(geometry):
    """Type, then the coordinate count of every ring or part, in order"""
    parts = shapely.get_parts(geometry) if shapely.get_type_id(geometry) >= 4 else [geometry]
    counts = []
    for part in parts:
        if shapely.get_type_id(part) == 3:
            rings = [shapely.get_exterior_ring(part)] + list(shapely.get_rings(part)[1:])
            counts.append(tuple(int(shapely.get_num_coordinates(r)) for r in rings))
        else:
            counts.append(int(shapely.get_num_coordinates(part)))
    return int(shapely.get_type_id(geometry)), tuple(counts)


@pytest.mark.parametrize('wkt', _cases())
def test_project_geometries_matches_pyproj(wkt):
    geometry = shapely.from_wkt(wkt)
    source = np.array([geometry], dtype=object)
    before = shapely.to_wkb(source, output_dimension=4, flavor='iso')

    out = project_geometries(source, 'EPSG:4326', 'EPSG:3857')

    has_z = bool(shapely.has_z(geometry))
    has_m = _HAS_M and bool(shapely.has_m(geometry))
    kwargs = {'include_z': has_z, **({'include_m': True} if has_m else {})}
    expected = shapely.get_coordinates(geometry, **kwargs)
    result = shapely.get_coordinates(out[0], **kwargs)

    # x and y as pyproj projects them; Z and M unchanged
    expected_x, expected_y = _direct('EPSG:4326', 'EPSG:3857', expected[:, 0], expected[:, 1])
    np.testing.assert_array_equal(result[:, 0], expected_x)
    np.testing.assert_array_equal(result[:, 1], expected_y)
    np.testing.assert_array_equal(result[:, 2:], expected[:, 2:])
    assert bool(shapely.has_z(out[0])) == has_z
    if _HAS_M:
        assert bool(shapely.has_m(out[0])) == has_m
    assert _structure(out[0]) == _structure(geometry)

    # The input array and its geometry are unchanged
    assert source[0] is geometry
    assert list(shapely.to_wkb(source, output_dimension=4, flavor='iso')) == list(before)
    assert out is not source and out[0] is not geometry


def test_project_geometries_mixed_dimensions_keep_order():
    wkts = ['POINT (1 2)', 'POINT Z (3 4 5)', 'LINESTRING (0 0, 1 1)', 'POINT Z (6 7 8)']
    if _HAS_M:
        wkts.insert(1, 'POINT M (9 10 11)')
    source = shapely.from_wkt(np.array(wkts, dtype=object))

    out = project_geometries(source, 'EPSG:4326', 'EPSG:3857')
    back = project_geometries(out, 'EPSG:3857', 'EPSG:4326')

    assert list(shapely.get_type_id(out)) == list(shapely.get_type_id(source))
    assert list(shapely.has_z(out)) == list(shapely.has_z(source))
    for a, b in zip(back, source):
        assert shapely.equals_exact(a, b, tolerance=1e-9)


def test_project_geometries_empty():
    out = project_geometries(np.array([], dtype=object), 'EPSG:4326', 'EPSG:3857')
    assert out.dtype == object and len(out) == 0


def test_project_geometries_non_finite_raises():
    source = np.array([shapely.Point(0, 52), shapely.Point(90, 0)], dtype=object)
    with pytest.raises(ValueError, match='EPSG:27700'):
        project_geometries(source, 'EPSG:4326', 'EPSG:27700')


@pytest.mark.skipif(not _HAS_M, reason='M values need shapely 2.1 or later')
def test_project_geometries_non_finite_raises_with_m():
    source = np.array([shapely.from_wkt('POINT M (90 0 1)')], dtype=object)
    with pytest.raises(ValueError, match='EPSG:27700'):
        project_geometries(source, 'EPSG:4326', 'EPSG:27700')

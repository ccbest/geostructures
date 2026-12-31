"""
Phase 3.5: shapefiles onto the three parts, the .prj and crs, and KML with
as_frame (STEP-3.md sections 4.2, 4.3, 4.7 and 4.8).

The archives in tests/test_files/shapefile were written with pyshp, and the
expected results were made on origin/main (9007acd): expected_read.json holds
what main's from_shapefile gives for each archive, written/ main's
to_shapefile output for each one it reads (with PYTHONHASHSEED=0), and
expected_kml.json main's from_fastkml_folder shapes. The script that makes
them is kept with the phase's notes, outside the repository.
"""
# pylint: disable=protected-access
from datetime import date, datetime, timedelta, timezone
import io
import json
import re
import logging
import os
from pathlib import Path
import subprocess
import sys
import warnings
from zipfile import ZipFile

import numpy as np
import pytest

from geostructures import (
    Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPoint, GeoPolygon,
    GeoRing, MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon, Track,
)
from geostructures import _shapefile_io
from geostructures._shapely_io import LazyPoints
from geostructures.coordinates import Coordinate as _Coordinate
from geostructures.time import TimeInterval
from geostructures.utils.logging import _WARNINGS
from tests.test_stored_shapes import _stored

shapefile = pytest.importorskip('shapefile')
pyproj = pytest.importorskip('pyproj')

FILES = Path(__file__).parent / 'test_files' / 'shapefile'
EXPECTED = json.loads((FILES / 'expected_read.json').read_text())
KML_EXPECTED = json.loads((FILES / 'expected_kml.json').read_text())
RIGHT_HAND_RULE = 'Polygon violates the right hand rule. Inverting coordinate order; this warning will not repeat.'

# Archives main reads as WGS84 coordinates (a .prj naming another CRS is now projected)
SAME_AS_MAIN = sorted(
    name for name, out in EXPECTED.items()
    if not out.get('hangs') and name != 'utm_polygons' and not (
        name.startswith('prj_epsg')
    )
)
# Archives of points only, all with Z or all without, and the same for M
ALL_POINTS = {
    'deleted', 'layers', 'pointm', 'pointm_nodata', 'points', 'pointz', 'pointzm', 'with_empty',
    'prj_crs84', 'prj_esri_wgs84', 'prj_gdal_wgs84', 'prj_gs_wgs84', 'utm_no_prj',
}
PROJECTED = sorted(name for name in EXPECTED if name.startswith('prj_epsg'))
# The WGS84 coordinates the .prj archives were projected from
LONS = np.array([14.0, 15.5, 16.25, -73.9, -0.12])
LATS = np.array([45.0, 46.5, 47.75, 40.7, 51.5])


def _value(v):
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    if isinstance(v, float) and v != v:  # NaN, so equal values compare equal
        return 'NaN'
    return v


def _serialise(shape):
    """As make_fixtures.serialise_shape"""

    def coords(obj):
        if isinstance(obj, _Coordinate):
            return [obj.longitude, obj.latitude, obj.z, obj.m]
        return [coords(x) for x in obj]

    name = type(shape).__name__
    if name == 'GeoPoint':
        geometry = coords(shape.coordinate)
    elif name == 'GeoLineString':
        geometry = coords(shape.vertices)
    elif name == 'GeoPolygon':
        geometry = coords(shape.linear_rings())
    elif name == 'MultiGeoPoint':
        geometry = [coords(x.coordinate) for x in shape.geoshapes]
    elif name == 'MultiGeoLineString':
        geometry = [coords(x.vertices) for x in shape.geoshapes]
    else:
        geometry = [coords(x.linear_rings()) for x in shape.geoshapes]
    dt = None if shape.dt is None else [
        shape.dt.start.isoformat(), str(shape.dt.start.tzinfo),
        shape.dt.end.isoformat(), str(shape.dt.end.tzinfo),
    ]
    props = {k: [type(v).__name__, _value(v)] for k, v in shape._properties.items()}
    return {'type': name, 'geometry': geometry, 'dt': dt, 'properties': props}


@pytest.fixture
def logged(caplog):
    """The geostructures logger's messages, with the once-a-session warnings forgotten"""
    before = set(_WARNINGS)
    _WARNINGS.clear()
    caplog.set_level(logging.WARNING, logger='geostructures')
    yield lambda: [x.getMessage() for x in caplog.records if x.name == 'geostructures']
    _WARNINGS.clear()
    _WARNINGS.update(before)


def _read(name, **kwargs):
    return FeatureCollection.from_shapefile(FILES / f'{name}.zip', **kwargs)


def _raw_points(name):
    """The x and y of every point in an archive, as stored"""
    with ZipFile(FILES / f'{name}.zip') as z:
        shp = [x for x in z.namelist() if x.endswith('.shp')][0]
    reader = shapefile.Reader(str(FILES / f'{name}.zip/{shp}'))
    xy = np.array([s.points[0] for s in reader.shapes()])
    reader.close()
    return xy[:, 0], xy[:, 1]


def _written(fc, **kwargs):
    """What fc.to_shapefile writes, by file name"""
    buffer = io.BytesIO()
    with ZipFile(buffer, 'w') as z:
        fc.to_shapefile(z, **kwargs)
    with ZipFile(buffer) as z:
        return {name: z.read(name) for name in z.namelist()}


def _dbf(data):
    """A dbf's fields and raw records, keyed by field name (field order and the date left out)"""
    reader = shapefile.Reader(dbf=io.BytesIO(data))
    fields = reader.fields[1:]
    header_len, record_len = int.from_bytes(data[8:10], 'little'), int.from_bytes(data[10:12], 'little')
    records = []
    for i in range(reader.numRecords):
        raw = data[header_len + i * record_len: header_len + (i + 1) * record_len]
        at, record = 1, {'deleted': raw[:1]}
        for name, _, size, _ in fields:
            record[name] = raw[at:at + size]
            at += size
        records.append(record)
    return sorted(tuple(x) for x in fields), records


def _same_dbf(left, right):
    """
    Two dbfs with the same fields and records. A field whose values are of
    more than one type takes the type of whichever comes last from a set, so
    its type (and so its values' text) can differ from one process to
    another; such fields are compared by name only
    """
    left_fields, left_records = _dbf(left)
    right_fields, right_records = _dbf(right)
    assert [x[0] for x in left_fields] == [x[0] for x in right_fields]
    assert len(left_records) == len(right_records)
    same = [a[0] for a, b in zip(left_fields, right_fields) if a == b]
    assert len(same) >= 2  # ID, at least, is always one type
    for a, b in zip(left_records, right_records):
        assert {k: a[k] for k in same} == {k: b[k] for k in same}


def _same_files(left, right, exact=True):
    """
    Two writes equal file for file, byte for byte; with exact False, the .dbf
    field for field (see _same_dbf)
    """
    assert list(left) == list(right)
    for name in left:
        if name.endswith('.dbf') and not exact:
            _same_dbf(left[name], right[name])
        else:
            assert left[name] == right[name], name


# ---------------------------------------------------------------- reading


@pytest.mark.parametrize('name', SAME_AS_MAIN)
def test_reads_the_shapes_main_reads(name, logged):
    expected = EXPECTED[name]
    if 'error' in expected:
        with pytest.raises(Exception) as caught:
            _read(name)
        assert [type(caught.value).__name__, str(caught.value)] == expected['error']
        return

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        # Projected values with no .prj are read as degrees only where crs says so
        fc = _read(name, crs='EPSG:4326') if name == 'utm_no_prj' else _read(name)
    # Warnings given while reading, before any shape is asked for. Main warned
    # that an Esri outer ring (clockwise) broke the right hand rule; it is now
    # turned without a warning, to the same shape
    assert logged() == [x for x in expected['logged'] if x != RIGHT_HAND_RULE]
    assert [[w.category.__name__, str(w.message)] for w in caught] == expected['warnings']
    assert [_serialise(x) for x in fc] == expected['shapes']
    assert isinstance(fc._shapes, LazyPoints) is (name in ALL_POINTS)


@pytest.mark.parametrize('name', sorted(ALL_POINTS))
def test_an_all_point_archive_builds_no_shape(name):
    fc = _read(name) if name != 'utm_no_prj' else _read(name, crs='EPSG:32633')
    assert isinstance(fc._shapes, LazyPoints)
    assert fc._shapes.created().sum() == 0
    fc.to_polars()
    _written(fc)
    assert fc._shapes.created().sum() == 0


def test_z_and_m_go_into_the_point_store():
    store = _read('pointzm')._shapes.points
    assert store.has_z and store.has_m
    assert not _read('pointz')._shapes.points.has_m
    pointm = _read('pointm')._shapes.points
    assert pointm.has_m and not pointm.has_z
    # M values pyshp reads as missing (no M bytes at all): no M
    nodata = _read('pointm_nodata')._shapes.points
    assert not nodata.has_m and not nodata.has_z


def test_records_lacking_fields_and_empty_values():
    fc = _read('layers')
    table = fc._shapes._source.properties
    # A field one layer lacks is absent from that layer's rows
    assert 'extra' not in fc[0].properties and fc[30].properties['extra'] == 0.0
    assert set(fc[34].properties) == {'tag'}
    assert 'count' in table._present
    # Empty values: None, as pyshp reads them; an empty string stays one
    assert fc[3].properties['count'] is None
    assert fc[4].properties['name'] == ''


@pytest.mark.parametrize('layers, rows', [
    (['points'], slice(0, 30)),
    (['other_fields'], slice(30, 34)),
    (['nofields', 'points'], [*range(30), 34, 35, 36]),
    (['nonexistent'], slice(0, 0)),
])
def test_read_layers(layers, rows):
    expected = EXPECTED['layers']['shapes']
    expected = expected[rows] if isinstance(rows, slice) else [expected[i] for i in rows]
    fc = _read('layers', read_layers=layers)
    assert [_serialise(x) for x in fc] == expected


@pytest.mark.parametrize('name, message', [
    ('nan_point', r"layer 'nan_point.shp', record 1: coordinates may not be NaN or infinite"),
    ('inf_line', r"layer 'inf_line.shp', record 1: coordinates may not be NaN or infinite"),
])
def test_coordinates_that_are_not_finite_raise_at_read(name, message):
    # main hangs on these (Coordinate never stops wrapping NaN or infinity)
    with pytest.raises(ValueError, match=message):
        _read(name)


@pytest.mark.parametrize('name', ['null_shape', 'bad_time', 'late_end'])
def test_bad_records_raise_at_read_as_main_does(name):
    expected = EXPECTED[name]['error']
    with pytest.raises(Exception) as caught:
        _read(name)
    assert [type(caught.value).__name__, str(caught.value)] == expected


@pytest.mark.parametrize('pair', [
    ('2020-01-01T00:00:00+00:00', '2020-01-01T01:00:00+00:00'),
    ('2020-01-01T00:00:00', '2020-01-01T02:00:00'),
    ('2020-01-02T03:04:05', ''),
    (None, '2020-01-03T00:00:00+05:30'),
    ('2020-01-04', '2020-01-04'),
    ('2020-01-05T00:00:00+01:00', '2020-01-04T23:00:00+00:00'),
    ('2020-01-05T00:00:00', '2020-01-05T00:00:00+00:00'),
    ('', None),
    (0, False),
    ('2020-01-02', '2020-01-01'),
    ('nope', ''),
    (date(2020, 1, 1), ''),
    (5, '2020-01-01'),
])
def test_times_follow_todays_rules(pair):
    """_point_times against main's own rule, _get_dt, then the shape's own conversion"""

    def todays():
        dt = _shapefile_io._get_dt({'s': pair[0], 'e': pair[1]}, 's', 'e')
        return GeoPoint(Coordinate(0., 0.), dt=dt).dt

    try:
        expected = todays()
    except Exception as e:  # pylint: disable=broad-except
        with pytest.raises(type(e)) as caught:
            _shapefile_io._point_times([pair[0]], [pair[1]])
        assert str(caught.value) == str(e)
        return

    times = _shapefile_io._point_times([pair[0], pair[0]], [pair[1], pair[1]])
    for row in range(2):
        got = times.interval(row)
        assert got == expected
        if got is not None:
            assert (got.start.tzinfo, got.end.tzinfo) == (expected.start.tzinfo, expected.end.tzinfo)


def test_times_read_each_distinct_value_once(monkeypatch):
    seen = []
    real = datetime

    class Counting(datetime):
        @classmethod
        def fromisoformat(cls, value):
            seen.append(value)
            return real.fromisoformat(value)

    monkeypatch.setattr(_shapefile_io, 'datetime', Counting)
    starts = ['2020-01-01T00:00:00+00:00', '2020-01-02T00:00:00+00:00'] * 50
    times = _shapefile_io._point_times(starts, [''] * 100)
    assert sorted(seen) == sorted(set(starts))
    assert times._has is None


def test_a_naive_instant_warns_once_at_read(logged):
    _shapefile_io._point_times(['2020-01-01T00:00:00', '2020-01-02T00:00:00'], ['', ''])
    assert logged() == [
        'Datetime does not contain timezone information; Zulu/UTC time assumed. '
        '(this warning will not repeat)'
    ]


def test_an_archive_mixing_z_with_no_z_is_read_shape_by_shape():
    fc = _read('points_and_pointz')
    assert isinstance(fc._shapes, list)
    assert [_serialise(x) for x in fc] == EXPECTED['points_and_pointz']['shapes']


def test_a_layer_of_unequal_records_is_read_point_by_point(monkeypatch):
    # pointz_lengths: some records carry M and some do not (so it is read
    # shape by shape); without its M values it goes onto the point store
    read = []
    real = _shapefile_io._each_point

    def each(layer):
        out = real(layer)
        read.append(layer.name)
        return out._replace(m=None, has_m=None)

    monkeypatch.setattr(_shapefile_io, '_each_point', each)
    fc = _read('pointz_lengths')
    assert read == ['pointz_lengths.shp']
    assert isinstance(fc._shapes, LazyPoints)
    expected = EXPECTED['pointz_lengths']['shapes']
    for got, want in zip(fc, expected):
        assert _serialise(got)['geometry'][:3] == want['geometry'][:3]


def test_a_shape_count_pyshp_cannot_split_into_records(monkeypatch):
    layer = _shapefile_io._Layer('x.shp', type('R', (), {'numShapes': None})(), b'\0' * 99, None)
    assert _shapefile_io._shape_count(layer) is None
    shp = (FILES / 'points.zip')
    with ZipFile(shp) as z:
        data = z.read('points.shp')
    reader = type('R', (), {'numShapes': None})()
    assert _shapefile_io._shape_count(_shapefile_io._Layer('p', reader, data, None)) == 30
    assert _shapefile_io._shape_count(_shapefile_io._Layer('p', reader, data + b'\0', None)) is None
    assert _shapefile_io._shape_count(_shapefile_io._Layer('p', reader, data[:100], None)) == 0
    # Fewer bytes than the .shx says: read shape by shape
    reader.numShapes = 31
    assert _shapefile_io._uniform_points(_shapefile_io._Layer('p', reader, data, None), 31, 1) is None
    # A PointZ whose records are too short to hold Z
    short = _shapefile_io._Layer('p', reader, data, None)
    assert _shapefile_io._uniform_points(short, 30, 11) is None


def test_a_pointz_layer_whose_records_hold_no_z_is_read_shape_by_shape():
    import struct
    record = struct.pack('>2i', 1, 10) + struct.pack('<i2d', 11, 1., 2.)
    data = b'\0' * 100 + record
    reader = type('R', (), {'numShapes': 1})()
    assert _shapefile_io._uniform_points(_shapefile_io._Layer('p', reader, data, None), 1, 11) is None


def test_a_point_layer_pyshp_finds_empty_is_skipped(monkeypatch):
    monkeypatch.setattr(_shapefile_io, '_shape_count', lambda layer: None)
    fc = _read('with_empty')
    assert [_serialise(x) for x in fc] == EXPECTED['with_empty']['shapes']


def test_null_shapes_have_no_coordinates_to_check():
    layer = _shapefile_io._Layer('x.shp', None, b'', None)
    shape = shapefile.Shape(0)
    assert _shapefile_io._ready_shapes(layer, [shape]) is None
    assert shape.points == []


def test_a_layer_whose_records_are_another_type_is_read_shape_by_shape():
    with ZipFile(FILES / 'points.zip') as z:
        data = z.read('points.shp')
    reader = type('R', (), {'numShapes': 30})()
    assert _shapefile_io._uniform_points(_shapefile_io._Layer('p', reader, data, None), 30, 21) is None


def test_an_empty_point_layer_is_skipped():
    fc = _read('with_empty')
    assert [_serialise(x) for x in fc] == EXPECTED['with_empty']['shapes']


# ---------------------------------------------------------------- the .prj and crs


@pytest.mark.parametrize('name', PROJECTED)
def test_a_prj_in_another_crs_is_projected(name):
    xs, ys = _raw_points(name)
    with ZipFile(FILES / f'{name}.zip') as z:
        prj = z.read(name + '.prj').decode()
    lons, lats = pyproj.Transformer.from_crs(pyproj.CRS.from_wkt(prj), 'EPSG:4326', always_xy=True).transform(xs, ys)
    fc = _read(name)
    assert isinstance(fc._shapes, LazyPoints)
    store = fc._shapes.points
    np.testing.assert_allclose(store.longitudes, lons, rtol=0, atol=1e-12)
    np.testing.assert_allclose(store.latitudes, lats, rtol=0, atol=1e-12)
    # Near the points the file was made from (OSGB36's datum shift is not exactly reversible)
    np.testing.assert_allclose(store.longitudes, LONS, rtol=0, atol=1e-7)
    # The archive's .prj wins over crs
    again = _read(name, crs='EPSG:3857')
    np.testing.assert_array_equal(again._shapes.points.longitudes, store.longitudes)


def test_crs_where_an_archive_has_no_prj():
    xs, ys = _raw_points('utm_no_prj')
    lons, lats = pyproj.Transformer.from_crs('EPSG:32633', 'EPSG:4326', always_xy=True).transform(xs, ys)
    store = _read('utm_no_prj', crs='EPSG:32633')._shapes.points
    np.testing.assert_allclose(store.longitudes, lons, rtol=0, atol=1e-12)
    np.testing.assert_allclose(store.latitudes, lats, rtol=0, atol=1e-12)
    # Left out, or WGS84: as main
    assert [_serialise(x) for x in _read('utm_no_prj', crs='EPSG:4326')] == EXPECTED['utm_no_prj']['shapes']


def test_a_polygon_archive_in_another_crs_is_projected_before_shapes_are_built():
    fc = _read('utm_polygons')
    assert isinstance(fc._shapes, list)
    reader = shapefile.Reader(str(FILES / 'utm_polygons.zip/utm_polygons.shp'))
    xs, ys = np.array(reader.shape(0).points).T
    reader.close()
    lons, lats = pyproj.Transformer.from_crs('EPSG:32633', 'EPSG:4326', always_xy=True).transform(xs, ys)
    got = np.array([c.to_float() for c in fc[0].linear_rings()[0]])
    expected = np.column_stack([lons, lats])
    # The ring is read in either direction (geostructures turns it counter-clockwise)
    assert np.allclose(got, expected, atol=1e-12) or np.allclose(got, expected[::-1], atol=1e-12)
    assert np.allclose(got[0], [14., 45.], atol=1e-9)


def test_wgs84_needs_no_pyproj(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pyproj', None)
    from geostructures import coordinates
    monkeypatch.setattr(coordinates, '_cached_transformer', None)
    for name in ('points', 'prj_gs_wgs84', 'prj_esri_wgs84', 'prj_gdal_wgs84', 'polygons'):
        fc = _read(name)
        assert [_serialise(x) for x in fc] == EXPECTED[name]['shapes']
        _written(fc)
        _written(fc, crs='EPSG:4326')


def test_a_prj_in_another_crs_without_pyproj_is_read_as_wgs84(monkeypatch, logged):
    monkeypatch.setitem(sys.modules, 'pyproj', None)
    for name in ('prj_epsg4269_wkt1_esri', 'prj_epsg4269_wkt1_gdal'):
        assert [_serialise(x) for x in _read(name)] == EXPECTED[name]['shapes']
    for name in ('prj_epsg32633_wkt1_esri', 'prj_epsg3857_wkt1_gdal'):
        with pytest.raises(ValueError, match='cannot be a longitude and latitude'):
            _read(name)
    assert logged() == [
        'A shapefile .prj could not be checked because pyproj is not installed; '
        'its coordinates are read as WGS84 longitude and latitude. Install '
        'geostructures[proj] to read files in other CRSs. (this warning will not repeat)'
    ]


def test_a_prj_that_is_not_utf8(tmp_path):
    text = pyproj.CRS.from_epsg(32633).to_wkt('WKT1_ESRI').replace('WGS_1984_UTM', 'WGS_1984_UTM\xe9')
    buffer = io.BytesIO()
    with ZipFile(FILES / 'prj_epsg32633_wkt1_esri.zip') as source, ZipFile(buffer, 'w') as z:
        for name in source.namelist():
            data = source.read(name)
            z.writestr(name.replace('.prj', '.PRJ'), text.encode('latin-1') if name.endswith('.prj') else data)
    path = tmp_path / 'latin1_prj.zip'
    path.write_bytes(buffer.getvalue())
    try:
        fc = FeatureCollection.from_shapefile(path)
    finally:
        path.unlink()
    np.testing.assert_allclose(fc._shapes.points.longitudes, LONS, atol=1e-9)


ESRI_WGS84 = (
    'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
    'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]'
)
# QA's M1 archives (qa/phase-3.5/make_qa_fixtures.py): a .prj main read as WGS84
# whatever it held, which pyproj cannot read, or reads only once a BOM is gone
QA_PRJS = {
    'bom': '\ufeff' + ESRI_WGS84,
    'empty': '',
    'broken': 'this is not WKT',
    'latin1': 'GEOGCS["WGS \xf1",DATUM'.encode('latin-1'),
}


def _qa_archive(path, prj, polygon, points=((10.5, 20.25), (-73.9, 40.7), (0.0, 0.0), (179.9, -89.9))):
    shp, shx, dbf = io.BytesIO(), io.BytesIO(), io.BytesIO()
    w = shapefile.Writer(shp=shp, shx=shx, dbf=dbf, shapeType=shapefile.POLYGON if polygon else shapefile.POINT)
    w.field('a', 'N', 5, 0)
    if polygon:
        for i, (x, y) in enumerate(points if polygon == 'each' else [(0, 0)]):
            w.poly([[(x, y), (x, y + 1), (x + 1, y + 1), (x, y)]])
            w.record(i + 1)
    else:
        for i, p in enumerate(points):
            w.point(*p)
            w.record(i)
    w.close()
    with ZipFile(path, 'w') as z:
        z.writestr('p.shp', shp.getvalue())
        z.writestr('p.shx', shx.getvalue())
        z.writestr('p.dbf', dbf.getvalue())
        if prj is not None:
            z.writestr('p.prj', prj)
    return path


@pytest.mark.parametrize('polygon', [False, True], ids=['points', 'polygon'])
@pytest.mark.parametrize('tag', sorted(QA_PRJS))
def test_a_prj_pyproj_cannot_read_is_read_as_wgs84(tag, polygon, tmp_path, logged):
    fc = FeatureCollection.from_shapefile(_qa_archive(tmp_path / 'a.zip', QA_PRJS[tag], polygon))
    without = FeatureCollection.from_shapefile(_qa_archive(tmp_path / 'b.zip', None, polygon))
    assert list(fc) == list(without)
    assert isinstance(fc._shapes, LazyPoints) is not polygon
    shape_warnings = [x for x in logged() if 'right hand rule' not in x]
    if tag in ('bom', 'empty'):
        # A BOM is dropped (a valid Esri WGS84 .prj), and an empty .prj is none
        assert shape_warnings == []
    else:
        assert shape_warnings == [
            "The .prj of shapefile layer 'p.shp' could not be read; its coordinates "
            'are read as WGS84 longitude and latitude. (this warning will not repeat)'
        ]


@pytest.mark.parametrize('polygon', [False, True], ids=['points', 'polygon'])
@pytest.mark.parametrize('tag', ['broken', 'latin1'])
def test_crs_where_a_prj_cannot_be_read(tag, polygon, tmp_path, logged):
    unreadable = _qa_archive(tmp_path / 'a.zip', QA_PRJS[tag], polygon)
    missing = _qa_archive(tmp_path / 'b.zip', None, polygon)
    fc = FeatureCollection.from_shapefile(unreadable, crs='EPSG:3857')
    assert list(fc) == list(FeatureCollection.from_shapefile(missing, crs='EPSG:3857'))
    assert list(fc) != list(FeatureCollection.from_shapefile(missing))
    assert [x for x in logged() if 'right hand rule' not in x] == [
        "The .prj of shapefile layer 'p.shp' could not be read; its coordinates "
        "are read in the crs given, 'EPSG:3857'. (this warning will not repeat)"
    ]


def test_crs_where_a_prj_cannot_be_checked_without_pyproj(monkeypatch, logged):
    monkeypatch.setitem(sys.modules, 'pyproj', None)
    name = 'prj_epsg32633_wkt1_esri'
    with pytest.raises(ImportError, match='pyproj'):
        _read(name, crs='EPSG:32633')
    assert logged() == []
    assert [_serialise(x) for x in _read(name, crs='EPSG:4326')] == EXPECTED[name]['shapes']
    assert len(logged()) == 1


UNKNOWN_CRS = {'missing': None, 'empty': '', 'broken': 'this is not WKT'}


@pytest.mark.parametrize('polygon', [False, 'each'], ids=['points', 'polygons'])
@pytest.mark.parametrize('tag', sorted(UNKNOWN_CRS))
@pytest.mark.parametrize('bad', [(421185., 4983437.), (0., 91.), (0., -92.5), (360.5, 0.), (-361., 0.)])
def test_values_that_cannot_be_degrees_in_an_unknown_crs(bad, tag, polygon, tmp_path):
    path = _qa_archive(tmp_path / 'a.zip', UNKNOWN_CRS[tag], polygon, [(1., 2.), bad, (3., 4.)])
    with pytest.raises(ValueError, match=r"layer 'p\.shp', record 1: .* Pass crs"):
        FeatureCollection.from_shapefile(path)
    # Said to be WGS84, by crs or by the .prj, the values are wrapped as ever
    said = FeatureCollection.from_shapefile(path, crs='EPSG:4326')
    named = _qa_archive(tmp_path / 'b.zip', ESRI_WGS84, polygon, [(1., 2.), bad, (3., 4.)])
    assert list(said) == list(FeatureCollection.from_shapefile(named))


def test_values_that_may_be_degrees_in_an_unknown_crs(tmp_path):
    points = [(360., 90.), (-360., -90.), (200., 0.), (0., 90.00000000000001)]
    fc = FeatureCollection.from_shapefile(_qa_archive(tmp_path / 'a.zip', None, False, points))
    assert list(fc) == [GeoPoint(Coordinate(*p), properties={'a': i}) for i, p in enumerate(points)]


def _square(x0, ccw=True, z=None, m=None):
    ring = [(x0, 0.), (x0 + 4., 0.), (x0 + 4., 4.), (x0, 4.), (x0, 0.)]
    ring = ring if ccw else ring[::-1]
    return [Coordinate(*xy, z=z, m=m) for xy in ring]


def _hole(x0, z=None, m=None):
    return GeoPolygon([Coordinate(*xy, z=z, m=m) for xy in [
        (x0 + 1., 1.), (x0 + 2., 1.), (x0 + 2., 2.), (x0 + 1., 2.), (x0 + 1., 1.)
    ]])


@pytest.mark.parametrize('zm', [{}, {'z': 5.}, {'m': 7.}, {'z': 5., 'm': 7.}], ids=['xy', 'z', 'm', 'zm'])
def test_polygons_read_back_without_the_right_hand_rule_warning(zm, tmp_path, logged):
    # Esri draws an outer ring clockwise, so every polygon read back warned
    shapes = [
        GeoPolygon(_square(0., **zm), properties={'n': 0}),
        GeoPolygon(_square(10., **zm), holes=[_hole(10., **zm)], properties={'n': 1}),
        MultiGeoPolygon([
            GeoPolygon(_square(20., **zm)), GeoPolygon(_square(30., **zm), holes=[_hole(30., **zm)]),
        ], properties={'n': 2}),
    ]
    fc = FeatureCollection(shapes)
    path = tmp_path / 'p.zip'
    with ZipFile(path, 'w') as z:
        fc.to_shapefile(z)
    logged_before = logged()
    back = sorted(FeatureCollection.from_shapefile(path), key=lambda x: x.properties['n'])
    assert [x.to_wkt() for x in back] == [x.to_wkt() for x in shapes]
    assert logged() == logged_before
    assert RIGHT_HAND_RULE not in logged()


def test_an_outer_ring_drawn_counter_clockwise_reads_as_one_drawn_clockwise(tmp_path, logged):
    """Another writer may not follow Esri's order; either way the shape is the same, with no warning"""
    def archive(name, ccw):
        shp, shx, dbf = io.BytesIO(), io.BytesIO(), io.BytesIO()
        w = shapefile.Writer(shp=shp, shx=shx, dbf=dbf, shapeType=shapefile.POLYGON)
        w.field('a', 'N', 5, 0)
        w.poly([[x.to_float() for x in _square(0., ccw=ccw)]])
        w.record(1)
        w.close()
        with ZipFile(tmp_path / name, 'w') as z:
            for ext, data in (('shp', shp), ('shx', shx), ('dbf', dbf)):
                z.writestr(f'p.{ext}', data.getvalue())
        return FeatureCollection.from_shapefile(tmp_path / name)

    clockwise, counter = archive('cw.zip', False), archive('ccw.zip', True)
    assert list(clockwise) == list(counter) == [GeoPolygon(_square(0.), properties={'a': 1})]
    assert RIGHT_HAND_RULE not in logged()


def _ring(x, y, size, hole=False):
    """A closed ring as a shapefile holds it: an outline clockwise, a hole counter-clockwise"""
    ring = [(x, y), (x, y + size), (x + size, y + size), (x + size, y), (x, y)]
    return ring[::-1] if hole else ring


_A, _B = _ring(0., 0., 10.), _ring(20., 0., 10.)
_HOLE_A, _HOLE_A2, _HOLE_B = _ring(2., 2., 2., True), _ring(6., 6., 2., True), _ring(22., 2., 2., True)
_ORPHAN = _ring(50., 50., 2., True)

# The rings in the order of the file, and each polygon's rings by their place in it
RING_ORDERS = {
    'usual': ([_A, _HOLE_A, _B, _HOLE_B], [[0, 1], [2, 3]]),
    'hole_first': ([_HOLE_A, _A], [[1, 0]]),
    'hole_between_holes': ([_HOLE_A, _A, _HOLE_A2], [[1, 0, 2]]),
    'outlines_then_hole': ([_A, _B, _HOLE_A], [[0, 2], [1]]),
    'holes_then_outlines': ([_HOLE_B, _HOLE_A, _A, _B], [[2, 1], [3, 0]]),
    'orphan_hole_first': ([_ORPHAN, _A, _HOLE_B, _B], [[1], [3, 2], [0]]),
    'only_holes': ([_HOLE_A, _HOLE_B], [[0], [1]]),
    'same_outline_twice': ([_HOLE_B, _A, _A, _B], [[1], [2], [3, 0]]),
    'same_hole_twice': ([_HOLE_A, _HOLE_A, _A, _B], [[2, 0, 1], [3]]),
}


def _write_rings(path, rings, has_z, has_m, prj=None):
    """An archive of one polygon, whose every vertex has a Z and M of its own"""
    shp, shx, dbf = io.BytesIO(), io.BytesIO(), io.BytesIO()
    w = shapefile.Writer(
        shp=shp, shx=shx, dbf=dbf, shapeType=shapefile.POLYGONZ if has_z else shapefile.POLYGONM
    )
    w.field('a', 'N', 5, 0)
    parts = []
    for i, ring in enumerate(rings):
        zs, ms = _ring_values(i, len(ring), has_z, has_m)
        parts.append([
            [*xy, *([z] if has_z else []), *([m] if has_m else [])] for xy, z, m in zip(ring, zs, ms)
        ])
    (w.polyz if has_z else w.polym)(parts)
    w.record(1)
    w.close()
    with ZipFile(path, 'w') as archive:
        for ext, data in (('shp', shp), ('shx', shx), ('dbf', dbf)):
            archive.writestr(f'p.{ext}', data.getvalue())
        if prj:
            archive.writestr('p.prj', prj)


def _ring_values(i, count, has_z, has_m):
    """The Z and M of the file's ring i, no two alike but the closing vertex's"""
    zs = [100. * (i + 1) + j % (count - 1) for j in range(count)]
    return zs if has_z else [None] * count, [z + 5000. for z in zs] if has_m else [None] * count


def _rings_read(shape):
    """Each polygon's rings as (longitude, latitude, z, m), an outline first"""
    polygons = shape.geoshapes if isinstance(shape, MultiGeoPolygon) else [shape]
    return [
        [[(c.longitude, c.latitude, c.z, c.m) for c in ring] for ring in [p.outline, *(h.outline for h in p.holes)]]
        for p in polygons
    ]


def _rings_expected(rings, polygons, has_z, has_m):
    def ring(i):
        out = [(*xy, z, m) for xy, z, m in zip(rings[i], *_ring_values(i, len(rings[i]), has_z, has_m))]
        # geostructures holds every ring counter-clockwise
        return out[::-1] if rings[i][1][0] == rings[i][0][0] else out
    return [[ring(i) for i in polygon] for polygon in polygons]


@pytest.mark.parametrize('has_z, has_m', [(True, False), (False, True), (True, True)], ids=['z', 'm', 'zm'])
@pytest.mark.parametrize('order', RING_ORDERS)
def test_each_ring_keeps_its_own_z_and_m(order, has_z, has_m, tmp_path):
    rings, polygons = RING_ORDERS[order]
    _write_rings(tmp_path / 'p.zip', rings, has_z, has_m)
    shape = FeatureCollection.from_shapefile(tmp_path / 'p.zip')[0]
    assert _rings_read(shape) == _rings_expected(rings, polygons, has_z, has_m)


def test_each_ring_keeps_its_own_z_and_m_in_another_crs(tmp_path):
    rings, polygons = RING_ORDERS['outlines_then_hole']
    to_mercator = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True).transform
    _write_rings(
        tmp_path / 'p.zip', [[to_mercator(*xy) for xy in ring] for ring in rings], True, True,
        prj=pyproj.CRS('EPSG:3857').to_wkt('WKT1_ESRI'),
    )
    got = _rings_read(FeatureCollection.from_shapefile(tmp_path / 'p.zip')[0])
    expected = _rings_expected(rings, polygons, True, True)
    assert [[len(r) for r in p] for p in got] == [[len(r) for r in p] for p in expected]
    for got_polygon, expected_polygon in zip(got, expected):
        for got_ring, expected_ring in zip(got_polygon, expected_polygon):
            assert np.allclose(got_ring, expected_ring, rtol=0, atol=1e-9)


@pytest.mark.parametrize('order, cls', [('hole_first', GeoPolygon), ('outlines_then_hole', MultiGeoPolygon)])
def test_from_pyshp_leaves_the_callers_shape_as_it_was(order, cls, tmp_path):
    rings, polygons = RING_ORDERS[order]
    _write_rings(tmp_path / 'p.zip', rings, True, True)
    with shapefile.Reader(str(tmp_path / 'p.zip')) as reader:
        shape = reader.shape(0)
    before = [list(x) for x in (shape.points, shape.parts, shape.z, shape.m)]
    for _ in range(2):
        assert _rings_read(cls.from_pyshp(shape)) == _rings_expected(rings, polygons, True, True)
    assert [list(x) for x in (shape.points, shape.parts, shape.z, shape.m)] == before


# ---------------------------------------------------------------- writing


@pytest.mark.parametrize('name', sorted(
    x.name[:-4] for x in (FILES / 'written').iterdir() if x.name != 'utm_polygons.zip'
))
def test_to_shapefile_writes_mains_output(name):
    """
    Every archive main reads, read and written again: main's output, the
    .shp, .shx and .prj byte for byte and the .dbf field for field. (main's
    dbf field order, and the type of a field holding values of more than one
    type, follow a set of (name, type) pairs, so change from one process to
    another; the dbf header holds the date it was written.) That the output
    is main's byte for byte is checked in one process, against the same
    collection written shape by shape, which is main's code
    (test_points_are_written_from_the_stores_as_from_their_shapes).
    """
    with ZipFile(FILES / 'written' / f'{name}.zip') as z:
        main = {x: z.read(x) for x in z.namelist()}
    _same_files(_written(_read(name)), main, exact=False)


# The family of layers each type of shape is written in
FAMILIES = {
    GeoPoint: 'points', MultiGeoPoint: 'multipoints', GeoLineString: 'lines', MultiGeoLineString: 'lines',
    **{x: 'shapes' for x in (GeoPolygon, GeoBox, GeoCircle, GeoEllipse, GeoRing, MultiGeoPolygon)},
}
CURVED = (GeoCircle, GeoEllipse, GeoRing)


def _of_every_type(layout, start=0.):
    """A shape of each type whose coordinates hold what layout names, each Z and M a value of its own"""
    values = iter(range(1, 1000))

    def at(x, y):
        return Coordinate(start + x, y, **{name: float(next(values)) for name in layout[2:]})

    def ring(x, y, size):
        corners = [at(x, y), at(x + size, y), at(x + size, y + size), at(x, y + size)]
        return [*corners, corners[0]]

    def polygon(x):
        return GeoPolygon(ring(x, 0., 4.), holes=[GeoPolygon(ring(x + 1., 1., 1.))])

    return [
        GeoPoint(at(0., 0.)),
        MultiGeoPoint([GeoPoint(at(0., 0.)), GeoPoint(at(1., 1.))]),
        GeoLineString([at(0., 0.), at(1., 1.), at(2., 0.)]),
        MultiGeoLineString([GeoLineString([at(0., 0.), at(1., 1.)]), GeoLineString([at(3., 0.), at(4., 1.)])]),
        polygon(0.),
        MultiGeoPolygon([polygon(0.), polygon(10.)]),
        GeoBox(at(0., 4.), at(4., 0.)),
        GeoCircle(at(2., 2.), 5000.),
        GeoEllipse(at(2., 2.), 5000., 3000., 45.),
        GeoRing(at(2., 2.), 3000., 5000.),
    ]


def _layer_of(shape, layout):
    """The layer a shape of layout belongs in: a box has no M of its own, nor a curved shape"""
    dims = {'xy': 'xy', 'xyz': 'xyz', 'xym': 'xym', 'xyzm': 'xyz'}[layout]
    if dims == 'xym' and isinstance(shape, (GeoBox, *CURVED)):
        dims = 'xy'
    return f'{FAMILIES[type(shape)]}_{dims}'


def _parts(shape):
    """The coordinates of each point, line or ring of a shape"""
    if isinstance(shape, (MultiGeoPoint, MultiGeoLineString, MultiGeoPolygon)):
        return [part for x in shape.geoshapes for part in _parts(x)]
    if isinstance(shape, GeoPoint):
        return [[shape.centroid]]
    return [shape.vertices] if isinstance(shape, GeoLineString) else shape.linear_rings()


def _vertices(shape, layer=None):
    """
    The vertices of each part of a shape, in any order; with layer, as that
    layer holds them (one with Z holds 0 for a vertex that has none, and the
    center's Z for each vertex of a curved shape)
    """
    no_z = shape.centroid.z if isinstance(shape, CURVED) and shape.has_z else 0.

    def held(c):
        z, m = c.z, c.m
        if layer is not None:
            z = (no_z if z is None else z) if layer.endswith('xyz') else None
            m = None if layer.endswith('xy') else m
        return c.longitude, c.latitude, z, m

    return [{held(c) for c in part} for part in _parts(shape)]


def _check_layers(shapes, layers, path):
    """Each shape is in its layer, and its record and what is read back hold its vertices' Z and M"""
    shapes = [x._copy_with(_properties={'n': i}) for i, x in enumerate(shapes)]
    written = _written(FeatureCollection(shapes))
    _same_files(_written(_stored(shapes)), written)

    found = {}
    types = {'xy': '', 'xyz': 'Z', 'xym': 'M'}
    for name in (x[:-4] for x in written if x.endswith('.shp')):
        with shapefile.Reader(shp=io.BytesIO(written[f'{name}.shp']), dbf=io.BytesIO(written[f'{name}.dbf'])) as r:
            kind = {'points': 'POINT', 'multipoints': 'MULTIPOINT', 'lines': 'POLYLINE', 'shapes': 'POLYGON'}
            family, dims = name.split('_')
            assert r.shapeTypeName == kind[family] + types[dims]
            found.update({x['n']: name for x in r.records()})
    assert found == dict(enumerate(layers))

    with ZipFile(path, 'w') as z:
        _stored(shapes).to_shapefile(z)
    back = {x.properties['n']: x for x in FeatureCollection.from_shapefile(path)}
    assert len(back) == len(shapes)
    for i, (shape, layer) in enumerate(zip(shapes, layers)):
        assert _vertices(back[i]) == _vertices(shape, layer), (type(shape), layer)


@pytest.mark.parametrize('layout', ['xy', 'xyz', 'xym', 'xyzm'])
@pytest.mark.parametrize('kind', range(len(FAMILIES)), ids=[type(x).__name__ for x in _of_every_type('xy')])
def test_each_shape_alone_is_in_the_layer_of_its_record(kind, layout, tmp_path):
    shape = _of_every_type(layout)[kind]
    _check_layers([shape], [_layer_of(shape, layout)], tmp_path / 'a.zip')


@pytest.mark.parametrize('layouts', [
    ('xy', 'xyz', 'xym', 'xyzm'), ('xyzm', 'xym', 'xyz', 'xy'), ('xym', 'xy', 'xyzm', 'xyz'),
], ids='-'.join)
def test_shapes_of_every_type_and_layout_together_are_each_in_their_layer(layouts, tmp_path):
    # A layer's type is that of its first record, and pyshp raises for a record of another
    shapes, layers = [], []
    for i, layout in enumerate(layouts):
        for shape in _of_every_type(layout, start=i * 20.):
            shapes.append(shape)
            layers.append(_layer_of(shape, layout))
    _check_layers(shapes, layers, tmp_path / 'a.zip')


@pytest.mark.parametrize('zm', [{'z': 5.}, {'m': 7.}], ids=['z', 'm'])
def test_a_polygon_with_z_or_m_on_its_hole_only_is_in_the_layer_of_its_record(zm, tmp_path):
    # Its record holds neither, as has_z and has_m look at the outline
    shapes = [GeoPolygon(_square(0., **zm)), GeoPolygon(_square(10.), holes=[_hole(10., **zm)])]
    _check_layers(shapes, [f'shapes_xy{next(iter(zm))}', 'shapes_xy'], tmp_path / 'a.zip')


def test_a_polygon_with_m_and_a_hole_with_z_is_in_the_layer_with_m():
    # Its record is an M record, as has_z looks at the outline
    shapes = [GeoPolygon(_square(0., m=7.)), GeoPolygon(_square(10., m=7.), holes=[_hole(10., z=5., m=7.)])]
    for fc in (FeatureCollection(shapes), _stored(shapes)):
        assert [x for x in _written(fc) if x.endswith('.shp')] == ['shapes_xym.shp']


def _values_written(shape):
    """The type of a shape's record, and each part's distinct (Z, M) in it; the same from arrays and from a list"""
    written = _written(FeatureCollection([shape]))
    _same_files(_written(_stored([shape])), written)
    name, = (x[:-4] for x in written if x.endswith('.shp'))
    with shapefile.Reader(shp=io.BytesIO(written[f'{name}.shp']), dbf=io.BytesIO(written[f'{name}.dbf'])) as r:
        record = r.shape(0)
    n = len(record.points)
    z, m = (list(getattr(record, x, [None] * n)) for x in 'zm')
    ends = [*record.parts[1:], n]
    return record.shapeTypeName, [set(zip(z[i:j], m[i:j])) for i, j in zip(record.parts, ends)]


def _curved(**zm):
    """A circle, an ellipse, a full ring and a full ring that does not start at 0 degrees"""
    center = Coordinate(2., 2., **zm)
    return [
        GeoCircle(center, 5000.), GeoEllipse(center, 5000., 3000., 45.),
        GeoRing(center, 3000., 5000.), GeoRing(center, 3000., 5000., 90., 450.),
    ]


@pytest.mark.parametrize('kind', range(4), ids=['circle', 'ellipse', 'ring', 'ring from 90'])
def test_a_curved_shape_is_written_with_the_z_of_its_center(kind):
    parts = 2 if kind == 2 else 1  # a ring from 0 to 360 degrees has its inner circle as a part of its own
    assert _values_written(_curved(z=5.)[kind]) == ('POLYGONZ', [{(5., None)}] * parts)
    # The center's M is not written
    assert _values_written(_curved(z=5., m=7.)[kind]) == ('POLYGONZ', [{(5., None)}] * parts)
    assert _values_written(_curved(m=7.)[kind]) == ('POLYGON', [{(None, None)}] * parts)

    # Only the file has the center's Z: the outline is as it was
    shape = _curved(z=5.)[kind]
    assert {c.z for ring in shape.linear_rings() for c in ring} == {None}
    assert not shape.to_shapely().has_z


def test_a_wedge_is_written_without_z():
    wedge = GeoRing(Coordinate(2., 2., z=5.), 3000., 5000., 0., 90.)
    assert _values_written(wedge) == ('POLYGON', [{(None, None)}])


def test_a_subclass_that_says_it_has_z_but_whose_center_has_none_is_written_with_0():
    class Tall(GeoCircle):
        has_z = True

    assert _values_written(Tall(Coordinate(2., 2.), 5000.)) == ('POLYGONZ', [{(0., None)}])


@pytest.mark.parametrize('kind', range(4), ids=['circle', 'ellipse', 'ring', 'ring from 90'])
def test_a_hole_of_a_curved_shape_keeps_its_own_z_and_m(kind):
    def hole(**zm):
        ring = [(2.03, 2.), (2.031, 2.), (2.031, 2.001), (2.03, 2.001), (2.03, 2.)]
        return GeoPolygon([Coordinate(*xy, **zm) for xy in ring])

    holes = [hole(z=9.), hole(m=7.), hole(z=9., m=7.), hole(), GeoCircle(Coordinate(2.03, 2., z=8.), 50.)]
    shape = _curved(z=5.)[kind]._copy_with(holes=holes)
    own = [{(5., None)}] * (2 if kind == 2 else 1)
    assert _values_written(shape) == (
        'POLYGONZ', [*own, {(9., None)}, {(0., 7.)}, {(9., 7.)}, {(0., None)}, {(8., None)}]
    )


@pytest.mark.parametrize('outline, hole, record, written', [
    ({'z': 5.}, {'m': 7.}, 'POLYGONZ', (0., 7.)),
    ({'z': 5.}, {'z': 6., 'm': 7.}, 'POLYGONZ', (6., 7.)),
    ({'z': 5.}, {}, 'POLYGONZ', (0., None)),
    ({'z': 5., 'm': 3.}, {'m': 7.}, 'POLYGONZ', (0., 7.)),
    ({'m': 3.}, {'z': 6.}, 'POLYGONM', (None, None)),
    ({'m': 3.}, {'z': 6., 'm': 7.}, 'POLYGONM', (None, 7.)),
    ({'m': 3.}, {}, 'POLYGONM', (None, None)),
    ({}, {'z': 6., 'm': 7.}, 'POLYGON', (None, None)),
], ids=str)
def test_a_holes_z_is_written_as_z_and_its_m_as_m(outline, hole, record, written):
    polygon = GeoPolygon(_square(0., **outline), holes=[_hole(0., **hole)])
    own = {(outline.get('z'), outline.get('m'))}
    assert _values_written(polygon) == (record, [own, {written}])

    # In a multipolygon the record is that of all its parts
    plain = GeoPolygon(_square(10., **outline))
    assert _values_written(MultiGeoPolygon([plain, polygon])) == (record, [own, own, {written}])


def test_z_and_m_on_some_vertices_or_parts_of_a_polygon_only():
    def mixed(x0):
        ring = [(x0, 0., 5., None), (x0 + 4., 0., None, 7.), (x0 + 4., 4., None, None)]
        return GeoPolygon([Coordinate(*x) for x in [*ring, ring[0]]])

    values = {(5., None), (0., 7.), (0., None)}
    assert _values_written(mixed(0.)) == ('POLYGONZ', [values])
    parts = [GeoPolygon(_square(0., z=5.)), GeoPolygon(_square(10., m=7.)), *_curved(z=6.)[:1], mixed(20.)]
    assert _values_written(MultiGeoPolygon(parts)) == ('POLYGONZ', [{(5., None)}, {(0., 7.)}, {(6., None)}, values])

    box = GeoBox(Coordinate(0., 4., z=5.), Coordinate(4., 0., m=7.))
    assert _values_written(box) == ('POLYGONZ', [{(5., None), (0., 7.)}])


@pytest.mark.parametrize('crs', [None, 'EPSG:3857'])
def test_heights_in_another_crs_read_back(crs, tmp_path):
    shapes = [_curved(z=5.)[2], GeoPolygon(_square(0., z=5.), holes=[_hole(0., m=7.)])]
    with ZipFile(tmp_path / 'a.zip', 'w') as z:
        FeatureCollection(shapes).to_shapefile(z, **({} if crs is None else {'crs': crs}))
    ring, polygon = FeatureCollection.from_shapefile(tmp_path / 'a.zip')
    assert {(c.z, c.m) for part in ring.linear_rings() for c in part} == {(5., None)}
    assert [{(c.z, c.m) for c in part} for part in polygon.linear_rings()] == [{(5., None)}, {(0., 7.)}]


def _point_collections():
    """All-point collections on the held form, in each holder"""
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    shapes = [
        GeoPoint(
            Coordinate(i * 10.5 - 30, i * 4.25 - 10),
            dt=None if i == 2 else TimeInterval(t0 + timedelta(hours=i), t0 + timedelta(hours=i + 1)),
            properties={'id': i, 'name': f'p{i}', 'speed': i * 1.5, **({'odd': True} if i % 2 else {})},
        )
        for i in range(6)
    ]
    out = {'light': _read('points'), 'pointz': _read('pointz'), 'pointzm': _read('pointzm'),
           'pointm': _read('pointm')}
    try:
        out['polars'] = FeatureCollection(shapes).as_frame('polars')
    except ImportError:  # pragma: no cover
        pass
    try:
        out['pandas'] = FeatureCollection(shapes).as_frame('pandas')
    except ImportError:  # pragma: no cover
        pass
    return out


@pytest.mark.parametrize('holder', ['light', 'pointz', 'pointzm', 'pointm', 'polars', 'pandas'])
@pytest.mark.parametrize('kwargs', [{}, {'include_properties': ['name', 'datetime_start']}, {'crs': 'EPSG:32633'}])
def test_points_are_written_from_the_stores_as_from_their_shapes(holder, kwargs):
    fc = _point_collections()[holder]
    assert isinstance(fc._shapes, LazyPoints)
    from_stores = _written(fc, **kwargs)
    assert fc._shapes.created().sum() == 0
    from_shapes = _written(FeatureCollection(list(fc)), **kwargs)
    _same_files(from_stores, from_shapes)


def test_a_point_already_built_and_changed_in_place_is_written_as_it_is(logged):
    fc = _read('points')
    shape = fc[3]
    shape.set_property('name', 'changed', inplace=True)
    written = _written(fc)
    assert shapefile.Reader(dbf=io.BytesIO(written['points_xy.dbf'])).record(3)['name'] == 'changed'
    _same_files(written, _written(FeatureCollection(list(fc))))


def test_a_point_built_with_another_coordinate_is_written_shape_by_shape():
    fc = _read('points')
    fc._shapes._source.shapes[0] = GeoPoint(Coordinate(1., 2.), properties={'name': 'other'})
    written = _written(fc)
    reader = shapefile.Reader(shp=io.BytesIO(written['points_xy.shp']), dbf=io.BytesIO(written['points_xy.dbf']))
    assert list(reader.shape(0).points[0]) == [1., 2.]


def test_an_empty_collection_on_the_held_form():
    fc = _read('points').filter_by_intersection(GeoPolygon([
        Coordinate(0., 0.), Coordinate(0.0001, 0.), Coordinate(0.0001, 0.0001), Coordinate(0., 0.),
    ]))
    assert len(fc) == 0 and isinstance(fc._shapes, LazyPoints)
    assert _written(fc) == {}


@pytest.mark.parametrize('fc', [
    pytest.param(lambda: _read('prj_gs_wgs84'), id='points from the stores'),
    pytest.param(lambda: _read('polygons'), id='polygons shape by shape'),
    pytest.param(lambda: FeatureCollection([
        GeoLineString([Coordinate(14., 45.), Coordinate(15., 46.)], properties={'n': 1}),
        GeoPolygon([Coordinate(14., 45.), Coordinate(15., 45.), Coordinate(15., 46.), Coordinate(14., 45.)]),
    ]), id='lines and polygons'),
])
def test_written_in_another_crs_reads_back_equal(fc, tmp_path):
    fc = fc()
    written = _written(fc, crs='EPSG:32633')
    prjs = [x for x in written if x.endswith('.prj')]
    assert prjs
    for prj in prjs:
        text = written[prj].decode()
        assert text == pyproj.CRS.from_epsg(32633).to_wkt('WKT1_ESRI')
        assert pyproj.CRS.from_wkt(text).to_epsg() == 32633
    buffer = io.BytesIO()
    with ZipFile(buffer, 'w') as z:
        for name, data in written.items():
            z.writestr(name, data)
    path = tmp_path / 'utm_written.zip'
    path.write_bytes(buffer.getvalue())
    try:
        back = FeatureCollection.from_shapefile(path)
    finally:
        path.unlink()

    def coordinates(collection):
        return np.array([
            c.to_float()[:2] for shape in collection
            for c in (shape.linear_rings()[0] if isinstance(shape, GeoPolygon) else
                      shape.vertices if isinstance(shape, GeoLineString) else
                      [shape.coordinate] if isinstance(shape, GeoPoint) else [])
        ])

    # Each layer is read back in turn, so compare layer by layer (sorted)
    got, expected = coordinates(back), coordinates(fc)
    assert got.shape == expected.shape
    np.testing.assert_allclose(np.sort(got, axis=0), np.sort(expected, axis=0), rtol=0, atol=1e-9)


def test_to_shapefile_crs_against_pyproj():
    fc = _read('prj_gs_wgs84')
    written = _written(fc, crs='EPSG:3857')
    reader = shapefile.Reader(shp=io.BytesIO(written['points_xy.shp']), dbf=io.BytesIO(written['points_xy.dbf']))
    xy = np.array([s.points[0] for s in reader.shapes()])
    xs, ys = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True).transform(LONS, LATS)
    np.testing.assert_allclose(xy[:, 0], xs, rtol=0, atol=1e-6)
    np.testing.assert_allclose(xy[:, 1], ys, rtol=0, atol=1e-6)
    # The same written shape by shape (through a projecting writer)
    _same_files(written, _written(FeatureCollection(list(fc)), crs='EPSG:3857'))


def test_to_shapefile_crs_wgs84_is_the_default():
    fc = _read('mixed')
    assert _written(fc, crs='EPSG:4326') == _written(fc) == _written(fc, crs='OGC:CRS84')


def test_to_shapefile_crs_without_a_prj(monkeypatch):
    crs = pyproj.CRS.from_epsg(32633)
    monkeypatch.setattr(pyproj.CRS, 'to_wkt', lambda self, *args, **kwargs: None)
    with pytest.raises(ValueError, match=r'cannot be written as a \.prj'):
        _written(_read('points'), crs=crs)


def test_multipoints_and_m_written_in_another_crs():
    from geostructures import MultiGeoPoint
    fc = FeatureCollection([
        MultiGeoPoint([GeoPoint(Coordinate(14., 45., m=1.)), GeoPoint(Coordinate(15., 46., m=2.))]),
        GeoPoint(Coordinate(14., 45., 3., 4.)),
    ])
    written = _written(fc, crs='EPSG:32633')
    reader = shapefile.Reader(
        shp=io.BytesIO(written['multipoints_xym.shp']), dbf=io.BytesIO(written['multipoints_xym.dbf'])
    )
    shape = reader.shape(0)
    xs, ys = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:32633', always_xy=True).transform([14., 15.], [45., 46.])
    np.testing.assert_allclose(np.array(shape.points), np.column_stack([xs, ys]), atol=1e-6)
    assert list(shape.m) == [1., 2.]


# Floats that keep their decimals (and sign, and type) through a write and a read
CONFLICTING = 'Conflicting data types found in properties; your shapefile may not be written correctly.'
FLOATS = [1.5, 0.1, 1e-7, -2.75, 2.0, 0.0, -0.0, 123456789.123456789, 1e15 + 0.5, 1e47, -1e47, 1e-30, -3.3e-12]


def _collections(holder, columns):
    """A collection of one point (or line) per row of columns, in each holder"""
    n = len(next(iter(columns.values())))
    rows = [{k: v[i] for k, v in columns.items()} for i in range(n)]
    if holder == 'lines':
        return FeatureCollection([
            GeoLineString([Coordinate(1., i * 0.5), Coordinate(2., i * 0.5)], properties=row)
            for i, row in enumerate(rows)
        ])
    fc = FeatureCollection([GeoPoint(Coordinate(1., i * 0.5), properties=row) for i, row in enumerate(rows)])
    if holder in ('polars', 'pandas'):
        pytest.importorskip(holder)
        fc = fc.as_frame(holder)
        assert isinstance(fc._shapes, LazyPoints)
    return fc


def _read_back(fc, tmp_path, **kwargs):
    """Every shape's properties, written by to_shapefile and read by from_shapefile"""
    path = tmp_path / 'written.zip'
    with ZipFile(path, 'w') as z:
        fc.to_shapefile(z, **kwargs)
    if isinstance(fc._shapes, LazyPoints):
        assert fc._shapes.created().sum() == 0  # written from the stores
    back = FeatureCollection.from_shapefile(path)
    return [x.properties for x in back]


@pytest.mark.parametrize('holder', ['points', 'lines', 'polars', 'pandas'])
def test_float_properties_keep_their_decimals(holder, tmp_path, logged):
    rng = np.random.default_rng(0)
    floats = FLOATS + (10.0 ** rng.uniform(-30, 47.9, 200) * rng.choice([-1, 1], 200)).tolist()
    back = _read_back(_collections(holder, {'f': floats}), tmp_path)
    assert [x['f'] for x in back] == floats
    assert all(type(x['f']) is float for x in back)
    assert [str(x['f']) for x in back[5:7]] == ['0.0', '-0.0']  # the sign of zero too
    assert CONFLICTING not in logged()


def test_float_fields_hold_47_decimals():
    written = _written(_collections('points', {'f': [1.5], 'i': [1]}))
    fields = shapefile.Reader(dbf=io.BytesIO(written['points_xy.dbf'])).fields[1:]
    assert sorted(fields) == [['ID', 'N', 50, 0], ['f', 'N', 50, 47], ['i', 'N', 50, 0]]


@pytest.mark.parametrize('holder', ['points', 'lines', 'polars'])
@pytest.mark.parametrize('value', [1e50, -1e50, 1.7976931348623157e308])
def test_a_float_too_wide_for_its_field_raises(holder, value, tmp_path):
    fc = _collections(holder, {'f': [1.5, value]})
    with pytest.raises(ValueError, match=re.escape(f"Property 'f' has the value {value!r}, which is too large")):
        _read_back(fc, tmp_path)


@pytest.mark.parametrize('value', [9.99e49, -9.99e48, -1e49, float('inf'), float('-inf')])
def test_the_widest_floats_and_infinity_are_written(value, tmp_path):
    assert [x['f'] for x in _read_back(_collections('points', {'f': [value]}), tmp_path)] == [value]


@pytest.mark.parametrize('holder', ['points', 'polars'])
def test_ints_and_floats_in_one_column_are_written_as_floats(holder, tmp_path, logged):
    back = _read_back(_collections(holder, {'f': [1, 2.5, -3]}), tmp_path)
    assert [x['f'] for x in back] == [1., 2.5, -3.]
    assert CONFLICTING not in logged()


@pytest.mark.parametrize('values', [
    [7, -12, 0, 2 ** 40],
    ['a', 'bé', '', 'x' * 60],
    [True, False, True, False],
    [date(2024, 1, 2), date(1999, 12, 31), date(2000, 2, 29), date(1970, 1, 1)],
    [datetime(2024, 1, 2, 3, 4, 5), datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)] * 2,
], ids=['int', 'str', 'bool', 'date', 'datetime'])
@pytest.mark.parametrize('holder', ['points', 'lines', 'polars'])
def test_fields_other_than_floats_are_written_as_main(values, holder):
    """
    A field of ints, strings, bools or dates is declared and written byte for
    byte as main does (its code, through pyshp directly)
    """
    if holder == 'polars' and isinstance(values[0], datetime):
        pytest.skip('a polars column holds one zone')
    written = _written(_collections(holder, {'v': values}))
    name = [x for x in written if x.endswith('.dbf')][0]

    expected = io.BytesIO()
    w = shapefile.Writer(dbf=expected)
    w.field('v', 'L' if isinstance(values[0], bool) else 'N' if isinstance(values[0], int) else 'C')
    w.field('ID', 'N')
    for i, v in enumerate(values):
        w.record(v.isoformat() if isinstance(v, (date, datetime)) else v, i)
    w.close()
    got, want = bytearray(written[name]), bytearray(expected.getvalue())
    got[1:4] = want[1:4] = b'\0\0\0'  # the date written
    assert got == want


@pytest.mark.parametrize('holder', ['points', 'lines', 'polars', 'pandas'])
def test_nan_and_none_in_numbers_are_written_as_nulls(holder, tmp_path, logged):
    nan = float('nan')
    columns = {
        'f': [1.5, None, nan, -2.25],
        'f_nan': [nan, 0.5, nan, 1.],
        'i': [1, None, 3, nan],
        'i_none': [None, 2, None, 4],
    }
    if holder == 'pandas':  # pandas holds a column of ints and None as floats
        columns = {k: v for k, v in columns.items() if not k.startswith('i')}
    back = _read_back(_collections(holder, columns), tmp_path)
    expected = {
        'f': [1.5, None, None, -2.25],
        'f_nan': [None, 0.5, None, 1.],
        'i': [1, None, 3, None],
        'i_none': [None, 2, None, 4],
    }
    for k in columns:
        assert [x[k] for x in back] == expected[k], k
    assert CONFLICTING not in logged()


def test_a_column_of_nan_only_is_a_float_field_of_nulls(tmp_path):
    nan = float('nan')
    back = _read_back(_collections('points', {'f': [nan, nan], 's': ['a', 'b']}), tmp_path)
    assert [x['f'] for x in back] == [None, None]


def test_conflicting_types_still_warn(logged):
    _written(_collections('points', {'v': [True, 'a']}))
    assert CONFLICTING in logged()


def test_fields_are_written_in_the_order_their_names_first_appear():
    # The order came from a set of (name, type) pairs, so changed from one process to another
    shapes = [
        GeoPoint(Coordinate(1., 1.), properties={'zeta': 1, 'alpha': 'a'}),
        GeoPoint(Coordinate(2., 2.), properties={'mid': 2.5, 'alpha': 'b', 'beta': True}),
        GeoPoint(Coordinate(3., 3.), properties={'zeta': 3, 'omega': None}),
    ]
    for holder in ('points', 'polars'):
        fc = FeatureCollection(shapes)
        if holder == 'polars':
            pytest.importorskip('polars')
            fc = fc.as_frame('polars')
        for kwargs in ({}, {'include_properties': ['omega', 'mid', 'zeta']}):
            written = _written(fc, **kwargs)
            fields = shapefile.Reader(dbf=io.BytesIO(written['points_xy.dbf'])).fields[1:]
            expected = ['zeta', 'alpha', 'mid', 'beta', 'omega'] if not kwargs else ['zeta', 'mid', 'omega']
            assert [x[0] for x in fields] == [*expected, 'ID'], (holder, kwargs)


def test_the_field_order_is_the_same_in_every_process(tmp_path):
    script = tmp_path / 'fields.py'
    script.write_text(
        'import io, sys, zipfile\n'
        'import shapefile\n'
        'from geostructures import Coordinate, FeatureCollection, GeoPoint\n'
        "props = {f'f{i}': [i, str(i), i + 0.5, True][i % 4] for i in range(12)}\n"
        'buffer = io.BytesIO()\n'
        "with zipfile.ZipFile(buffer, 'w') as z:\n"
        '    FeatureCollection([GeoPoint(Coordinate(1., 1.), properties=props)]).to_shapefile(z)\n'
        "with zipfile.ZipFile(buffer) as z:\n"
        "    dbf = z.read('points_xy.dbf')\n"
        "print([x[:2] for x in shapefile.Reader(dbf=io.BytesIO(dbf)).fields[1:]])\n"
    )
    outputs = set()
    for seed in ('0', '1', '2', '3'):
        run = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, check=True,
            env={**os.environ, 'PYTHONHASHSEED': seed},
        )
        outputs.add(run.stdout)
    assert len(outputs) == 1
    assert outputs.pop().startswith("[['f0', 'N'], ['f1', 'C'], ['f2', 'N'], ['f3', 'L'], ['f4', 'N']")


def test_a_field_of_values_of_mixed_types_is_text(tmp_path, logged):
    # Its type came from whichever pair a set gave last: an int field could not hold the text
    back = _read_back(_collections('points', {'v': [1, 'a', None, 2.5]}), tmp_path)
    assert [x['v'] for x in back] == ['1', 'a', '', '2.5']  # a text field reads None back as ''
    assert CONFLICTING in logged()


# ---------------------------------------------------------------- as_frame and the rest


@pytest.mark.parametrize('tool', ['light', 'polars', 'pandas'])
def test_as_frame_on_an_all_point_archive(tool):
    pytest.importorskip(tool) if tool != 'light' else None
    fc = _read('points', as_frame=tool)
    light = _read('points')
    # The same as as_frame on the light table (pandas holds a missing float as NaN)
    expected = EXPECTED['points']['shapes'] if tool == 'light' else [_serialise(x) for x in light.as_frame(tool)]
    assert [_serialise(x) for x in fc] == expected
    if tool == 'polars':
        import polars as pl
        kept = fc.pipe(lambda d: d.filter(pl.col('count') > 10))
        assert [x.properties['count'] for x in kept] == [
            x.properties['count'] for x in light if (x.properties['count'] or 0) > 10
        ]
    elif tool == 'pandas':
        kept = fc.pipe(lambda d: d.query('count > 10'))
        assert len(kept) == len([x for x in light if (x.properties['count'] or 0) > 10])
    else:
        with pytest.raises(AttributeError, match='as_frame'):
            fc.query('count > 10')


@pytest.mark.parametrize('tool', ['polars', 'pandas'])
def test_as_frame_on_an_archive_of_other_shapes(tool):
    pytest.importorskip(tool)
    held, light = _read('mixed', as_frame=tool), _read('mixed')
    assert held._shapes._source.properties.frame_calls.tool.lower() == tool
    assert list(held) == list(light) and held.bounds == light.bounds


def test_as_frame_names_are_checked_before_reading():
    with pytest.raises(ValueError, match="as_frame takes 'light', 'polars' or 'pandas'"):
        FeatureCollection.from_shapefile(FILES / 'missing.zip', as_frame='arrow')


def test_a_track_from_an_all_point_archive(tmp_path):
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    shapes = [GeoPoint(Coordinate(i, i), dt=t0 + timedelta(hours=(5 * i) % 7)) for i in range(7)]
    written = _written(FeatureCollection(shapes))
    path = tmp_path / 'track.zip'
    with ZipFile(path, 'w') as z:
        for name, data in written.items():
            z.writestr(name, data)
    try:
        track = Track.from_shapefile(path)
        assert isinstance(track, Track) and isinstance(track._shapes, LazyPoints)
        assert list(track) == list(Track(shapes))
        with pytest.raises(ValueError, match='All track geoshapes must have an associated time value'):
            Track.from_shapefile(FILES / 'points.zip')
    finally:
        path.unlink()


def test_no_written_file_shows_the_row_numbers():
    pytest.importorskip('polars')
    pytest.importorskip('pandas')
    from tests.test_tables_out import _states
    for state, fc in _states().items():
        written = _written(fc)
        for name, data in written.items():
            if name.endswith('.dbf'):
                reader = shapefile.Reader(dbf=io.BytesIO(data))
                text = str(reader.fields) + str(reader.records())
                if state == 'data column named __row':
                    assert '__gs' not in text and 'gs_row' not in text, state
                else:
                    assert '__row' not in text and '__gs' not in text, state


def test_shapefiles_with_neither_frame_tool(monkeypatch):
    for name in ('polars', 'pandas', 'geopandas', 'pyarrow'):
        monkeypatch.setitem(sys.modules, name, None)
    for name in ('points', 'polygons'):
        fc = _read(name, as_frame='light')
        assert [_serialise(x) for x in fc] == EXPECTED[name]['shapes']
        _written(fc)
    with pytest.raises(ImportError, match=r'geostructures\[polars\]'):
        _read('points', as_frame='polars')


# ---------------------------------------------------------------- KML


def _kml_text(content):
    """A KML file's bytes as the text fastkml's from_string takes (as parse_kml reads them)"""
    from geostructures.parsers import _XML_DECLARATION

    return _XML_DECLARATION.sub('', content.decode('utf-8').lstrip('\ufeff'), count=1)


def _kml_folders(name):
    from fastkml import KML

    def walk(obj):
        for feature in getattr(obj, 'features', []) or []:
            if type(feature).__name__ in ('Document', 'Folder'):
                yield feature
                yield from walk(feature)

    return list(walk(KML.from_string(_kml_text((FILES.parent / name).read_bytes()))))


@pytest.mark.parametrize('name', sorted(KML_EXPECTED))
def test_kml_shapes_and_warnings_as_main(name, logged, caplog):
    pytest.importorskip('fastkml')
    for folder, expected in zip(_kml_folders(name), KML_EXPECTED[name], strict=True):
        _WARNINGS.clear()
        caplog.clear()
        fc = FeatureCollection.from_fastkml_folder(folder)
        assert isinstance(fc._shapes, list)
        assert [_serialise(x) for x in fc] == expected['shapes']
        assert logged() == expected['logged']


@pytest.mark.parametrize('tool', ['light', 'polars', 'pandas'])
def test_kml_as_frame(tool):
    pytest.importorskip('fastkml')
    pl = pytest.importorskip('polars')
    if tool != 'light':
        pytest.importorskip(tool)
    folder = _kml_folders('test_kml.kml')[0]
    light = FeatureCollection.from_fastkml_folder(folder)
    table = light.to_polars(geometry_as='wkt')
    assert isinstance(table, pl.DataFrame) and len(table) == len(light)
    assert table.equals(FeatureCollection(list(light)).to_polars(geometry_as='wkt'))
    if tool == 'light':
        assert FeatureCollection.from_fastkml_folder(folder, as_frame='light')._shapes == light._shapes
        return
    points = [x for x in light if isinstance(x, GeoPoint)]
    assert 0 < len(points) < len(light)
    assert list(FeatureCollection.from_fastkml_folder(folder, as_frame=tool)) == list(light)
    point_folder = _kml_folders('test_kml.kml')[1]
    held = FeatureCollection.from_fastkml_folder(point_folder, as_frame=tool)
    assert [_serialise(x) for x in held] == KML_EXPECTED['test_kml.kml'][1]['shapes']
    assert {'longitude', 'latitude', 'z'} <= set(held.to_polars().columns)
    assert len(held.as_frame('light')) == 3

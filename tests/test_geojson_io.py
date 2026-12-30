"""
Phase 3.4: GeoJSON onto the three parts (STEP-3.md sections 4.2, 4.3, 4.7, 4.8 and 10)

The expected outputs in tests/test_files/geojson/expected were made on
origin/main by make_fixtures.py in that folder.
"""
# pylint: disable=protected-access
import copy
from datetime import datetime, timezone
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from geostructures import (
    Coordinate, FeatureCollection, GeoLineString, GeoPoint, GeoPolygon, MultiGeoLineString, MultiGeoPoint,
    MultiGeoPolygon, Track, _geojson_io,
)
from geostructures._base import BaseShape
from geostructures._light_table import LightTable
from geostructures._shapely_io import LazyPoints
from geostructures.time import TimeInterval, _TimeColumns
from geostructures.utils import logging as gs_logging

FILES = Path(__file__).parent / 'test_files' / 'geojson'
sys.path.insert(0, str(FILES))
from make_fixtures import CASES, WRITES, shape_record  # noqa: E402  pylint: disable=wrong-import-position

CLASSES = {'FeatureCollection': FeatureCollection, 'Track': Track}
NAIVE = 'Datetime does not contain timezone information; Zulu/UTC time assumed. (this warning will not repeat)'


def _expected(case):
    return json.loads((FILES / 'expected' / f'{case}.json').read_text())


def _file(name):
    return json.loads((FILES / name).read_text())


def _read(case, **extra):
    name, cls, kwargs = CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return CLASSES[cls].from_geojson(_file(name), **kwargs, **extra)


def _point(lon, lat, props=None, z=None):
    coords = [lon, lat] if z is None else [lon, lat, z]
    return {'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': coords},
            'properties': {} if props is None else props}


def _collection(*features, **extra):
    return {'type': 'FeatureCollection', 'features': list(features), **extra}


@pytest.fixture
def built(monkeypatch):
    """Counts the shapes built (every shape's constructor runs BaseShape.__init__)"""
    count = [0]
    original = BaseShape.__init__

    def _counting(self, *args, **kwargs):
        count[0] += 1
        original(self, *args, **kwargs)

    monkeypatch.setattr(BaseShape, '__init__', _counting)
    return count


SHAPE_BY_SHAPE = ['points_mixed_z', 'points_z_null', 'points_z_null_some', 'mixed', 'polygons']
ALL_POINTS = [x for x in CASES if x.startswith('points_') and x not in SHAPE_BY_SHAPE] + ['properties_null']


# ---------------------------------------------------------------- the same shapes as main


@pytest.mark.parametrize('case', list(CASES))
def test_the_same_shapes_as_main(case):
    expected = _expected(case)
    fc = _read(case)
    assert type(fc).__name__ == expected['collection']
    assert isinstance(fc._shapes, LazyPoints) == (case in ALL_POINTS)
    assert [shape_record(x) for x in fc] == expected['shapes']


@pytest.mark.parametrize('case', ALL_POINTS)
def test_each_shape_on_its_own_equals_main(case):
    """Asked for one at a time, out of order, each shape is main's (types included)"""
    expected = _expected(case)['shapes']
    fc = _read(case)
    for i in reversed(range(len(fc))):
        assert shape_record(fc[i]) == expected[i]


def test_the_shape_class_and_values_by_type():
    fc = _read('points_iso')
    shape = fc[0]
    assert type(shape) is GeoPoint and type(shape.coordinate) is Coordinate
    assert type(shape.dt) is TimeInterval
    assert [type(x) for x in fc[3].properties.values()] == [str, int, type(fc[3].dt.start), type(fc[3].dt.end)]


@pytest.mark.parametrize('case', ALL_POINTS)
def test_an_all_point_read_builds_no_shape(case, built):
    fc = _read(case)
    assert built[0] == 0
    assert isinstance(fc._shapes, LazyPoints) and isinstance(fc._shapes._source.properties, LightTable)
    assert fc._shapes._source.shapes == {}
    fc[1]
    assert built[0] == 1


@pytest.mark.parametrize('case', SHAPE_BY_SHAPE)
def test_any_other_file_is_read_shape_by_shape(case, built):
    fc = _read(case)
    assert isinstance(fc._shapes, list)
    assert built[0] >= len(fc)


@pytest.mark.parametrize('case', ['points_z_null', 'points_z_null_some'])
def test_a_null_z_reads_shape_by_shape_as_main(case):
    """Main's Coordinate reads a null Z as none, so the points are not all 3D"""
    fc = _read(case)
    assert isinstance(fc._shapes, list)
    assert fc[1].coordinate.z is None
    out = json.dumps(fc.to_geojson(), sort_keys=True, allow_nan=False)
    assert out == _expected(case)['to_geojson']['plain']


def test_a_point_with_m_values_reads_as_main():
    """A fourth value is dropped, as main's Coordinate(**zip(...)) drops it"""
    fc = FeatureCollection.from_geojson(_collection(_point(1.0, 2.0, z=3.0)))
    gj = _collection({**_point(1.0, 2.0), 'geometry': {'type': 'Point', 'coordinates': [1.0, 2.0, 3.0, 4.0]}})
    assert FeatureCollection.from_geojson(gj)[0].coordinate == fc[0].coordinate == Coordinate(1.0, 2.0, 3.0)


def test_a_feature_that_is_not_a_plain_point_feature_reads_shape_by_shape(built):
    """A bare geometry, a feature without 'type', or non-dict properties: read as main reads them"""
    bare = {'type': 'Point', 'coordinates': [1.0, 2.0]}
    untyped = {'geometry': {'type': 'Point', 'coordinates': [3.0, 4.0]}, 'properties': {'a': 1}}
    fc = FeatureCollection.from_geojson(_collection(_point(0.0, 0.0), bare, untyped))
    assert isinstance(fc._shapes, list)
    assert [x.coordinate for x in fc] == [Coordinate(0.0, 0.0), Coordinate(1.0, 2.0), Coordinate(3.0, 4.0)]
    with pytest.raises(TypeError):
        FeatureCollection.from_geojson(_collection(_point(0.0, 0.0), {**_point(1.0, 1.0), 'properties': [1]}))
    with pytest.raises(TypeError, match='latitude'):
        FeatureCollection.from_geojson(
            _collection({**_point(0.0, 0.0), 'geometry': {'type': 'Point', 'coordinates': [1.0]}})
        )
    with pytest.raises(TypeError):
        FeatureCollection.from_geojson(
            _collection({**_point(0.0, 0.0), 'geometry': {'type': 'Point', 'coordinates': 7}})
        )


def test_an_empty_file():
    for gj in (_collection(), {'type': 'FeatureCollection'}):
        fc = FeatureCollection.from_geojson(gj)
        assert len(fc) == 0 and isinstance(fc._shapes, list)


def test_a_track_is_ordered_and_needs_times():
    fc = _read('points_iso_track')
    assert type(fc) is Track and isinstance(fc._shapes, LazyPoints)
    assert [x.properties['n'] for x in fc] == [2, 4, 3, 1]
    with pytest.raises(ValueError, match='must have an associated time'):
        Track.from_geojson(_collection(_point(1.0, 2.0)))


def test_the_keyword_order_and_defaults():
    import inspect
    params = list(inspect.signature(FeatureCollection.from_geojson).parameters)
    assert params == [
        'gjson', 'time_start_property', 'time_end_property', 'time_format', 'as_frame', 'crs'
    ]
    assert inspect.signature(FeatureCollection.from_geojson).parameters['as_frame'].default == 'light'
    assert inspect.signature(FeatureCollection.to_geojson).parameters.keys() == {'self', 'properties', 'kwargs'}


# ---------------------------------------------------------------- times


def test_each_distinct_time_is_parsed_once(monkeypatch):
    seen = []
    original = _geojson_io._parse_time

    def _counting(value, time_format):
        seen.append(value)
        return original(value, time_format)

    monkeypatch.setattr(_geojson_io, '_parse_time', _counting)
    t = '2024-01-01T00:00:00Z'
    features = [_point(float(i), 0.0, {'datetime_start': t if i % 2 else '2024-01-02T00:00:00Z'}) for i in range(10)]
    fc = FeatureCollection.from_geojson(_collection(*features))
    assert sorted(x for x in seen if x) == ['2024-01-01T00:00:00Z', '2024-01-02T00:00:00Z']
    assert fc[1].dt.start.isoformat() == '2024-01-01T00:00:00+00:00'


def test_the_naive_time_warning_is_given_as_main_gives_it(monkeypatch, caplog):
    def _read_fresh(*features):
        monkeypatch.setattr(gs_logging, '_WARNINGS', set())
        caplog.clear()
        FeatureCollection.from_geojson(_collection(*features))
        return [x.message for x in caplog.records]

    naive, aware = '2024-01-01T00:00:00', '2024-01-01T06:00:00Z'
    assert _read_fresh(_point(1.0, 1.0, {'datetime_start': naive})) == [NAIVE]
    assert _read_fresh(_point(1.0, 1.0, {'datetime_end': naive})) == [NAIVE]
    # Main builds TimeInterval(start, end) from both, which says nothing
    assert _read_fresh(_point(1.0, 1.0, {'datetime_start': naive, 'datetime_end': naive})) == []
    assert _read_fresh(_point(1.0, 1.0, {'datetime_start': naive, 'datetime_end': aware})) == []
    assert _read_fresh(_point(1.0, 1.0, {'datetime_start': aware})) == []


def test_one_property_for_start_and_end():
    """Main reads it once, as the start (then finds no end)"""
    gj = _collection(_point(1.0, 1.0, {'t': '2024-01-01T00:00:00Z', 'a': 1}))
    fc = FeatureCollection.from_geojson(gj, time_start_property='t', time_end_property='t')
    assert fc[0].dt == TimeInterval(*[fc[0].dt.start] * 2)
    assert fc[0].properties == {'a': 1, 'datetime_start': fc[0].dt.start, 'datetime_end': fc[0].dt.start}


def test_start_and_end_zones_that_are_equal_but_not_the_same_object():
    """timezone.utc and timezone(timedelta(0)) compare equal: each row keeps its own"""
    gj = _collection(
        _point(1.0, 1.0, {'datetime_start': '2024-01-01T00:00:00+05:30'}),
        _point(1.0, 1.0, {'datetime_start': '2024-01-01T00:00:00Z', 'datetime_end': '2024-01-01T08:00:00+05:30'}),
        _point(1.0, 1.0, {'datetime_end': '2024-01-01T01:00:00+00:00'}),
    )
    fc = FeatureCollection.from_geojson(gj)
    assert [x.dt.start.isoformat() for x in fc] == [
        '2024-01-01T00:00:00+05:30', '2024-01-01T00:00:00+00:00', '2024-01-01T01:00:00+00:00'
    ]
    assert fc[1].dt.end.isoformat() == '2024-01-01T08:00:00+05:30'


# ---------------------------------------------------------------- errors at read time


_BASE = _point(1.0, 2.0, {'datetime_start': '2024-01-01T00:00:00Z'})

BAD = {
    'an unsupported type': ({'geometry': {'type': 'Test'}}, ValueError, 'Failed to parse geojson'),
    'a geometry type main does not read': ({'geometry': {'type': 'point', 'coordinates': [1, 2]}},
                                           ValueError, 'expected Point'),
    'coordinates missing': ({'geometry': {'type': 'Point'}}, ValueError, 'Feature 1 has no coordinates'),
    'coordinates null': ({'geometry': {'type': 'Point', 'coordinates': None}},
                         ValueError, 'Feature 1 has no coordinates'),
    'polygon coordinates missing': ({'geometry': {'type': 'Polygon'}}, ValueError, 'Feature 1 has no coordinates'),
    'coordinates not numbers': ({'geometry': {'type': 'Point', 'coordinates': ['a', 'b']}},
                                ValueError, r"could not convert string to float: 'a' \(feature 1\)$"),
    'a coordinate null': ({'geometry': {'type': 'Point', 'coordinates': [None, 2.0]}},
                          TypeError, r'float.*\(feature 1\)$'),
    'coordinates NaN': ({'geometry': {'type': 'Point', 'coordinates': [float('nan'), 2.0]}},
                        ValueError, 'Feature 1 has a longitude or latitude that is NaN or infinite'),
    'coordinates infinite': ({'geometry': {'type': 'Point', 'coordinates': [1.0, float('-inf')]}},
                             ValueError, 'NaN or infinite'),
    'coordinates "nan"': ({'geometry': {'type': 'Point', 'coordinates': ['nan', 2.0]}},
                          ValueError, 'NaN or infinite'),
    'Z coordinates NaN': ({'geometry': {'type': 'Point', 'coordinates': [1.0, float('nan'), 3.0]}},
                          ValueError, 'NaN or infinite'),
    'polygon coordinates NaN': ({'geometry': {'type': 'Polygon', 'coordinates': [
        [[0, 0], [1, float('nan')], [1, 1], [0, 0]]]}}, ValueError, 'Feature 1 has a longitude'),
    'a time that will not parse': ({'properties': {'datetime_start': 'yesterday'}},
                                   ValueError, r"Invalid isoformat string: 'yesterday' \(feature 1\)$"),
    'a time that is not text': ({'properties': {'datetime_start': 5}}, AttributeError, r'endswith.*\(feature 1\)$'),
    'a time out of range': ({'properties': {'datetime_start': '2024-13-01T00:00:00Z'}},
                            ValueError, r'month must be in 1\.\.12.*\(feature 1\)$'),
    'an end before its start': ({'properties': {'datetime_start': '2024-01-02T00:00:00Z',
                                                'datetime_end': '2024-01-01T00:00:00Z'}},
                                ValueError, r'end date 2024-01-01 00:00:00\+00:00 must not be less than start date '
                                            r'2024-01-02 00:00:00\+00:00 \(feature 1\)$'),
}


@pytest.mark.parametrize('case', list(BAD))
def test_a_bad_feature_raises_at_read_time(case, built):
    change, error, message = BAD[case]
    gj = _collection(copy.deepcopy(_BASE), {**copy.deepcopy(_BASE), **change})
    with pytest.raises(error, match=message):
        FeatureCollection.from_geojson(gj)
    if case.startswith('coordinates') and 'polygon' not in case:
        assert built[0] == 0


@pytest.mark.parametrize('feature,error', [
    (5, TypeError),
    ({'type': 'Feature', 'geometry': None, 'properties': {}}, AttributeError),
    ({'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': [[0, 0], ['a', 1]]}}, ValueError),
])
def test_what_main_refuses_shape_by_shape_it_still_refuses(feature, error):
    with pytest.raises(error):
        FeatureCollection.from_geojson(_collection(_point(1.0, 2.0), feature))


def test_a_bad_time_raises_with_a_time_format():
    gj = _collection(_point(1.0, 2.0, {'datetime_start': '2024-01-01T00:00:00'}))
    with pytest.raises(ValueError, match=r'unconverted data remains: T00:00:00 \(feature 0\)$'):
        FeatureCollection.from_geojson(gj, time_format='%Y-%m-%d')


def test_a_mixed_file_with_nan_coordinates_raises_rather_than_hanging():
    polygon = {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]]}, 'properties': {}}
    gj = _collection(polygon, _point(float('inf'), 1.0))
    with pytest.raises(ValueError, match='Feature 1 has a longitude or latitude'):
        FeatureCollection.from_geojson(gj)


def test_not_a_feature_collection_and_a_wrong_tool():
    with pytest.raises(ValueError, match='expected FeatureCollection'):
        FeatureCollection.from_geojson({'type': 'Feature'})
    with pytest.raises(ValueError, match="not 'arrow'"):
        FeatureCollection.from_geojson(_collection(_point(1.0, 1.0)), as_frame='arrow')


# ---------------------------------------------------------------- fixes the design note lists


@pytest.mark.parametrize('case', list(CASES))
def test_the_callers_dict_is_unchanged(case):
    name, cls, kwargs = CASES[case]
    gj = _file(name)
    before = copy.deepcopy(gj)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fc = CLASSES[cls].from_geojson(gj, **kwargs)
        list(fc)
        fc.to_geojson()
    assert gj == before


def test_the_callers_dict_is_unchanged_with_a_crs():
    pytest.importorskip('pyproj')
    for case in ('points_iso', 'mixed'):
        gj = _file(CASES[case][0])
        before = copy.deepcopy(gj)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            list(FeatureCollection.from_geojson(gj, crs='EPSG:3857'))
        assert gj == before


def test_null_properties_are_no_properties():
    for gj in (_file('properties_null.geojson'), _file('mixed.geojson')):
        gj['features'][0]['properties'] = None
        fc = FeatureCollection.from_geojson(gj)
        assert fc[0].properties == {k: v for k, v in fc[0].properties.items() if k.startswith('datetime_')}


SHAPE_GEOMETRIES = {
    GeoPoint: {'type': 'Point', 'coordinates': [1.0, 2.0]},
    GeoLineString: {'type': 'LineString', 'coordinates': [[0.0, 0.0], [1.0, 1.0]]},
    GeoPolygon: {'type': 'Polygon', 'coordinates': [
        [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]],
        [[1.0, 1.0], [1.0, 2.0], [2.0, 2.0], [2.0, 1.0], [1.0, 1.0]],
    ]},
    MultiGeoPoint: {'type': 'MultiPoint', 'coordinates': [[1.0, 2.0], [3.0, 4.0]]},
    MultiGeoLineString: {'type': 'MultiLineString', 'coordinates': [[[0.0, 0.0], [1.0, 1.0]]]},
    MultiGeoPolygon: {'type': 'MultiPolygon', 'coordinates': [
        [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]],
    ]},
}


@pytest.mark.parametrize('cls', list(SHAPE_GEOMETRIES), ids=lambda x: x.__name__)
def test_a_shapes_own_from_geojson_leaves_the_callers_dict_unchanged(cls):
    # It took the time keys out of the caller's properties
    feature = {'type': 'Feature', 'geometry': SHAPE_GEOMETRIES[cls], 'properties': {
        'datetime_start': '2020-01-01T00:00:00+00:00', 'datetime_end': '2020-01-02T00:00:00+00:00', 'a': 1,
    }}
    before = copy.deepcopy(feature)
    shape = cls.from_geojson(feature)
    assert feature == before
    assert shape.dt == TimeInterval(datetime(2020, 1, 1, tzinfo=timezone.utc), datetime(2020, 1, 2, tzinfo=timezone.utc))
    shape.properties['b'] = 2
    assert feature == before


@pytest.mark.parametrize('cls', list(SHAPE_GEOMETRIES), ids=lambda x: x.__name__)
def test_a_shapes_own_from_geojson_reads_null_properties_as_none(cls):
    # It raised AttributeError ('NoneType' object has no attribute 'pop')
    shape = cls.from_geojson({'type': 'Feature', 'geometry': SHAPE_GEOMETRIES[cls], 'properties': None})
    assert shape.dt is None
    assert shape == cls.from_geojson({'type': 'Feature', 'geometry': SHAPE_GEOMETRIES[cls], 'properties': {}})


def test_longitude_200_reads_as_minus_160():
    fc = FeatureCollection.from_geojson(_collection(_point(200.0, 10.0)))
    assert fc[0].coordinate == Coordinate(-160.0, 10.0)
    assert fc._shapes.points.longitudes.tolist() == [-160.0]


# ---------------------------------------------------------------- to_geojson


@pytest.mark.parametrize('case', list(CASES))
@pytest.mark.parametrize('write', list(WRITES))
def test_to_geojson_equals_mains(case, write):
    if case == 'points_wrap':
        pytest.skip('see test_to_geojson_for_a_longitude_of_180')
    args, kwargs = WRITES[write]
    fc = _read(case)
    assert json.dumps(fc.to_geojson(*args, **kwargs), sort_keys=True) == _expected(case)['to_geojson'][write]


@pytest.mark.parametrize('write', list(WRITES))
def test_to_geojson_for_a_longitude_of_180(write):
    """
    Coordinate gave the int -180 for a longitude of 180 (or one wrapping to
    it) when the fixtures were made, which json writes as -180; the store
    holds the float, -180.0, and so does Coordinate now. Every other value is
    as the fixtures have it.
    """
    args, kwargs = WRITES[write]
    out = json.dumps(_read('points_wrap').to_geojson(*args, **kwargs), sort_keys=True)
    expected = _expected('points_wrap')['to_geojson'][write]
    assert out != expected
    assert out == re.sub(r'-180(?=[,\]])', '-180.0', expected)
    built = FeatureCollection([GeoPoint(Coordinate(180., 1.)), GeoPoint(Coordinate(-540., 2.))])
    assert '"coordinates": [-180.0, 1.0]' in json.dumps(built.to_geojson(*args, **kwargs))
    assert '"coordinates": [-180.0, 2.0]' in json.dumps(built.to_geojson(*args, **kwargs))


@pytest.mark.parametrize('case', ALL_POINTS)
def test_to_geojson_builds_no_shape(case, built):
    fc = _read(case)
    for args, kwargs in WRITES.values():
        fc.to_geojson(*args, **kwargs)
    assert built[0] == 0 and fc._shapes._source.shapes == {}


def test_to_geojson_after_some_shapes_are_built():
    fc = _read('points_iso')
    shape = fc[2]
    extra = WRITES['properties'][1]['properties']
    out = fc.to_geojson(properties=extra)
    assert out['features'][2] == shape.to_geojson(properties=extra, id=2)
    assert json.dumps(out, sort_keys=True) == _expected('points_iso')['to_geojson']['properties']


def test_to_geojson_equals_the_shapes_own_dicts():
    """Not just the same text: the same dicts, tuples included (a point's bbox)"""
    fc = _read('points_z')
    shapes = list(_read('points_z'))
    for args, kwargs in WRITES.values():
        assert fc.to_geojson(*args, **kwargs) == FeatureCollection(shapes).to_geojson(*args, **kwargs)


def test_to_geojson_of_a_subset_and_of_more_rows_than_a_batch():
    features = [_point(float(i % 360 - 180) + 0.5, 1.0, {'i': i}) for i in range(25_000)]
    fc = FeatureCollection.from_geojson(_collection(*features))
    out = fc.to_geojson()
    assert len(out['features']) == 25_000
    assert out['features'][24_999]['properties'] == {'i': 24_999}
    assert out['features'][24_999]['id'] == 24_999
    part = fc[10:12]
    assert part.to_geojson() == FeatureCollection(list(part)).to_geojson()


# ---------------------------------------------------------------- every reader into to_geojson


def _every_reader():
    """Collections of points from each reader, and the shapes main's to_geojson writes"""
    from tests.test_tables_out import _states
    out = {case: _read(case) for case in ALL_POINTS}
    out.update(_states())
    return out


@pytest.mark.parametrize('write', list(WRITES))
def test_to_geojson_from_every_reader_equals_the_shapes(write):
    pytest.importorskip('polars')
    pytest.importorskip('pandas')
    args, kwargs = WRITES[write]
    for name, fc in _every_reader().items():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = json.dumps(fc.to_geojson(*args, **kwargs), sort_keys=True)
            # A list of the same shapes writes through each shape (main's code)
            expected = json.dumps(FeatureCollection(list(fc)).to_geojson(*args, **kwargs), sort_keys=True)
        assert out == expected, name
        if name != 'data column named __row':
            assert '__row' not in out and '__gs' not in out, name


def test_to_geojson_on_shapes_read_lazily_from_shapely():
    shapely = pytest.importorskip('shapely')
    fc = FeatureCollection.from_shapely(shapely.GeometryCollection([shapely.Point(1, 2), shapely.Point(3, 4)]))
    assert fc.to_geojson() == FeatureCollection(list(fc)).to_geojson()


# ---------------------------------------------------------------- crs


def _projected_file():
    """Points in Web Mercator (EPSG:3857), from WGS84 by pyproj itself"""
    pyproj = pytest.importorskip('pyproj')
    to_3857 = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True)
    lonlat = [(-73.5, 40.25), (10.0, 20.0), (179.0, -60.0)]
    features = []
    for i, (lon, lat) in enumerate(lonlat):
        x, y = to_3857.transform(lon, lat)
        features.append(_point(x, y, {'i': i}, z=float(i)))
    return _collection(*features), pyproj


def test_crs_projects_points_as_pyproj_does(built):
    gj, pyproj = _projected_file()
    fc = FeatureCollection.from_geojson(gj, crs='EPSG:3857')
    assert built[0] == 0
    back = pyproj.Transformer.from_crs('EPSG:3857', 'EPSG:4326', always_xy=True)
    for shape, feature in zip(fc, gj['features']):
        x, y, z = feature['geometry']['coordinates']
        lon, lat = back.transform(x, y)
        assert shape.coordinate == Coordinate(lon, lat, z)


def test_crs_projects_other_shapes_before_they_are_built():
    gj, pyproj = _projected_file()
    to_3857 = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True)
    ring = [to_3857.transform(*p) for p in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)]]
    polygon = {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [[list(p) for p in ring]]},
               'properties': {'name': 'square'}}
    bare = {'type': 'Point', 'coordinates': list(ring[1])}
    gj['features'] += [polygon, bare]
    fc = FeatureCollection.from_geojson(gj, crs='EPSG:3857')
    assert isinstance(fc._shapes, list)
    back = pyproj.Transformer.from_crs('EPSG:3857', 'EPSG:4326', always_xy=True)
    expected = GeoPolygon([Coordinate(*back.transform(*p)) for p in ring], properties={'name': 'square'})
    assert fc[3] == expected and fc[3].properties == {'name': 'square'}
    assert fc[4].coordinate == Coordinate(*back.transform(*ring[1]))
    assert fc[0].coordinate.z == 0.0


def test_a_files_own_crs_wins():
    gj, _ = _projected_file()
    by_keyword = FeatureCollection.from_geojson(copy.deepcopy(gj), crs='EPSG:3857')
    gj['crs'] = {'type': 'name', 'properties': {'name': 'urn:ogc:def:crs:EPSG::3857'}}
    by_member = FeatureCollection.from_geojson(copy.deepcopy(gj), crs='EPSG:32633')
    assert list(by_member) == list(by_keyword)
    assert FeatureCollection.from_geojson(copy.deepcopy(gj)) == by_keyword


@pytest.mark.parametrize('member', [
    {'type': 'name', 'properties': {'name': 'urn:ogc:def:crs:OGC:1.3:CRS84'}},
    {'type': 'name', 'properties': {'name': 'EPSG:4326'}},
    {'type': 'link', 'properties': {'href': 'http://example.com/crs/42'}},
    {'type': 'name', 'properties': None},
    None,
])
def test_no_crs_or_a_wgs84_member_needs_no_pyproj(member, monkeypatch):
    def _refuse(*_):
        raise AssertionError('pyproj was asked')

    monkeypatch.setattr(_geojson_io, 'is_wgs84', _refuse)
    monkeypatch.setattr(_geojson_io, 'project_xy', _refuse)
    gj = _collection(_point(1.0, 2.0))
    if member is not None:
        gj['crs'] = member
    assert FeatureCollection.from_geojson(gj)[0].coordinate == Coordinate(1.0, 2.0)
    gj['features'].append({'type': 'Feature', 'geometry': {'type': 'LineString', 'coordinates': [[0, 0], [1, 1]]}})
    assert FeatureCollection.from_geojson(gj)[0].coordinate == Coordinate(1.0, 2.0)


def test_a_wgs84_crs_by_another_name_projects_nothing():
    pyproj = pytest.importorskip('pyproj')
    gj = _collection(_point(1.25, 2.5))
    assert FeatureCollection.from_geojson(gj, crs='WGS 84')[0].coordinate == Coordinate(1.25, 2.5)
    assert FeatureCollection.from_geojson(gj, crs=pyproj.CRS('EPSG:4326'))[0].coordinate == Coordinate(1.25, 2.5)


# ---------------------------------------------------------------- as_frame


@pytest.mark.parametrize('tool', ['polars', 'pandas'])
@pytest.mark.parametrize('cls', [FeatureCollection, Track])
def test_as_frame_then_a_frame_call(tool, cls):
    pytest.importorskip(tool)
    gj = _file('points_track.geojson')
    fc = cls.from_geojson(gj, as_frame=tool)
    assert type(fc) is cls
    assert list(fc) == list(cls.from_geojson(gj))
    assert [x.properties for x in fc] == [x.properties for x in cls.from_geojson(gj)]
    if tool == 'polars':
        import polars as pl
        out = fc.pipe(lambda d: d.filter(pl.col('n') > 2))
    else:
        out = fc.pipe(lambda d: d.query('n > 2'))
    assert sorted(x.properties['n'] for x in out) == [3, 4]
    assert type(out) is cls


@pytest.mark.parametrize('tool', ['polars', 'pandas'])
def test_as_frame_on_another_file(tool):
    pytest.importorskip(tool)
    held = FeatureCollection.from_geojson(_file('mixed.geojson'), as_frame=tool)
    assert held._shapes._source.properties.frame_calls.tool.lower() == tool
    assert list(held) == list(FeatureCollection.from_geojson(_file('mixed.geojson')))


def test_as_frame_light_is_the_default():
    fc = FeatureCollection.from_geojson(_file('points_iso.geojson'), as_frame='light')
    assert isinstance(fc._shapes._source.properties, LightTable)
    with pytest.raises(AttributeError, match='as_frame'):
        fc.query('speed > 1')
    other = FeatureCollection.from_geojson(_file('polygons.geojson'), as_frame='light')
    assert isinstance(other._shapes, list)


@pytest.mark.parametrize('tool', ['polars', 'pandas'])
def test_as_frame_never_shows_the_row_numbers(tool):
    pytest.importorskip(tool)
    fc = FeatureCollection.from_geojson(_file('points_iso.geojson'), as_frame=tool)
    shown = ' '.join([str(fc.to_polars()), str(fc.to_pandas()), json.dumps(fc.to_geojson()), repr(fc)])
    if tool == 'polars':
        import polars as pl
        shown += str(fc.pipe(lambda d: d.filter(pl.col('name').is_not_null())).to_polars())
    else:
        shown += str(fc.pipe(lambda d: d.query('count > 0')).to_pandas())
    assert '__row' not in shown and '__gs' not in shown


def test_to_polars_of_an_all_point_read():
    pl = pytest.importorskip('polars')
    fc = _read('points_iso')
    out = fc.to_polars()
    assert out.columns[:3] == ['name', 'speed', 'count']
    assert out['longitude'].to_list()[:2] == [-73.5, -73.25]
    listed = FeatureCollection(list(_read('points_iso'))).to_polars()
    # The same columns and values as a list of the same shapes gives (Object columns compare by value)
    assert sorted(out.columns) == sorted(listed.columns)
    assert all(out[x].dtype == listed[x].dtype and out[x].to_list() == listed[x].to_list() for x in out.columns)
    assert isinstance(out, pl.DataFrame)


def test_with_neither_tool(monkeypatch):
    for name in ('polars', 'pandas', 'geopandas', 'pyarrow', 'pyproj', 'shapely'):
        monkeypatch.setitem(sys.modules, name, None)
    fc = _read('points_iso')
    assert isinstance(fc._shapes._source.properties, LightTable)
    assert json.dumps(fc.to_geojson(), sort_keys=True) == _expected('points_iso')['to_geojson']['plain']
    assert [shape_record(x) for x in fc] == _expected('points_iso')['shapes']
    with pytest.raises(ImportError, match=r'geostructures\[polars\]'):
        _read('points_iso', as_frame='polars')
    assert fc.as_frame('light') is fc


# ---------------------------------------------------------------- the time store's zones


def test_from_endpoints_with_equal_zones_that_are_different_objects():
    """_Zones.pick tells zones apart by identity, as from_rows does"""
    from datetime import timedelta, timezone
    other_utc = timezone(timedelta(0))
    zones = np.array([timezone.utc, other_utc], dtype=object)
    times = _TimeColumns.from_endpoints(
        np.array([0, 0]), np.array([True, False]), zones,
        np.array([0, 0]), np.array([False, True]), np.array([other_utc, timezone.utc], dtype=object),
    )
    assert times.interval(0).start.tzinfo is timezone.utc
    assert times.interval(1).start.tzinfo is timezone.utc


def test_to_geojson_of_points_read_with_one_time_column():
    """A source whose start and end are one column holds one array for both"""
    pl = pytest.importorskip('polars')
    from datetime import datetime, timezone
    frame = pl.DataFrame({
        'lon': [1.0, 2.0], 'lat': [3.0, 4.0], 'speed': [1.5, None],
        't': [datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 2, tzinfo=timezone.utc)],
    })
    fc = FeatureCollection.from_polars(frame, lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t')
    times = fc._shapes._source.times
    assert times.ends is times.starts
    assert fc.to_geojson() == FeatureCollection(list(fc)).to_geojson()

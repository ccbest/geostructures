
from datetime import datetime, timedelta, timezone
import pickle
import tempfile
import weakref

from fastkml import Placemark
from fastkml.times import TimeStamp, KmlDateTime
from fastkml.data import ExtendedData, Data
from pygeoif import MultiPolygon
import numpy as np
import pytest
import shapely

from geostructures import (
    Coordinate, GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPoint, GeoPolygon,
    GeoRing, MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon
)
from geostructures.time import TimeInterval
from geostructures.utils.logging import _WARNINGS

from tests.functions import assert_contains_coordinates_agrees, default_test_datetime


def test_baseshape_start():
    point = GeoPoint(Coordinate('0.0', '0.0'), dt=default_test_datetime)
    assert point.start == default_test_datetime

    point = GeoPoint(
        Coordinate('0.0', '0.0'),
        dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2))
    )
    assert point.start == datetime(2020, 1, 1, tzinfo=timezone.utc)

    with pytest.raises(ValueError):
        _ = GeoPoint(Coordinate('0.0', '0.0')).start


def test_baseshape_end():
    point = GeoPoint(Coordinate('0.0', '0.0'), dt=default_test_datetime)
    assert point.end == default_test_datetime

    point = GeoPoint(
        Coordinate('0.0', '0.0'),
        dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2))
    )
    assert point.end == datetime(2020, 1, 2, tzinfo=timezone.utc)

    with pytest.raises(ValueError):
        _ = GeoPoint(Coordinate('0.0', '0.0')).end


def test_baseshape_properties():
    # Base Case
    point = GeoPoint(Coordinate('0.0', '0.0'))
    assert point.properties == {}

    point = GeoPoint(Coordinate('0.0', '0.0'), dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 1)))
    assert point.properties == {
        "datetime_start": datetime(2020, 1, 1, tzinfo=timezone.utc),
        "datetime_end": datetime(2020, 1, 1, tzinfo=timezone.utc),
    }

    point = GeoPoint(Coordinate('0.0', '0.0'), properties={'test': 'prop'})
    assert point.properties == {'test': 'prop'}


def test_baseshape_set_property():
    point = GeoPoint(Coordinate('0.0', '0.0'), dt=datetime(2020, 1, 1, 12))
    assert point.properties == {
        'datetime_start': datetime(2020, 1, 1, 12, tzinfo=timezone.utc),
        'datetime_end': datetime(2020, 1, 1, 12, tzinfo=timezone.utc)
    }

    point.set_property('test_property', 1, inplace=True)
    assert point.properties == {
        'datetime_start': datetime(2020, 1, 1, 12, tzinfo=timezone.utc),
        'datetime_end': datetime(2020, 1, 1, 12, tzinfo=timezone.utc),
        'test_property': 1
    }


def test_baseshape_buffer_dt():
    # Base Case
    point = GeoPoint(Coordinate('0.0', '0.0'), dt=TimeInterval(datetime(2020, 1, 1, 12), datetime(2020, 1, 3, 12)))
    point2 = point.buffer_dt(timedelta(hours=1), inplace=False)
    assert point2 == GeoPoint(
        Coordinate('0.0', '0.0'),
        dt=TimeInterval(datetime(2020, 1, 1, 11), datetime(2020, 1, 3, 13))
    )

    # In place
    point.buffer_dt(timedelta(hours=2), inplace=True)
    assert point == GeoPoint(
        Coordinate('0.0', '0.0'),
        dt=TimeInterval(datetime(2020, 1, 1, 10), datetime(2020, 1, 3, 14))
    )

    point = GeoPoint(Coordinate('0.0', '0.0'))
    with pytest.raises(ValueError):
        point.buffer_dt(timedelta(hours=1))


def test_baseshape_set_dt():
    point = GeoPoint(Coordinate('0.0', '0.0'))
    point2 = point.set_dt(datetime(2020, 1, 1), inplace=False)
    assert point2 is not point
    assert point2.dt == TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 1))
    assert point.dt is None

    point.set_dt(datetime(2020, 1, 1), inplace=True)
    assert point.dt == TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 1))

    with pytest.raises(ValueError):
        point.set_dt('not a date')


def test_baseshape_strip_dt():
    point = GeoPoint(Coordinate('0.0', '0.0'), dt=datetime(2020, 1, 1, 12))
    expected = GeoPoint(Coordinate('0.0', '0.0'))
    assert point.strip_dt() == expected


def test_baseshape_contains():
    # Base Case
    circle_outer = GeoCircle(Coordinate(0., 0.), 5_000, dt=TimeInterval(datetime(2020, 1, 2), datetime(2020, 1, 3)))
    circle_inner = GeoCircle(Coordinate(0., 0.), 2_000, dt=datetime(2020, 1, 2, 12))
    assert circle_outer.contains(circle_inner)

    # Time bounding
    circle_outer = GeoCircle(Coordinate(0., 0.), 5_000, dt=datetime(2020, 1, 2))
    circle_inner = GeoCircle(Coordinate(0., 0.), 2_000, dt=datetime(2020, 1, 1))
    assert not circle_outer.contains(circle_inner)

    # dt not defined
    circle_outer = GeoCircle(Coordinate(0., 0.), 5_000)
    circle_inner = GeoCircle(Coordinate(0., 0.), 2_000)
    assert circle_outer.contains(circle_inner)


def test_baseshape_contains_dunder():
    circle = GeoCircle(Coordinate('0.0', '0.0'), 500, dt=datetime(2020, 1, 1, 1))
    assert Coordinate('0.0', '0.0') in circle
    assert GeoPoint(Coordinate('0.0', '0.0'), dt=datetime(2020, 1, 1, 1)) in circle
    assert GeoPoint(Coordinate('0.0', '0.0'), dt=None) in circle
    assert GeoPoint(
        Coordinate('0.0', '0.0'), dt=datetime(2020, 1, 1, 1)
    ) in GeoCircle(Coordinate('0.0', '0.0'), 500, dt=None)


def _square(lon, lat, size):
    return GeoPolygon([
        Coordinate(lon - size, lat - size), Coordinate(lon + size, lat - size),
        Coordinate(lon + size, lat + size), Coordinate(lon - size, lat + size),
        Coordinate(lon - size, lat - size),
    ])


def _every_shape(lon, lat):
    """One of each shape class centred on (lon, lat), with and without holes"""
    center = Coordinate(lon, lat)
    hole = GeoCircle(center, 15_000)
    square_hole = _square(lon, lat, 0.2)
    line = GeoLineString([
        Coordinate(lon - 1, lat - 0.5), Coordinate(lon, lat), Coordinate(lon + 1, lat + 0.5)
    ])
    return [
        GeoPoint(center),
        line,
        _square(lon, lat, 1),
        GeoPolygon(_square(lon, lat, 1).outline, holes=[square_hole]),
        # Boxes may not span the antimeridian
        GeoBox(Coordinate(lon - 0.4, lat + 1), Coordinate(lon + 0.4, lat - 1)),
        GeoBox(Coordinate(lon - 0.4, lat + 1), Coordinate(lon + 0.4, lat - 1), holes=[hole]),
        GeoCircle(center, 100_000),
        GeoCircle(center, 100_000, holes=[square_hole]),
        GeoEllipse(center, 150_000, 50_000, 30),
        GeoEllipse(center, 50_000, 150_000, 300, holes=[hole]),
        GeoRing(center, 30_000, 120_000),
        GeoRing(center, 0, 120_000, 45, 135, holes=[hole]),
        MultiGeoPoint([GeoPoint(center), GeoPoint(Coordinate(lon + 0.5, lat))]),
        MultiGeoLineString([line, GeoLineString([Coordinate(lon, lat - 1), Coordinate(lon, lat + 1)])]),
        MultiGeoPolygon([_square(lon, lat, 1), GeoCircle(center, 150_000, holes=[hole]).to_polygon()]),
    ]


@pytest.mark.parametrize('center', [(0., 0.), (179.5, 10.), (-179.5, -10.), (30., 88.), (-30., -88.)])
def test_baseshape_contains_coordinates(center, geodesic_algorithm):
    lon, lat = center
    for shape in _every_shape(lon, lat):
        assert_contains_coordinates_agrees(shape, lon, lat)


def test_baseshape_contains_coordinates_input_types():
    shape = _square(0., 0., 1)
    # Points on the edge are outside a polygon
    lons, lats = [0.5, 2., 0., -1.], [0.5, 0., 0.9, -1.]
    expected = [True, False, True, False]

    assert shape.contains_coordinates(lons, lats).tolist() == expected
    assert shape.contains_coordinates(tuple(lons), tuple(lats)).tolist() == expected
    assert shape.contains_coordinates(np.array(lons), np.array(lats)).tolist() == expected
    assert shape.contains_coordinates(
        np.array(lons, dtype=np.float32), np.array(lats, dtype=np.float32)
    ).tolist() == [
        shape.contains_coordinate(Coordinate(float(x), float(y)))
        for x, y in zip(np.array(lons, dtype=np.float32), np.array(lats, dtype=np.float32))
    ]
    assert shape.contains_coordinates(
        np.array([0, 2, 0, -1]), np.array([0, 0, 1, -1])
    ).tolist() == [True, False, False, False]

    result = shape.contains_coordinates(np.array(lons), np.array(lats))
    assert isinstance(result, np.ndarray) and result.dtype == bool and result.ndim == 1

    # The inputs are not modified, even when they are wrapped into range
    wrapped_lons, wrapped_lats = np.array([360.5, 180., 0.]), np.array([0.5, 0., 179.5])
    shape.contains_coordinates(wrapped_lons, wrapped_lats)
    assert wrapped_lons.tolist() == [360.5, 180., 0.]
    assert wrapped_lats.tolist() == [0.5, 0., 179.5]


def test_baseshape_contains_coordinates_pandas():
    pd = pytest.importorskip('pandas')
    shape = _square(0., 0., 1)
    frame = pd.DataFrame({'lon': [0.5, 2., None], 'lat': [0.5, 0., 0.]})
    assert shape.contains_coordinates(frame['lon'], frame['lat']).tolist() == [True, False, False]


def test_baseshape_contains_coordinates_polars():
    pl = pytest.importorskip('polars')
    shape = _square(0., 0., 1)
    frame = pl.DataFrame({
        'longitude': [0.5, 2., None, 0.], 'latitude': [0.5, 0., 0., 0.9]
    })
    assert shape.contains_coordinates(frame['longitude'], frame['latitude']).tolist() ==         [True, False, False, True]

    filtered = frame.filter(shape.contains_coordinates(frame['longitude'], frame['latitude']))
    assert filtered['longitude'].to_list() == [0.5, 0.]


def test_baseshape_contains_coordinates_empty_and_invalid():
    shape = _square(0., 0., 1)
    for empty in ([], np.array([]), ()):
        result = shape.contains_coordinates(empty, empty)
        assert result.tolist() == [] and result.dtype == bool

    with pytest.raises(ValueError, match='same length'):
        shape.contains_coordinates([0., 1.], [0.])

    with pytest.raises(ValueError, match='one-dimensional'):
        shape.contains_coordinates([[0., 1.]], [[0., 1.]])

    with pytest.raises(ValueError, match='one-dimensional'):
        shape.contains_coordinates(0., 0.)


class _CountingPolygon(GeoPolygon):
    """Overrides contains_coordinate, and records every coordinate it is given"""

    def contains_coordinate(self, coord: Coordinate) -> bool:
        self.__dict__.setdefault('_seen', []).append(coord)
        return coord.longitude > 0


def test_baseshape_contains_coordinates_nan():
    shape = _CountingPolygon(_square(0., 0., 1).outline)
    nan, inf = float('nan'), float('inf')
    lons = [0.5, nan, 0.5, inf, -inf, 0.5, None]
    lats = [0.5, 0.5, nan, 0.5, 0.5, inf, 0.5]
    assert shape.contains_coordinates(lons, lats).tolist() ==         [True, False, False, False, False, False, False]

    # Only the finite pair reached contains_coordinate
    assert shape.__dict__['_seen'] == [Coordinate(0.5, 0.5)]

    # Pairs that are all invalid skip the shape altogether
    assert shape.contains_coordinates([nan], [nan]).tolist() == [False]


def test_baseshape_contains_coordinates_follows_override():
    shape = _CountingPolygon(_square(0., 0., 1).outline)
    lons, lats = [5., -0.5, 0.5, -5.], [5., 0.5, 0.5, 5.]
    # The override, not GeoPolygon's own test, decides
    assert shape.contains_coordinates(lons, lats).tolist() == [True, False, True, False]
    assert shape.contains_coordinates(lons, lats).tolist() ==         [shape.contains_coordinate(Coordinate(x, y)) for x, y in zip(lons, lats)]


def test_baseshape_contains_time():
    geopoint = GeoPoint(Coordinate('0.0', '0.0'), dt=datetime(2020, 1, 1, 1))
    assert geopoint.contains_time(datetime(2020, 1, 1, 1))
    assert not geopoint.contains_time(datetime(2020, 1, 1, 1, 1))
    assert not geopoint.contains_time(TimeInterval(datetime(2020, 1, 1, 1), datetime(2020, 1, 1, 1, 1)))

    geopoint = GeoPoint(Coordinate('0.0', '0.0'), dt=TimeInterval(datetime(2020, 1, 1, 12), datetime(2020, 1, 3, 12)))
    assert geopoint.contains_time(datetime(2020, 1, 2))
    assert not geopoint.contains_time(datetime(2020, 1, 4, 12))
    assert geopoint.contains_time(TimeInterval(datetime(2020, 1, 1, 14), datetime(2020, 1, 1, 16)))
    assert not geopoint.contains_time(TimeInterval(datetime(2020, 1, 3, 11), datetime(2020, 1, 3, 14)))

    geopoint = GeoPoint(Coordinate('0.0', '0.0'), dt=None)
    assert not geopoint.contains_time(datetime(2020, 1, 4, 12))
    assert not geopoint.contains_time(TimeInterval(datetime(2020, 1, 1, 14), datetime(2020, 1, 1, 16)))

    with pytest.raises(ValueError):
        geopoint = GeoPoint(
            Coordinate('0.0', '0.0'),
            dt=TimeInterval(datetime(2020, 1, 1, 12), datetime(2020, 1, 3, 12))
        )
        geopoint.contains_time('not a date')


def test_baseshape_intersects_time():
    geopoint = GeoPoint(Coordinate('0.0', '0.0'), dt=datetime(2020, 1, 1, 1))
    assert geopoint.intersects_time(datetime(2020, 1, 1, 1))
    assert not geopoint.intersects_time(datetime(2020, 1, 1, 1, 1))
    assert geopoint.intersects_time(TimeInterval(datetime(2020, 1, 1, 1), datetime(2020, 1, 1, 1, 1)))

    geopoint = GeoPoint(Coordinate('0.0', '0.0'), dt=TimeInterval(datetime(2020, 1, 1, 12), datetime(2020, 1, 3, 12)))
    assert geopoint.intersects_time(datetime(2020, 1, 2))
    assert not geopoint.intersects_time(datetime(2020, 1, 4, 12))
    assert geopoint.intersects_time(TimeInterval(datetime(2020, 1, 1, 14), datetime(2020, 1, 1, 16)))

    geopoint = GeoPoint(Coordinate('0.0', '0.0'), dt=None)
    assert not geopoint.intersects_time(datetime(2020, 1, 4, 12))
    assert not geopoint.intersects_time(TimeInterval(datetime(2020, 1, 1, 14), datetime(2020, 1, 1, 16)))


def test_baseshape_intersects():
    # Base case
    circle1 = GeoCircle(Coordinate(0.0, 0.0), 5_000)
    circle2 = GeoCircle(Coordinate(0.0, 0.0), 5_000)
    assert circle1.intersects(circle2)

    # Intersecting datetimes
    circle1 = GeoCircle(Coordinate(0.0, 0.0), 5_000, dt=datetime(2020, 1, 1))
    circle2 = GeoCircle(Coordinate(0.0, 0.0), 5_000, dt=datetime(2020, 1, 1))
    assert circle1.intersects(circle2)

    # Non-intersecting datetimes
    circle1 = GeoCircle(Coordinate(0.0, 0.0), 5_000, dt=datetime(2020, 1, 2))
    circle2 = GeoCircle(Coordinate(0.0, 0.0), 5_000, dt=datetime(2020, 1, 1))
    assert not circle1.intersects(circle2)


def test_baseshape_pickle():
    point = GeoPoint(
        Coordinate('0.0', '0.0'),
        dt=datetime(2020, 1, 1, 12),
        properties={'test': 'prop'}
    )
    with tempfile.TemporaryDirectory() as tempdir:
        with open(f'{tempdir}/temp.pkl', 'wb') as f:
            pickle.dump(point, f)

        with open(f'{tempdir}/temp.pkl', 'rb') as f:
            new_point = pickle.load(f)

        assert point == new_point
        assert point.properties == new_point.properties

        # Make sure the original wasn't mutated and the new call works
        assert point.to_shapely() == shapely.Point((0.0, 0.0))
        assert new_point.to_shapely() == shapely.Point((0.0, 0.0))


@pytest.fixture
def fresh_warnings():
    # warn_once dedupes for the life of the process
    _WARNINGS.clear()


def test_baseshape_inplace_deprecated(caplog, fresh_warnings):
    point = GeoPoint(Coordinate(0.0, 0.0), dt=datetime(2020, 1, 1))
    for method, args in (
        ('set_dt', (datetime(2020, 1, 2),)),
        ('set_property', ('key', 'value')),
        ('buffer_dt', (timedelta(hours=1),)),
        ('strip_dt', ()),
    ):
        # Opting into copies is silent and leaves the original untouched
        caplog.clear()
        before = (point.dt, point.properties)
        result = getattr(point, method)(*args, inplace=False)
        assert result is not point
        assert (point.dt, point.properties) == before
        assert caplog.text == ''

        # The default (and explicit inplace=True) still mutates, but warns
        caplog.clear()
        assert getattr(point, method)(*args) is point
        assert f'Modifying shapes in place with {method}() is deprecated' in caplog.text
        assert (point.dt, point.properties) != before


def test_baseshape_assignment_deprecated(caplog, fresh_warnings):
    # Assignments made while constructing aren't mutation
    caplog.clear()
    poly = GeoPolygon([
        Coordinate(0., 0.), Coordinate(1., 0.), Coordinate(1., 1.),
        Coordinate(0., 1.), Coordinate(0., 0.)
    ])
    assert caplog.text == ''

    assert poly.bounds == (0., 0., 1., 1.)
    assert poly.to_shapely().bounds == (0., 0., 1., 1.)

    poly.outline = (
        Coordinate(0., 0.), Coordinate(2., 0.), Coordinate(2., 2.),
        Coordinate(0., 2.), Coordinate(0., 0.)
    )
    assert 'Assigning to GeoPolygon.outline is deprecated' in caplog.text

    # Values cached from the old outline are discarded
    assert poly.bounds == (0., 0., 2., 2.)
    assert poly.to_shapely().bounds == (0., 0., 2., 2.)


def test_baseshape_internal_modification_silent(caplog, fresh_warnings):
    # Library code builds shapes up without tripping the deprecation warnings
    mp = MultiGeoPoint(
        [GeoPoint(Coordinate(0., 0.)), GeoPoint(Coordinate(1., 1.))],
        dt=datetime(2020, 1, 1),
        properties={'test': 'prop'},
    )
    caplog.clear()
    split = mp.split()
    assert [x.dt for x in split] == [mp.dt, mp.dt]
    assert all(x._properties == {'test': 'prop'} for x in split)

    placemark = GeoPoint(Coordinate(1., 0.), dt=datetime(2020, 1, 1)).to_fastkml_placemark()
    assert GeoPoint.from_fastkml_placemark(placemark).dt == mp.dt
    assert caplog.text == ''


def test_baseshape_containers_immutable():
    hole = GeoCircle(Coordinate(0.5, 0.5), 100)
    poly = GeoPolygon(
        [
            Coordinate(0., 0.), Coordinate(1., 0.), Coordinate(1., 1.),
            Coordinate(0., 1.), Coordinate(0., 0.)
        ],
        holes=[hole]
    )
    assert isinstance(poly.outline, tuple)
    assert poly.holes == (hole,)

    line = GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.)])
    assert isinstance(line.vertices, tuple)

    assert isinstance(MultiGeoPolygon([poly]).geoshapes, tuple)

    # bounding_coords hands back a list the caller is free to modify
    coords = poly.bounding_coords()
    coords.pop()
    assert len(poly.outline) == 5


def test_baseshape_unpickle_legacy_state():
    # Pickles from earlier versions stored a placeholder 'to_shapely' entry
    point = GeoPoint(Coordinate(0., 0.))
    state = point.__getstate__()
    state['to_shapely'] = None

    restored = GeoPoint._rebuild_from_state(state)
    assert restored.to_shapely() == shapely.Point(0., 0.)


def test_baseshape_to_shapely_cache():
    point = GeoPoint(Coordinate(0.0, 0.0))

    # Converted once, then reused
    shp = point.to_shapely()
    assert point.to_shapely() is shp

    # Cache is excluded from pickled state and rebuilt on demand
    new_point = pickle.loads(pickle.dumps(point))
    assert '_shapely' not in new_point.__dict__
    assert new_point.to_shapely() == shp

    # Shape is released by refcount alone (no reference cycle)
    ref = weakref.ref(point)
    del point, shp
    assert ref() is None


def test_baseshape_to_fastkml_placemark():
    shape = MultiGeoPolygon(
        [
            GeoBox(Coordinate(0., 1.), Coordinate(1., 0.)).to_polygon()
        ],
        dt=datetime(2020, 1, 1),
        properties={'test': 'prop'}
    )
    actual = shape.to_fastkml_placemark()
    expected = Placemark(
        geometry=MultiPolygon(
            [
                [
                    [x.to_float() for x in ring]
                    for ring in shape
                ] for shape in shape.linear_rings()
            ]
        ),
        times=TimeStamp(timestamp=KmlDateTime(datetime(2020, 1, 1, tzinfo=timezone.utc))),
        extended_data=ExtendedData(elements=[Data(name='test', value='prop')])
    )
    assert actual.geometry == expected.geometry
    assert actual.times == expected.times
    assert actual.extended_data == expected.extended_data
    assert actual == expected

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
from polars.testing import assert_frame_equal
import pytest
import shapely

from geostructures import (
    Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPoint,
    GeoPolygon, GeoRing, Track,
)
from geostructures.multistructures import MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon
from geostructures.time import TimeInterval
from geostructures._polars_io import collection_to_html, shapes_to_polars
from geostructures._shapely_io import LazyPoints, LazyShapes


_SQUARE = [Coordinate(0.0, 0.0), Coordinate(1.0, 0.0), Coordinate(1.0, 1.0), Coordinate(0.0, 0.0)]


def _point(**kwargs):
    return GeoPoint(Coordinate(1.0, 2.0), **kwargs)


def test_column_time_converted_to_utc():
    plus_three = timezone(timedelta(hours=3))
    shapes = [
        _point(dt=datetime(2024, 1, 1, 3, tzinfo=plus_three)),
        _point(dt=datetime(2024, 1, 1, 1, tzinfo=timezone.utc)),
        _point(),
    ]
    frame = shapes_to_polars(shapes)

    expected = [datetime(2024, 1, 1, 0, tzinfo=timezone.utc), datetime(2024, 1, 1, 1, tzinfo=timezone.utc), None]
    for name in ('datetime_start', 'datetime_end'):
        assert frame.schema[name] == pl.Datetime('us', 'UTC')
        assert frame[name].to_list() == expected


def test_column_mixed_types_fall_back_to_object():
    shapes = [_point(properties={'a': 1, 'b': 1}), _point(properties={'a': 'x', 'b': 2})]
    frame = shapes_to_polars(shapes)

    assert frame.schema['a'] == pl.Object
    assert frame['a'].to_list() == [1, 'x']
    assert frame.schema['b'] == pl.Int64


def test_shapes_to_polars_row_order():
    shapes = [_point(properties={'i': i}) for i in (3, 1, 2)]
    assert shapes_to_polars(shapes)['i'].to_list() == [3, 1, 2]


def test_shapes_to_polars_default_columns():
    shapes = [
        _point(properties={'b': 1, 'a': 2}),
        _point(dt=TimeInterval(datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 2, tzinfo=timezone.utc)),
               properties={'c': 3, 'a': 4}),
    ]
    frame = shapes_to_polars(shapes)
    assert frame.columns == ['geometry', 'datetime_start', 'datetime_end', 'b', 'a', 'c']

    # No time columns when no shape has a time
    frame = shapes_to_polars([_point(properties={'b': 1})])
    assert frame.columns == ['geometry', 'b']


def test_shapes_to_polars_include_properties():
    shapes = [
        _point(dt=datetime(2024, 1, 1, tzinfo=timezone.utc), properties={'b': 1, 'a': 2, 'c': 3}),
    ]
    frame = shapes_to_polars(shapes, include_properties=['c', 'datetime_end', 'a', 'missing'])
    assert frame.columns == ['geometry', 'c', 'datetime_end', 'a', 'missing']
    assert frame.schema['datetime_end'] == pl.Datetime('us', 'UTC')
    assert frame['missing'].to_list() == [None]

    assert shapes_to_polars(shapes, include_properties=[]).columns == ['geometry']


def test_shapes_to_polars_missing_key_is_null():
    shapes = [_point(properties={'a': 1}), _point(properties={'b': 'x'})]
    frame = shapes_to_polars(shapes)
    assert frame['a'].to_list() == [1, None]
    assert frame['b'].to_list() == [None, 'x']


def test_shapes_to_polars_geometry_label():
    shapes = [
        GeoPolygon(_SQUARE),
        _point(),
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        GeoCircle(Coordinate(0.0, 0.0), 1000),
        GeoEllipse(Coordinate(0.0, 0.0), 1000, 500, 45),
        GeoRing(Coordinate(0.0, 0.0), inner_radius=500, outer_radius=1000),
        GeoLineString([Coordinate(0.0, 0.0), Coordinate(1.0, 1.0)]),
        MultiGeoPoint([_point(), GeoPoint(Coordinate(0.0, 0.0))]),
        MultiGeoLineString([GeoLineString([Coordinate(0.0, 0.0), Coordinate(1.0, 1.0)])]),
        MultiGeoPolygon([GeoPolygon(_SQUARE)]),
        _point(),
    ]
    frame = shapes_to_polars(shapes)
    expected = [
        '<GeoPolygon>', '<GeoPoint>', '<GeoBox>', '<GeoCircle>', '<GeoEllipse>', '<GeoRing>',
        '<GeoLineString>', '<MultiGeoPoint>', '<MultiGeoLineString>', '<MultiGeoPolygon>', '<GeoPoint>',
    ]
    assert frame['geometry'].to_list() == expected
    assert frame.schema['geometry'] == pl.Enum(sorted(set(expected)))
    assert frame.filter(pl.col('geometry') == '<GeoPoint>').height == 2


def test_shapes_to_polars_lazy():
    frame = shapes_to_polars([_point(properties={'a': 1})], lazy=True)
    assert isinstance(frame, pl.LazyFrame)
    assert frame.collect()['a'].to_list() == [1]


def test_shapes_to_polars_empty():
    frame = shapes_to_polars([])
    assert frame.columns == ['geometry']
    assert frame.height == 0


def test_shapes_to_polars_geometry_property():
    # As in to_geopandas, the geometry column replaces a property named 'geometry'
    shapes = [_point(properties={'geometry': 'x', 'a': 1})]
    assert shapes_to_polars(shapes).columns == ['geometry', 'a']
    assert shapes_to_polars(shapes)['geometry'].to_list() == ['<GeoPoint>']
    assert shapes_to_polars(shapes, include_properties=['geometry', 'a']).columns == ['geometry', 'a']


def test_collection_to_html():
    shapes = [
        _point(properties={'a': 1, 'geometry': 'x'}),
        GeoPolygon(_SQUARE, properties={'b': 'y'}),
        _point(dt=datetime(2024, 1, 1, tzinfo=timezone.utc)),
    ]
    out = collection_to_html('FeatureCollection', shapes)
    assert out.startswith('<p>FeatureCollection: 3 shapes x 4 fields (GeoPoint, GeoPolygon)</p>')
    assert '&lt;GeoPoint&gt;' in out and '&lt;GeoPolygon&gt;' in out
    assert 'showing' not in out

    out = collection_to_html('Track', [_point()])
    assert out.startswith('<p>Track: 1 shape x 0 fields (GeoPoint)</p>')

    out = collection_to_html('FeatureCollection', [])
    assert out.startswith('<p>FeatureCollection: 0 shapes x 0 fields</p>')


def test_collection_to_html_long(monkeypatch):
    import geostructures._polars_io as polars_io

    shapes = [_point(properties={'i': i}) for i in range(10_000)]
    converted = []
    original = polars_io.shapes_to_polars

    def _spy(sample, *args, **kwargs):
        converted.append(len(sample))
        return original(sample, *args, **kwargs)

    monkeypatch.setattr(polars_io, 'shapes_to_polars', _spy)
    out = collection_to_html('FeatureCollection', shapes)

    assert converted == [10]
    assert out.startswith(
        '<p>FeatureCollection: 10,000 shapes x 1 field (GeoPoint); showing the first 5 and last 5</p>'
    )
    for i in (0, 4, 9995, 9999):
        assert f'<td>{i}</td>' in out
    assert '<td>5</td>' not in out and '<td>9994</td>' not in out


def _timed_points(n):
    """A GeoDataFrame of timed points with two property columns"""
    rng = np.random.default_rng(0)
    start = pd.Timestamp('2024-01-01', tz='UTC') + pd.to_timedelta(
        rng.integers(0, 86_400, n), unit='s'
    )
    return gpd.GeoDataFrame(
        {
            'speed': rng.uniform(0, 25, n),
            'label': [('a', 'b')[i % 2] for i in range(n)],
            'datetime_start': start,
            'datetime_end': start + pd.Timedelta(minutes=5),
        },
        geometry=shapely.points(rng.uniform(-10, 10, (n, 2))),
        crs='EPSG:4326',
    )


def _lazy_and_eager(df, cls=FeatureCollection):
    """The same data held as lazily created shapes, and as ordinary shape objects"""
    lazy = cls.from_geopandas(df)
    eager = cls(list(cls.from_geopandas(df)))
    assert isinstance(lazy._shapes, LazyShapes) and isinstance(eager._shapes, list)
    return lazy, eager


def _assert_same_frame(left, right):
    """Frame equality that also holds for pl.Object columns containing NaN"""
    assert left.schema == right.schema
    for name in left.columns:
        for a, b in zip(left[name].to_list(), right[name].to_list(), strict=True):
            assert a == b or (a != a and b != b), name


def test_to_polars_creates_no_shapes():
    lazy, eager = _lazy_and_eager(_timed_points(10_000))

    frame = lazy.to_polars()
    assert frame.columns == [
        'speed', 'label', 'datetime_start', 'datetime_end', 'geometry_type', 'longitude', 'latitude',
    ]
    assert_frame_equal(frame, eager.to_polars())
    assert_frame_equal(lazy.to_polars(geometry_as='wkt'), eager.to_polars(geometry_as='wkt'))
    assert_frame_equal(
        lazy.to_polars(include_properties=['label', 'missing']),
        eager.to_polars(include_properties=['label', 'missing']),
    )
    assert_frame_equal(lazy.to_polars(lazy=True).collect(), eager.to_polars())
    assert lazy._shapes.created().sum() == 0

    # A subset of a lazily read collection is read from the same source
    subset = lazy.filter_by_intersection(GeoBox(Coordinate(-5., 5.), Coordinate(5., -5.)))
    assert 0 < len(subset) < len(lazy)
    assert_frame_equal(subset.to_polars(), FeatureCollection(list(subset.geoshapes)).to_polars())


def test_repr_html_creates_no_shapes():
    lazy, eager = _lazy_and_eager(_timed_points(10_000))

    out = lazy._repr_html_()
    assert lazy._shapes.created().sum() == 0
    assert out == eager._repr_html_()
    assert out.startswith(
        '<p>FeatureCollection: 10,000 shapes x 4 fields (GeoPoint); '
        'showing the first 5 and last 5</p>'
    )

    # Ten shapes or fewer are shown whole
    lazy, eager = _lazy_and_eager(_timed_points(7), Track)
    assert lazy._repr_html_() == eager._repr_html_()
    assert lazy._shapes.created().sum() == 0


@pytest.mark.parametrize('seed', range(3))
def test_lazily_held_shapes_match_eager(seed):
    """Every geometry type, with times and properties missing from some rows"""
    import random
    from tests.test_shapely_io import _random_dataframe

    lazy, eager = _lazy_and_eager(_random_dataframe(random.Random(seed), 300))

    frame = lazy.to_polars(return_geometry=False)
    assert lazy._shapes.created().sum() == 0
    _assert_same_frame(frame, eager.to_polars(return_geometry=False))
    assert lazy._repr_html_() == eager._repr_html_()
    assert lazy._shapes.created().sum() == 0

    # Shapes that have been created are read as they are now, not as they were read
    lazy[3].set_property('added', 1, inplace=True)
    eager[3].set_property('added', 1, inplace=True)
    assert lazy._shapes.created().sum() == 1
    assert 'added' in lazy.to_polars(return_geometry=False).columns
    _assert_same_frame(lazy.to_polars(return_geometry=False), eager.to_polars(return_geometry=False))
    assert lazy._repr_html_() == eager._repr_html_()
    assert lazy._shapes.created().sum() == 1

    # WKT is each shape's own text, so the shapes are built for it
    _assert_same_frame(lazy.to_polars(geometry_as='wkt'), eager.to_polars(geometry_as='wkt'))


def test_lazily_held_shapes_without_times_or_properties():
    geometries = [shapely.Point(0, 1), shapely.LineString([(0, 0), (1, 1)])]
    lazy = FeatureCollection.from_shapely(geometries)
    eager = FeatureCollection(list(FeatureCollection.from_shapely(geometries)))

    assert lazy._repr_html_() == eager._repr_html_()
    assert lazy._repr_html_().startswith(
        '<p>FeatureCollection: 2 shapes x 0 fields (GeoLineString, GeoPoint)</p>'
    )
    assert lazy._shapes.created().sum() == 0
    assert lazy.to_polars(geometry_as='wkt').columns == ['geometry']
    assert_frame_equal(lazy.to_polars(geometry_as='wkt'), eager.to_polars(geometry_as='wkt'))

    empty = FeatureCollection.from_shapely([])
    assert empty.to_polars().shape == (0, 3)
    assert empty.to_polars(geometry_as='wkt').shape == (0, 1)
    assert empty._repr_html_() == FeatureCollection([])._repr_html_()


def test_to_polars_geometry_shape_is_gone():
    lazy, _ = _lazy_and_eager(_timed_points(20))

    with pytest.raises(ValueError, match="geometry_as must be 'geostructures' or 'wkt', not 'shape'"):
        lazy.to_polars(geometry_as='shape')
    with pytest.raises(TypeError):
        lazy.to_polars(geometry='shape')
    assert lazy._shapes.created().sum() == 0


# from_polars

_UTC_ZONE = ZoneInfo('UTC')


def _point_frame(n, seed=0):
    """A frame of points with times (one row untimed), a float and a string property"""
    rng = np.random.default_rng(seed)
    start = pl.Series(
        np.datetime64('2024-01-01T00:00:00', 'us') + rng.integers(0, 86_400_000_000, n).astype('timedelta64[us]')
    ).dt.replace_time_zone('UTC')
    return pl.DataFrame({
        'longitude': rng.uniform(-10, 10, n),
        'latitude': rng.uniform(-10, 10, n),
        'datetime_start': start,
        'datetime_end': start + timedelta(minutes=5),
        'speed': rng.uniform(0, 25, n),
        'label': [('a', 'b')[i % 2] for i in range(n)],
    }).with_columns(
        datetime_start=pl.when(pl.int_range(pl.len()) == 3).then(None).otherwise(pl.col('datetime_start')),
        datetime_end=pl.when(pl.int_range(pl.len()) == 3).then(None).otherwise(pl.col('datetime_end')),
    )


def _points_one_at_a_time(frame, lon_field='longitude', lat_field='latitude'):
    """What from_polars should give: a GeoPoint per row, built from its Python values"""
    shapes = []
    for row in frame.iter_rows(named=True):
        lon, lat = row.pop(lon_field), row.pop(lat_field)
        start, end = row.pop('datetime_start', None), row.pop('datetime_end', None)
        row.pop('geometry', None)
        dt = TimeInterval(start or end, end or start) if (start or end) else None
        shapes.append(GeoPoint(Coordinate(lon, lat), dt=dt, properties=row))
    return shapes


def _same_points(left, right):
    """Points equal in their stored coordinates, times (and time zones) and properties"""
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert type(a) is type(b) is GeoPoint
        assert (a.coordinate.longitude, a.coordinate.latitude) == (b.coordinate.longitude, b.coordinate.latitude)
        assert a.dt == b.dt
        if a.dt is not None:
            assert (a.start.tzinfo, a.end.tzinfo) == (b.start.tzinfo, b.end.tzinfo)
        assert a.properties == b.properties


def test_frame_rows():
    from geostructures._polars_io import _FrameRows

    rows = _FrameRows(pl.DataFrame({'a': [1, None], 'b': ['x', 'y']}), 2)
    assert len(rows) == 2
    assert rows[1] == {'a': None, 'b': 'y'}
    # A frame without columns has no height of its own
    assert len(_FrameRows(pl.DataFrame(), 3)) == 3 and _FrameRows(pl.DataFrame(), 3)[2] == {}


def test_from_polars_points():
    frame = _point_frame(500).with_columns(geometry=pl.lit('<GeoPoint>'))
    fcol = FeatureCollection.from_polars(frame)

    assert isinstance(fcol._shapes, LazyPoints)
    assert len(fcol) == 500 and fcol._shapes.created().sum() == 0
    _same_points(list(fcol), _points_one_at_a_time(frame))
    # Longitude, latitude, times and the label column are not properties
    assert fcol[0].properties == {
        'datetime_start': fcol[0].start, 'datetime_end': fcol[0].end,
        'speed': frame['speed'][0], 'label': 'a',
    }
    assert fcol[3].dt is None and fcol[3].properties == {'speed': frame['speed'][3], 'label': 'b'}
    assert fcol[0].start.tzinfo == _UTC_ZONE


def test_from_polars_lazy_frame():
    frame = _point_frame(50)
    _same_points(list(FeatureCollection.from_polars(frame.lazy())), list(FeatureCollection.from_polars(frame)))

    with pytest.raises(TypeError, match='polars DataFrame or LazyFrame'):
        FeatureCollection.from_polars(frame.to_dicts())


def test_from_polars_geometry_column_of_shapes():
    shapes = [
        GeoPoint(Coordinate(1.0, 2.0), dt=datetime(2024, 1, 2, tzinfo=timezone.utc), properties={'a': 1}),
        GeoPolygon(_SQUARE, dt=datetime(2024, 1, 1, tzinfo=timezone.utc)),
        GeoCircle(Coordinate(3.0, 4.0), 1_000.0, dt=datetime(2024, 1, 3, tzinfo=timezone.utc)),
    ]
    for cls in (FeatureCollection, Track):
        original = cls(shapes)
        frame = pl.DataFrame({'geometry': pl.Series(list(original), dtype=pl.Object), 'extra': 1})
        restored = cls.from_polars(frame)

        # The shapes are used as they are; the frame's other columns aren't read
        assert restored == original
        assert all(a is b for a, b in zip(restored, original))
        assert all('extra' not in x.properties for x in restored)

    empty = pl.DataFrame({'geometry': pl.Series([], dtype=pl.Object)})
    assert FeatureCollection.from_polars(empty) == FeatureCollection([])


def test_from_polars_rejects_missing_or_bad_coordinates():
    with pytest.raises(ValueError, match="'longitude' and 'latitude'.*missing 'latitude'"):
        FeatureCollection.from_polars(pl.DataFrame({'longitude': [1.0]}))
    with pytest.raises(ValueError, match="'x' and 'y'.*missing 'x', 'y'"):
        FeatureCollection.from_polars(pl.DataFrame({'longitude': [1.0], 'latitude': [2.0]}), lon_field='x', lat_field='y')
    # A geometry column of text that isn't WKT points, or that isn't shapes, doesn't count as geometry
    with pytest.raises(ValueError, match="row 0's geometry is '<GeoPoint>'"):
        FeatureCollection.from_polars(pl.DataFrame({'geometry': ['<GeoPoint>']}))
    with pytest.raises(ValueError, match='missing'):
        FeatureCollection.from_polars(pl.DataFrame({'geometry': pl.Series([object()], dtype=pl.Object)}))

    for bad in (None, float('nan'), float('inf')):
        for field in ('longitude', 'latitude'):
            frame = pl.DataFrame({'longitude': [1.0, 2.0], 'latitude': [3.0, 4.0]})
            frame = frame.with_columns(pl.Series(field, [1.0, bad], dtype=pl.Float64))
            with pytest.raises(ValueError, match='may not be missing, NaN or infinite'):
                FeatureCollection.from_polars(frame)


def test_from_polars_coordinates_as_coordinate_stores_them():
    lons = [180.0, -180.0, 0.0, -0.0, 540.0, -190.5, 10.0, 1.5, 3]
    lats = [90.0, -90.0, 91.0, -91.0, 0.0, 200.0, -300.0, 2.5, 4]
    frame = pl.DataFrame({'lon': lons, 'lat': lats})
    fcol = FeatureCollection.from_polars(frame, lon_field='lat', lat_field='lon')
    expected = [GeoPoint(Coordinate(lat, lon), properties={}) for lon, lat in zip(lons, lats)]
    _same_points(list(fcol), expected)
    # Stored as the shapes store them, so the arrays match too
    assert fcol._columns.point_coords.tolist() == [
        [x.coordinate.longitude, x.coordinate.latitude] for x in expected
    ]

    # Integer and float32 columns are read as the floats Coordinate would make of them
    frame = pl.DataFrame({'longitude': pl.Series([1, 2], dtype=pl.Int32), 'latitude': pl.Series([0.1, 0.2], dtype=pl.Float32)})
    _same_points(list(FeatureCollection.from_polars(frame)), _points_one_at_a_time(frame))


def test_from_polars_time_columns(caplog):
    from geostructures.utils.logging import _WARNINGS

    paris = 'Europe/Paris'
    frame = pl.DataFrame({
        'longitude': [0.0] * 4,
        'latitude': [0.0] * 4,
        'datetime_start': pl.Series([datetime(2020, 1, 1), datetime(2020, 1, 2), None, None]).dt.replace_time_zone(paris),
        'datetime_end': pl.Series([datetime(2020, 1, 3), None, datetime(2020, 1, 4), None]),  # naive: UTC
        'x': range(4),
    })
    _WARNINGS.clear()
    fcol = FeatureCollection.from_polars(frame)
    assert 'Zulu/UTC time assumed' in caplog.text

    zone = ZoneInfo(paris)
    assert fcol[0].dt == TimeInterval(datetime(2020, 1, 1, tzinfo=zone), datetime(2020, 1, 3, tzinfo=timezone.utc))
    assert fcol[0].start.tzinfo == zone and fcol[0].end.tzinfo is timezone.utc
    # A single endpoint becomes an instant, in that endpoint's timezone
    assert fcol[1].dt == TimeInterval(datetime(2020, 1, 2, tzinfo=zone), datetime(2020, 1, 2, tzinfo=zone))
    assert fcol[1].end.tzinfo == zone
    assert fcol[2].dt == TimeInterval(datetime(2020, 1, 4, tzinfo=timezone.utc), datetime(2020, 1, 4, tzinfo=timezone.utc))
    assert fcol[3].dt is None
    assert [x.properties.get('x') for x in fcol] == [0, 1, 2, 3]
    _same_points(list(fcol), _points_one_at_a_time(frame))

    # Other time units are read as microseconds
    frame = pl.DataFrame({
        'longitude': [0.0], 'latitude': [0.0],
        'datetime_start': pl.Series([datetime(2020, 1, 1, 0, 0, 0, 5)]).cast(pl.Datetime('ns', 'UTC')),
    })
    assert FeatureCollection.from_polars(frame)[0].start == datetime(2020, 1, 1, 0, 0, 0, 5, tzinfo=timezone.utc)

    # Object columns of python datetimes, and other types, which are ignored
    frame = pl.DataFrame({
        'longitude': [0.0] * 3, 'latitude': [0.0] * 3,
        'datetime_start': pl.Series([datetime(2020, 1, 1, tzinfo=zone), datetime(2020, 1, 1), 'n/a'], dtype=pl.Object),
        'datetime_end': ['a', 'b', None],
    })
    fcol = FeatureCollection.from_polars(frame)
    assert fcol[0].start == datetime(2020, 1, 1, tzinfo=zone) and fcol[0].start.tzinfo is zone
    assert fcol[1].start == datetime(2020, 1, 1, tzinfo=timezone.utc)
    assert fcol[2].dt is None
    assert all('datetime_end' not in x._properties for x in fcol)

    # Absent time columns mean no time; other names can be given
    frame = pl.DataFrame({'longitude': [0.0], 'latitude': [0.0], 't': [datetime(2020, 1, 1, tzinfo=timezone.utc)]})
    assert FeatureCollection.from_polars(frame)[0].dt is None
    assert FeatureCollection.from_polars(frame)[0].properties == {'t': datetime(2020, 1, 1, tzinfo=_UTC_ZONE)}
    assert FeatureCollection.from_polars(frame, time_start_field='t')[0].start == datetime(2020, 1, 1, tzinfo=timezone.utc)
    assert FeatureCollection.from_polars(frame, time_end_field='t')[0].end == datetime(2020, 1, 1, tzinfo=timezone.utc)

    frame = pl.DataFrame({
        'longitude': [0.0], 'latitude': [0.0],
        'datetime_start': [datetime(2020, 1, 2)], 'datetime_end': [datetime(2020, 1, 1)],
    })
    with pytest.raises(ValueError, match='must not be less than start date'):
        FeatureCollection.from_polars(frame)


def test_from_polars_round_trip_through_shapes():
    rng = np.random.default_rng(1)
    shapes = [
        GeoPoint(
            Coordinate(*rng.uniform(-90, 90, 2).tolist()),
            dt=TimeInterval(datetime(2024, 1, 1, i, tzinfo=timezone.utc), datetime(2024, 1, 2, i, tzinfo=timezone.utc)),
            properties={'i': i, 'name': f'p{i}'},
        )
        for i in range(20)
    ]
    original = Track(shapes)
    assert Track.from_polars(pl.DataFrame({'geometry': pl.Series(shapes, dtype=pl.Object)})) == original

    # Written with longitudes and latitudes as columns and read back
    frame = original.to_polars().with_columns(
        longitude=pl.Series([x.coordinate.longitude for x in original]),
        latitude=pl.Series([x.coordinate.latitude for x in original]),
    )
    restored = Track.from_polars(frame)
    # geometry_type names each row's class, so it is not a property
    _same_points(list(restored), _points_one_at_a_time(frame.drop('geometry_type')))
    assert [x.coordinate for x in restored] == [x.coordinate for x in original]
    assert [x.dt for x in restored] == [x.dt for x in original]
    assert [x._properties for x in restored] == [x._properties for x in original]
    assert all(x.start.tzinfo == _UTC_ZONE for x in restored)


def test_from_polars_creates_no_shapes():
    frame = _point_frame(5_000)
    fcol = FeatureCollection.from_polars(frame)
    eager = FeatureCollection(_points_one_at_a_time(frame))
    box = GeoBox(Coordinate(-5., 5.), Coordinate(5., -5.))
    window = TimeInterval(datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 1, 6, tzinfo=timezone.utc))

    def unchanged(value):
        assert fcol._shapes.created().sum() == 0
        return value

    assert unchanged(len(fcol)) == 5_000
    kept = unchanged(fcol.filter_by_intersection(box))
    assert 0 < len(kept) < len(fcol)
    assert len(kept) == len(eager.filter_by_intersection(box))
    assert unchanged(len(fcol.filter_by_dt(window))) == len(eager.filter_by_dt(window))
    assert unchanged(fcol.bounds) == eager.bounds
    assert_frame_equal(unchanged(fcol.to_polars()), eager.to_polars())
    assert_frame_equal(unchanged(kept.to_polars()), eager.filter_by_intersection(box).to_polars())
    assert unchanged(fcol._repr_html_()) == eager._repr_html_()


def test_from_polars_without_shapely(monkeypatch):
    import sys

    frame = _point_frame(1_000)
    expected = FeatureCollection(_points_one_at_a_time(frame))
    box = GeoBox(Coordinate(-5., 5.), Coordinate(5., -5.))

    # Every later import of shapely fails
    monkeypatch.setitem(sys.modules, 'shapely', None)
    fcol = FeatureCollection.from_polars(frame)
    kept = fcol.filter_by_intersection(box)
    assert_frame_equal(kept.to_polars(), expected.filter_by_intersection(box).to_polars())
    assert fcol._shapes.created().sum() == 0
    with pytest.raises(ImportError):
        kept.to_shapely()


def test_from_polars_modify_pickle_and_slice():
    import pickle

    frame = _point_frame(200)
    extra = GeoPoint(Coordinate(1., 1.), dt=datetime(2024, 1, 1, 12, tzinfo=timezone.utc))
    box = GeoBox(Coordinate(-5., 5.), Coordinate(5., -5.))

    for cls in (FeatureCollection, Track):
        source = frame if cls is FeatureCollection else frame.filter(pl.col('datetime_start').is_not_null())
        col = cls.from_polars(source)
        reference = cls(_points_one_at_a_time(source))
        _ = col._columns.envelopes, col._columns.has_dt

        # Pickled and sliced, still lazily held
        restored = pickle.loads(pickle.dumps(col))
        assert isinstance(restored._shapes, LazyPoints) and restored._shapes.created().sum() == 0
        _same_points(list(restored), list(reference))
        made = col._shapes[10]
        sliced = col._shapes[10:20]
        assert isinstance(sliced, LazyPoints)
        _same_points(list(sliced), list(reference)[10:20])
        # A slice carries over the shapes its rows already had
        assert sliced[0] is made

        existing = col[7]
        col.append(extra)
        reference.append(extra)
        # Modifying keeps the frame (step 2, phase 2.5) and the shapes already created
        assert isinstance(col._shapes, LazyPoints)
        assert any(x is existing for x in col)
        del col[5]
        del reference[5]
        _same_points([x for x in col if x != extra], [x for x in reference if x != extra])
        assert [x.dt for x in col.filter_by_intersection(box)] == [x.dt for x in reference.filter_by_intersection(box)]


def test_track_from_polars():
    frame = _point_frame(300)
    timed = frame.filter(pl.col('datetime_start').is_not_null())

    track = Track.from_polars(timed)
    assert isinstance(track, Track) and isinstance(track._shapes, LazyPoints)
    # Ordered by start time from the arrays, without creating a shape
    assert track._shapes.created().sum() == 0
    expected = sorted(_points_one_at_a_time(timed), key=lambda x: x.start)
    _same_points(list(track), expected)

    with pytest.raises(ValueError, match='must have an associated time value'):
        Track.from_polars(frame)


def test_from_polars_to_shapely_and_geopandas():
    frame = _point_frame(500)
    fcol = FeatureCollection.from_polars(frame)
    eager = FeatureCollection(_points_one_at_a_time(frame))

    assert list(shapely.to_wkb(fcol.to_shapely())) == list(shapely.to_wkb(eager.to_shapely()))
    assert fcol._shapes.created().sum() == 0

    left, right = fcol.to_geopandas(), eager.to_geopandas()
    assert list(left.geometry.to_wkb()) == list(right.geometry.to_wkb())
    pd.testing.assert_frame_equal(
        pd.DataFrame(left.drop(columns='geometry')).sort_index(axis=1),
        pd.DataFrame(right.drop(columns='geometry')).sort_index(axis=1),
    )
    assert left.crs == right.crs


def test_lazy_points_defaults():
    points = LazyPoints(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    assert points.type_names() == ['GeoPoint', 'GeoPoint']
    assert [x.dt for x in points] == [None, None] and [x.properties for x in points] == [{}, {}]
    assert list(shapely.to_wkt(points.take(np.array([1])).geometries)) == ['POINT (2 4)']


# crs on from_polars

def _to_3857(frame):
    """The frame with its longitude and latitude columns projected to EPSG:3857 by pyproj directly"""
    from pyproj import Transformer
    x, y = Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True).transform(
        frame['longitude'].to_numpy(), frame['latitude'].to_numpy()
    )
    return frame.with_columns(longitude=pl.Series(x), latitude=pl.Series(y))


def _to_4326(frame):
    from pyproj import Transformer
    lon, lat = Transformer.from_crs('EPSG:3857', 'EPSG:4326', always_xy=True).transform(
        frame['longitude'].to_numpy(), frame['latitude'].to_numpy()
    )
    return frame.with_columns(longitude=pl.Series(lon), latitude=pl.Series(lat))


@pytest.mark.parametrize('crs', [None, 'EPSG:4326', 'epsg:4326', 'OGC:CRS84'])
def test_from_polars_crs_default_unchanged(crs):
    frame = _point_frame(300)
    _same_points(list(FeatureCollection.from_polars(frame, crs=crs)), list(FeatureCollection.from_polars(frame)))


def test_from_polars_crs_default_needs_no_pyproj(monkeypatch):
    import sys

    frame = _point_frame(300)
    expected = list(FeatureCollection.from_polars(frame))
    monkeypatch.setitem(sys.modules, 'pyproj', None)
    for crs in (None, 'EPSG:4326', 'epsg:4326'):
        _same_points(list(FeatureCollection.from_polars(frame, crs=crs)), expected)


def test_from_polars_crs_projects_to_wgs84():
    projected = _to_3857(_point_frame(1_000))
    before = projected.clone()

    for source in (projected, projected.lazy()):
        fcol = FeatureCollection.from_polars(source, crs='EPSG:3857')
        assert fcol._shapes.created().sum() == 0
        _same_points(list(fcol), _points_one_at_a_time(_to_4326(projected)))

    # The caller's frame is unchanged
    assert_frame_equal(projected, before)


def test_from_polars_crs_creates_no_shapes():
    fcol = FeatureCollection.from_polars(_to_3857(_point_frame(500)), crs='EPSG:3857')
    fcol.bounds
    fcol.filter_by_dt(TimeInterval(datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 1, 6, tzinfo=timezone.utc)))
    assert fcol._shapes.created().sum() == 0


def test_from_polars_crs_geometry_column_of_shapes():
    shapes = [GeoPoint(Coordinate(-76.0, 37.0)), GeoCircle(Coordinate(-75.0, 38.0), 1_000)]
    frame = pl.DataFrame({'geometry': pl.Series(shapes, dtype=pl.Object)})

    fcol = FeatureCollection.from_polars(frame, crs='EPSG:3857')
    assert all(a is b for a, b in zip(fcol, shapes))


def test_from_polars_crs_track():
    timed = _to_3857(_point_frame(300).filter(pl.col('datetime_start').is_not_null()))

    track = Track.from_polars(timed, crs='EPSG:3857')
    assert isinstance(track, Track) and track._shapes.created().sum() == 0
    expected = sorted(_points_one_at_a_time(_to_4326(timed)), key=lambda x: x.start)
    _same_points(list(track), expected)

    with pytest.raises(ValueError, match='must have an associated time value'):
        Track.from_polars(_to_3857(_point_frame(300)), crs='EPSG:3857')


def test_from_polars_crs_empty_and_one_row():
    frame = _to_3857(_point_frame(10))
    assert len(FeatureCollection.from_polars(frame.head(0), crs='EPSG:3857')) == 0
    _same_points(
        list(FeatureCollection.from_polars(frame.head(1), crs='EPSG:3857')),
        _points_one_at_a_time(_to_4326(frame.head(1))),
    )


def test_from_polars_crs_antimeridian_and_poles():
    frame = pl.DataFrame({'longitude': [179.9, -180.0, 0.0, 0.0], 'latitude': [10.0, 10.0, 89.0, -89.0]})
    fcol = FeatureCollection.from_polars(_to_3857(frame), crs='EPSG:3857')
    for shape, (lon, lat) in zip(fcol, frame.iter_rows()):
        assert shape.coordinate.longitude == pytest.approx(lon, abs=1e-7)
        assert shape.coordinate.latitude == pytest.approx(lat, abs=1e-7)


def test_from_polars_crs_errors(monkeypatch):
    import sys
    from pyproj.exceptions import CRSError

    frame = _point_frame(5)
    with pytest.raises(CRSError):
        FeatureCollection.from_polars(frame, crs='not a crs')
    with pytest.raises(ValueError, match='EPSG:27700'):
        FeatureCollection.from_polars(pl.DataFrame({'longitude': [1e12], 'latitude': [1e12]}), crs='EPSG:27700')

    # Existing errors, with their existing messages
    with pytest.raises(TypeError, match='Expected a polars DataFrame or LazyFrame'):
        FeatureCollection.from_polars(frame.to_dict(as_series=False), crs='EPSG:3857')
    with pytest.raises(ValueError, match="missing 'latitude'"):
        FeatureCollection.from_polars(frame.drop('latitude'), crs='EPSG:3857')
    for value in (None, float('nan'), float('inf')):
        bad = pl.DataFrame({'longitude': [0.0, 1.0], 'latitude': [0.0, value]}, strict=False)
        with pytest.raises(ValueError, match='may not be missing, NaN or infinite'):
            FeatureCollection.from_polars(bad, crs='EPSG:3857')

    monkeypatch.setitem(sys.modules, 'pyproj', None)
    with pytest.raises(ImportError, match=r'geostructures\[proj\]'):
        FeatureCollection.from_polars(frame, crs='EPSG:3857')

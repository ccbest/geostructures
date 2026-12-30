"""
Collections read from shapely/geopandas create their shapes on demand, and
exports build shapely geometries from arrays. These tests hold both to the
behavior of the previous implementations, which went through WKT text one
shape at a time (reproduced here as references).
"""
from datetime import datetime, timedelta, timezone
import random

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from geostructures import (
    Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPoint,
    GeoPolygon, GeoRing, MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon, Track
)
from geostructures._columnar import ShapeColumns
from geostructures._shapely_io import (
    LazyShapes, as_geometry_array, shape_from_shapely, shapes_to_shapely
)
from geostructures.time import TimeInterval, _TimeColumns
from tests.functions import assert_shape_equivalence
from tests.test_columnar import _random_shapes


_CONV_MAP = {
    'Point': GeoPoint,
    'LineString': GeoLineString,
    'Polygon': GeoPolygon,
    'MultiPoint': MultiGeoPoint,
    'MultiLineString': MultiGeoLineString,
    'MultiPolygon': MultiGeoPolygon,
}


def _signature(shape):
    """Everything that identifies a shape: type, exact coordinates and structure, time, properties"""
    def coords(seq):
        return tuple((c.longitude, c.latitude, c.z, c.m) for c in seq)

    if isinstance(shape, GeoPoint):
        geometry = coords([shape.coordinate])
    elif isinstance(shape, GeoLineString):
        geometry = coords(shape.vertices)
    elif isinstance(shape, GeoPolygon):
        geometry = (coords(shape.outline), tuple(_signature(h) for h in shape.holes))
    else:
        geometry = tuple(_signature(x) for x in shape.geoshapes)
    return type(shape).__name__, geometry, shape.dt, repr(shape._properties)


def _old_from_geopandas(df, time_start_field='datetime_start', time_end_field='datetime_end'):
    """
    The previous FeatureCollection.from_geopandas, shape by shape via WKT - with
    its missing-time handling fixed (NaT is truthy, so a start without an end
    used to become a TimeInterval ending at NaT rather than an instant)
    """
    def _get_dt(rec):
        dt_start, dt_end = rec.get(time_start_field), rec.get(time_end_field)
        dt_start = dt_start if isinstance(dt_start, datetime) and not pd.isnull(dt_start) else None
        dt_end = dt_end if isinstance(dt_end, datetime) and not pd.isnull(dt_end) else None
        if dt_start is None and dt_end is None:
            return None
        if dt_start is None or dt_end is None or dt_start == dt_end:
            return dt_start or dt_end
        return TimeInterval(dt_start, dt_end)

    prop_fields = [x for x in df.columns if x not in (time_start_field, time_end_field, 'geometry')]
    shapes = []
    for record in df.to_dict('records'):
        props = {k: v for k, v in record.items() if k in prop_fields}
        shapes.append(_CONV_MAP[record['geometry'].geom_type].from_wkt(
            record['geometry'].wkt, dt=_get_dt(record), properties=props
        ))
    return shapes


def _old_to_geopandas(shapes):
    """The previous CollectionBase.to_geopandas"""
    keys = set(_key for x in shapes for _key in x.properties.keys())
    return gpd.GeoDataFrame(
        data=pd.DataFrame([{key: x.properties.get(key) for key in keys} for x in shapes]),
        geometry=gpd.GeoSeries.from_wkt([x.to_wkt() for x in shapes])
    )


def _nice(rnd, low, high):
    # Multiples of 1/8 print exactly in WKT, so the old WKT path is exact too
    return rnd.randint(int(low * 8), int(high * 8)) / 8


def _random_geometries(rnd, n):
    """Mixed geometries, including Z/M values, holes, clockwise rings and out-of-range coordinates"""
    def coord(dims):
        lon = _nice(rnd, -200, 200) if rnd.random() < 0.1 else _nice(rnd, -20, 20)
        lat = _nice(rnd, -20, 20)
        return (lon, lat, *(_nice(rnd, 0, 10) for _ in range(dims - 2)))

    def ring(dims, cx, cy, size, clockwise):
        pts = [(cx - size, cy - size), (cx + size, cy - size), (cx + size, cy + size), (cx - size, cy + size)]
        if clockwise:
            pts = pts[::-1]
        pts = [(*p, *(_nice(rnd, 0, 10) for _ in range(dims - 2))) for p in pts]
        return [*pts, pts[0]]

    def polygon(dims):
        cx, cy = _nice(rnd, -20, 20), _nice(rnd, -20, 20)
        holes = [ring(dims, cx, cy, 0.5, rnd.random() < 0.5)] if rnd.random() < 0.4 else []
        return shapely.Polygon(ring(dims, cx, cy, 2, rnd.random() < 0.5), holes)

    geometries = []
    for _ in range(n):
        dims = rnd.choice([2, 2, 2, 3])
        kind = rnd.random()
        if kind < 0.4:
            geom = shapely.Point(coord(dims))
        elif kind < 0.55:
            geom = shapely.LineString([coord(dims) for _ in range(rnd.randint(2, 5))])
        elif kind < 0.75:
            geom = polygon(dims)
        elif kind < 0.85:
            geom = shapely.MultiPoint([coord(dims) for _ in range(rnd.randint(1, 4))])
        elif kind < 0.92:
            geom = shapely.MultiLineString([[coord(dims) for _ in range(3)] for _ in range(2)])
        else:
            geom = shapely.MultiPolygon([polygon(dims) for _ in range(2)])
        geometries.append(geom)

    # M values, via WKT
    geometries += [
        shapely.from_wkt('POINT M (1 2 3)'),
        shapely.from_wkt('POINT ZM (1 2 3 4)'),
        shapely.from_wkt('LINESTRING M (0 0 1, 1 1 2)'),
        shapely.from_wkt('POLYGON M ((0 0 1, 1 0 2, 1 1 3, 0 0 1))'),
    ]
    return geometries


_T0 = datetime(2020, 1, 1, tzinfo=timezone.utc)


def _random_dataframe(rnd, n):
    geometries = _random_geometries(rnd, n)
    starts, ends = [], []
    for _ in geometries:
        roll = rnd.random()
        start = _T0 + timedelta(hours=rnd.randint(0, 5))
        if roll < 0.2:
            starts.append(None)
            ends.append(None)
        elif roll < 0.4:
            starts.append(start)
            ends.append(None)
        elif roll < 0.5:
            starts.append(start)
            ends.append(start)
        else:
            starts.append(start)
            ends.append(start + timedelta(hours=rnd.randint(1, 3)))
    return gpd.GeoDataFrame(
        {
            'speed': [rnd.random() for _ in geometries],
            'label': [rnd.choice(['a', 'b', None]) for _ in geometries],
            'count': [rnd.randint(0, 9) for _ in geometries],
            'datetime_start': pd.to_datetime(starts, utc=True),
            'datetime_end': pd.to_datetime(ends, utc=True),
        },
        geometry=geometries,
    )


@pytest.mark.parametrize('seed', range(3))
def test_shape_from_shapely_matches_wkt_path(seed):
    rnd = random.Random(seed)
    for geom in _random_geometries(rnd, 200):
        expected = _CONV_MAP[geom.geom_type].from_wkt(geom.wkt)
        assert _signature(shape_from_shapely(geom)) == _signature(expected), geom.wkt


def test_shape_from_shapely_is_exact():
    # GEOS doesn't always write enough digits to round-trip a float through WKT
    xy = np.random.default_rng(0).uniform(-1, 1, (2_000, 2))
    for (x, y), geom in zip(xy.tolist(), shapely.points(xy)):
        coord = shape_from_shapely(geom).coordinate
        assert (coord.longitude, coord.latitude) == (x, y)


@pytest.mark.parametrize('seed', range(3))
def test_from_geopandas_matches_previous_implementation(seed):
    df = _random_dataframe(random.Random(seed), 200)
    expected = [_signature(x) for x in _old_from_geopandas(df)]

    fcol = FeatureCollection.from_geopandas(df)
    assert isinstance(fcol._shapes, LazyShapes)
    assert [_signature(x) for x in fcol] == expected
    # The same row is always the same object
    assert all(x is y for x, y in zip(fcol, fcol))

    timed = df[df['datetime_start'].notna()]
    expected_track = sorted(_old_from_geopandas(timed), key=lambda x: x.start)
    assert [_signature(x) for x in Track.from_geopandas(timed)] == \
        [_signature(x) for x in expected_track]

    with pytest.raises(ValueError, match='must have an associated time value'):
        Track.from_geopandas(df)


@pytest.mark.parametrize('seed', range(3))
def test_lazy_columns_match_shape_columns(seed):
    df = _random_dataframe(random.Random(seed), 300)
    lazy = ShapeColumns(FeatureCollection.from_geopandas(df)._shapes)
    eager = ShapeColumns(_old_from_geopandas(df))

    np.testing.assert_array_equal(lazy.is_point, eager.is_point)
    np.testing.assert_array_equal(lazy.point_coords, eager.point_coords)
    np.testing.assert_array_equal(lazy.envelopes, eager.envelopes)
    np.testing.assert_array_equal(lazy.has_dt, eager.has_dt)
    for lazy_times, eager_times in zip(lazy._times[:2], eager._times[:2]):
        np.testing.assert_array_equal(lazy_times, eager_times)


@pytest.mark.parametrize('seed', range(3))
def test_lazy_filters_match_eager(seed):
    rnd = random.Random(seed)
    df = _random_dataframe(rnd, 300)
    lazy = FeatureCollection.from_geopandas(df)
    eager = FeatureCollection(_old_from_geopandas(df))
    lazy_rows = {id(x): i for i, x in enumerate(lazy)}
    eager_rows = {id(x): i for i, x in enumerate(eager)}

    queries = [
        GeoBox(Coordinate(-10., 10.), Coordinate(10., -10.)),
        GeoPolygon([Coordinate(0., 0.), Coordinate(15., 0.), Coordinate(15., 15.), Coordinate(0., 0.)]),
        GeoCircle(Coordinate(0., 0.), 800_000, dt=TimeInterval(_T0, _T0 + timedelta(hours=3))),
    ]
    for query in queries:
        for method in ('filter_by_intersection', 'filter_contained_by', 'filter_contains'):
            assert [lazy_rows[id(x)] for x in getattr(lazy, method)(query)] == \
                [eager_rows[id(x)] for x in getattr(eager, method)(query)], (method, query)
        assert lazy.intersects(query) == eager.intersects(query)

    window = TimeInterval(_T0 + timedelta(hours=1), _T0 + timedelta(hours=3))
    assert [lazy_rows[id(x)] for x in lazy.filter_by_dt(window)] == \
        [eager_rows[id(x)] for x in eager.filter_by_dt(window)]


def test_point_workflows_create_few_shapes():
    n = 5_000
    xy = np.random.default_rng(0).uniform(-10, 10, (n, 2))
    df = gpd.GeoDataFrame(
        {'datetime_start': pd.date_range('2020-01-01', periods=n, freq='s', tz='UTC')},
        geometry=shapely.points(xy),
    )
    track = Track.from_geopandas(df)
    filtered = track.filter_by_intersection(GeoBox(Coordinate(0., 1.), Coordinate(1., 0.)))
    filtered = filtered[datetime(2020, 1, 1):datetime(2020, 1, 1, 1)]
    out = filtered.to_geopandas()

    assert len(out) == len(filtered) > 0
    # Nothing above needed a shape object
    assert not track._shapes.created().any()

    # Indexing creates just that shape. Points held as arrays give a subset
    # its own cache of created shapes (the parent's stays as it was), so the
    # count is across the two together
    _ = filtered[0]
    assert track._shapes.created().sum() + filtered._shapes.created().sum() == 1


@pytest.mark.parametrize('seed', range(3))
def test_to_shapely_matches_shapes(seed):
    shapes, _ = _random_shapes(random.Random(seed), 300)
    shapes += [
        GeoPoint(Coordinate(1., 2., z=3.)),
        GeoLineString([Coordinate(0., 0., z=1.), Coordinate(1., 1., z=2.)]),
        GeoPolygon([
            Coordinate(0., 0., z=1.), Coordinate(1., 0., z=1.),
            Coordinate(1., 1., z=1.), Coordinate(0., 0., z=1.)
        ]),
        GeoRing(Coordinate(0., 0.), 1_000, 2_000),
        GeoRing(Coordinate(0., 0.), 1_000, 2_000, angle_min=0, angle_max=90),
        GeoEllipse(Coordinate(0., 0.), 2_000, 1_000, 45),
        GeoPoint(Coordinate(1., 2., m=3.)),
    ]
    # Compare against fresh copies, since conversion caches on the shapes
    expected = [shapely.to_wkb(x.copy().to_shapely()) for x in shapes]

    converted = FeatureCollection(shapes).to_shapely()
    assert [shapely.to_wkb(x) for x in converted] == expected
    # And each shape's own to_shapely() now returns the same geometry
    assert all(x.to_shapely() is g for x, g in zip(shapes, converted))


@pytest.mark.parametrize('seed', range(3))
def test_lazy_to_shapely_matches_shapes(seed):
    df = _random_dataframe(random.Random(seed), 300)
    expected = [shapely.to_wkb(x.to_shapely()) for x in _old_from_geopandas(df)]
    assert [shapely.to_wkb(x) for x in FeatureCollection.from_geopandas(df).to_shapely()] == expected


@pytest.mark.parametrize('seed', range(3))
def test_to_geopandas_matches_previous_implementation(seed):
    rnd = random.Random(seed)
    df = _random_dataframe(rnd, 200)
    shapes, _ = _random_shapes(rnd, 100)
    shapes += [GeoPoint(Coordinate(1., 2., m=3.)), GeoLineString([Coordinate(0., 0., z=1., m=2.), Coordinate(1., 1., z=1., m=2.)])]

    for collection, reference in (
        (FeatureCollection.from_geopandas(df), _old_from_geopandas(df)),
        (FeatureCollection([x.copy() for x in shapes]), shapes),
    ):
        actual, expected = collection.to_geopandas(), _old_to_geopandas(reference)
        # The previous column order came from a set; it is now fixed (data, times, geometry)
        assert set(actual.columns) == set(expected.columns)
        pd.testing.assert_frame_equal(
            pd.DataFrame(actual.drop(columns='geometry')),
            pd.DataFrame(expected[list(actual.columns)].drop(columns='geometry')),
        )
        # The previous implementation went via to_wkt(), which rounds to 12
        # decimal places; geometries now carry the shapes' exact coordinates.
        # Full GeoRings are excluded: their to_wkt() and to_shapely() draw
        # different rings, and geometries now consistently follow to_shapely()
        # (checked in test_to_shapely_matches_shapes)
        comparable = np.array([
            not (isinstance(x, GeoRing) and x.angle_min == 0 and x.angle_max == 360)
            for x in reference
        ])
        assert list(actual.geometry.geom_type) == list(expected.geometry.geom_type)
        assert list(actual.geometry.has_z) == list(expected.geometry.has_z)
        assert shapely.equals_exact(
            actual.geometry.values[comparable], expected.geometry.values[comparable],
            tolerance=1e-11
        ).all()


def test_from_geopandas_geometry_only():
    df = gpd.GeoDataFrame(geometry=[shapely.Point(0, 1), shapely.Point(1, 2)])
    assert list(FeatureCollection.from_geopandas(df)) == \
        [GeoPoint(Coordinate(0., 1.)), GeoPoint(Coordinate(1., 2.))]


def test_from_shapely_inputs():
    geometries = [shapely.Point(0, 1), shapely.LineString([(0, 0), (1, 1)])]
    expected = [GeoPoint(Coordinate(0., 1.)), GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.)])]

    for source in (
        shapely.GeometryCollection(geometries),
        geometries,
        np.array(geometries, dtype=object),
        gpd.GeoSeries(geometries),
    ):
        assert list(FeatureCollection.from_shapely(source)) == expected


def test_from_shapely_rejects_unconvertible():
    for bad in (
        [None],
        [shapely.Point()],
        [shapely.GeometryCollection([shapely.Point(0, 0)])],
        [shapely.LinearRing([(0, 0), (1, 0), (1, 1), (0, 0)])],
        [shapely.Point(float('nan'), 0)],
    ):
        with pytest.raises(ValueError):
            FeatureCollection.from_shapely(bad)


def test_time_filters_floor_nanoseconds():
    # pandas Timestamps carry nanoseconds, which TimeInterval floors to microseconds
    base = pd.Timestamp('2020-01-01', tz='UTC')
    times = [base + pd.Timedelta(nanoseconds=n) for n in (0, 1, 500, 999, 1_000, 1_001)]
    shapes = [GeoPoint(Coordinate(0., 0.), dt=t) for t in times]
    shapes += [GeoPoint(Coordinate(0., 0.), dt=TimeInterval(a, b)) for a in times for b in times if a < b]
    fcol = FeatureCollection(shapes)

    for start in times:
        for end in times:
            if end < start:
                continue
            query = TimeInterval(start, end)
            assert [id(x) for x in fcol.filter_by_dt(query)] == \
                [id(x) for x in shapes if query.intersects(x.dt)]

    assert GeoPoint(Coordinate(0., 0.), dt=times[3]).dt == GeoPoint(Coordinate(0., 0.), dt=base).dt
    assert GeoPoint(Coordinate(0., 0.), dt=times[3]).dt != GeoPoint(Coordinate(0., 0.), dt=times[4]).dt

    track = Track(shapes)
    for t in times:
        t_floor = t.floor('us')
        assert [id(x) for x in track[t:]] == [id(x) for x in track if t_floor <= x.start]
        assert [id(x) for x in track[:t]] == [id(x) for x in track if x.end < t_floor]


def test_lazy_shapes_take_shares_created_shapes():
    lazy = LazyShapes(np.array([shapely.Point(0, 0), shapely.Point(1, 1)], dtype=object))
    subset = lazy.take(np.array([1]))
    assert subset[0] is lazy[1]
    assert lazy.created().tolist() == [False, True]
    assert lazy[-1] is lazy[1]
    assert list(lazy[1:]) == [lazy[1]]
    assert list(lazy.take(np.array([False, True]))) == [lazy[1]]


def test_shapes_to_shapely_empty():
    assert len(shapes_to_shapely([])) == 0
    assert len(FeatureCollection([]).to_geopandas()) == 0


def test_from_geopandas_time_columns():
    from zoneinfo import ZoneInfo

    paris = ZoneInfo('Europe/Paris')
    points = [shapely.Point(0, 0)] * 4
    starts = pd.Series(pd.to_datetime(['2020-01-01', '2020-01-02', None, None])).dt.tz_localize(paris)
    ends = pd.Series(pd.to_datetime(['2020-01-03', None, '2020-01-04', None]))   # naive: UTC
    df = gpd.GeoDataFrame({'datetime_start': starts, 'datetime_end': ends, 'x': range(4)}, geometry=points)
    fcol = FeatureCollection.from_geopandas(df)

    assert fcol[0].dt == TimeInterval(datetime(2020, 1, 1, tzinfo=paris), datetime(2020, 1, 3))
    assert fcol[0].start.tzinfo is paris and fcol[0].end.tzinfo is timezone.utc
    # A single endpoint becomes an instant, in that endpoint's timezone
    assert fcol[1].dt == TimeInterval(datetime(2020, 1, 2, tzinfo=paris), datetime(2020, 1, 2, tzinfo=paris))
    assert fcol[1].end.tzinfo is paris
    assert fcol[2].dt == TimeInterval(datetime(2020, 1, 4), datetime(2020, 1, 4))
    assert fcol[3].dt is None
    assert [x.properties.get('x') for x in fcol] == [0, 1, 2, 3]

    # Object columns of python datetimes (and non-datetimes, which are ignored)
    df = gpd.GeoDataFrame(
        {'datetime_start': [datetime(2020, 1, 1, tzinfo=paris), datetime(2020, 1, 1), 'n/a', None]},
        geometry=points
    )
    fcol = FeatureCollection.from_geopandas(df)
    assert fcol[0].start == datetime(2020, 1, 1, tzinfo=paris) and fcol[0].start.tzinfo is paris
    assert fcol[1].start == datetime(2020, 1, 1, tzinfo=timezone.utc)
    assert fcol[2].dt is None and fcol[3].dt is None
    assert FeatureCollection.from_geopandas(df).filter_by_dt(datetime(2020, 1, 1)).geoshapes == (fcol[1],)

    df = gpd.GeoDataFrame(
        {'datetime_start': pd.to_datetime(['2020-01-02']), 'datetime_end': pd.to_datetime(['2020-01-01'])},
        geometry=points[:1]
    )
    with pytest.raises(ValueError):
        FeatureCollection.from_geopandas(df)


def test_lazy_collection_mutation():
    full = _random_dataframe(random.Random(3), 200)
    extra = GeoPoint(Coordinate(1., 1.), dt=_T0)
    window = TimeInterval(_T0, _T0 + timedelta(hours=3))
    area = GeoBox(Coordinate(-20., 20.), Coordinate(20., -20.))

    for cls in (FeatureCollection, Track):
        df = full
        if cls is Track:
            df = full[full['datetime_start'].notna() | full['datetime_end'].notna()]
        expected = list(_old_from_geopandas(df))
        col = cls.from_geopandas(df)
        _ = col._columns.envelopes, col._columns.has_dt
        reference = cls(expected)
        col.append(extra)
        reference.append(extra)
        del col[5]
        del reference[5]
        assert len(col) == len(reference)
        assert [x.to_wkt() for x in col] == [x.to_wkt() for x in reference]
        assert [x.dt for x in col] == [x.dt for x in reference]
        assert [x.to_wkt() for x in col.filter_by_intersection(area)] == \
            [x.to_wkt() for x in reference.filter_by_intersection(area)]
        assert [x.dt for x in col.filter_by_dt(window)] == [x.dt for x in reference.filter_by_dt(window)]


def _lazy_collection(df, cls=FeatureCollection):
    """
    A collection holding the dataframe's rows as shapes created on demand, with
    the times and properties _old_from_geopandas gives them
    """
    reference = _old_from_geopandas(df)
    return cls._from_lazy(LazyShapes(
        as_geometry_array(df.geometry.values),
        _TimeColumns.from_intervals([x.dt for x in reference]),
        [x._properties for x in reference],
    ))


@pytest.mark.parametrize('seed', range(3))
def test_lazily_held_columns_match_shape_columns(seed):
    df = _random_dataframe(random.Random(seed), 300)
    collection = _lazy_collection(df)
    lazy = ShapeColumns(collection._shapes)
    eager = ShapeColumns(_old_from_geopandas(df))

    # Read from the source arrays; only points outside Coordinate's range
    # (which wraps them) need their shape
    np.testing.assert_array_equal(lazy.is_point, eager.is_point)
    np.testing.assert_array_equal(lazy.point_coords, eager.point_coords)
    np.testing.assert_array_equal(lazy.has_dt, eager.has_dt)
    for lazy_times, eager_times in zip(lazy._times[:2], eager._times[:2]):
        np.testing.assert_array_equal(lazy_times, eager_times)
    created = collection._shapes.created()
    assert 0 < created.sum() < lazy.is_point.sum()
    assert not created[~lazy.is_point].any()

    np.testing.assert_array_equal(lazy.envelopes, eager.envelopes)


@pytest.mark.parametrize('seed', range(3))
def test_lazily_held_filters_match_eager(seed):
    df = _random_dataframe(random.Random(seed), 300)
    lazy = _lazy_collection(df)
    assert isinstance(lazy._shapes, LazyShapes)
    eager = FeatureCollection(_old_from_geopandas(df))
    eager_rows = {id(x): i for i, x in enumerate(eager)}

    def rows(subset):
        # Subsets share the source's shapes, so a row is always the same object
        assert isinstance(subset._shapes, LazyShapes)
        positions = {id(x): i for i, x in enumerate(lazy)}
        return [positions[id(x)] for x in subset]

    queries = [
        GeoBox(Coordinate(-10., 10.), Coordinate(10., -10.)),
        GeoPolygon([Coordinate(0., 0.), Coordinate(15., 0.), Coordinate(15., 15.), Coordinate(0., 0.)]),
        GeoCircle(Coordinate(0., 0.), 800_000, dt=TimeInterval(_T0, _T0 + timedelta(hours=3))),
    ]
    for query in queries:
        for method in ('filter_by_intersection', 'filter_contained_by', 'filter_contains'):
            expected = [eager_rows[id(x)] for x in getattr(eager, method)(query)]
            assert rows(getattr(lazy, method)(query)) == expected, (method, query)
        assert lazy.intersects(query) == eager.intersects(query)

    window = TimeInterval(_T0 + timedelta(hours=1), _T0 + timedelta(hours=3))
    assert rows(lazy.filter_by_dt(window)) == [eager_rows[id(x)] for x in eager.filter_by_dt(window)]

    assert [_signature(x) for x in lazy] == [_signature(x) for x in eager]
    assert all(x is y for x, y in zip(lazy, lazy))
    assert lazy[5] in lazy


def test_point_filter_creates_no_shapes():
    xy = np.random.default_rng(0).uniform(-10, 10, (5_000, 2))
    fcol = FeatureCollection.from_shapely(shapely.points(xy))
    filtered = fcol.filter_by_intersection(GeoBox(Coordinate(0., 1.), Coordinate(1., 0.)))
    exported = filtered.to_shapely()

    assert len(exported) == len(filtered) > 0
    # Nothing above needed a shape object
    assert fcol._shapes.created().sum() == 0

    # Indexing creates just that shape. Points held as arrays give a subset
    # its own cache of created shapes (the parent's stays as it was), so the
    # count is across the two together
    _ = filtered[0]
    assert fcol._shapes.created().sum() + filtered._shapes.created().sum() == 1


@pytest.mark.parametrize('seed', range(3))
def test_lazily_held_to_shapely_matches_shapes(seed):
    df = _random_dataframe(random.Random(seed), 300)
    expected = [shapely.to_wkb(x.to_shapely()) for x in _old_from_geopandas(df)]
    polygons = [i for i, x in enumerate(df.geometry) if x.geom_type == 'Polygon']

    collection = _lazy_collection(df)
    # A shape converted before the collection keeps the geometry it returned
    cached = collection[polygons[0]].to_shapely()

    converted = collection.to_shapely()
    assert [shapely.to_wkb(x) for x in converted] == expected
    assert converted[polygons[0]] is cached
    # And each shape's own to_shapely() returns the geometry the collection returned
    assert all(collection[i].to_shapely() is converted[i] for i in polygons)


def test_shapes_to_shapely_mixed_dimensions():
    # Shapes mixing 2D and 3D coordinates are left to their own to_shapely()
    def shapes():
        return [
            MultiGeoPoint([GeoPoint(Coordinate(0., 0., z=1.)), GeoPoint(Coordinate(1., 1.))]),
            MultiGeoLineString([
                GeoLineString([Coordinate(0., 0., z=1.), Coordinate(1., 1., z=1.)]),
                GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.)]),
            ]),
            GeoPolygon(
                [
                    Coordinate(0., 0., z=1.), Coordinate(4., 0., z=1.),
                    Coordinate(4., 4., z=1.), Coordinate(0., 0., z=1.)
                ],
                holes=[GeoPolygon([
                    Coordinate(1., .5), Coordinate(2., .5), Coordinate(2., 1.5), Coordinate(1., .5)
                ])],
            ),
            MultiGeoPolygon([
                GeoPolygon([
                    Coordinate(0., 0., z=1.), Coordinate(1., 0., z=1.),
                    Coordinate(1., 1., z=1.), Coordinate(0., 0., z=1.)
                ]),
                GeoPolygon([
                    Coordinate(5., 5.), Coordinate(6., 5.), Coordinate(6., 6.), Coordinate(5., 5.)
                ]),
            ]),
        ]

    expected = [shapely.to_wkb(x.to_shapely()) for x in shapes()]
    assert [shapely.to_wkb(x) for x in shapes_to_shapely(shapes())] == expected

    # ...including where that fails
    for unconvertible in (
        GeoLineString([Coordinate(0., 0., z=1.), Coordinate(1., 1.)]),
        GeoPolygon([
            Coordinate(0., 0., z=1.), Coordinate(1., 0.), Coordinate(1., 1.), Coordinate(0., 0., z=1.)
        ]),
    ):
        with pytest.raises(ValueError):
            unconvertible.copy().to_shapely()
        with pytest.raises(ValueError):
            shapes_to_shapely([unconvertible])


def test_as_geometry_array_requires_one_dimension():
    with pytest.raises(ValueError, match='one-dimensional'):
        as_geometry_array(shapely.points([[[0., 1.]], [[2., 3.]]]))


def test_shape_from_shapely_rejects_unsupported():
    with pytest.raises(ValueError, match='Unrecognized geometry type'):
        shape_from_shapely(shapely.LinearRing([(0, 0), (1, 0), (1, 1), (0, 0)]))


def test_lazy_shapes_properties_at_and_created():
    plus_one = timezone(timedelta(hours=1))
    interval = TimeInterval(datetime(2020, 1, 1, tzinfo=plus_one), datetime(2020, 1, 2, tzinfo=timezone.utc))
    properties = [{'name': 'a'}, None, {'name': 'c'}]
    lazy = LazyShapes(
        as_geometry_array(shapely.points([[0., 0.], [1., 1.], [2., 2.]])),
        _TimeColumns.from_intervals([interval, None, None]),
        properties,
    )
    assert lazy.created().tolist() == [False, False, False]

    # What each shape's .properties will be, without creating the shape
    assert lazy.properties_at(0) == {
        'name': 'a', 'datetime_start': interval.start, 'datetime_end': interval.end
    }
    assert lazy.properties_at(0)['datetime_start'].tzinfo == plus_one
    assert lazy.properties_at(1) == {}
    assert lazy.properties_at(2) == {'name': 'c'}
    assert properties[0] == {'name': 'a'}
    assert lazy.created().tolist() == [False, False, False]

    assert [lazy.properties_at(i) for i in range(3)] == [x.properties for x in lazy]
    assert lazy.created().tolist() == [True, True, True]

    # Subsets report their own rows
    lazy = LazyShapes(as_geometry_array(shapely.points([[0., 0.], [1., 1.], [2., 2.]])), None, properties)
    subset = lazy.take(np.array([2, 0]))
    assert subset.properties_at(0) == {'name': 'c'} and subset.properties_at(1) == {'name': 'a'}
    _ = subset[0]
    assert subset.created().tolist() == [True, False]
    assert lazy.created().tolist() == [False, False, True]


def test_track_from_lazy_shapes():
    df = _random_dataframe(random.Random(1), 200)
    timed = df[df['datetime_start'].notna()]

    track = _lazy_collection(timed, Track)
    assert isinstance(track, Track) and isinstance(track._shapes, LazyShapes)
    # Ordered by start time from the arrays, without creating a shape
    assert not track._shapes.created().any()
    expected = sorted(_old_from_geopandas(timed), key=lambda x: x.start)
    assert [_signature(x) for x in track] == [_signature(x) for x in expected]

    with pytest.raises(ValueError, match='must have an associated time value'):
        _lazy_collection(df, Track)
    with pytest.raises(ValueError, match='must have an associated time value'):
        Track.from_shapely([shapely.Point(0, 1)])


def test_lazily_held_collection_mutation():
    full = _random_dataframe(random.Random(3), 200)
    extra = GeoPoint(Coordinate(1., 1.), dt=_T0)
    window = TimeInterval(_T0, _T0 + timedelta(hours=3))
    area = GeoBox(Coordinate(-20., 20.), Coordinate(20., -20.))

    for cls in (FeatureCollection, Track):
        df = full
        if cls is Track:
            df = full[full['datetime_start'].notna() | full['datetime_end'].notna()]
        col = _lazy_collection(df, cls)
        _ = col._columns.envelopes, col._columns.has_dt
        reference = cls(_old_from_geopandas(df))
        existing = col[7]

        col.append(extra)
        reference.append(extra)
        # Modifying creates every shape, keeping those already created
        assert isinstance(col._shapes, list)
        assert any(x is existing for x in col)
        del col[5]
        del reference[5]

        assert len(col) == len(reference)
        assert [_signature(x) for x in col] == [_signature(x) for x in reference]
        in_area = [_signature(x) for x in reference.filter_by_intersection(area)]
        assert [_signature(x) for x in col.filter_by_intersection(area)] == in_area
        assert [x.dt for x in col.filter_by_dt(window)] == [x.dt for x in reference.filter_by_dt(window)]


def test_from_geopandas_rejects_unconvertible():
    for bad in (None, shapely.Point(), shapely.Point(float('nan'), 0)):
        df = gpd.GeoDataFrame({'x': [1, 2]}, geometry=[shapely.Point(0, 1), bad])
        with pytest.raises(ValueError):
            FeatureCollection.from_geopandas(df)


def test_from_geopandas_reprojects_lazily():
    xy = np.random.default_rng(0).uniform(-10, 10, (50, 2))
    wgs84 = gpd.GeoDataFrame({'x': range(50)}, geometry=shapely.points(xy), crs='EPSG:4326')
    projected = wgs84.to_crs('EPSG:3857')

    fcol = FeatureCollection.from_geopandas(projected)
    assert isinstance(fcol._shapes, LazyShapes) and not fcol._shapes.created().any()
    coords = np.array([[x.coordinate.longitude, x.coordinate.latitude] for x in fcol])
    np.testing.assert_allclose(coords, xy, atol=1e-9)
    assert [x.properties['x'] for x in fcol] == list(range(50))


def test_geopandas_helpers_create_no_shapes():
    df = _random_dataframe(random.Random(5), 200)
    reference = _old_from_geopandas(df)
    fcol = FeatureCollection.from_geopandas(df)

    assert fcol._row_properties() == [x.properties for x in reference]
    assert fcol._rows_with_m() == [i for i, x in enumerate(reference) if x.has_m]
    # The comparison above means something only if some rows carry M values and some don't
    assert 0 < len(fcol._rows_with_m()) < len(fcol)
    assert fcol._shapes.created().sum() == 0

    # Rows already created report their shape's own properties
    created = fcol[3]
    assert fcol._row_properties()[3] == created.properties
    assert fcol._shapes.created().sum() == 1

    eager = FeatureCollection(reference)
    assert eager._row_properties() == [x.properties for x in reference]
    assert eager._rows_with_m() == fcol._rows_with_m()


def test_geopandas_round_trip_is_exact():
    xy = np.random.default_rng(0).uniform(-10, 10, (2_000, 2))
    df = gpd.GeoDataFrame({'x': range(2_000)}, geometry=shapely.points(xy), crs='EPSG:4326')

    out = FeatureCollection.from_geopandas(df).to_geopandas()
    assert out.crs == 'EPSG:4326'
    np.testing.assert_array_equal(shapely.get_coordinates(out.geometry.values), xy)

    # M values, which shapely geometries can't carry, survive via WKT
    with_m = FeatureCollection([GeoPoint(Coordinate(1., 2., m=3.)), GeoPoint(Coordinate(4., 5.))])
    geometries = with_m.to_geopandas().geometry
    assert geometries[0].wkt == 'POINT M (1 2 3)' and geometries[1].wkt == 'POINT (4 5)'


def test_geopandas_empty_frame():
    empty = gpd.GeoDataFrame(
        {
            'x': pd.Series([], dtype='int64'),
            'datetime_start': pd.to_datetime([], utc=True),
            'datetime_end': pd.to_datetime([], utc=True),
        },
        geometry=gpd.GeoSeries([], crs='EPSG:4326'),
    )
    # With property and time columns, with a geometry column only, and in a projected CRS
    for df in (empty, empty[['geometry']], empty.to_crs('EPSG:3857')):
        for cls in (FeatureCollection, Track):
            fcol = cls.from_geopandas(df)
            assert len(fcol) == 0 and list(fcol) == []
            assert fcol._row_properties() == [] and fcol._rows_with_m() == []
            assert len(fcol.to_shapely()) == 0

            out = fcol.to_geopandas()
            assert len(out) == 0 and out.crs == 'EPSG:4326'
            assert len(cls.from_geopandas(out)) == 0


def test_from_ragged_array_creates_no_shapes():
    coords = np.array([[float(i), 1.] for i in range(1_000)])
    fcol = FeatureCollection.from_ragged_array(shapely.GeometryType.POINT, coords)

    assert len(fcol) == 1_000
    assert fcol._shapes.created().sum() == 0
    assert fcol[3] == GeoPoint(Coordinate(3., 1.))


def test_ragged_array_round_trip():
    for shapes in (
        [GeoPoint(Coordinate(float(i), 1.)) for i in range(5)],
        [GeoPolygon([
            Coordinate(i, 0.), Coordinate(i + 1., 0.), Coordinate(i + 1., 1.), Coordinate(i, 0.)
        ]) for i in range(3)],
    ):
        fcol = FeatureCollection(shapes)
        geometry_type, coords, offsets = fcol.to_ragged_array()
        assert list(FeatureCollection.from_ragged_array(geometry_type, coords, offsets)) == shapes

    with pytest.raises(ValueError):
        FeatureCollection([GeoPoint(Coordinate(0., 0.)), GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.)])]).to_ragged_array()


def test_ragged_array_offsets():
    lines = [
        GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.)]),
        GeoLineString([Coordinate(2., 2.), Coordinate(3., 3.), Coordinate(4., 5.)]),
    ]
    geometry_type, coords, offsets = FeatureCollection(lines).to_ragged_array()
    assert geometry_type == shapely.GeometryType.LINESTRING
    assert coords.shape == (5, 2)
    assert [x.tolist() for x in offsets] == [[0, 2, 5]]
    assert list(FeatureCollection.from_ragged_array(geometry_type, coords, offsets)) == lines

    def _square(lo, hi):
        return [Coordinate(lo, lo), Coordinate(hi, lo), Coordinate(hi, hi), Coordinate(lo, hi), Coordinate(lo, lo)]

    polygons = [
        GeoPolygon(_square(0., 10.), holes=[GeoPolygon(_square(2., 3.))]),
        GeoPolygon(_square(20., 21.)),
    ]
    geometry_type, coords, offsets = FeatureCollection(polygons).to_ragged_array()
    assert geometry_type == shapely.GeometryType.POLYGON
    # Ring offsets into the coordinates, then each polygon's offsets into the rings
    assert [x.tolist() for x in offsets] == [[0, 5, 10, 15], [0, 2, 3]]
    assert list(FeatureCollection.from_ragged_array(geometry_type, coords, offsets)) == polygons


def test_ragged_array_mixed_types():
    # Shapely promotes single geometries to the multi type they are mixed with
    fcol = FeatureCollection([
        MultiGeoPoint([GeoPoint(Coordinate(0., 0.)), GeoPoint(Coordinate(1., 1.))]),
        GeoPoint(Coordinate(2., 2.)),
    ])
    geometry_type, coords, offsets = fcol.to_ragged_array()
    assert geometry_type == shapely.GeometryType.MULTIPOINT
    assert list(FeatureCollection.from_ragged_array(geometry_type, coords, offsets)) == [
        fcol[0], MultiGeoPoint([GeoPoint(Coordinate(2., 2.))]),
    ]

    # Curved shapes and boxes are written as their polygon outlines
    fcol = FeatureCollection([
        GeoCircle(Coordinate(0., 0.), 1000), GeoBox(Coordinate(0., 1.), Coordinate(1., 0.)),
    ])
    geometry_type, _, offsets = fcol.to_ragged_array()
    assert geometry_type == shapely.GeometryType.POLYGON
    assert offsets[1].tolist() == [0, 1, 2]


def test_ragged_array_include_z():
    fcol = FeatureCollection([GeoPoint(Coordinate(1., 2., z=3.)), GeoPoint(Coordinate(4., 5., z=6.))])

    for include_z in (None, True):
        _, coords, _ = fcol.to_ragged_array(include_z=include_z)
        assert coords.tolist() == [[1., 2., 3.], [4., 5., 6.]]

    _, coords, _ = fcol.to_ragged_array(include_z=False)
    assert coords.tolist() == [[1., 2.], [4., 5.]]

    assert list(FeatureCollection.from_ragged_array(*fcol.to_ragged_array())) == list(fcol)


# crs on from_shapely and to_shapely

def _pyproj(from_crs, to_crs, x, y):
    """pyproj called directly, independent of geostructures' transformer cache"""
    from pyproj import Transformer
    return Transformer.from_crs(from_crs, to_crs, always_xy=True).transform(x, y)


def _project_directly(geometries, from_crs, to_crs):
    """Each geometry's x and y projected by pyproj, keeping Z (no M)"""
    out = []
    for geometry in geometries:
        has_z = bool(shapely.has_z(geometry))

        def _xy(coords):
            coords = coords.copy()
            coords[:, 0], coords[:, 1] = _pyproj(from_crs, to_crs, coords[:, 0], coords[:, 1])
            return coords

        out.append(shapely.transform(geometry, _xy, include_z=has_z))
    return np.array(out, dtype=object)


def _every_shape_type(dt=None):
    hole = GeoPolygon([Coordinate(-75.8, 37.2), Coordinate(-75.6, 37.2), Coordinate(-75.6, 37.4), Coordinate(-75.8, 37.2)])
    return [
        GeoPoint(Coordinate(-76.0, 37.0), dt=dt),
        GeoPoint(Coordinate(-76.0, 37.0, z=12.5), dt=dt),
        GeoLineString([Coordinate(-76.0, 37.0), Coordinate(-75.5, 37.5), Coordinate(-75.0, 37.0)], dt=dt),
        GeoPolygon(
            [Coordinate(-76.0, 37.0), Coordinate(-75.0, 37.0), Coordinate(-75.0, 38.0), Coordinate(-76.0, 37.0)],
            holes=[hole], dt=dt,
        ),
        GeoBox(Coordinate(-76.0, 38.0), Coordinate(-75.0, 37.0), dt=dt),
        GeoCircle(Coordinate(-76.0, 37.0), 5_000, dt=dt),
        GeoEllipse(Coordinate(-76.0, 37.0), 5_000, 2_000, 45, dt=dt),
        GeoRing(Coordinate(-76.0, 37.0), 1_000, 5_000, 10, 100, dt=dt),
        MultiGeoPoint([GeoPoint(Coordinate(-76.0, 37.0)), GeoPoint(Coordinate(-75.0, 38.0))], dt=dt),
        MultiGeoLineString([
            GeoLineString([Coordinate(-76.0, 37.0), Coordinate(-75.5, 37.5)]),
            GeoLineString([Coordinate(-75.0, 37.0), Coordinate(-75.2, 37.9)]),
        ], dt=dt),
        MultiGeoPolygon([
            GeoPolygon([Coordinate(-76.0, 37.0), Coordinate(-75.0, 37.0), Coordinate(-75.0, 38.0), Coordinate(-76.0, 37.0)]),
            GeoPolygon([Coordinate(-74.0, 37.0), Coordinate(-73.0, 37.0), Coordinate(-73.0, 38.0), Coordinate(-74.0, 37.0)]),
        ], dt=dt),
    ]


def _same_geometries(left, right, tolerance=0.0):
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert shapely.equals_exact(a, b, tolerance=tolerance), (a, b)
        assert bool(shapely.has_z(a)) == bool(shapely.has_z(b))


@pytest.mark.parametrize('crs', [None, 'EPSG:4326', 'epsg:4326', 'OGC:CRS84'])
def test_from_shapely_crs_default_unchanged(crs):
    geometries = _random_geometries(random.Random(0), 100)
    expected = [_signature(x) for x in FeatureCollection.from_shapely(geometries)]

    assert [_signature(x) for x in FeatureCollection.from_shapely(geometries, crs=crs)] == expected
    # x stays longitude
    assert FeatureCollection.from_shapely([shapely.Point(-76.0, 37.0)], crs=crs)[0].centroid.longitude == -76.0


def test_from_shapely_crs_default_needs_no_pyproj(monkeypatch):
    import sys

    geometries = _random_geometries(random.Random(0), 50)
    expected = [_signature(x) for x in FeatureCollection.from_shapely(geometries)]
    monkeypatch.setitem(sys.modules, 'pyproj', None)
    for crs in (None, 'EPSG:4326', 'epsg:4326'):
        assert [_signature(x) for x in FeatureCollection.from_shapely(geometries, crs=crs)] == expected


def test_from_shapely_crs_projects_to_wgs84():
    rng = np.random.default_rng(0)
    lon, lat = rng.uniform(-180, 180, 1_000), rng.uniform(-80, 80, 1_000)
    x, y = _pyproj('EPSG:4326', 'EPSG:3857', lon, lat)
    source = shapely.points(np.column_stack((x, y)))
    before = list(shapely.to_wkb(source))

    fcol = FeatureCollection.from_shapely(source, crs='EPSG:3857')

    back_lon, back_lat = _pyproj('EPSG:3857', 'EPSG:4326', x, y)
    expected = FeatureCollection.from_shapely(shapely.points(np.column_stack((back_lon, back_lat))))
    assert [_signature(a) for a in fcol] == [_signature(b) for b in expected]
    # The caller's geometries are unchanged
    assert list(shapely.to_wkb(source)) == before


def test_from_shapely_crs_every_type_with_z_and_m():
    geometries = np.array(_random_geometries(random.Random(1), 200), dtype=object)
    source = _project_directly(geometries[:-4], 'EPSG:4326', 'EPSG:3857')

    fcol = FeatureCollection.from_shapely(source, crs='EPSG:3857')
    expected = FeatureCollection.from_shapely(_project_directly(source, 'EPSG:3857', 'EPSG:4326'))
    assert [_signature(a) for a in fcol] == [_signature(b) for b in expected]

    if hasattr(shapely, 'has_m'):
        m_source = np.array([
            shapely.from_wkt('POINT M (-8460281 4439106 3)'),
            shapely.from_wkt('LINESTRING ZM (-8460281 4439106 1 2, -8360281 4539106 3 4)'),
        ], dtype=object)
        m_col = FeatureCollection.from_shapely(m_source, crs='EPSG:3857')
        assert m_col[0].coordinate.m == 3.0
        assert [(c.z, c.m) for c in m_col[1].vertices] == [(1.0, 2.0), (3.0, 4.0)]
        lon, lat = _pyproj('EPSG:3857', 'EPSG:4326', -8460281.0, 4439106.0)
        assert (m_col[0].coordinate.longitude, m_col[0].coordinate.latitude) == (lon, lat)


def test_from_shapely_crs_creates_no_shapes():
    rng = np.random.default_rng(2)
    x, y = rng.uniform(-8.5e6, -8.3e6, 500), rng.uniform(4.4e6, 4.6e6, 500)
    fcol = FeatureCollection.from_shapely(shapely.points(np.column_stack((x, y))), crs='EPSG:3857')
    assert fcol._shapes.created().sum() == 0

    fcol.bounds
    fcol.filter_by_dt(datetime(2020, 1, 1, tzinfo=timezone.utc))
    assert fcol._shapes.created().sum() == 0


def test_from_shapely_crs_empty_and_one_row():
    assert len(FeatureCollection.from_shapely([], crs='EPSG:3857')) == 0

    x, y = _pyproj('EPSG:4326', 'EPSG:3857', -76.0, 37.0)
    fcol = FeatureCollection.from_shapely([shapely.Point(x, y)], crs='EPSG:3857')
    assert fcol[0].coordinate.longitude == pytest.approx(-76.0, abs=1e-9)
    assert fcol[0].coordinate.latitude == pytest.approx(37.0, abs=1e-9)


def test_from_shapely_crs_errors(monkeypatch):
    import sys
    from pyproj.exceptions import CRSError

    with pytest.raises(CRSError):
        FeatureCollection.from_shapely([shapely.Point(0, 0)], crs='not a crs')

    with pytest.raises(ValueError, match='EPSG:27700'):
        FeatureCollection.from_shapely([shapely.Point(1e12, 1e12)], crs='EPSG:27700')

    # Existing errors, with their existing messages
    with pytest.raises(ValueError, match='Unrecognized geometry type: LinearRing'):
        FeatureCollection.from_shapely([shapely.LinearRing([(0, 0), (1, 0), (1, 1)])], crs='EPSG:3857')
    with pytest.raises(ValueError, match='Empty geometries cannot be converted'):
        FeatureCollection.from_shapely([shapely.Point()], crs='EPSG:3857')
    with pytest.raises(ValueError, match='NaN or infinite coordinates'):
        FeatureCollection.from_shapely([shapely.Point(np.nan, 0)], crs='EPSG:3857')

    monkeypatch.setitem(sys.modules, 'pyproj', None)
    with pytest.raises(ImportError, match=r'geostructures\[proj\]'):
        FeatureCollection.from_shapely([shapely.Point(0, 0)], crs='EPSG:3857')


@pytest.mark.parametrize('crs', [None, 'EPSG:4326', 'epsg:4326', 'OGC:CRS84'])
def test_to_shapely_crs_default_unchanged(crs):
    for cls, dt in ((FeatureCollection, None), (Track, datetime(2020, 1, 1, tzinfo=timezone.utc))):
        fcol = cls(_every_shape_type(dt))
        _same_geometries(fcol.to_shapely(crs=crs), fcol.to_shapely())


def test_to_shapely_crs_default_needs_no_pyproj(monkeypatch):
    import sys

    fcol = FeatureCollection(_every_shape_type())
    expected = fcol.to_shapely()
    monkeypatch.setitem(sys.modules, 'pyproj', None)
    for crs in (None, 'EPSG:4326', 'epsg:4326'):
        _same_geometries(fcol.to_shapely(crs=crs), expected)


def test_to_shapely_crs_projects_every_type():
    fcol = FeatureCollection(_every_shape_type())
    wgs84 = fcol.to_shapely()

    projected = fcol.to_shapely(crs='EPSG:3857')
    _same_geometries(projected, _project_directly(wgs84, 'EPSG:4326', 'EPSG:3857'))
    # Z passes through
    assert shapely.get_coordinates(projected[1], include_z=True)[0, 2] == 12.5

    # Nothing cached changes: the collection's and each shape's geometries are still WGS84
    _same_geometries(fcol.to_shapely(), wgs84)
    _same_geometries([shape.to_shapely() for shape in fcol], wgs84)


def test_to_shapely_crs_leaves_lazy_collection_unchanged():
    geometries = _random_geometries(random.Random(3), 100)[:-4]
    before = shapely.to_wkb(geometries).tolist()
    fcol = FeatureCollection.from_shapely(geometries)
    wgs84 = fcol.to_shapely()
    created = [shape.to_shapely() for shape in list(fcol)[:10]]

    projected = fcol.to_shapely(crs='EPSG:3857')
    _same_geometries(projected, _project_directly(wgs84, 'EPSG:4326', 'EPSG:3857'))
    _same_geometries(fcol.to_shapely(), wgs84)
    _same_geometries([shape.to_shapely() for shape in list(fcol)[:10]], created)
    # The source geometries the collection was read from are untouched
    assert shapely.to_wkb(geometries).tolist() == before


def test_to_shapely_crs_curved_outlines(geodesic_algorithm):
    shapes = [
        GeoCircle(Coordinate(-76.0, 37.0), 5_000),
        GeoEllipse(Coordinate(-76.0, 37.0), 5_000, 2_000, 30),
        GeoRing(Coordinate(-76.0, 37.0), 1_000, 5_000, 20, 200),
    ]
    projected = FeatureCollection(shapes).to_shapely(crs='EPSG:3857')

    for shape, geometry in zip(shapes, projected):
        # The outline is drawn in WGS84 and its vertices projected, same count and order
        vertices = np.array([[c.longitude, c.latitude] for c in shape.bounding_coords()])
        x, y = _pyproj('EPSG:4326', 'EPSG:3857', vertices[:, 0], vertices[:, 1])
        result = shapely.get_coordinates(shapely.get_exterior_ring(geometry))
        np.testing.assert_array_equal(result, np.column_stack((x, y)))


def test_to_shapely_crs_track():
    times = [datetime(2020, 1, d, tzinfo=timezone.utc) for d in (3, 1, 2)]
    track = Track([GeoPoint(Coordinate(-76.0 + i, 37.0), dt=t) for i, t in enumerate(times)])
    projected = track.to_shapely(crs='EPSG:3857')
    _same_geometries(projected, _project_directly(track.to_shapely(), 'EPSG:4326', 'EPSG:3857'))


def test_to_shapely_crs_empty_and_one_row():
    assert len(FeatureCollection([]).to_shapely(crs='EPSG:3857')) == 0

    projected = FeatureCollection([GeoPoint(Coordinate(-76.0, 37.0))]).to_shapely(crs='EPSG:3857')
    assert shapely.get_coordinates(projected).tolist() == [list(_pyproj('EPSG:4326', 'EPSG:3857', -76.0, 37.0))]


def test_to_shapely_crs_antimeridian_and_poles():
    shapes = [
        GeoPoint(Coordinate(179.9, 10.0)), GeoPoint(Coordinate(-180.0, 10.0)),
        GeoPoint(Coordinate(0.0, 90.0)), GeoPoint(Coordinate(0.0, -90.0)),
    ]
    fcol = FeatureCollection(shapes)
    projected = fcol.to_shapely(crs='EPSG:3857')
    coords = shapely.get_coordinates(projected)
    x, y = _pyproj('EPSG:4326', 'EPSG:3857', [179.9, -180.0, 0.0, 0.0], [10.0, 10.0, 90.0, -90.0])
    np.testing.assert_array_equal(coords, np.column_stack((x, y)))

    # Pyproj holds the antimeridian points in EPSG:3857, so they read back
    back = FeatureCollection.from_shapely(projected[:2], crs='EPSG:3857')
    for a, b in zip(back, shapes[:2]):
        assert_shape_equivalence(a, b)


def test_shapely_crs_round_trip():
    cases = [
        ('EPSG:3857', FeatureCollection(_every_shape_type())),
        # Inside the British National Grid's area
        ('EPSG:27700', FeatureCollection([
            GeoPoint(Coordinate(-1.5, 52.0)),
            GeoLineString([Coordinate(-2.0, 51.0), Coordinate(-1.0, 53.0)]),
            GeoPolygon([Coordinate(-3.0, 51.0), Coordinate(-1.0, 51.0), Coordinate(-1.0, 53.0), Coordinate(-3.0, 51.0)]),
        ])),
    ]
    for crs, fcol in cases:
        back = FeatureCollection.from_shapely(fcol.to_shapely(crs=crs), crs=crs)
        expected = FeatureCollection.from_shapely(fcol.to_shapely())
        for a, b in zip(back, expected):
            assert_shape_equivalence(a, b)


def test_to_shapely_crs_errors(monkeypatch):
    import sys
    from pyproj.exceptions import CRSError

    fcol = FeatureCollection([GeoPoint(Coordinate(0.0, 52.0)), GeoPoint(Coordinate(90.0, 0.0))])
    with pytest.raises(CRSError):
        fcol.to_shapely(crs='not a crs')
    with pytest.raises(ValueError, match='EPSG:27700'):
        fcol.to_shapely(crs='EPSG:27700')

    monkeypatch.setitem(sys.modules, 'pyproj', None)
    with pytest.raises(ImportError, match=r'geostructures\[proj\]'):
        fcol.to_shapely(crs='EPSG:3857')

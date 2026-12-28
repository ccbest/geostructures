"""
Polars data held by position (step 1, phase 1.3): a point collection read from
a Polars DataFrame or LazyFrame keeps its data, points and times matched by
position, a subset takes its rows from all three, and a LazyFrame is run only
for the columns the stores hold until a row's properties are asked for.
"""
# pylint: disable=protected-access
from datetime import datetime, timedelta, timezone
import json
import pickle

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoBox, GeoPoint, GeoPolygon, Track
from geostructures._polars_io import _FrameRows, _LazyFrameRows
from geostructures._shapely_io import LazyPoints
from geostructures.time import TimeInterval

pl = pytest.importorskip('polars')
from polars.testing import assert_frame_equal  # noqa: E402  pylint: disable=wrong-import-position

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)
N = 60
BOX = GeoBox(Coordinate(-30., 40.), Coordinate(30., -40.))
WINDOW = TimeInterval(T0 + timedelta(hours=10), T0 + timedelta(hours=40))


def _frame(n=N):
    """
    n points, each row distinguishable (its id is in every column), times out
    of order, and two longitudes outside Coordinate's range (stored wrapped)
    """
    ids = np.arange(n)
    hours = (ids * 37) % n
    lons = ids * 1.5 - 40.0
    lons[[3, 7]] = [190.0, -200.0]
    start = pl.Series([T0 + timedelta(hours=int(h)) for h in hours]).dt.replace_time_zone('UTC')
    return pl.DataFrame({
        'id': ids,
        'longitude': lons,
        'latitude': ids * 0.5 - 15.0,
        'datetime_start': start,
        'datetime_end': start + timedelta(minutes=30),
        'name': [f'p{i}' for i in ids],
        'speed': ids * 2.0,
    })


def _reference(frame, cls=FeatureCollection):
    """The same collection built one GeoPoint at a time"""
    shapes = []
    for row in frame.iter_rows(named=True):
        lon, lat = row.pop('longitude'), row.pop('latitude')
        dt = TimeInterval(row.pop('datetime_start'), row.pop('datetime_end'))
        shapes.append(GeoPoint(Coordinate(lon, lat), dt=dt, properties=row))
    return cls(shapes)


@pytest.fixture(params=['eager', 'lazy', 'scan'])
def source(request, tmp_path):
    """The reference frame as a DataFrame, a LazyFrame, and a scan of a Parquet file"""
    frame = _frame()
    if request.param == 'eager':
        return frame
    if request.param == 'lazy':
        return frame.lazy()
    path = tmp_path / 'points.parquet'
    frame.write_parquet(path)
    return pl.scan_parquet(path)


def _same(left, right):
    """Shapes equal in coordinates, time (and zones) and properties"""
    left, right = list(left), list(right)
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert type(a) is type(b) is GeoPoint
        assert (a.coordinate.longitude, a.coordinate.latitude) == (b.coordinate.longitude, b.coordinate.latitude)
        assert a.dt == b.dt and (a.start.tzinfo, a.end.tzinfo) == (b.start.tzinfo, b.end.tzinfo)
        assert a.properties == b.properties


def _created(col) -> int:
    return int(col._shapes.created().sum())


def _matched(col):
    """Each row's data, point and time are the row they started as"""
    reference = list(_reference(_frame()))
    for point in col:
        expected = reference[point.properties['id']]
        assert point.coordinate == expected.coordinate and point.dt == expected.dt
        assert point.properties == expected.properties


@pytest.fixture
def collects(monkeypatch):
    """Counts the times a LazyFrame is run"""
    count = {'n': 0}
    original = pl.LazyFrame.collect

    def counting(self, *args, **kwargs):
        count['n'] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, 'collect', counting)
    return count


# ---------------------------------------------------------------- the adapters

def test_frame_rows_take():
    rows = _FrameRows(pl.DataFrame({'a': [1, 2, 3], 'b': ['x', 'y', 'z']}), 3)
    taken = rows.take(np.array([2, 0]))
    assert len(taken) == 2 and taken[0] == {'a': 3, 'b': 'z'} and taken[1] == {'a': 1, 'b': 'x'}
    assert taken.columns == ['a', 'b'] and isinstance(taken.frame, pl.DataFrame)

    # A frame without columns keeps its length apart
    empty = _FrameRows(pl.DataFrame(), 3).take(np.array([1, 2]))
    assert len(empty) == 2 and empty[1] == {} and empty.columns == []


def test_lazy_frame_rows(collects):
    plan = pl.LazyFrame({'lon': [1., 2., 3.], 'lat': [4., 5., 6.], 'a': ['x', 'y', 'z']})
    rows = _LazyFrameRows(plan, 3, ['a'], 'lon', 'lat', None)
    rows.match_points(np.array([1., 2., 3.]), np.array([4., 5., 6.]))
    assert rows.columns == ['a'] and isinstance(rows.frame, pl.LazyFrame)
    assert rows.frame.collect_schema().names() == ['a']

    taken = rows.take(np.array([2, 0]))
    taken.match_points(np.array([3., 1.]), np.array([6., 4.]))
    assert collects['n'] == 0
    assert taken[0] == {'a': 'z'} and taken[1] == {'a': 'x'}
    assert collects['n'] == 1
    assert taken.collect() is taken.collect() and collects['n'] == 1

    # No data columns: nothing to read, so nothing is run
    bare = _LazyFrameRows(plan, 3, [], 'lon', 'lat', None)
    assert bare[1] == {} and collects['n'] == 1


def test_lazy_points_plain_properties_take():
    points = LazyPoints(np.array([1., 2., 3.]), np.array([4., 5., 6.]), properties=[{'a': 1}, None, {'a': 3}])
    taken = points.take(np.array([2, 0]))
    assert [x.properties for x in taken] == [{'a': 3}, {'a': 1}]
    assert taken._rows is None


# ---------------------------------------------------------------- same answers

def test_same_answers_as_points_built_one_at_a_time(source):
    fcol = FeatureCollection.from_polars(source)
    reference = _reference(_frame())

    assert len(fcol) == len(reference) and bool(fcol)
    assert fcol.bounds == reference.bounds
    assert fcol.filter_by_dt(WINDOW).geoshapes == reference.filter_by_dt(WINDOW).geoshapes
    for method in ('filter_by_intersection', 'filter_contained_by'):
        assert getattr(fcol, method)(BOX).geoshapes == getattr(reference, method)(BOX).geoshapes
    assert _created(fcol) == 0
    point = reference[20]
    assert fcol.filter_contains(point).geoshapes == reference.filter_contains(point).geoshapes

    _same(fcol[5:40:3], reference[5:40:3])
    _same([fcol[0], fcol[-1], fcol[3]], [reference[0], reference[-1], reference[3]])
    assert fcol[3] is fcol[3]
    with pytest.warns(DeprecationWarning, match='filter_by_property is deprecated'):
        _same(fcol.filter_by_property('speed', lambda x: x > 50), reference.filter_by_property('speed', lambda x: x > 50))
    _same(fcol.filter_by_predicate(lambda x: x.properties['id'] % 3 == 0), reference.filter_by_predicate(lambda x: x.properties['id'] % 3 == 0))
    _same(fcol, reference)
    _same(fcol.geoshapes, reference.geoshapes)
    assert fcol == reference


def test_same_exports_as_points_built_one_at_a_time(source):
    shapely = pytest.importorskip('shapely')
    fcol = FeatureCollection.from_polars(source)
    reference = _reference(_frame())

    assert_frame_equal(fcol.to_polars(), reference.to_polars())
    assert fcol._repr_html_() == reference._repr_html_()
    assert all(shapely.equals_exact(fcol.to_shapely(), reference.to_shapely(), 0))
    assert _created(fcol) == 0

    subset = fcol.filter_by_intersection(BOX)
    expected = reference.filter_by_intersection(BOX)
    assert_frame_equal(subset.to_polars(), expected.to_polars())
    assert subset._repr_html_() == expected._repr_html_()

    assert json.dumps(fcol.to_geojson(), default=str) == json.dumps(reference.to_geojson(), default=str)
    pytest.importorskip('geopandas')
    left, right = fcol.to_geopandas(), reference.to_geopandas()
    assert list(left.columns) == list(right.columns)
    assert left.drop(columns='geometry').equals(right.drop(columns='geometry'))
    assert left.geometry.geom_equals_exact(right.geometry, 0).all()


def test_copy_pickle_and_in_place_methods(source):
    fcol = FeatureCollection.from_polars(source)
    reference = _reference(_frame())

    copied = fcol.copy()
    assert copied._shapes._source is fcol._shapes._source
    restored = pickle.loads(pickle.dumps(fcol.filter_by_dt(WINDOW)))
    assert isinstance(restored._shapes, LazyPoints) and _created(restored) == 0
    _same(restored, reference.filter_by_dt(WINDOW))

    extra = GeoPoint(Coordinate(1., 1.), dt=T0)
    if isinstance(source, pl.LazyFrame):
        # A plan's rows cannot be changed in place (step 2, phase 2.3); once
        # collected they can
        for change in (
            lambda x: x.append(extra), lambda x: x.insert(2, extra),
            lambda x: x.__delitem__(10), lambda x: x.pop(0),
        ):
            with pytest.raises(TypeError, match='cannot be changed in place'):
                change(copied)
        copied = copied.collect()
    for col in (copied, reference):
        col.append(extra)
        col.insert(2, extra)
        del col[10]
        col.pop(0)
    # They keep the frame (step 2, phase 2.5)
    assert isinstance(copied._shapes, LazyPoints)
    _same([x for x in copied if x != extra], [x for x in reference if x != extra])
    assert len(fcol) == N


def test_track(source):
    track = Track.from_polars(source)
    reference = _reference(_frame(), Track)
    assert _created(track) == 0 and track._shapes._rows is None

    _same(track, reference)
    _same(track[T0 + timedelta(hours=5):T0 + timedelta(hours=25)], reference[T0 + timedelta(hours=5):T0 + timedelta(hours=25)])
    _same(track[T0 + timedelta(hours=7, minutes=10)], reference[T0 + timedelta(hours=7, minutes=10)])
    _same(track[2:9], reference[2:9])
    _same([track.first, track.last], [reference.first, reference.last])
    assert (track.start, track.end) == (reference.start, reference.end)


# ---------------------------------------------------------------- held by position

def test_subsets_take_every_part(source):
    fcol = FeatureCollection.from_polars(source)
    made = fcol[30]

    chained = fcol.filter_by_dt(WINDOW).filter_by_intersection(BOX)[1:]
    held = chained._shapes
    assert held._rows is None and len(held._source.geometries.longitudes) == len(chained)
    assert len(held._source.times) == len(chained)
    assert len(held._source.properties) == len(chained)
    assert _created(chained) == int(any(x is made for x in chained))
    _matched(chained)

    # The filters read the subset's own stores, without copying them
    is_point, lons, lats = chained._columns._points
    assert lons is held._source.geometries.longitudes and lats is held._source.geometries.latitudes
    assert chained._columns._times[0] is held._source.times.starts

    _matched(fcol[::-1])
    _matched(Track.from_polars(source).filter_by_intersection(BOX))


def test_lazy_data_stays_lazy(source, collects):
    if isinstance(source, pl.DataFrame):
        pytest.skip('a DataFrame is not run')

    fcol = FeatureCollection.from_polars(source)
    assert collects['n'] == 1
    rows = fcol._shapes._source.properties
    assert isinstance(rows, _LazyFrameRows) and isinstance(rows.frame, pl.LazyFrame)
    assert rows.columns == ['id', 'name', 'speed']

    chained = fcol.filter_by_dt(WINDOW).filter_by_intersection(BOX)[2:]
    track = Track.from_polars(source)
    _ = len(chained), chained.bounds, track.bounds, len(track.filter_by_dt(WINDOW))
    assert collects['n'] == 2  # the Track's own read of its stores
    assert isinstance(chained._shapes._source.properties.frame, pl.LazyFrame)
    assert _created(fcol) == _created(chained) == _created(track) == 0

    # The first row asked for runs the plan once; the rows are then kept
    _ = chained[0], chained[1], list(chained)
    assert collects['n'] == 3
    _matched(chained)


def test_source_unchanged(source):
    before = source.collect() if isinstance(source, pl.LazyFrame) else source.clone()
    fcol = FeatureCollection.from_polars(source)
    _ = list(fcol.filter_by_intersection(BOX)), fcol.to_polars(), Track.from_polars(source)[:5].to_polars()
    after = source.collect() if isinstance(source, pl.LazyFrame) else source
    assert_frame_equal(after, before)


def test_lazy_geometry_column_of_shapes():
    shapes = [GeoPoint(Coordinate(1., 2.)), GeoPoint(Coordinate(3., 4.))]
    lazy = pl.DataFrame({'geometry': pl.Series(shapes, dtype=pl.Object)}).lazy()
    fcol = FeatureCollection.from_polars(lazy)
    assert isinstance(fcol._shapes, list) and fcol[1] is shapes[1]

    # Labels (not shapes) are dropped from the plan, as from a DataFrame
    labelled = _frame(10).with_columns(geometry=pl.lit('<GeoPoint>')).lazy()
    assert 'geometry' not in FeatureCollection.from_polars(labelled)[0].properties


def test_lazy_projected_points_check_their_order():
    pytest.importorskip('pyproj')
    frame = pl.DataFrame({'x': [0., 111_319.49], 'y': [0., 0.], 'a': ['p', 'q']})
    fcol = FeatureCollection.from_polars(frame.lazy(), lon_field='x', lat_field='y', crs='EPSG:3857')
    assert [x.properties for x in fcol] == [{'a': 'p'}, {'a': 'q'}]
    assert fcol[1].coordinate.longitude == pytest.approx(1.0)


# ---------------------------------------------------------------- the row-order guard

def test_row_order_guard(tmp_path):
    # CSV, since Polars keeps a Parquet file's metadata by path and so can't
    # rescan one rewritten in place
    path = tmp_path / 'points.csv'
    frame = _frame().select('id', 'longitude', 'latitude', 'name', 'speed')
    frame.write_csv(path)
    fcol = FeatureCollection.from_polars(pl.scan_csv(path))
    subset = fcol.filter_by_intersection(BOX)
    unchanged = fcol[5:9]
    _ = unchanged[0]

    # The plan now gives its rows back in another order
    frame.reverse().write_csv(path)
    with pytest.raises(ValueError, match='another order'):
        _ = fcol[0]
    with pytest.raises(ValueError, match='another order'):
        _ = subset.to_polars()
    # Rows already read are kept
    assert [x.properties['id'] for x in unchanged] == [5, 6, 7, 8]

    # Fewer rows
    fcol = FeatureCollection.from_polars(pl.scan_csv(path))
    frame.head(10).write_csv(path)
    with pytest.raises(ValueError, match='another order'):
        _ = fcol[0]

    # A coordinate that is no longer a number
    fcol = FeatureCollection.from_polars(pl.scan_csv(path))
    frame.head(10).with_columns(longitude=pl.lit(None, pl.Float64)).write_csv(path)
    with pytest.raises(ValueError, match='another order'):
        _ = fcol[0]


# A device that does not move: every row has one point, so only its time (or Z,
# or M) tells one row from another

def _still(n=12):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return pl.DataFrame({
        'k': range(n), 'lon': [-77.1] * n, 'lat': [38.9] * n,
        't': [start + timedelta(minutes=i) for i in range(n)],
        'until': [start + timedelta(minutes=2 * i + 1) for i in range(n)],
        'z': [float(i) for i in range(n)],
    })


_STILL_FIELDS = {
    'time': {'time_start_field': 't', 'time_end_field': 't'},
    'end time': {'time_start_field': 'start', 'time_end_field': 'until'},
    'naive time': {'time_start_field': 'naive', 'time_end_field': 'naive'},
    'missing times': {'time_start_field': 'gaps', 'time_end_field': 'gaps'},
    'z': {},
    'm': {},
}

_STILL_READS = {
    'a shape': lambda fcol: fcol[0].properties,
    'collect': lambda fcol: fcol.collect(),
    'to_polars': lambda fcol: fcol.to_polars(),
    'to_polars lazy, of a subset': lambda fcol: fcol[1:9].to_polars(lazy=True).collect(),
    'subset': lambda fcol: fcol[1:9][0].properties,
}


@pytest.mark.parametrize('read', _STILL_READS)
@pytest.mark.parametrize('fields', _STILL_FIELDS)
def test_row_order_guard_where_points_repeat(fields, read):
    frame = _still().with_columns(
        # One start for every row, so the end alone differs
        start=pl.lit(datetime(2026, 1, 1, tzinfo=UTC)),
        naive=pl.col('t').dt.replace_time_zone(None),
        gaps=pl.when(pl.col('k') % 3 > 0).then('t'),
    )
    if fields in ('z', 'm'):
        # Z and M are read from geostructures' own form (see to_polars)
        frame = frame.select('k', pl.lit('GeoPoint').alias('geometry_type'), 'lon', 'lat', pl.col('z').alias(fields))
    state = {'frame': frame}
    plan = pl.defer(lambda: state['frame'], schema=frame.schema)
    fcol = FeatureCollection.from_polars(plan, lon_field='lon', lat_field='lat', **_STILL_FIELDS[fields])
    _STILL_READS[read](fcol)

    fcol = FeatureCollection.from_polars(plan, lon_field='lon', lat_field='lat', **_STILL_FIELDS[fields])
    state['frame'] = frame.reverse()
    with pytest.raises((ValueError, pl.exceptions.ComputeError), match='another order'):
        _STILL_READS[read](fcol)


_STILL_PIPES = {
    'the points, then the data': lambda out: (len(out), out[0].properties),
    'the points, then collect': lambda out: (len(out), out.collect()),
    'the points, then the lazy table': lambda out: (len(out), out[1:3].to_polars(lazy=True).collect()),
    'the points, then a pipe': lambda out: (len(out), out[1:3].pipe(lambda d: d).collect()),
}


@pytest.mark.parametrize('read', _STILL_PIPES)
@pytest.mark.parametrize('fields', _STILL_FIELDS)
def test_row_order_guard_after_pipe_where_points_repeat(fields, read):
    """Points and data read from a pipe's plan in two runs are compared by time, Z and M as well"""
    frame = _still().with_columns(
        start=pl.lit(datetime(2026, 1, 1, tzinfo=UTC)), naive=pl.col('t').dt.replace_time_zone(None),
        gaps=pl.when(pl.col('k') % 3 > 0).then('t'),
    )
    if fields in ('z', 'm'):
        frame = frame.select('k', pl.lit('GeoPoint').alias('geometry_type'), 'lon', 'lat', pl.col('z').alias(fields))
    # Each run gives the rows the other way round from the last
    state = {'frame': frame, 'turned': False}

    def _next():
        if state['turned']:
            state['frame'] = state['frame'].reverse()
        return state['frame']

    plan = pl.defer(_next, schema=frame.schema)
    for turned in (False, True):
        state.update(frame=frame, turned=False)
        fcol = FeatureCollection.from_polars(plan, lon_field='lon', lat_field='lat', **_STILL_FIELDS[fields])
        out = fcol.pipe(lambda d: d.filter(pl.col('k') > 3))
        state['turned'] = turned
        if turned:
            with pytest.raises((ValueError, pl.exceptions.ComputeError), match='another order'):
                _STILL_PIPES[read](out)
        else:
            _STILL_PIPES[read](out)


def test_a_pipe_read_in_one_run_keeps_its_rows_whatever_their_order():
    state = {'frame': _still()}
    plan = pl.defer(lambda: state['frame'], schema=state['frame'].schema)
    fcol = FeatureCollection.from_polars(plan, lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t')
    out = fcol.pipe(lambda d: d.filter(pl.col('k') > 3))
    state['frame'] = _still().reverse()
    assert [(x.properties['k'], x.start.minute) for x in out.collect()] == [(i, i) for i in range(11, 3, -1)]


def test_row_order_guard_after_a_pipe():
    """A chain's rows are checked against the times of the rows it kept, in its order"""
    state = {'frame': _still()}
    plan = pl.defer(lambda: state['frame'], schema=state['frame'].schema)
    fields = {'lon_field': 'lon', 'lat_field': 'lat', 'time_start_field': 't', 'time_end_field': 'until'}
    fcol = FeatureCollection.from_polars(plan, **fields)
    out = fcol.pipe(lambda d: d.filter(pl.col('k') > 3).sort('k', descending=True))
    assert len(out) == 8
    subset = out[2:5]
    assert [x.properties['k'] for x in subset] == [9, 8, 7]
    assert [x.start.minute for x in subset] == [9, 8, 7]
    late = out[1:3]

    state['frame'] = _still().with_columns(pl.col('t').reverse())
    with pytest.raises(ValueError, match='another order'):
        _ = late[0].properties


@pytest.mark.parametrize('tag', ['Z', 'M'])
def test_row_order_guard_wkt(tag):
    frame = pl.DataFrame({'k': range(5), 'geometry': [f'POINT {tag} (1 2 {i})' for i in range(5)]})
    state = {'frame': frame}
    plan = pl.defer(lambda: state['frame'], schema=frame.schema)
    fcol = FeatureCollection.from_polars(plan)
    assert [x.properties['k'] for x in fcol] == list(range(5))
    fcol = FeatureCollection.from_polars(plan)
    state['frame'] = frame.reverse()
    with pytest.raises(ValueError, match='another order'):
        _ = fcol[0]

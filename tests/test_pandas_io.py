"""
pandas data held by position (step 1, phase 1.4): from_pandas reads a pandas
DataFrame of points into a collection holding the frame's data, its points
and its times, matched by position, with the points and times read from the
frame's columns without a copy where their type allows.
"""
# pylint: disable=protected-access
from datetime import datetime, timedelta, timezone
import json
import pickle
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoBox, GeoPoint, Track
from geostructures import _pandas_io
from geostructures._pandas_io import _PandasRows, _copy_on_write
from geostructures._shapely_io import LazyPoints
from geostructures.time import TimeInterval

pd = pytest.importorskip('pandas')

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)
N = 60
BOX = GeoBox(Coordinate(-30., 40.), Coordinate(30., -40.))
WINDOW = TimeInterval(T0 + timedelta(hours=10), T0 + timedelta(hours=40))
COPY_KEYWORD = 'ignore:The copy keyword is deprecated'


def _frame(n=N):
    """
    n points, each row distinguishable (its id is in every column), times out
    of order, two longitudes outside Coordinate's range (stored wrapped), and
    an index that is neither unique nor in order
    """
    ids = np.arange(n)
    hours = (ids * 37) % n
    lons = ids * 1.5 - 40.0
    wrapped = [x for x in (3, 7) if x < n]
    lons[wrapped] = [190.0, -200.0][:len(wrapped)]
    start = pd.Series(pd.to_datetime(T0) + pd.to_timedelta(hours, unit='h')).dt.as_unit('us')
    return pd.DataFrame({
        'id': ids,
        'longitude': lons,
        'latitude': ids * 0.5 - 15.0,
        'datetime_start': start,
        'datetime_end': start + timedelta(minutes=30),
        'name': [f'p{i}' for i in ids],
        'speed': ids * 2.0,
    }, index=ids[::-1] % 7)


def _reference(frame, cls=FeatureCollection):
    """The same collection built one GeoPoint at a time"""
    shapes = []
    for row in frame.to_dict('records'):
        lon, lat = row.pop('longitude'), row.pop('latitude')
        dt = TimeInterval(row.pop('datetime_start').to_pydatetime(), row.pop('datetime_end').to_pydatetime())
        shapes.append(GeoPoint(Coordinate(lon, lat), dt=dt, properties=row))
    return cls(shapes)


@pytest.fixture(params=['drop', 'concat'])
def held(request, monkeypatch):
    """
    How the data columns are held: by drop (pandas 3, or pandas 2 with
    copy-on-write), or put together with concat (pandas 2 without it, its
    default). Under pandas 3 the second is forced, to test it here too.
    """
    if request.param == 'concat':
        monkeypatch.setattr(_pandas_io, '_copy_on_write', lambda pd: False)
    return request.param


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


# ---------------------------------------------------------------- the adapter

def test_pandas_rows_take():
    rows = _PandasRows(pd.DataFrame({'a': [1, 2, 3], 'b': ['x', 'y', 'z']}, index=[5, 5, 1]))
    taken = rows.take(np.array([2, 0]))
    assert len(taken) == 2 and taken[0] == {'a': 3, 'b': 'z'} and taken[1] == {'a': 1, 'b': 'x'}
    assert taken.columns == ['a', 'b'] and isinstance(taken.frame, pd.DataFrame)

    # A frame without columns still has its rows
    empty = _PandasRows(pd.DataFrame(index=range(3))).take(np.array([1, 2]))
    assert len(empty) == 2 and empty[1] == {} and empty.columns == []


def test_pandas_rows_give_what_to_dict_gives():
    frame = pd.DataFrame({
        'int': [1, 2],
        'float': [1.5, np.nan],
        'bool': [True, False],
        'str': ['x', None],
        'nullable': pd.array([1, None], dtype='Int64'),
        'category': pd.Categorical(['p', 'q']),
        'time': pd.to_datetime(['2024-01-01', None]),
        'zoned': pd.to_datetime(['2024-01-01', '2024-01-02']).tz_localize('Europe/London'),
        'span': pd.to_timedelta([1, 2], unit='s'),
        'nested': [{'k': [1]}, [1, 'a']],
        'numpy': np.array([np.datetime64('2024-01-01'), np.timedelta64(3, 's')], dtype=object),
    })
    rows = _PandasRows(frame)
    for i, expected in enumerate(frame.to_dict('records')):
        got = rows[i]
        assert list(got) == list(expected)
        for key, value in expected.items():
            assert type(got[key]) is type(value), key
            assert got[key] == value or (pd.isnull(got[key]) and pd.isnull(value)), key


def test_pandas_rows_pickle():
    rows = pickle.loads(pickle.dumps(_PandasRows(pd.DataFrame({'a': [1, 2]}))))
    assert rows[1] == {'a': 2}


def test_copy_on_write():
    assert _copy_on_write(SimpleNamespace(__version__='3.0.0'))
    for option, expected in ((False, False), ('warn', False), (True, True)):
        fake = SimpleNamespace(__version__='2.2.2', get_option=lambda name, value=option: value)
        assert _copy_on_write(fake) is expected


# ---------------------------------------------------------------- same answers

@pytest.mark.filterwarnings(COPY_KEYWORD)
def test_same_answers_as_points_built_one_at_a_time(held):
    fcol = FeatureCollection.from_pandas(_frame())
    reference = _reference(_frame())
    assert isinstance(fcol._shapes, LazyPoints)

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


@pytest.mark.filterwarnings(COPY_KEYWORD)
def test_same_exports_as_points_built_one_at_a_time(held):
    fcol = FeatureCollection.from_pandas(_frame())
    reference = _reference(_frame())

    assert json.dumps(fcol.to_geojson(), default=str) == json.dumps(reference.to_geojson(), default=str)

    fcol = FeatureCollection.from_pandas(_frame())
    pl = pytest.importorskip('polars')
    from polars.testing import assert_frame_equal  # pylint: disable=import-outside-toplevel
    assert_frame_equal(fcol.to_polars(), reference.to_polars())
    assert fcol._repr_html_() == reference._repr_html_()
    subset = fcol.filter_by_intersection(BOX)
    assert_frame_equal(subset.to_polars(), reference.filter_by_intersection(BOX).to_polars())
    assert isinstance(subset.to_polars(lazy=True), pl.LazyFrame)
    assert _created(fcol) == _created(subset) == 0

    shapely = pytest.importorskip('shapely')
    assert all(shapely.equals_exact(fcol.to_shapely(), reference.to_shapely(), 0))
    assert _created(fcol) == 0

    pytest.importorskip('geopandas')
    left, right = fcol.to_geopandas(), reference.to_geopandas()
    assert list(left.columns) == list(right.columns)
    assert left.drop(columns='geometry').equals(right.drop(columns='geometry'))
    assert left.geometry.geom_equals_exact(right.geometry, 0).all()


@pytest.mark.filterwarnings(COPY_KEYWORD)
def test_copy_pickle_and_in_place_methods(held):
    fcol = FeatureCollection.from_pandas(_frame())
    reference = _reference(_frame())

    copied = fcol.copy()
    assert copied._shapes._source is fcol._shapes._source
    restored = pickle.loads(pickle.dumps(fcol.filter_by_dt(WINDOW)))
    assert isinstance(restored._shapes, LazyPoints) and _created(restored) == 0
    _same(restored, reference.filter_by_dt(WINDOW))

    extra = GeoPoint(Coordinate(1., 1.), dt=T0)
    for col in (copied, reference):
        col.append(extra)
        col.insert(2, extra)
        del col[10]
        col.pop(0)
    # They keep the frame (step 2, phase 2.5)
    assert isinstance(copied._shapes, LazyPoints)
    _same([x for x in copied if x != extra], [x for x in reference if x != extra])
    assert len(fcol) == N


@pytest.mark.filterwarnings(COPY_KEYWORD)
def test_track(held):
    track = Track.from_pandas(_frame())
    reference = _reference(_frame(), Track)
    assert _created(track) == 0

    _same(track, reference)
    _same(track[T0 + timedelta(hours=5):T0 + timedelta(hours=25)], reference[T0 + timedelta(hours=5):T0 + timedelta(hours=25)])
    _same(track[T0 + timedelta(hours=7, minutes=10)], reference[T0 + timedelta(hours=7, minutes=10)])
    _same(track[2:9], reference[2:9])
    _same([track.first, track.last], [reference.first, reference.last])
    assert (track.start, track.end) == (reference.start, reference.end)

    # Rows already in time order are not reordered
    ordered = Track.from_pandas(_frame().sort_values('datetime_start'))
    assert ordered._shapes._rows is None
    assert ordered._shapes._source.properties.frame is not None


# ---------------------------------------------------------------- held by position

@pytest.mark.filterwarnings(COPY_KEYWORD)
def test_subsets_take_every_part(held):
    fcol = FeatureCollection.from_pandas(_frame())
    made = fcol[30]

    chained = fcol.filter_by_dt(WINDOW).filter_by_intersection(BOX)[1:]
    held_parts = chained._shapes
    assert held_parts._rows is None and len(held_parts._source.geometries.longitudes) == len(chained)
    assert len(held_parts._source.times) == len(chained)
    assert len(held_parts._source.properties) == len(chained)
    assert isinstance(held_parts._source.properties, _PandasRows)
    assert _created(chained) == int(any(x is made for x in chained))
    _matched(chained)

    # The filters read the subset's own stores, without copying them
    is_point, lons, lats = chained._columns._points
    assert is_point.all()
    assert lons is held_parts._source.geometries.longitudes and lats is held_parts._source.geometries.latitudes
    assert chained._columns._times[0] is held_parts._source.times.starts

    _matched(fcol[::-1])
    _matched(Track.from_pandas(_frame()).filter_by_intersection(BOX))


@pytest.mark.filterwarnings(COPY_KEYWORD)
def test_source_unchanged(held):
    frame = _frame()
    before = frame.copy(deep=True)
    fcol = FeatureCollection.from_pandas(frame)
    _ = list(fcol.filter_by_intersection(BOX)), fcol.to_geojson(), list(Track.from_pandas(frame)[:5])
    pd.testing.assert_frame_equal(frame, before)


def test_needs_neither_geopandas_nor_shapely(monkeypatch):
    for name in ('geopandas', 'shapely'):
        monkeypatch.setitem(sys.modules, name, None)
    fcol = FeatureCollection.from_pandas(_frame())
    _same(fcol.filter_by_intersection(BOX), _reference(_frame()).filter_by_intersection(BOX))
    assert fcol.bounds == _reference(_frame()).bounds


# ---------------------------------------------------------------- no copies

@pytest.mark.filterwarnings(COPY_KEYWORD)
def test_stores_are_views_of_the_frame(held):
    frame = _frame()
    fcol = FeatureCollection.from_pandas(frame)
    source = fcol._shapes._source

    # Two longitudes are outside Coordinate's range, so both coordinates are copies
    assert not np.shares_memory(source.geometries.longitudes, frame['longitude'].to_numpy())
    assert not np.shares_memory(source.geometries.latitudes, frame['latitude'].to_numpy())
    assert np.shares_memory(source.times.starts, frame['datetime_start'].array.asi8)
    assert np.shares_memory(source.times.ends, frame['datetime_end'].array.asi8)
    assert set(source.series) == {'datetime_start', 'datetime_end'}

    # Every data column shares the frame's memory
    data = source.properties.frame
    assert list(data.columns) == ['id', 'name', 'speed']
    for name in ('id', 'speed'):
        assert np.shares_memory(data[name].to_numpy(), frame[name].to_numpy())

    in_range = frame.assign(longitude=frame['longitude'].clip(-180, 179))
    source = FeatureCollection.from_pandas(in_range)._shapes._source
    assert np.shares_memory(source.geometries.longitudes, in_range['longitude'].to_numpy())
    assert np.shares_memory(source.geometries.latitudes, in_range['latitude'].to_numpy())
    assert set(source.series) == {'longitude', 'latitude', 'datetime_start', 'datetime_end'}


def test_one_column_for_both_endpoints():
    frame = _frame()
    fcol = FeatureCollection.from_pandas(frame, time_end_field='datetime_start')
    times = fcol._shapes._source.times
    assert times.ends is times.starts
    start = frame['datetime_start'].iloc[4].to_pydatetime()
    assert fcol[4].dt == TimeInterval(start, start)


def test_copies_where_the_type_needs_one():
    frame = _frame().astype({'latitude': 'float32', 'longitude': 'Float64'})
    frame['datetime_start'] = frame['datetime_start'].dt.as_unit('ns')
    fcol = FeatureCollection.from_pandas(frame)
    source = fcol._shapes._source
    # The microsecond column the ns one was converted to is the store's own
    assert set(source.series) == {'datetime_start', 'datetime_end'}
    _same(fcol, _reference(_frame().astype({'latitude': 'float32'})))


# ---------------------------------------------------------------- time

def test_time_with_missing_values():
    frame = _frame(4)
    frame.loc[frame['id'] == 1, 'datetime_start'] = pd.NaT
    frame.loc[frame['id'] == 2, ['datetime_start', 'datetime_end']] = pd.NaT
    fcol = FeatureCollection.from_pandas(frame)
    ends = frame['datetime_end'].tolist()
    assert fcol[1].dt == TimeInterval(ends[1].to_pydatetime(), ends[1].to_pydatetime())
    assert fcol[2].dt is None
    assert fcol[3].dt == TimeInterval(frame['datetime_start'].iloc[3].to_pydatetime(), ends[3].to_pydatetime())
    assert set(fcol._shapes._source.series) <= {'longitude', 'latitude'}


def test_naive_and_zoned_time(caplog):
    frame = _frame(3)
    naive = frame.assign(
        datetime_start=frame['datetime_start'].dt.tz_localize(None),
        datetime_end=frame['datetime_end'].dt.tz_localize(None),
    )
    fcol = FeatureCollection.from_pandas(naive)
    assert fcol[0].start.tzinfo is UTC and fcol[0].start == frame['datetime_start'].iloc[0]

    london = ZoneInfo('Europe/London')
    zoned = frame.assign(
        datetime_start=frame['datetime_start'].dt.tz_convert(london),
        datetime_end=frame['datetime_end'].dt.tz_convert(london),
    )
    point = FeatureCollection.from_pandas(zoned)[1]
    assert point.start.tzinfo == london and point.start == frame['datetime_start'].iloc[1]


def test_time_held_as_objects():
    """A column of datetimes pandas holds as objects is read row by row, keeping each zone"""
    tokyo, london = ZoneInfo('Asia/Tokyo'), ZoneInfo('Europe/London')
    frame = pd.DataFrame({
        'longitude': [1., 2., 3., 4.],
        'latitude': [1., 2., 3., 4.],
        'datetime_start': pd.Series(
            [datetime(2024, 1, 1, tzinfo=tokyo), datetime(2024, 1, 1, tzinfo=london), None, 'soon'],
            dtype=object,
        ),
    })
    fcol = FeatureCollection.from_pandas(frame)
    assert fcol[0].start.tzinfo == tokyo and fcol[1].start.tzinfo == london
    assert fcol[2].dt is None and fcol[3].dt is None


def test_end_before_start():
    frame = _frame(3)
    with pytest.raises(ValueError, match='must not be less than'):
        FeatureCollection.from_pandas(frame, time_start_field='datetime_end', time_end_field='datetime_start')


# ---------------------------------------------------------------- the frame given

def test_geometry_column():
    shapes = [GeoPoint(Coordinate(1., 2.)), GeoPoint(Coordinate(3., 4.))]
    fcol = FeatureCollection.from_pandas(pd.DataFrame({'geometry': shapes, 'a': [1, 2]}))
    assert isinstance(fcol._shapes, list) and fcol[1] is shapes[1]

    # Not shapes, so dropped
    labelled = _frame(3).assign(geometry='POINT (0 0)')
    assert 'geometry' not in FeatureCollection.from_pandas(labelled)[0].properties


def test_projected_points():
    pytest.importorskip('pyproj')
    frame = pd.DataFrame({'x': [0., 111_319.49], 'y': [0., 0.], 'a': ['p', 'q']})
    fcol = FeatureCollection.from_pandas(frame, lon_field='x', lat_field='y', crs='EPSG:3857')
    assert [x.properties for x in fcol] == [{'a': 'p'}, {'a': 'q'}]
    assert fcol[1].coordinate.longitude == pytest.approx(1.0)
    assert fcol._shapes._source.series == {}


def test_empty_frame():
    fcol = FeatureCollection.from_pandas(_frame(0))
    assert len(fcol) == 0 and list(fcol) == []


def test_bad_frames():
    with pytest.raises(TypeError, match='pandas DataFrame'):
        FeatureCollection.from_pandas({'longitude': [1.], 'latitude': [1.]})
    with pytest.raises(ValueError, match="missing 'latitude'"):
        FeatureCollection.from_pandas(pd.DataFrame({'longitude': [1.]}))
    with pytest.raises(ValueError, match='may not be missing'):
        FeatureCollection.from_pandas(pd.DataFrame({'longitude': [1., np.nan], 'latitude': [1., 2.]}))
    with pytest.raises(ValueError, match='may not be missing'):
        FeatureCollection.from_pandas(
            pd.DataFrame({'longitude': pd.array([1., None], dtype='Float64'), 'latitude': [1., 2.]})
        )
    with pytest.raises(ValueError, match="repeated 'a'"):
        FeatureCollection.from_pandas(
            pd.DataFrame([[1., 2., 3, 4]], columns=['longitude', 'latitude', 'a', 'a'])
        )


@pytest.mark.filterwarnings(COPY_KEYWORD)
def test_no_data_columns(held):
    fcol = FeatureCollection.from_pandas(pd.DataFrame({'longitude': [1., 2.], 'latitude': [3., 4.]}, index=[7, 7]))
    assert [x.properties for x in fcol] == [{}, {}]
    assert len(fcol._shapes._source.properties) == 2

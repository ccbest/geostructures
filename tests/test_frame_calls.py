"""
pipe on a collection holding a Polars DataFrame: its function gets the held
frame, and the frame it gives back is read as a collection. No other name is
handed to the frame. test_pipe.py has the rules on what comes back.
"""
# pylint: disable=protected-access
import copy
from datetime import datetime, timedelta, timezone
import pickle
import sys
import warnings

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoPoint, Track
from geostructures.time import TimeInterval
from geostructures.utils.logging import _WARNINGS
from tests.functions import handed_names

pl = pytest.importorskip('polars')
cs = pytest.importorskip('polars.selectors')
from polars.testing import assert_frame_equal  # noqa: E402  pylint: disable=wrong-import-position

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)
N = 40


def _frame(n=N):
    """
    n points in time order, each row distinguishable (its id is in every
    column), under names of the source's own: lon, lat, t
    """
    ids = np.arange(n)
    return pl.DataFrame({
        'id': ids,
        'lon': ids * 1.5 - 30.0,
        'lat': ids * 0.5 - 10.0,
        't': pl.Series([T0 + timedelta(hours=int(i)) for i in ids]).dt.replace_time_zone('UTC'),
        'name': [f'p{i % 7}' for i in ids],
        'speed': ((ids * 37) % n) * 1.0,
        'k': ids * 10,
    })


def _read(frame, cls=FeatureCollection, **kwargs):
    return cls.from_polars(
        frame, lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t',
        **kwargs
    )


def _matched(col, source=None):
    """
    Every row's point and time is the one its source row (found by its id)
    had, and its data is that row's data with whatever columns were added
    """
    source = _frame() if source is None else source
    by_id = {row['id']: row for row in source.iter_rows(named=True)}
    for shape in col:
        row = by_id[shape.properties['id']]
        assert (shape.coordinate.longitude, shape.coordinate.latitude) == (row['lon'], row['lat'])
        assert shape.dt == TimeInterval(row['t'], row['t'])
        for key in ('name', 'speed', 'k'):
            if key in shape.properties:
                assert shape.properties[key] == row[key]


def _seen(seen, look):
    """A function that puts what look says of the frame it is given in seen, and returns the frame"""
    def _function(d):
        seen.append(look(d))
        return d
    return _function


def _in_place(change):
    """A function that makes change to the frame it is given, and returns it"""
    def _function(d):
        change(d)
        return d
    return _function


@pytest.fixture
def fcol():
    return _read(_frame())


@pytest.fixture
def strict():
    """Any warning is an error"""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        yield


# ---------------------------------------------------------------- the columns handed


def test_handed_columns_are_the_sources_names(fcol, strict):
    assert handed_names(fcol) == ['id', 'name', 'speed', 'k', 't', 'geometry_type', 'lon', 'lat']
    assert fcol.pipe(_seen(seen := [], lambda d: d.shape)) == fcol and seen == [(N, 8)]
    assert fcol['t'].dtype == pl.Datetime('us', 'UTC')

    # The point columns are the stores, as they are
    lons, lats = fcol._shapes._source.geometries.longitudes, fcol._shapes._source.geometries.latitudes
    assert np.array_equal(fcol['lon'].to_numpy(), lons)
    assert np.array_equal(fcol['lat'].to_numpy(), lats)
    assert fcol['t'].to_list() == _frame()['t'].to_list()


def test_the_frame_is_what_to_polars_gives(fcol, strict):
    seen = []
    fcol.pipe(_seen(seen, lambda d: d))
    assert_frame_equal(seen[0], fcol.to_polars())


def test_handed_columns_copy_nothing(fcol):
    seen = []
    fcol.pipe(_seen(seen, lambda d: d))
    handed, source = seen[0], fcol._shapes._source
    assert np.shares_memory(handed['lon'].to_numpy(), source.geometries.longitudes)
    assert np.shares_memory(handed['lat'].to_numpy(), source.geometries.latitudes)
    assert np.shares_memory(handed['t'].to_physical().to_numpy(), source.times.starts)


def test_a_frame_in_many_chunks(tmp_path):
    path = tmp_path / 'points.parquet'
    _frame().write_parquet(path, row_group_size=7)
    frame = pl.read_parquet(path)
    assert frame['id'].n_chunks() > 1

    col = _read(frame)
    _matched(col.pipe(lambda d: d.filter(pl.col('speed') > 10).sort('speed')))
    out = col.pipe(lambda d: d.rechunk().with_columns(x=1))
    assert out._shapes._source.geometries.longitudes is col._shapes._source.geometries.longitudes
    _matched(out)


def test_handed_times(strict):
    frame = _frame().with_columns(
        start=pl.col('t').dt.convert_time_zone('Europe/Paris'),
        end=(pl.col('t') + timedelta(minutes=30)).dt.convert_time_zone('Europe/Paris'),
    ).drop('t')
    col = FeatureCollection.from_polars(
        frame, lon_field='lon', lat_field='lat', time_start_field='start', time_end_field='end'
    )
    assert handed_names(col)[-5:-3] == ['start', 'end']
    assert col['start'].dtype == pl.Datetime('us', 'Europe/Paris')
    assert col['end'].to_list() == frame['end'].to_list()
    assert len(col.pipe(lambda d: d.filter(pl.col('start').dt.convert_time_zone('UTC') >= T0 + timedelta(hours=10)))) == N - 10


def test_times_without_a_zone_are_handed_without_one(strict):
    """A naive source is handed naive, so a naive comparison works as on the bare frame"""
    frame = _frame().with_columns(pl.col('t').dt.replace_time_zone(None))
    col = _read(frame)
    assert col['t'].dtype == pl.Datetime('us')
    assert col['t'].to_list() == frame['t'].to_list()
    after = pl.col('t') > datetime(2024, 1, 1, 10)
    out = col.pipe(lambda d: d.filter(after))
    assert len(out) == len(frame.filter(after)) == N - 11
    assert out[0].dt.start == T0 + timedelta(hours=11)
    # A zoned source keeps its zone, and an endpoint without a column takes the other's
    assert _read(_frame())['t'].dtype == pl.Datetime('us', 'UTC')
    col = FeatureCollection.from_polars(frame, lon_field='lon', lat_field='lat', time_start_field='t')
    assert col['t'].dtype == col['datetime_end'].dtype == pl.Datetime('us')


def test_rows_without_a_time_are_handed_as_missing(strict):
    frame = _frame().with_columns(
        t=pl.when(pl.col('id') % 4 == 0).then(None).otherwise(pl.col('t'))
    )
    col = _read(frame)
    assert col['t'].null_count() == N // 4
    assert col['t'].to_list() == frame['t'].to_list()
    untimed = col.pipe(lambda d: d.filter(pl.col('t').is_null()))
    assert len(untimed) == N // 4
    assert all(x.dt is None for x in untimed)


def test_a_source_without_a_time_hands_none(strict):
    col = FeatureCollection.from_polars(_frame().drop('t'), lon_field='lon', lat_field='lat')
    assert handed_names(col) == ['id', 'name', 'speed', 'k', 'geometry_type', 'lon', 'lat']
    assert len(col.pipe(lambda d: d.sort('speed'))) == N


def test_a_source_read_with_a_crs_hands_wgs84_degrees(strict):
    frame = _frame().with_columns(x=pl.col('lon') * 100_000, y=pl.col('lat') * 100_000)
    col = FeatureCollection.from_polars(
        frame.drop('lon', 'lat'), lon_field='x', lat_field='y', time_start_field='t',
        time_end_field='t', crs='EPSG:3857',
    )
    assert handed_names(col)[-4:] == ['t', 'geometry_type', 'longitude', 'latitude']
    lons = col._shapes._source.geometries.longitudes
    assert np.array_equal(col['longitude'].to_numpy(), lons)
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        col.pipe(lambda d: d.filter(pl.col('x') > 0))
    # Carried by a subset and by a frame call
    assert handed_names(col.pipe(lambda d: d.sort('speed').filter(pl.col('k') > 50)))[-4:] == ['t', 'geometry_type', 'longitude', 'latitude']


def test_a_data_column_with_a_handed_name_keeps_it():
    frame = _frame().with_columns(
        x=pl.col('lon') * 100_000, y=pl.col('lat') * 100_000, longitude=pl.lit('mine')
    )
    col = FeatureCollection.from_polars(
        frame.drop('lon', 'lat'), lon_field='x', lat_field='y', crs='EPSG:3857',
    )
    assert col['longitude'].unique().to_list() == ['mine']
    assert 'gs_longitude' in handed_names(col)
    # The points are read from the column they were handed in, and the data column stays data
    out = col.pipe(lambda d: d.filter(pl.col('gs_longitude') > 0).with_columns(longitude=pl.lit('new')))
    assert out[0].properties['longitude'] == 'new' and out[0].coordinate.longitude > 0
    assert handed_names(out) == handed_names(col)


def test_a_data_column_with_the_other_handed_name_too(strict):
    """The data's 'longitude' and 'gs_longitude' both stay, and the points' is 'gs_longitude_1'"""
    before = set(_WARNINGS)
    frame = _frame().with_columns(
        x=pl.col('lon') * 100_000, y=pl.col('lat') * 100_000,
        longitude=pl.lit('mine'), gs_longitude=pl.lit('mine too'),
    )
    col = FeatureCollection.from_polars(
        frame.drop('lon', 'lat'), lon_field='x', lat_field='y', crs='EPSG:3857',
    )
    assert col['gs_longitude'].unique().to_list() == ['mine too']
    assert 'gs_longitude_1' in handed_names(col)
    assert col.pipe(lambda d: d) == col
    # The once-only warning is left for the test above
    _WARNINGS.intersection_update(before)


def test_a_frame_without_data_columns():
    frame = _frame().select('lon', 'lat', 't')
    col = _read(frame)
    assert handed_names(col) == ['t', 'geometry_type', 'lon', 'lat']
    out = col.pipe(lambda d: d.filter(pl.col('lon') > 0).sort('lat', descending=True))
    assert [x.coordinate.longitude for x in out] == sorted(
        [x for x in frame['lon'] if x > 0], reverse=True
    )
    assert handed_names(out) == ['t', 'geometry_type', 'lon', 'lat']


# ---------------------------------------------------------------- calls and results


def _chain(d, names):
    """Filter, a new column, a sort, a filter on the time and a left join"""
    return (
        d.filter(pl.col('speed') > 5)
        .with_columns(knots=pl.col('speed') * 1.944)
        .sort('name', 'speed')
        .filter(pl.col('t') > T0 + timedelta(hours=3))
        .join(names, on='name', how='left', maintain_order='left')
    )


def test_a_chain_matches_the_bare_frame(fcol, strict):
    names = pl.DataFrame({'name': ['p1', 'p1', 'p3'], 'label': ['a', 'b', 'c']})
    out = fcol.pipe(_chain, names)
    bare = _chain(_frame(), names)
    assert type(out) is FeatureCollection
    assert len(out) == len(bare) > N // 2
    assert handed_names(out) == bare.columns[:1] + bare.columns[4:] + ['t', 'geometry_type', 'lon', 'lat']
    assert_frame_equal(out._shapes._source.properties.frame, bare.drop('lon', 'lat', 't'))
    assert [x.coordinate.longitude for x in out] == bare['lon'].to_list()
    _matched(out)

    # A pipe for each step gives the same collection
    steps = (
        fcol.pipe(lambda d: d.filter(pl.col('speed') > 5))
        .pipe(lambda d: d.with_columns(knots=pl.col('speed') * 1.944))
        .pipe(lambda d: d.sort('name', 'speed'))
        .pipe(lambda d: d.filter(pl.col('t') > T0 + timedelta(hours=3)))
        .pipe(lambda d: d.join(names, on='name', how='left', maintain_order='left'))
    )
    assert steps == out


def test_columns_left_alone_are_not_copied(fcol, strict):
    out = fcol.pipe(lambda d: d.with_columns(knots=pl.col('speed') * 2))
    old, new = fcol._shapes._source, out._shapes._source
    assert new.geometries.longitudes is old.geometries.longitudes
    assert new.geometries.latitudes is old.geometries.latitudes
    assert new.times is old.times
    assert out['knots'].to_list() == (_frame()['speed'] * 2).to_list()
    _matched(out)


def test_a_left_join_repeats_points(fcol, strict):
    out = fcol.pipe(lambda d: d.join(pl.DataFrame({'id': [3, 3, 5], 'x': [1, 2, 3]}), on='id', how='left'))
    assert len(out) == N + 1
    assert [x.properties['id'] for x in out][3:6] == [3, 3, 4]
    _matched(out)


def test_rows_with_no_point_raise(fcol):
    for call in (
        lambda d: d.join(pl.DataFrame({'id': [-1]}), on='id', how='full'),
        lambda d: d.with_columns(pl.all().shift(1)),
        lambda d: d.vstack(d.clear(1)),
        lambda d: d.extend(d.clear(1)),
    ):
        with pytest.raises(ValueError, match="row [0-9]+ has no 'lon', and every row needs a point"):
            fcol.pipe(call)
    assert len(fcol) == N
    _matched(fcol)


def test_every_column_a_function_makes_is_data(strict):
    """Whatever its name: there is no reserved one"""
    col = _read(_frame().with_columns(__row_id=pl.col('id')))
    out = col.pipe(lambda d: d.with_columns(pl.all().shift().name.suffix('_prev'), __gs_flag=1))
    assert handed_names(out) == [
        'id', 'name', 'speed', 'k', '__row_id', 'id_prev', 'name_prev', 'speed_prev', 'k_prev',
        '__row_id_prev', 't_prev', 'geometry_type_prev', 'lon_prev', 'lat_prev', '__gs_flag',
        't', 'geometry_type', 'lon', 'lat',
    ]
    _matched(out)


def test_a_struct_of_every_column(strict):
    col = _read(_frame())
    out = col.pipe(lambda d: d.with_columns(pl.struct(pl.all()).alias('s')))
    assert out['s'].to_list() == col.to_polars().to_dicts()
    _matched(out)


def test_grouping(fcol, strict):
    # The first row of each group is a row of the collection
    out = fcol.pipe(lambda d: d.group_by('name', maintain_order=True).first())
    assert type(out) is FeatureCollection and len(out) == 7
    _matched(out)


def test_a_renamed_point_column_raises(fcol):
    """Its name is how it is known: a data column takes any new one"""
    for call in (
        lambda d: d.rename(str.upper),
        lambda d: d.rename({'lon': 'x'}),
        lambda d: d.map_rows(lambda row: row),
    ):
        with pytest.raises(ValueError, match="returned a frame without 'lon'.*must keep the columns"):
            fcol.pipe(call)
    out = fcol.pipe(lambda d: d.rename({'speed': 'SPEED'}))
    assert handed_names(out) == ['id', 'name', 'SPEED', 'k', 't', 'geometry_type', 'lon', 'lat']


def test_the_tools_own_errors_come_through(fcol):
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        fcol.pipe(lambda d: d.sort('no_such_column'))
    with pytest.raises(AttributeError, match="'DataFrame' object has no attribute 'sort_values'"):
        fcol.pipe(lambda d: d.sort_values('speed'))
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        fcol['no_such_column']  # pylint: disable=pointless-statement
    assert len(fcol) == N


def test_a_select_with_the_points_and_times(fcol, strict):
    out = fcol.pipe(lambda d: d.select('id', 'speed', (pl.col('k') * 2).alias('k2'), 'lon', 'lat', 't'))
    assert type(out) is FeatureCollection
    assert handed_names(out) == ['id', 'speed', 'k2', 't', 'geometry_type', 'lon', 'lat']
    assert [x.properties['k2'] for x in out] == [x.properties['id'] * 20 for x in out]
    _matched(out)
    _matched(fcol.pipe(lambda d: d.select(pl.all())))


def test_unique(strict):
    frame = pl.concat([_frame(), _frame().head(3)])
    out = _read(frame).pipe(lambda d: d.unique(maintain_order=True))
    assert len(out) == N
    _matched(out)
    assert len(_read(frame).pipe(lambda d: d.unique(subset=['name']))) == 7


def test_selectors(fcol, strict):
    out = fcol.pipe(lambda d: d.with_columns(cs.integer().reverse()))
    assert type(out) is FeatureCollection
    assert out['k'].to_list() == _frame()['k'].to_list()[::-1]
    assert out['lon'].to_list() == _frame()['lon'].to_list()

    out = fcol.pipe(lambda d: d.with_columns((cs.numeric() - cs.by_name('lon', 'lat')) * 2))
    assert out['speed'].to_list() == (_frame()['speed'] * 2).to_list()


def test_the_callers_frame_is_unchanged():
    frame = _frame()
    before = frame.clone()
    col = _read(frame)
    col.pipe(lambda d: d.with_columns(speed=pl.col('speed') * 3).sort('k', descending=True).filter(pl.col('id') > 3))
    col.pipe(_in_place(lambda d: d.__setitem__((0, 'speed'), 9.0)))
    col.pipe(_in_place(lambda d: d.drop_in_place('name')))
    assert_frame_equal(frame, before)
    _matched(col)


def test_a_function_changing_its_frame_in_place(fcol, strict):
    """The function has a frame of its own: the collection never changes"""
    assert len(fcol.pipe(_in_place(lambda d: d.extend(d)))) == 2 * N
    _matched(fcol.pipe(_in_place(lambda d: d.extend(d))))
    out = fcol.pipe(_in_place(lambda d: d.insert_column(0, pl.Series('x', [1] * N))))
    assert type(out) is FeatureCollection and out[3].properties['x'] == 1
    out = fcol.pipe(_in_place(lambda d: d.__setitem__((0, 'lon'), 9.0)))
    assert out[0].coordinate.longitude == 9.0 and out[1] == fcol[1]
    _matched(fcol)
    assert fcol['lon'].to_list() == _frame()['lon'].to_list()


def test_empty_results(fcol, strict):
    out = fcol.pipe(lambda d: d.filter(pl.col('speed') < 0))
    assert len(out) == 0
    assert handed_names(out) == handed_names(fcol)
    assert len(out.pipe(lambda d: d.sort('speed').with_columns(x=pl.lit(1)))) == 0


def test_to_methods_after_a_chain(fcol):
    out = fcol.pipe(lambda d: d.filter(pl.col('speed') > 5).sort('speed').with_columns(knots=pl.col('speed') * 2))
    reference = FeatureCollection(list(out))
    assert out.to_geojson() == reference.to_geojson()
    # The same rows, under the source's names
    assert_frame_equal(
        out.to_polars().rename({'t': 'datetime_start', 'lon': 'longitude', 'lat': 'latitude'}),
        reference.to_polars().drop('datetime_end'),
    )
    assert out.bounds == reference.bounds
    assert out.filter_by_dt(TimeInterval(T0, T0 + timedelta(hours=20))) == \
        reference.filter_by_dt(TimeInterval(T0, T0 + timedelta(hours=20)))
    shapely = pytest.importorskip('shapely')
    assert shapely.equals(out.to_shapely(), reference.to_shapely()).all()


def test_frame_calls_and_geostructures_methods_mix(fcol, strict):
    window = TimeInterval(T0 + timedelta(hours=5), T0 + timedelta(hours=30))
    out = fcol.pipe(lambda d: d.filter(pl.col('speed') > 5)).filter_by_dt(window).pipe(lambda d: d.sort('speed'))
    reference = FeatureCollection(list(fcol.pipe(lambda d: d.filter(pl.col('speed') > 5)))).filter_by_dt(window)
    assert [x.properties['speed'] for x in out] == sorted(x.properties['speed'] for x in reference)
    assert len(out) > 10
    _matched(out)


def test_frame_calls_without_pandas(monkeypatch, fcol, strict):
    for name in ('pandas', 'geopandas'):
        monkeypatch.setitem(sys.modules, name, None)
    _matched(fcol.pipe(lambda d: d.filter(pl.col('speed') > 5).sort('speed').with_columns(x=pl.lit(1))))


# ---------------------------------------------------------------- fc[...]


def test_item_access(fcol, strict):
    assert fcol['speed'].to_list() == _frame()['speed'].to_list()
    assert isinstance(fcol[0], GeoPoint)
    assert isinstance(fcol[np.int64(3)], GeoPoint)
    assert len(fcol[2:5]) == 3


@pytest.mark.parametrize('cls', [FeatureCollection, Track])
def test_other_keys_point_to_pipe(cls):
    col = _read(_frame(), cls)
    for key in (col['speed'] > 10, (col['speed'] > 10).to_numpy(), ['speed'], (0, 'speed'), pl.col('speed')):
        with pytest.raises(TypeError, match=r"is indexed by.*with pipe: fc\.pipe\(lambda d: d\.filter"):
            col[key]  # pylint: disable=pointless-statement
    for key in ('speed', (0, 'speed'), ['speed']):
        with pytest.raises(TypeError, match=r'set by position or slice.*fc\.pipe\(lambda d: d\.with_columns'):
            col[key] = 1.0
    _matched(col)


def test_track_item_access(strict):
    track = _read(_frame(), Track)
    assert track['speed'].to_list() == _frame()['speed'].to_list()
    assert track[T0 + timedelta(hours=2)][0].properties['id'] == 2
    with pytest.raises(TypeError, match='Tracks cannot be indexed by'):
        track[np.int64(1)]  # pylint: disable=pointless-statement


def test_item_access_without_a_frame():
    shapes = [GeoPoint(Coordinate(1.0, 2.0), dt=T0)]
    with pytest.raises(TypeError):
        FeatureCollection(shapes)['speed']  # pylint: disable=pointless-statement
    with pytest.raises(TypeError, match='Tracks cannot be indexed by'):
        Track(shapes)['speed']  # pylint: disable=pointless-statement


# ---------------------------------------------------------------- names that clash


def test_filter_of_an_expression_points_to_pipe(fcol, strict):
    for args, kwargs in (((pl.col('speed') > 10,), {}), ((fcol['speed'] > 10,), {}), ((), {'name': 'p1'})):
        with pytest.raises(TypeError, match=r"filter\(\) takes one function.*fc\.pipe\(lambda d: d\.filter"):
            fcol.filter(*args, **kwargs)
    _matched(fcol.pipe(lambda d: d.filter(pl.col('speed') > 10, k=50)))
    assert len(fcol.pipe(lambda d: d.filter(name='p1'))) == len(_frame().filter(name='p1'))


def test_filter_of_a_function_is_geostructures(fcol):
    with pytest.warns(DeprecationWarning, match=r'fc\.pipe.*filter_by_predicate'):
        out = fcol.filter(lambda x: x.properties['speed'] > 10)
    assert len(out) == int((_frame()['speed'] > 10).sum())
    with pytest.warns(DeprecationWarning):
        out = fcol.filter(predicate=lambda x: x.properties['speed'] > 10)
    _matched(out)


def test_remove(fcol, strict):
    with pytest.raises(TypeError, match='remove.. takes a shape, not Expr.*through pipe'):
        fcol.remove(pl.col('speed') > 10)
    out = fcol.pipe(lambda d: d.remove(pl.col('speed') > 10))
    assert len(out) == int((_frame()['speed'] <= 10).sum())
    _matched(out)

    shape = fcol[4]
    fcol.remove(shape)
    assert len(fcol) == N - 1
    assert shape not in fcol


def test_pop(fcol, strict):
    with pytest.raises(TypeError, match='pop.. takes a position, not str.*with pipe'):
        fcol.pop('speed')
    assert fcol.pop(0).properties['id'] == 0 and len(fcol) == N - 1


def test_remove_without_a_frame():
    shapes = [GeoPoint(Coordinate(1.0, 2.0)), GeoPoint(Coordinate(3.0, 4.0))]
    col = FeatureCollection(shapes)
    with pytest.raises(ValueError):
        col.remove(1)
    with pytest.raises(TypeError, match='remove'):
        col.remove()
    col.remove(shape=shapes[0])
    assert col == FeatureCollection(shapes[1:])


def test_count(fcol, strict):
    with pytest.raises(TypeError, match='count.. takes a shape, not str.*through pipe'):
        fcol.count('speed')
    assert fcol.count(fcol[3]) == 1
    assert fcol.count(shape=fcol[3]) == 1


def test_count_without_a_frame():
    shapes = [GeoPoint(Coordinate(1.0, 2.0)), GeoPoint(Coordinate(1.0, 2.0))]
    col = FeatureCollection(shapes)
    assert col.count(shapes[0]) == 2
    assert col.count(1) == 0
    with pytest.raises(TypeError, match='count'):
        col.count()


def test_extend(strict):
    for cls in (FeatureCollection, Track):
        col = _read(_frame(), cls)
        # A frame's rows are not shapes
        with pytest.raises(TypeError, match='may only contain shapes, not Series'):
            col.extend(_frame())
        _matched(col)
        col.extend([GeoPoint(Coordinate(1.0, 2.0), dt=T0 + timedelta(days=10))])
        assert len(col) == N + 1


def test_clear_is_geostructures(fcol):
    fcol.clear()
    assert len(fcol) == 0


# ---------------------------------------------------------------- Track


def test_track_frame_calls(strict):
    track = _read(_frame(), Track)
    kept = track.pipe(lambda d: d.filter(pl.col('speed') > 10))
    assert type(kept) is Track
    _matched(kept)
    assert type(track.pipe(lambda d: d.with_columns(x=pl.lit(1)))) is Track
    assert track.pipe(lambda d: d.sort('speed')) == track
    assert type(track) is Track and len(track) == N
    _matched(track)


# ---------------------------------------------------------------- names the collection does not have


def test_private_names_are_not_handed_on(fcol):
    for name in ('_private', '__geo_interface__', '__array__', '__dataframe__'):
        assert not hasattr(fcol, name)
    with pytest.raises(AttributeError, match="'FeatureCollection' object has no attribute '_x'"):
        _ = fcol._x


def test_a_property_error_is_not_swallowed():
    class Sub(FeatureCollection):  # pylint: disable=missing-class-docstring
        @property
        def broken(self):
            raise AttributeError('the real error')

    col = _read(_frame(), Sub)
    with pytest.raises(AttributeError, match='the real error'):
        _ = col.broken


def test_copy_pickle_and_dir(fcol, strict):
    for other in (pickle.loads(pickle.dumps(fcol)), copy.copy(fcol), copy.deepcopy(fcol), fcol.copy()):
        _matched(other.pipe(lambda d: d.filter(pl.col('speed') > 10).sort('speed')))
    assert {'pipe', 'collect', 'lazy', 'filter_by_dt', 'bounds'} <= set(dir(fcol))
    assert not {'with_columns', 'sort', 'columns'} & set(dir(fcol))


def test_a_collection_without_a_frame():
    col = FeatureCollection([GeoPoint(Coordinate(1.0, 2.0))])
    with pytest.raises(AttributeError, match=r"has no attribute 'sort' \(it holds no frame; use fc\.as_frame\('polars'\) first"):
        col.sort('x')
    with pytest.raises(AttributeError, match=r"^pipe\(\) needs a frame, and this FeatureCollection holds none; "
                                             r"use fc\.as_frame\('polars'\) or fc\.as_frame\('pandas'\) first$"):
        col.pipe(len)
    for name in ('collect', 'lazy'):
        with pytest.raises(AttributeError, match=rf"^{name}\(\) needs a frame.*use fc\.as_frame\('polars'\) first$"):
            getattr(col, name)()
    assert not hasattr(col, 'columns')


def test_pipe_with_no_tool_installed(monkeypatch):
    for name in ('polars', 'pandas'):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(AttributeError, match=r'holds none; install geostructures\[polars\] or geostructures\[pandas\]'):
        FeatureCollection([GeoPoint(Coordinate(1.0, 2.0))]).pipe(len)


def test_frame_names_point_to_pipe():
    pd = pytest.importorskip('pandas')
    eager = _read(_frame())
    pandas = FeatureCollection.from_pandas(
        pd.DataFrame({'speed': [1.0], 'lon': [1.0], 'lat': [2.0]}), lon_field='lon', lat_field='lat'
    )
    for col, names in (
        (eager, ('sort', 'with_columns', 'select', 'group_by', 'describe', 'join', 'write_csv', 'deserialize')),
        (eager.lazy(), ('sort', 'with_columns', 'explain', 'collect_schema', 'sink_parquet')),
        (eager.lazy().pipe(lambda d: d.sort('speed')), ('sort', 'with_columns')),
        (pandas, ('query', 'sort_values', 'assign', 'groupby', 'merge', 'from_dict')),
    ):
        for name in names:
            with pytest.raises(AttributeError, match=rf"has no attribute '{name}'.*fc\.pipe\(lambda d: d\.{name}\(\.\.\.\)\)$"):
                getattr(col, name)
            assert not hasattr(col, name) and name not in dir(col)
    for col, name in ((eager, 'columns'), (eager, 'schema'), (eager.lazy(), 'width'), (pandas, 'shape'), (pandas, 'loc')):
        with pytest.raises(AttributeError, match=rf'fc\.pipe\(lambda d: d\.{name}\)$'):
            getattr(col, name)
    for col in (eager, eager.lazy(), pandas):
        with pytest.raises(AttributeError, match=r"has no attribute 'speed'\. Read a column with fc\['speed'\]$"):
            _ = col.speed
        with pytest.raises(AttributeError, match="has no attribute 'lenght'$"):
            _ = col.lenght


def test_collect_and_lazy_on_the_wrong_frame(fcol):
    with pytest.raises(TypeError, match=r'collect\(\) is for .* a Polars LazyFrame; .* holds a Polars DataFrame, already'):
        fcol.collect()
    pytest.importorskip('pandas')
    for name in ('collect', 'lazy'):
        with pytest.raises(TypeError, match=rf'{name}\(\) is for a collection holding a Polars .* holds a pandas frame'):
            getattr(fcol.as_frame('pandas'), name)()

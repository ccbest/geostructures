"""
pipe on a collection holding a Polars LazyFrame: it adds to the plan and runs
nothing, the points and times are read the first time something needs them
(the plan run for their columns alone), collect() and lazy() give collections,
and a lazy collection is not changed in place.
"""
# pylint: disable=protected-access
import copy
from datetime import datetime, timedelta, timezone
import pickle
import sys
import warnings

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoBox, GeoPoint, Track
from geostructures import _polars_io
from geostructures._polars_io import _FrameRows, _LazyFrameRows
from geostructures.time import TimeInterval
from tests.functions import handed_names

pl = pytest.importorskip('polars')
from polars.testing import assert_frame_equal  # noqa: E402  pylint: disable=wrong-import-position

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)
N = 40
NAMES = pl.DataFrame({'name': ['p1', 'p1', 'p3'], 'label': ['a', 'b', 'c']})
WINDOW = TimeInterval(T0 + timedelta(hours=5), T0 + timedelta(hours=30))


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


def _steps(d, names):
    """Filter, a new column, a sort, a filter on the time and a left join"""
    return (
        d.filter(pl.col('speed') > 5)
        .with_columns(knots=pl.col('speed') * 1.944)
        .sort('name', 'speed')
        .filter(pl.col('t') > T0 + timedelta(hours=3))
        .join(names, on='name', how='left', maintain_order='left')
    )


def _chain(col, names):
    """_steps in two pipes; on a bare frame, _steps"""
    if isinstance(col, (pl.DataFrame, pl.LazyFrame)):
        return _steps(col, names)
    return col.pipe(lambda d: d.filter(pl.col('speed') > 5)).pipe(_steps, names)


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
    """A function that puts what look says of the plan it is given in seen, and returns the plan"""
    def _function(d):
        seen.append(look(d))
        return d
    return _function


def _pending(col):
    return '_pending' in col.__dict__


@pytest.fixture
def runs(monkeypatch):
    """How many times a plan is run"""
    count = {'n': 0}
    collect = _polars_io._collect

    def _counted(plan, **kwargs):
        count['n'] += 1
        return collect(plan, **kwargs)

    monkeypatch.setattr(_polars_io, '_collect', _counted)
    return count


@pytest.fixture
def lazy():
    return _read(_frame().lazy())


@pytest.fixture
def strict():
    """Any warning is an error"""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        yield


# ---------------------------------------------------------------- laziness


def test_a_chain_runs_nothing_until_its_rows_are_needed(runs, strict):
    col = _read(_frame().lazy())
    assert runs['n'] == 1  # from_polars: the stores' columns

    out = _chain(col, NAMES.lazy())
    assert runs['n'] == 1 and _pending(out)

    assert len(out) > 10
    assert runs['n'] == 2 and not _pending(out)
    # The points and times were run for, and the data left in the plan
    assert isinstance(out._shapes._source.properties, _LazyFrameRows)

    _matched(out)  # the data: the plan run once more
    _matched(out)
    assert runs['n'] == 3


def test_rows_are_resolved_in_one_run(runs, strict):
    col = _read(_frame().lazy())
    runs['n'] = 0
    out = _chain(col, NAMES.lazy())
    assert len(out) > 10 and len(out) == len(out)
    assert runs['n'] == 1

    # The whole chain in one pipe
    runs['n'] = 0
    assert col.pipe(_steps, NAMES.lazy()) == out
    assert _chain(col, NAMES.lazy()).collect() == out


def test_the_same_chain_as_eager_and_as_the_bare_plan(strict):
    eager = _chain(_read(_frame()), NAMES)
    out = _chain(_read(_frame().lazy()), NAMES.lazy())
    assert type(out) is FeatureCollection
    assert out == eager
    assert handed_names(out.collect()) == handed_names(eager)

    bare = _chain(_frame().lazy(), NAMES.lazy()).collect()
    assert [x.properties['id'] for x in out] == bare['id'].to_list()
    assert [x.coordinate.longitude for x in out] == bare['lon'].to_list()
    assert_frame_equal(out._shapes._source.properties.collect(), bare.drop('lon', 'lat', 't'))


def test_every_kind_of_step_keeps_the_parts_matched(lazy, strict):
    for out in (
        lazy.pipe(lambda d: d.with_columns(knots=pl.col('speed') * 2)),
        lazy.pipe(lambda d: d.filter(pl.col('speed') > 10)),
        lazy.pipe(lambda d: d.sort('speed', descending=True)),
        lazy.pipe(lambda d: d.join(pl.LazyFrame({'id': [3, 3, 5], 'x': [1, 2, 3]}), on='id', how='left')),
        lazy.pipe(lambda d: d.head(7)),
        lazy.pipe(lambda d: d.filter(pl.col('k') > 50))[2:9],
        lazy.pipe(lambda d: d.with_columns(cs_k=pl.col('k')).filter(pl.col('lon') > 0).sort('lat')),
    ):
        _matched(out)
    out = lazy.pipe(lambda d: d.join(pl.LazyFrame({'id': [3, 3, 5], 'x': [1, 2, 3]}), on='id', how='left'))
    assert sorted(x.properties['id'] for x in out).count(3) == 2


def test_numbered_after_a_subset(lazy, strict):
    # filter_by_dt adds a gather to the plan
    subset = lazy.filter_by_dt(WINDOW)
    assert isinstance(subset._shapes._source.properties, _LazyFrameRows)
    out = subset.pipe(lambda d: d.sort('speed').filter(pl.col('k') > 100))
    expected = _read(_frame()).filter_by_dt(WINDOW).pipe(lambda d: d.sort('speed').filter(pl.col('k') > 100))
    assert out == expected
    _matched(out)


def test_geostructures_methods_in_a_lazy_chain(lazy, strict):
    box = GeoBox(Coordinate(-20., 10.), Coordinate(20., -10.))
    eager = _read(_frame())
    for col in (lazy, eager):
        out = col.pipe(lambda d: d.filter(pl.col('speed') > 5)).filter_by_dt(WINDOW).pipe(lambda d: d.sort('speed'))
        assert len(out) > 5
        _matched(out)
    assert lazy.pipe(lambda d: d.filter(pl.col('speed') > 5)).filter_by_dt(WINDOW).pipe(lambda d: d.sort('speed')) == \
        eager.pipe(lambda d: d.filter(pl.col('speed') > 5)).filter_by_dt(WINDOW).pipe(lambda d: d.sort('speed'))
    assert lazy.pipe(lambda d: d.sort('speed')).filter_by_intersection(box) == \
        eager.pipe(lambda d: d.sort('speed')).filter_by_intersection(box)
    assert lazy.pipe(lambda d: d.filter(pl.col('k') > 30)).bounds == eager.pipe(lambda d: d.filter(pl.col('k') > 30)).bounds


# ---------------------------------------------------------------- the columns handed


def test_handed_columns(lazy, strict):
    assert handed_names(lazy) == ['id', 'name', 'speed', 'k', 't', 'geometry_type', 'lon', 'lat']
    seen = []
    lazy.pipe(_seen(seen, lambda d: d.collect_schema()['t']))
    lazy.pipe(_seen(seen, lambda d: d.select('lon', 'lat', 't').collect()))
    assert seen[0] == pl.Datetime('us', 'UTC')
    assert seen[1].equals(_frame().select('lon', 'lat', 't'))


def test_a_filter_reaches_the_source(lazy, tmp_path, strict):
    """The function's plan is the source's own, renamed, so nothing is put between a filter and the file"""
    path = tmp_path / 'points.parquet'
    _frame().write_parquet(path)
    seen = []
    out = _read(pl.scan_parquet(path)).pipe(lambda d: d.filter(pl.col('speed') > 30))
    out.pipe(_seen(seen, lambda d: d.explain()))
    scan = seen[0][seen[0].index('Parquet SCAN'):]
    assert 'SELECTION' in scan and 'speed' in scan and 'python' not in seen[0].lower()
    assert len(out) == int((_frame()['speed'] > 30).sum())


def test_rows_without_a_time_are_handed_as_missing(strict):
    frame = _frame().with_columns(
        t=pl.when(pl.col('id') % 4 == 0).then(None).otherwise(pl.col('t'))
    )
    col = _read(frame.lazy())
    untimed = col.pipe(lambda d: d.filter(pl.col('t').is_null()))
    assert len(untimed) == N // 4
    assert all(x.dt is None for x in untimed)


def test_handed_times_and_a_source_read_with_a_crs(strict):
    frame = _frame().with_columns(
        x=pl.col('lon') * 100_000, y=pl.col('lat') * 100_000,
        end=(pl.col('t') + timedelta(minutes=30)).dt.convert_time_zone('Europe/Paris'),
    ).drop('lon', 'lat')
    fields = {'lon_field': 'x', 'lat_field': 'y', 'time_start_field': 't', 'time_end_field': 'end', 'crs': 'EPSG:3857'}
    col = FeatureCollection.from_polars(frame.lazy(), **fields)
    assert handed_names(col)[-5:] == ['t', 'end', 'geometry_type', 'longitude', 'latitude']
    seen = []
    col.pipe(_seen(seen, lambda d: d.collect_schema()['end']))
    assert seen == [pl.Datetime('us', 'Europe/Paris')]
    out = col.pipe(lambda d: d.filter(pl.col('longitude') > 0).sort('end', descending=True))
    eager = FeatureCollection.from_polars(frame, **fields).pipe(
        lambda d: d.filter(pl.col('longitude') > 0).sort('end', descending=True)
    )
    assert out == eager and len(out) > 5
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        col.pipe(lambda d: d.filter(pl.col('x') > 0))


def test_times_without_a_zone_are_handed_without_one(strict):
    """As on a DataFrame"""
    frame = _frame().with_columns(pl.col('t').dt.replace_time_zone(None))
    col = _read(frame.lazy())
    seen = []
    after = pl.col('t') > datetime(2024, 1, 1, 10)
    out = col.pipe(_seen(seen, lambda d: d.collect_schema()['t'])).pipe(lambda d: d.filter(after))
    out.pipe(_seen(seen, lambda d: d.collect_schema()['t']))
    assert seen == [pl.Datetime('us')] * 2
    assert len(out) == N - 11
    assert len(out.collect().pipe(lambda d: d.filter(after))) == N - 11


def test_names_the_row_order_check_uses(strict):
    """A source column named like one the check adds to a plan is the user's data, and the plan works"""
    frame = _frame().with_columns(__gs_lon=pl.lit(1.0), __gs_lon_1=pl.lit(2.0), __gs_lat=pl.lit(3.0))
    col = _read(frame.lazy())
    assert col._shapes._source.properties.guard == ('__gs_lon_2', '__gs_lat_1', '__gs_start')
    out = col.pipe(lambda d: d.filter(pl.col('speed') > 10).sort('speed'))
    assert len(out) == int((frame['speed'] > 10).sum())
    _matched(out)
    assert [x.properties['__gs_lon'] for x in out] == [1.0] * len(out)
    for other in (out, out.collect(), col, col.collect()):
        assert handed_names(other) == [
            'id', 'name', 'speed', 'k', '__gs_lon', '__gs_lon_1', '__gs_lat', 't', 'geometry_type', 'lon', 'lat'
        ]
    assert out.collect()['__gs_lat'].to_list() == [3.0] * len(out)


def test_a_source_without_a_time_hands_none(strict):
    col = FeatureCollection.from_polars(_frame().drop('t').lazy(), lon_field='lon', lat_field='lat')
    assert handed_names(col) == ['id', 'name', 'speed', 'k', 'geometry_type', 'lon', 'lat']
    assert len(col.pipe(lambda d: d.sort('speed'))) == N


def test_a_plan_without_data_columns(strict):
    col = _read(_frame().select('lon', 'lat', 't').lazy())
    out = col.pipe(lambda d: d.filter(pl.col('lon') > 0).sort('lat', descending=True))
    assert [x.coordinate.longitude for x in out] == sorted(
        [x for x in _frame()['lon'] if x > 0], reverse=True
    )
    assert out[0].properties == {'datetime_start': out[0].start, 'datetime_end': out[0].end}


# ---------------------------------------------------------------- calls and results


def test_a_struct_of_every_column(lazy, strict):
    out = lazy.pipe(lambda d: d.with_columns(pl.struct(pl.all()).alias('s')))
    assert list(out[0].properties['s']) == ['id', 'name', 'speed', 'k', 't', 'geometry_type', 'lon', 'lat']
    _matched(out)


def test_every_column_a_function_makes_is_data(lazy, strict):
    out = lazy.pipe(lambda d: d.with_columns(pl.all().name.suffix('_x'), __gs_flag=1))
    assert handed_names(out) == [
        'id', 'name', 'speed', 'k', 'id_x', 'name_x', 'speed_x', 'k_x', 't_x', 'geometry_type_x', 'lon_x',
        'lat_x', '__gs_flag', 't', 'geometry_type', 'lon', 'lat',
    ]
    assert len(out) == N
    _matched(out)


def test_a_summary_joined_back_in_one_pipe(lazy, strict):
    """A result by group, joined to the rows inside the function"""
    def _with_max(d):
        return d.join(d.group_by('name').agg(top=pl.col('speed').max()), on='name', how='left')

    out = lazy.pipe(_with_max)
    top = {name: speed for name, speed in _frame().group_by('name').agg(pl.col('speed').max()).iter_rows()}
    assert [x.properties['top'] for x in out] == [top[x.properties['name']] for x in out]
    _matched(out)


def test_rows_with_no_point_raise_when_resolved(lazy):
    for call in (
        lambda d: d.join(pl.LazyFrame({'id': [-1]}), on='id', how='full'),
        lambda d: d.with_columns(pl.all().shift(1)),
    ):
        out = lazy.pipe(call)
        for need in (len, lambda x: x.collect(), lambda x: x.to_polars()):
            with pytest.raises(ValueError, match="row [0-9]+ has no 'lon', and every row needs a point"):
                need(out)
        assert _pending(out)
    _matched(lazy)


def test_a_select_with_the_points_and_times(lazy, strict):
    out = lazy.pipe(lambda d: d.select('id', 'speed', (pl.col('k') * 2).alias('k2'), 'lon', 'lat', 't'))
    assert handed_names(out) == ['id', 'speed', 'k2', 't', 'geometry_type', 'lon', 'lat']
    assert [x.properties['k2'] for x in out] == [x.properties['id'] * 20 for x in out]
    _matched(out)
    _matched(lazy.pipe(lambda d: d.select(pl.all())))


def test_the_tools_own_errors_come_through(lazy):
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        lazy.pipe(lambda d: d.sort('no_such_column'))
    with pytest.raises(AttributeError, match="'LazyFrame' object has no attribute 'sort_values'"):
        lazy.pipe(lambda d: d.sort_values('speed'))
    # A plan's column is not known until it runs
    with pytest.raises(TypeError, match=r'collect\(\) it first'):
        lazy['speed']  # pylint: disable=pointless-statement
    assert len(lazy) == N


def test_names_that_clash(lazy, strict):
    """filter and count are the frame's inside a pipe, and the collection's outside"""
    out = lazy.pipe(lambda d: d.filter(pl.col('speed') > 10, k=50))
    _matched(out)
    out = lazy.pipe(lambda d: d.remove(pl.col('speed') > 10))
    assert len(out) == int((_frame()['speed'] <= 10).sum())
    assert lazy.count(lazy[3]) == 1
    with pytest.warns(DeprecationWarning, match='pipe'):
        out = lazy.filter(lambda x: x.properties['speed'] > 10)
    assert len(out) == int((_frame()['speed'] > 10).sum())


def test_item_access(lazy, strict):
    assert isinstance(lazy[0], GeoPoint)
    pending = lazy.pipe(lambda d: d.sort('speed'))
    _matched(pending[5:20])
    assert len(pending[5:20]) == 15


def test_empty_results(lazy, strict):
    out = lazy.pipe(lambda d: d.filter(pl.col('speed') < 0))
    assert len(out) == 0
    assert len(out.pipe(lambda d: d.sort('speed').with_columns(x=pl.lit(1)))) == 0
    assert handed_names(out.collect()) == handed_names(lazy.collect())


def test_the_callers_frame_is_unchanged():
    frame = _frame()
    before = frame.clone()
    col = _read(frame.lazy())
    len(col.pipe(lambda d: d.with_columns(speed=pl.col('speed') * 3).sort('k', descending=True)).collect())
    assert_frame_equal(frame, before)


def test_frame_calls_without_pandas(monkeypatch, lazy, strict):
    for name in ('pandas', 'geopandas'):
        monkeypatch.setitem(sys.modules, name, None)
    _matched(lazy.pipe(lambda d: d.filter(pl.col('speed') > 5).sort('speed').with_columns(x=pl.lit(1))))


# ---------------------------------------------------------------- collect() and lazy()


def test_collect(lazy, runs, strict):
    out = lazy.collect()
    assert isinstance(out._shapes._source.properties, _FrameRows)
    assert out == _read(_frame())
    assert out._shapes._source.geometries.longitudes is lazy._shapes._source.geometries.longitudes
    assert runs['n'] == 1

    chained = _chain(lazy, NAMES.lazy())
    runs['n'] = 0
    collected = chained.collect()
    assert runs['n'] == 1 and _pending(chained)
    assert isinstance(collected._shapes._source.properties, _FrameRows)
    assert collected == _chain(_read(_frame()), NAMES)
    # A collected collection hands an eager frame
    seen = []
    collected.pipe(_seen(seen, lambda d: d.height))
    assert seen == [len(collected)]


@pytest.mark.parametrize('times', ['all', 'some missing', 'not read'])
def test_collect_streaming(tmp_path, times, strict):
    # A source of many chunks, run in batches by the streaming engine: the
    # same frame as the default engine, the bare chain's rows, and every
    # point and time its own row's
    frame = _frame(4000).with_columns(lon=(pl.col('id') % 200) * 0.5, lat=(pl.col('id') % 300) * 0.25)
    if times == 'some missing':
        frame = frame.with_columns(t=pl.when(pl.col('id') % 3 == 0).then(None).otherwise(pl.col('t')))
    path = tmp_path / 'many.parquet'
    frame.write_parquet(path, row_group_size=100)
    kwargs = {'time_start_field': 't', 'time_end_field': 't'} if times != 'not read' else {}
    col = FeatureCollection.from_polars(pl.scan_parquet(path), lon_field='lon', lat_field='lat', **kwargs)
    by_id = {row['id']: row for row in frame.iter_rows(named=True)}

    bare = _chain(pl.scan_parquet(path), NAMES.lazy()).collect(engine='streaming')
    for chained in (
        _chain(col, NAMES.lazy()),
        col.pipe(lambda d: d.with_columns(lon2=pl.col('lon') * 2).filter(pl.col('lon2') > 0))[5:900],
    ):
        default = chained.collect()
        streamed = chained.collect(engine='streaming')
        assert streamed == default
        # The same rows in the same order; the labels of a row the join
        # repeats may come in either order on each engine (the bare chain's too)
        got, want = (x._shapes._source.properties.frame for x in (streamed, default))
        assert got['id'].to_list() == want['id'].to_list()
        assert_frame_equal(got.sort(got.columns, nulls_last=True), want.sort(want.columns, nulls_last=True))
        for shape in streamed:
            row = by_id[shape.properties['id']]
            assert (shape.coordinate.longitude, shape.coordinate.latitude) == (row['lon'], row['lat'])
            assert (shape.dt and shape.dt.start) == (row['t'] if kwargs else None)
    assert [x.properties['id'] for x in _chain(col, NAMES.lazy()).collect(engine='streaming')] == \
        bare['id'].to_list()


def test_lazy(strict, runs):
    eager = _read(_frame())
    out = eager.lazy()
    assert type(out) is FeatureCollection
    rows = out._shapes._source.properties
    assert isinstance(rows, _LazyFrameRows) and rows.guard == ()
    assert out._shapes._source.geometries.longitudes is eager._shapes._source.geometries.longitudes
    assert out == eager

    chained = _chain(out, NAMES.lazy())
    assert _pending(chained)
    assert chained == _chain(eager, NAMES)
    assert chained.collect() == _chain(eager, NAMES)

    # Already lazy: the same rows, known or not
    pending = _chain(out, NAMES.lazy())
    again = pending.lazy()
    assert again is not pending and _pending(again)
    assert again == chained
    assert out.lazy() == eager
    assert runs['n'] > 0


def test_a_plan_whose_rows_come_back_in_another_order():
    """
    A pipe's points and data are read in one run, so any order pairs them.
    Points already read are paired with data read later: that is checked
    """
    source = [_frame()]
    plan = _frame().lazy().map_batches(lambda d: source[0])
    col = _read(plan).pipe(lambda d: d.with_columns(x=1))
    source[0] = _frame().reverse()
    collected = col.collect()
    _matched(collected)
    assert [x.properties['id'] for x in collected] == list(range(N))[::-1]
    assert len(col) == N
    source[0] = _frame()
    with pytest.raises(ValueError, match='LazyFrame gave back different points'):
        col.collect()
    with pytest.raises(ValueError, match='LazyFrame gave back different points'):
        _ = col[0].properties


# ---------------------------------------------------------------- refusals


def test_in_place_changes_are_refused(lazy):
    shape = GeoPoint(Coordinate(1.0, 2.0), dt=T0)
    pending = lazy.pipe(lambda d: d.sort('speed'))
    for col in (lazy, pending):
        for change in (
            lambda x: x.append(shape),
            lambda x: x.extend([shape]),
            lambda x: x.insert(0, shape),
            lambda x: x.pop(),
            lambda x: x.remove(shape),
            lambda x: x.clear(),
            lambda x: x.__delitem__(0),
            lambda x: x.__setitem__(0, shape),
            lambda x: setattr(x, 'geoshapes', [shape]),
            lambda x: x.__iadd__([shape]),
        ):
            with pytest.raises(TypeError, match='holding a lazy Polars frame cannot be changed in place'):
                change(col)
        assert len(col) == N
        _matched(col)

    track = _read(_frame().lazy(), Track)
    with pytest.raises(TypeError, match='Track holding a lazy Polars frame'):
        track.append(GeoPoint(Coordinate(1.0, 2.0), dt=T0 + timedelta(days=9)))

    # Collected, they can
    collected = lazy.collect()
    collected.append(shape)
    assert len(collected) == N + 1


# ---------------------------------------------------------------- Track


def test_track_frame_calls(strict):
    track = _read(_frame().lazy(), Track)
    kept = track.pipe(lambda d: d.filter(pl.col('speed') > 10))
    assert type(kept) is Track and _pending(kept)
    _matched(kept)
    assert type(track.pipe(lambda d: d.with_columns(x=pl.lit(1)))) is Track

    # The rows are put in time order whatever order the function gave them
    out = track.pipe(lambda d: d.sort('speed'))
    assert out == track and type(out) is Track
    assert out.collect() == track and type(out.collect()) is Track
    assert type(track.lazy()) is Track
    _matched(track)


# ---------------------------------------------------------------- __getattr__ itself


def test_private_names_are_not_handed_on(lazy):
    pending = lazy.pipe(lambda d: d.sort('speed'))
    for col in (lazy, pending):
        for name in ('_private', '__geo_interface__', '__array__', '__dataframe__'):
            assert not hasattr(col, name)
    assert _pending(pending)


def test_copy_and_pickle(lazy, strict):
    pending = lazy.pipe(lambda d: d.filter(pl.col('speed') > 10))
    for col in (lazy, pending):
        others = (pickle.loads(pickle.dumps(col)), copy.copy(col), copy.deepcopy(col))
        assert [_pending(x) for x in others] == [col is pending] * 3
        for other in others:
            _matched(other.pipe(lambda d: d.filter(pl.col('speed') > 20).sort('speed')))
            assert len(other.pipe(lambda d: d.filter(pl.col('speed') > 20))) == int((_frame()['speed'] > 20).sum())
        _matched(col.copy())


def test_pickle_after_calls(lazy, strict):
    for col in (_chain(lazy, NAMES.lazy()), lazy.pipe(lambda d: d.sort('speed').filter(pl.col('t') > T0))):
        len(col)
        for pending in (col, col.pipe(lambda d: d.sort('k'))):
            other = pickle.loads(pickle.dumps(pending))
            assert other == pending
            assert_frame_equal(other.collect()._shapes._source.properties.frame,
                               pending.collect()._shapes._source.properties.frame)
            _matched(other)


def test_pickle_after_calls_without_cloudpickle(monkeypatch, lazy, strict):
    monkeypatch.setitem(sys.modules, 'cloudpickle', None)
    # Nothing in the plan needs it where the points are the source's own columns
    pending = lazy.pipe(lambda d: d.filter(pl.col('speed') > 10))
    resolved = pending.pipe(lambda d: d.sort('k'))
    assert len(resolved) > 0
    for col in (lazy, pending, resolved, pending.collect()):
        _matched(pickle.loads(pickle.dumps(col)))
    # A function of the user's in the plan does
    col = lazy.pipe(lambda d: d.with_columns(pl.col('k').map_batches(lambda x: x * 2)))
    with pytest.raises(ImportError, match=r'(?s)needs cloudpickle.*geostructures\[polars\]'):
        pickle.dumps(col)

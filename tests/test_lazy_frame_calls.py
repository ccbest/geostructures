"""
pipe on a collection holding a Polars LazyFrame: it adds to the plan and runs
nothing, the rows are worked out the first time something needs them (the
plan run for its row numbers alone), collect() and lazy() give collections,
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
from geostructures._frame_calls import NotACollectionWarning, TrackOrderWarning
from geostructures._polars_io import _FrameRows, _LazyFrameRows
from geostructures.time import TimeInterval
from tests.functions import lent_names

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
    """Filter, a new column, a sort, a filter on the lent time and a left join"""
    return (
        d.filter(pl.col('speed') > 5)
        .with_columns(knots=pl.col('speed') * 1.944)
        .sort('name', 'speed')
        .filter(pl.col('t') > T0 + timedelta(hours=3))
        .join(names, on='name', how='left', maintain_order='left')
    )


def _chain(col, names):
    """_steps in two pipes, so the lent columns are lent twice; on a bare frame, _steps"""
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


def _hidden(frame):
    """Nothing geostructures adds to a plan is in frame"""
    names = frame.collect_schema().names() if isinstance(frame, pl.LazyFrame) else lent_names(frame)
    assert not {'__row', '__gs_lon', '__gs_lat', '__gs_start', '__gs_end'} & set(names)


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
    # Only '__row' and the row-order check's columns were run for
    assert isinstance(out._shapes._source.properties, _LazyFrameRows)

    _matched(out)  # the data: the plan run once more
    _matched(out)
    assert runs['n'] == 3


def test_rows_are_resolved_in_one_run(runs, strict):
    # '__row' and the row-order check's columns are run for together, once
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
    assert lent_names(out.collect()) == lent_names(eager)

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


def test_a_call_that_adds_a_column_takes_nothing(lazy, strict):
    out = lazy.pipe(lambda d: d.with_columns(knots=pl.col('speed') * 2))
    old, new = lazy._shapes._source, out._shapes._source
    assert new.geometries.longitudes is old.geometries.longitudes
    assert new.times is old.times


def test_numbered_after_a_subset(lazy, strict):
    # filter_by_dt adds a gather to the plan; '__row' counts after it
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


# ---------------------------------------------------------------- the lent columns


def test_lent_columns(lazy, strict):
    assert lent_names(lazy) == ['id', 'name', 'speed', 'k', 'lon', 'lat', 't']
    assert lazy.pipe(lambda d: d.collect_schema())['t'] == pl.Datetime('us', 'UTC')
    assert lazy.pipe(lambda d: d.select('lon', 'lat', 't').collect()).equals(_frame().select('lon', 'lat', 't'))


def test_the_lend_takes_only_the_rows_a_chain_keeps(monkeypatch, lazy, strict):
    # The stored values are taken after the plan's filters, and a lent column
    # the function drops is not taken at all
    taken = []
    gather = _polars_io._taken

    def _counted(pl_, stored, has, idx):
        taken.append(len(idx))
        return gather(pl_, stored, has, idx)

    monkeypatch.setattr(_polars_io, '_taken', _counted)
    kept = _frame().filter(pl.col('speed') > 30)
    out = lazy.pipe(lambda d: d.filter(pl.col('speed') > 30).filter(pl.col('t') > T0 + timedelta(hours=20)))
    assert len(out) == int((kept['t'] > T0 + timedelta(hours=20)).sum()) < len(kept)
    # Each of the three lent columns, to filter on and to check it was not changed
    assert 0 < sum(taken) <= 3 * len(kept)
    _matched(out)
    taken.clear()
    out = lazy.pipe(lambda d: d.filter(pl.col('speed') > 30).sort('k').drop('lon', 'lat', 't'))
    assert len(out) == len(kept) and taken == []


def test_rows_without_a_time_are_lent_as_missing(strict):
    frame = _frame().with_columns(
        t=pl.when(pl.col('id') % 4 == 0).then(None).otherwise(pl.col('t'))
    )
    col = _read(frame.lazy())
    untimed = col.pipe(lambda d: d.filter(pl.col('t').is_null()))
    assert len(untimed) == N // 4
    assert all(x.dt is None for x in untimed)


def test_lent_times_and_a_source_read_with_a_crs(strict):
    frame = _frame().with_columns(
        x=pl.col('lon') * 100_000, y=pl.col('lat') * 100_000,
        end=(pl.col('t') + timedelta(minutes=30)).dt.convert_time_zone('Europe/Paris'),
    ).drop('lon', 'lat')
    col = FeatureCollection.from_polars(
        frame.lazy(), lon_field='x', lat_field='y', time_start_field='t', time_end_field='end',
        crs='EPSG:3857',
    )
    assert lent_names(col)[-4:] == ['longitude', 'latitude', 't', 'end']
    assert col.pipe(lambda d: d.collect_schema())['end'] == pl.Datetime('us', 'Europe/Paris')
    out = col.pipe(lambda d: d.filter(pl.col('longitude') > 0).sort('end', descending=True))
    eager = FeatureCollection.from_polars(
        frame, lon_field='x', lat_field='y', time_start_field='t', time_end_field='end',
        crs='EPSG:3857',
    ).pipe(lambda d: d.filter(pl.col('longitude') > 0).sort('end', descending=True))
    assert out == eager and len(out) > 5
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        col.pipe(lambda d: d.filter(pl.col('x') > 0))


def test_times_without_a_zone_are_lent_without_one(strict):
    """F4, as on a DataFrame"""
    frame = _frame().with_columns(pl.col('t').dt.replace_time_zone(None))
    col = _read(frame.lazy())
    assert col.pipe(lambda d: d.collect_schema())['t'] == pl.Datetime('us')
    after = pl.col('t') > datetime(2024, 1, 1, 10)
    out = col.pipe(lambda d: d.filter(after))
    assert len(out) == N - 11
    assert len(out.collect().pipe(lambda d: d.filter(after))) == N - 11


def test_hidden_names_the_source_has(strict):
    """F6: a source column named like a hidden one is the user's data, and the plan works"""
    frame = _frame().with_columns(__gs_lon=pl.lit(1.0), __gs_lon_1=pl.lit(2.0), __gs_lat=pl.lit(3.0))
    col = _read(frame.lazy())
    assert col._shapes._source.properties.guard == ('__gs_lon_2', '__gs_lat_1', '__gs_start')
    out = col.pipe(lambda d: d.filter(pl.col('speed') > 10).sort('speed'))
    assert len(out) == int((frame['speed'] > 10).sum())
    _matched(out)
    assert [x.properties['__gs_lon'] for x in out] == [1.0] * len(out)
    for eager in (out.collect(), col.collect()):
        assert set(eager.pipe(lambda d: d.columns)) == {
            '__row', 'id', 'name', 'speed', 'k', '__gs_lon', '__gs_lon_1', '__gs_lat', 'lon', 'lat', 't'
        }
    assert out.collect()['__gs_lat'].to_list() == [3.0] * len(out)


def test_a_source_without_a_time_lends_none(strict):
    col = FeatureCollection.from_polars(_frame().drop('t').lazy(), lon_field='lon', lat_field='lat')
    assert lent_names(col) == ['id', 'name', 'speed', 'k', 'lon', 'lat']
    assert len(col.pipe(lambda d: d.sort('speed'))) == N


def test_a_plan_without_data_columns(strict):
    col = _read(_frame().select('lon', 'lat', 't').lazy())
    out = col.pipe(lambda d: d.filter(pl.col('lon') > 0).sort('lat', descending=True))
    assert [x.coordinate.longitude for x in out] == sorted(
        [x for x in _frame()['lon'] if x > 0], reverse=True
    )
    assert out[0].properties == {'datetime_start': out[0].start, 'datetime_end': out[0].end}


# ---------------------------------------------------------------- calls and results


def test_results_that_are_not_rows(lazy):
    data = ['id', 'name', 'speed', 'k', 'lon', 'lat', 't']
    for name in ('min', 'max', 'null_count', 'count'):
        with pytest.warns(NotACollectionWarning, match='returned as a plain Polars frame'):
            result = lazy.pipe(lambda d, name=name: getattr(d.drop('__row'), name)())
        assert isinstance(result, pl.LazyFrame)
        assert_frame_equal(result.collect(), getattr(_frame().lazy().select(data), name)().collect())
    # A frame the function collects itself is its own result
    result = lazy.pipe(lambda d: d.select(data).describe())
    assert_frame_equal(result, _frame().select(data).describe())
    # The plan's text shows how it was built, '__row' and the lending included
    assert isinstance(lazy.pipe(lambda d: d.explain()), str)

    with pytest.warns(NotACollectionWarning, match='returned as a plain Polars frame'):
        out = lazy.pipe(lambda d: d.select(pl.col('speed').mean()))
    assert isinstance(out, pl.LazyFrame) and out.collect().item() == _frame()['speed'].mean()

    for function in (
        lambda d: d.drop('__row'),
        lambda d: d.with_columns(pl.all().cast(pl.String)),
    ):
        with pytest.warns(NotACollectionWarning):
            out = lazy.pipe(function)
        assert isinstance(out, pl.LazyFrame)
        _hidden(out)


def test_a_struct_a_call_makes_holds_no_hidden_fields(lazy):
    """F3: pl.struct(pl.all()) on a plan holds neither '__row' nor the hidden columns"""
    out = lazy.pipe(lambda d: d.with_columns(pl.struct(pl.all()).alias('s'), pl.struct('__gs_lon').alias('g')))
    assert list(out[0].properties['s']) == ['id', 'name', 'speed', 'k', 'lon', 'lat', 't']
    assert 'g' not in lent_names(out)
    _matched(out)


def test_columns_a_call_makes_from_hidden_ones_are_dropped(lazy, strict):
    """F3: pl.all() reaches '__row' and the hidden columns; what it makes from them is dropped"""
    out = lazy.pipe(lambda d: d.with_columns(pl.all().name.suffix('_x')))
    assert lent_names(out) == [
        'id', 'name', 'speed', 'k', 'id_x', 'name_x', 'speed_x', 'k_x', 'lon_x', 'lat_x', 't_x',
        'lon', 'lat', 't',
    ]
    _hidden(out.collect())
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


def test_pipe_gives_the_lent_plan(lazy, strict):
    """The user's function gets the lent plan; what it gives back is a collection without them"""
    assert '__row' in lazy.pipe(lambda x: x.collect_schema().names())
    out = lazy.pipe(lambda x: x.filter(pl.col('speed') > 10))
    _matched(out)
    _hidden(out.collect())


def test_rows_that_cannot_be_matched_raise_when_resolved(lazy):
    for call in (
        lambda x: x.pipe(lambda d: d.join(pl.LazyFrame({'id': [-1]}), on='id', how='full')),
        lambda x: x.pipe(lambda d: d.with_columns(pl.all().shift(1))),
        lambda x: x.pipe(lambda d: d.with_columns(pl.col('__row').struct.with_fields(pl.field('__row') + N))),
    ):
        out = call(lazy)
        with pytest.raises(ValueError, match="rows of the lazy pipe cannot be matched"):
            len(out)
        with pytest.raises(ValueError, match="rows of the lazy pipe cannot be matched"):
            out.collect()
        assert _pending(out)
    _matched(lazy)


def test_select_with_row_keeps_the_rows(lazy, strict):
    out = lazy.pipe(lambda d: d.select('__row', 'id', 'speed', (pl.col('k') * 2).alias('k2')))
    assert lent_names(out) == ['id', 'speed', 'k2', 'lon', 'lat', 't']
    assert [x.properties['k2'] for x in out] == [x.properties['id'] * 20 for x in out]
    _matched(out)
    _matched(lazy.pipe(lambda d: d.select(pl.all())))
    _matched(lazy.pipe(lambda d: d.select_seq('id', 'name', '__row')))


def test_select_without_row_is_a_plain_plan(lazy):
    with pytest.warns(NotACollectionWarning):
        out = lazy.pipe(lambda d: d.select('id', 'speed'))
    assert_frame_equal(out.collect(), _frame().select('id', 'speed'))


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
    assert lent_names(out.collect()) == lent_names(lazy.collect())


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
    collected = chained.collect()
    assert runs['n'] == 2 and _pending(chained)
    assert isinstance(collected._shapes._source.properties, _FrameRows)
    assert collected == _chain(_read(_frame()), NAMES)
    # A collected collection lends an eager frame
    assert collected.pipe(lambda d: d.height) == len(collected)


@pytest.mark.parametrize('times', ['lent', 'some missing', 'not read'])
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
    col = _read(_frame().lazy())
    out = col.pipe(lambda d: d.sort('speed'))
    out.__dict__['_pending'].geometries = out.__dict__['_pending'].geometries.take(np.arange(N)[::-1])
    with pytest.raises(ValueError, match='LazyFrame gave back different points'):
        len(out)
    with pytest.raises(ValueError, match='LazyFrame gave back different points'):
        out.collect()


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
    # Resolved at once, to know it is still in time order
    assert type(kept) is Track and not _pending(kept)
    _matched(kept)
    assert type(track.pipe(lambda d: d.with_columns(x=pl.lit(1)))) is Track

    with pytest.warns(TrackOrderWarning, match='is a FeatureCollection, not a Track'):
        out = track.pipe(lambda d: d.sort('speed'))
    assert type(out) is FeatureCollection
    _matched(out)
    assert type(track) is Track and len(track) == N
    _matched(track)
    assert type(track.collect()) is Track and type(track.lazy()) is Track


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
    # The plan holds the lend's function, which Polars pickles with cloudpickle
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
    # Nothing in the plan needs it before a call, and after a collect()
    _matched(pickle.loads(pickle.dumps(lazy)))
    _matched(pickle.loads(pickle.dumps(lazy.pipe(lambda d: d.filter(pl.col('speed') > 10)).collect())))
    # A pending collection, and one whose rows are known
    pending = lazy.pipe(lambda d: d.filter(pl.col('speed') > 10))
    resolved = pending.pipe(lambda d: d.sort('k'))
    assert len(resolved) > 0
    for col in (pending, resolved):
        with pytest.raises(ImportError, match=r'(?s)needs cloudpickle.*geostructures\[polars\]'):
            pickle.dumps(col)

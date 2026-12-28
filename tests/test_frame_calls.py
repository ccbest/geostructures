"""
pipe on a collection holding a Polars DataFrame: its function gets the held
frame, and rows of the collection it gives back are a collection again, with
every point and time still matched to its row. No other name is handed to the
frame. test_pipe.py has the checks on what the function changes.
"""
# pylint: disable=protected-access
import copy
from datetime import datetime, timedelta, timezone
import logging
import pickle
import sys
import warnings

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoPoint, Track
from geostructures import _frame_calls
from geostructures._frame_calls import (
    NotACollectionWarning, RowsRefusedWarning, TrackOrderWarning
)
from geostructures.time import TimeInterval
from geostructures.utils.logging import _WARNINGS
from tests.functions import lent_names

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


def _in_place(change):
    """A function that makes change to the frame it is given, and returns it"""
    def _function(d):
        change(d)
        return d
    return _function


def _no_row(frame):
    assert '__row' not in frame.columns


@pytest.fixture
def fcol():
    return _read(_frame())


@pytest.fixture
def strict():
    """Any warning is an error"""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        yield


# ---------------------------------------------------------------- the lent columns


def test_lent_columns_are_the_sources_names(fcol, strict):
    assert lent_names(fcol) == ['id', 'name', 'speed', 'k', 'lon', 'lat', 't']
    assert fcol.pipe(lambda d: d.columns)[-1] == '__row'
    assert fcol.pipe(lambda d: d.shape) == (N, 8)
    assert fcol['t'].dtype == pl.Datetime('us', 'UTC')

    # The lent columns are the stores, as they are
    lons, lats = fcol._shapes._source.geometries.longitudes, fcol._shapes._source.geometries.latitudes
    assert np.array_equal(fcol['lon'].to_numpy(), lons)
    assert np.array_equal(fcol['lat'].to_numpy(), lats)
    assert fcol['t'].to_list() == _frame()['t'].to_list()


def test_lent_columns_copy_nothing(fcol):
    lent, _, _ = _frame_calls._lend(fcol)
    lons, lats = fcol._shapes._source.geometries.longitudes, fcol._shapes._source.geometries.latitudes
    assert np.shares_memory(lent['lon'].to_numpy(), lons)
    assert np.shares_memory(lent['lat'].to_numpy(), lats)
    assert np.shares_memory(lent['t'].to_physical().to_numpy(), fcol._shapes._source.times.starts)
    assert lent['__row'].dtype == pl.Struct({'__row': pl.Int64})


def test_lent_columns_follow_the_frames_chunks(tmp_path):
    path = tmp_path / 'points.parquet'
    _frame().write_parquet(path, row_group_size=7)
    frame = pl.read_parquet(path)
    chunks = frame['id'].n_chunks()
    assert chunks > 1

    lent, _, _ = _frame_calls._lend(_read(frame))
    assert {lent[x].n_chunks() for x in lent.columns} == {chunks}
    _matched(_read(frame).pipe(lambda d: d.filter(pl.col('speed') > 10).sort('speed')))


def test_lent_times(strict):
    frame = _frame().with_columns(
        start=pl.col('t').dt.convert_time_zone('Europe/Paris'),
        end=(pl.col('t') + timedelta(minutes=30)).dt.convert_time_zone('Europe/Paris'),
    ).drop('t')
    col = FeatureCollection.from_polars(
        frame, lon_field='lon', lat_field='lat', time_start_field='start', time_end_field='end'
    )
    assert lent_names(col)[-2:] == ['start', 'end']
    assert col['start'].dtype == pl.Datetime('us', 'Europe/Paris')
    assert col['end'].to_list() == frame['end'].to_list()
    assert len(col.pipe(lambda d: d.filter(pl.col('start').dt.convert_time_zone('UTC') >= T0 + timedelta(hours=10)))) == N - 10


def test_times_without_a_zone_are_lent_without_one(strict):
    """F4: a naive source is lent naive, so a naive comparison works as on the bare frame"""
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


def test_rows_without_a_time_are_lent_as_missing(strict):
    frame = _frame().with_columns(
        t=pl.when(pl.col('id') % 4 == 0).then(None).otherwise(pl.col('t'))
    )
    col = _read(frame)
    assert col['t'].null_count() == N // 4
    assert col['t'].to_list() == frame['t'].to_list()
    untimed = col.pipe(lambda d: d.filter(pl.col('t').is_null()))
    assert len(untimed) == N // 4
    assert all(x.dt is None for x in untimed)


def test_a_source_without_a_time_lends_none(strict):
    col = FeatureCollection.from_polars(_frame().drop('t'), lon_field='lon', lat_field='lat')
    assert lent_names(col) == ['id', 'name', 'speed', 'k', 'lon', 'lat']
    assert len(col.pipe(lambda d: d.sort('speed'))) == N


def test_a_source_read_with_a_crs_lends_wgs84_degrees(strict):
    frame = _frame().with_columns(x=pl.col('lon') * 100_000, y=pl.col('lat') * 100_000)
    col = FeatureCollection.from_polars(
        frame.drop('lon', 'lat'), lon_field='x', lat_field='y', time_start_field='t',
        time_end_field='t', crs='EPSG:3857',
    )
    assert lent_names(col)[-3:] == ['longitude', 'latitude', 't']
    lons = col._shapes._source.geometries.longitudes
    assert np.array_equal(col['longitude'].to_numpy(), lons)
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        col.pipe(lambda d: d.filter(pl.col('x') > 0))
    # Carried by a subset and by a frame call
    assert lent_names(col.pipe(lambda d: d.sort('speed').filter(pl.col('k') > 50)))[-3:] == ['longitude', 'latitude', 't']


def test_a_data_column_with_a_lent_name_keeps_it(caplog):
    frame = _frame().with_columns(__row=pl.col('id') * 2)
    col = _read(frame)
    with caplog.at_level(logging.WARNING, logger='geostructures'):
        assert col.pipe(lambda d: d.columns)[-1] == 'gs_row'
    assert "'__row'" in caplog.text and 'gs_<name>' in caplog.text
    assert col['__row'].to_list() == frame['__row'].to_list()

    out = col.pipe(lambda d: d.filter(pl.col('speed') > 10).sort('speed'))
    assert [x.properties['__row'] for x in out] == [x.properties['id'] * 2 for x in out]
    _matched(out)

    frame = _frame().with_columns(
        x=pl.col('lon') * 100_000, y=pl.col('lat') * 100_000, longitude=pl.lit('mine')
    )
    col = FeatureCollection.from_polars(
        frame.drop('lon', 'lat'), lon_field='x', lat_field='y', crs='EPSG:3857',
    )
    assert col['longitude'].unique().to_list() == ['mine']
    assert 'gs_longitude' in lent_names(col)


def test_a_data_column_with_the_other_lent_name_too(strict):
    """F5: the data's '__row' and 'gs_row' both stay, and '__row' is lent as 'gs_row_1'"""
    before = set(_WARNINGS)
    frame = _frame().with_columns(__row=pl.col('id') * 2, gs_row=pl.col('id') * 3)
    col = _read(frame)
    assert col.pipe(lambda d: d.columns)[4:7] == ['__row', 'gs_row', 'lon']
    assert col.pipe(lambda d: d.columns)[-1] == 'gs_row_1'
    out = col.pipe(lambda d: d.with_columns(z=1).filter(pl.col('speed') > 10))
    assert [(x.properties['__row'], x.properties['gs_row']) for x in out] == [
        (x.properties['id'] * 2, x.properties['id'] * 3) for x in out
    ]
    _matched(out)

    frame = _frame().with_columns(
        x=pl.col('lon') * 100_000, y=pl.col('lat') * 100_000,
        longitude=pl.lit('mine'), gs_longitude=pl.lit('mine too'),
    )
    col = FeatureCollection.from_polars(
        frame.drop('lon', 'lat'), lon_field='x', lat_field='y', crs='EPSG:3857',
    )
    assert col['gs_longitude'].unique().to_list() == ['mine too']
    assert 'gs_longitude_1' in lent_names(col)
    # The once-only warning is left for the test above
    _WARNINGS.intersection_update(before)


def test_a_frame_without_data_columns():
    frame = _frame().select('lon', 'lat', 't')
    col = _read(frame)
    assert lent_names(col) == ['lon', 'lat', 't']
    out = col.pipe(lambda d: d.filter(pl.col('lon') > 0).sort('lat', descending=True))
    assert [x.coordinate.longitude for x in out] == sorted(
        [x for x in frame['lon'] if x > 0], reverse=True
    )
    assert lent_names(out) == ['lon', 'lat', 't']


# ---------------------------------------------------------------- calls and results


def _chain(d, names):
    """Filter, a new column, a sort, a filter on the lent time and a left join"""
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
    assert lent_names(out) == bare.columns[:1] + bare.columns[4:] + ['lon', 'lat', 't']
    assert_frame_equal(out._shapes._source.properties.frame, bare.drop('lon', 'lat', 't'))
    assert [x.coordinate.longitude for x in out] == bare['lon'].to_list()
    _matched(out)
    _no_row(out._shapes._source.properties.frame)

    # A pipe for each step gives the same collection
    steps = (
        fcol.pipe(lambda d: d.filter(pl.col('speed') > 5))
        .pipe(lambda d: d.with_columns(knots=pl.col('speed') * 1.944))
        .pipe(lambda d: d.sort('name', 'speed'))
        .pipe(lambda d: d.filter(pl.col('t') > T0 + timedelta(hours=3)))
        .pipe(lambda d: d.join(names, on='name', how='left', maintain_order='left'))
    )
    assert steps == out


def test_a_call_that_adds_a_column_takes_nothing(fcol, strict):
    out = fcol.pipe(lambda d: d.with_columns(knots=pl.col('speed') * 2))
    old, new = fcol._shapes._source, out._shapes._source
    assert new.geometries.longitudes is old.geometries.longitudes
    assert new.times is old.times
    assert out['knots'].to_list() == (_frame()['speed'] * 2).to_list()
    _matched(out)


def test_unchanged_rows_are_not_read_back(tmp_path, monkeypatch, strict):
    # On a frame in many chunks (as read from Parquet), rows a call leaves
    # as they were are known by the memory of '__row' alone; rows a call
    # changes, or copies, are read back and taken
    path = tmp_path / 'points.parquet'
    _frame().write_parquet(path, row_group_size=7)
    col = _read(pl.read_parquet(path))
    calls = col._shapes._source.properties.frame_calls
    read = []
    positions = type(calls).positions
    monkeypatch.setattr(
        type(calls), 'positions', staticmethod(lambda *a: read.append(1) or positions(*a))
    )

    out = col.pipe(lambda d: d.with_columns(knots=pl.col('speed') * 2))
    assert not read
    assert out._shapes._source.geometries.longitudes is col._shapes._source.geometries.longitudes
    _matched(out)

    for call in (
        lambda x: x.pipe(lambda d: d.sort('speed')),
        lambda x: x.pipe(lambda d: d.reverse()),
        lambda x: x.pipe(lambda d: d.rechunk()),  # the same rows, copied: read back
        lambda x: x.pipe(lambda d: d.filter(pl.col('speed') > 10)),
    ):
        read.clear()
        out = call(col)
        assert read
        _matched(out)
    assert [x.properties['id'] for x in col.pipe(lambda d: d.reverse())] == list(range(N))[::-1]


def test_unchanged_is_false_for_any_other_row_numbers(fcol):
    lent, lent_names, calls = _frame_calls._lend(fcol)
    row = lent_names.row
    assert calls.unchanged(lent.with_columns(x=pl.lit(1)), lent, row)
    for result in (
        lent.drop(row),
        lent.with_columns(pl.col(row).struct.field('__row').alias(row)),
        lent.with_columns(pl.when(pl.col('id') > 3).then(pl.col(row)).alias(row)),
        lent.reverse(),
        lent.head(N - 1).vstack(lent.tail(1)),
    ):
        assert not calls.unchanged(result, lent, row)


def test_a_left_join_repeats_points(fcol, strict):
    out = fcol.pipe(lambda d: d.join(pl.DataFrame({'id': [3, 3, 5], 'x': [1, 2, 3]}), on='id', how='left'))
    assert len(out) == N + 1
    assert [x.properties['id'] for x in out][3:6] == [3, 3, 4]
    _matched(out)


def test_rows_with_no_point_are_refused(fcol):
    for call in (
        lambda x: x.pipe(lambda d: d.join(pl.DataFrame({'id': [-1]}), on='id', how='full')),
        lambda x: x.pipe(lambda d: d.with_columns(pl.all().shift(1))),
    ):
        with pytest.warns(RowsRefusedWarning, match='refused; the collection is returned unchanged'):
            assert call(fcol) is fcol
    assert len(fcol) == N
    _matched(fcol)


@pytest.mark.parametrize('call', [
    lambda x: x.pipe(lambda d: d.drop('__row')),
    lambda x: x.pipe(lambda d: d.with_columns(pl.all().cast(pl.String))),
    lambda x: x.pipe(lambda d: d.with_columns(pl.col('__row').struct.with_fields(pl.field('__row') + N))),
])
def test_a_frame_that_is_not_the_rows_is_the_tools_own(fcol, call):
    with pytest.warns(NotACollectionWarning, match='returned as a plain Polars frame'):
        out = call(fcol)
    assert isinstance(out, pl.DataFrame)
    _no_row(out)
    assert len(fcol) == N


def test_columns_a_call_makes_from_the_row_numbers_are_dropped(strict):
    """F3: '__row_prev' from pl.all(), or a copy of '__row', is never data; the data's own stay"""
    col = _read(_frame().with_columns(__row_id=pl.col('id')))
    out = col.pipe(lambda d: d.with_columns(pl.all().shift().name.suffix('_prev')))
    assert type(out) is FeatureCollection
    assert lent_names(out) == [
        'id', 'name', 'speed', 'k', '__row_id', 'id_prev', 'name_prev', 'speed_prev', 'k_prev',
        'lon_prev', 'lat_prev', 't_prev', 'lon', 'lat', 't',
    ]
    assert '__row_prev' not in out[0].properties
    _matched(out)
    out = col.pipe(lambda d: d.with_columns(pl.col('__row').alias('copy'), __gs_x=1).filter(pl.col('speed') > 10))
    assert lent_names(out) == lent_names(col)
    assert '__row_id' in out.to_polars().columns


def test_columns_with_reserved_names_are_dropped_silently(caplog, strict):
    """F3: '__row' and '__gs_' are reserved prefixes: a call cannot make such a column"""
    col = _read(_frame())
    with caplog.at_level(logging.WARNING, logger='geostructures'):
        out = col.pipe(lambda d: d.with_columns(pl.lit(1).alias('__gs_flag')))
    assert lent_names(out) == lent_names(col)
    assert not caplog.text


def test_a_struct_a_call_makes_holds_no_row_numbers(caplog, strict):
    """F3: pl.struct(pl.all()) keeps the data's fields alone; a user's struct of any fields is kept"""
    col = _read(_frame())
    with caplog.at_level(logging.WARNING, logger='geostructures'):
        out = col.pipe(lambda d: d.with_columns(
            pl.struct(pl.all()).alias('s'), pl.struct(pl.col('id').alias('i')).alias('own')
        ))
    assert type(out) is FeatureCollection
    assert list(out[0].properties['s']) == ['id', 'name', 'speed', 'k', 'lon', 'lat', 't']
    assert out[0].properties['own'] == {'i': out[0].properties['id']}
    assert not caplog.text
    _matched(out)


def test_grouping_and_summaries_give_no_row_numbers(fcol):
    """F3: what a function gives that is not the collection's rows never holds '__row'"""
    for function in (
        lambda d: d.group_by('name', maintain_order=True).agg(pl.all()),
        lambda d: d.group_by_dynamic('t', every='4h').agg(pl.col('speed').max()),
        lambda d: d.rolling('t', period='2h').agg(pl.col('speed').sum()),
        lambda d: d.describe(),
        lambda d: d.drop('__row').max(),
        lambda d: d.null_count(),
    ):
        with pytest.warns(NotACollectionWarning, match='The function given to pipe gave back a frame'):
            out = fcol.pipe(function)
        assert isinstance(out, pl.DataFrame)
        _no_row(out)
    # The first row of each group is a row of the collection
    out = fcol.pipe(lambda d: d.group_by('name', maintain_order=True).first())
    assert type(out) is FeatureCollection and len(out) == 7
    _matched(out)


def test_every_column_renamed(fcol, strict):
    """The lent columns take their names back, and the data keeps its new ones"""
    out = fcol.pipe(lambda d: d.map_rows(lambda row: row))
    assert type(out) is FeatureCollection and lent_names(out)[-3:] == ['lon', 'lat', 't']
    with pytest.warns(NotACollectionWarning):
        out = fcol.pipe(lambda d: d.map_rows(lambda row: (row[0], row[-1])))
    assert out.columns == ['column_0']


def test_results_that_are_not_frames_are_the_tools_own(fcol, strict):
    speed = fcol.pipe(lambda d: d.get_column('speed'))
    assert isinstance(speed, pl.Series)
    assert speed.to_list() == _frame()['speed'].to_list()
    grouped = fcol.pipe(lambda d: d.group_by('name'))
    assert not isinstance(grouped, pl.DataFrame)


def test_the_tools_own_errors_come_through(fcol):
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        fcol.pipe(lambda d: d.sort('no_such_column'))
    with pytest.raises(AttributeError, match="'DataFrame' object has no attribute 'sort_values'"):
        fcol.pipe(lambda d: d.sort_values('speed'))
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        fcol['no_such_column']  # pylint: disable=pointless-statement
    assert len(fcol) == N


def test_select_keeps_the_rows(fcol, strict):
    out = fcol.pipe(lambda d: d.select('id', 'speed', (pl.col('k') * 2).alias('k2'), '__row'))
    assert type(out) is FeatureCollection
    assert lent_names(out) == ['id', 'speed', 'k2', 'lon', 'lat', 't']
    assert [x.properties['k2'] for x in out] == [x.properties['id'] * 20 for x in out]
    _matched(out)

    # Every column, '__row' with them
    _matched(fcol.pipe(lambda d: d.select(pl.all())))


def test_select_of_an_aggregate_is_the_tools_own(fcol):
    with pytest.warns(NotACollectionWarning):
        out = fcol.pipe(lambda d: d.select(pl.col('speed').mean()))
    assert out.shape == (1, 1)
    assert out.item() == _frame()['speed'].mean()


def test_unique(strict):
    frame = pl.concat([_frame(), _frame().head(3)])
    col = _read(frame)
    # '__row' differs on every row, so the columns to compare are named
    out = col.pipe(lambda d: d.unique(subset=pl.all().exclude('__row'), maintain_order=True))
    assert len(out) == N
    _matched(out)
    assert len(col.pipe(lambda d: d.unique(subset=['name']))) == 7


def test_selectors_pass_the_row_numbers_by(fcol, strict):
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
    """The function has a frame of its own, so what it gives back is compared with the one lent"""
    assert len(fcol.pipe(_in_place(lambda d: d.extend(d)))) == 2 * N
    _matched(fcol.pipe(_in_place(lambda d: d.extend(d))))
    out = fcol.pipe(_in_place(lambda d: d.insert_column(0, pl.Series('x', [1] * N))))
    assert type(out) is FeatureCollection and out[3].properties['x'] == 1
    out = fcol.pipe(_in_place(lambda d: setattr(d, 'columns', [x.upper() for x in d.columns])))
    assert type(out) is FeatureCollection and lent_names(out) == ['ID', 'NAME', 'SPEED', 'K', 'lon', 'lat', 't']
    with pytest.raises(ValueError, match="changed 'lon'"):
        fcol.pipe(_in_place(lambda d: d.__setitem__((0, 'lon'), 9.0)))
    _matched(fcol)
    assert fcol['lon'].to_list() == _frame()['lon'].to_list()


def test_empty_results(fcol, strict):
    out = fcol.pipe(lambda d: d.filter(pl.col('speed') < 0))
    assert len(out) == 0
    assert lent_names(out) == lent_names(fcol)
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
    # '__row' is not a column to read
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        fcol['__row']  # pylint: disable=pointless-statement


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
        # A frame's rows have no point or time
        with pytest.raises(TypeError, match='may only contain shapes, not Series'):
            col.extend(_frame())
        for name in ('extend', 'vstack'):
            with pytest.warns(RowsRefusedWarning, match='so it was refused'):
                assert col.pipe(lambda d: getattr(d, name)(d.clear(1))) is col  # pylint: disable=cell-var-from-loop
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

    with pytest.warns(TrackOrderWarning, match='is a FeatureCollection, not a Track'):
        out = track.pipe(lambda d: d.sort('speed'))
    assert type(out) is FeatureCollection
    _matched(out)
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

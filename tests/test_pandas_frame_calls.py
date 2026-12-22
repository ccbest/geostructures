"""
Frame calls on a pandas DataFrame (step 2, phase 2.4): a collection read by
from_pandas hands the names it does not have to the frame it holds, in
pandas' own syntax, and a call that gives back the collection's rows is a
collection again, with every point and time still matched to its row. Calls
that change the frame in place (inplace=True, pop, insert, update, item
assignment, writes through loc and iloc) change the collection's frame and
never the caller's frame or the stored points.
"""
# pylint: disable=protected-access
import copy
from datetime import datetime, timedelta, timezone
import logging
import pickle
import sys
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoPoint, Track
from geostructures import _frame_calls, _pandas_io
from geostructures._frame_calls import (
    Indexer, NotACollectionWarning, RowsRefusedWarning, TrackOrderWarning
)
from geostructures._pandas_io import _PandasFrameCalls, _PandasRows, _warn_old
from geostructures.time import TimeInterval
from geostructures.utils.logging import _WARNINGS

pd = pytest.importorskip('pandas')

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)
N = 40
# pandas 3 deprecates inplace=True and the copy-on-write option (which the
# pandas 2 path sets) with a DeprecationWarning; neither is geostructures'
COPY_KEYWORD = 'The copy keyword is deprecated'


def _frame(n=N):
    """
    n points in time order, each row distinguishable (its id is in every
    column), under names of the source's own (lon, lat, t), with an index
    that is neither unique nor in order
    """
    ids = np.arange(n)
    return pd.DataFrame({
        'id': ids,
        'lon': ids * 1.5 - 30.0,
        'lat': ids * 0.5 - 10.0,
        't': pd.DatetimeIndex([T0 + timedelta(hours=int(i)) for i in ids]).as_unit('us'),
        'name': [f'p{i % 7}' for i in ids],
        'speed': ((ids * 37) % n) * 1.0,
        'kind': np.where(ids % 3 == 0, 'cargo', 'other'),
        'track': ids % 4,
    }, index=ids[::-1] % 7)


def _read(frame, cls=FeatureCollection, **kwargs):
    return cls.from_pandas(
        frame, lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t',
        **kwargs
    )


def _matched(col, source=None):
    """
    Every row's point and time is the one its source row (found by its id)
    had, and its data is that row's data with whatever columns were added
    """
    source = _frame() if source is None else source
    by_id = {row['id']: row for row in source.to_dict('records')}
    for shape in col:
        row = by_id[shape.properties['id']]
        assert (shape.coordinate.longitude, shape.coordinate.latitude) == (row['lon'], row['lat'])
        assert shape.dt == TimeInterval(row['t'].to_pydatetime(), row['t'].to_pydatetime())
        for key in ('name', 'speed', 'track'):
            if key in shape.properties:
                assert shape.properties[key] == row[key]


def _same_points(out, col):
    """
    out holds col's very longitudes after a call that took no rows. pandas 2
    without copy-on-write copies every column on assign, the row numbers
    included, so every point is taken again: equal, not the same array
    """
    lons, before = out._shapes._source.geometries.longitudes, col._shapes._source.geometries.longitudes
    if _pandas_io._copy_on_write(pd):
        assert lons is before
    else:
        assert np.array_equal(lons, before)


def _no_row(frame):
    assert '__row' not in frame.columns


def _ids(col):
    return [x.properties['id'] for x in col]


def _lons(col):
    return [x.coordinate.longitude for x in col]


@pytest.fixture
def fcol():
    return _read(_frame())


@pytest.fixture
def strict():
    """Any warning is an error"""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        yield


@pytest.fixture(params=['pandas 3', 'no copy-on-write'])
def mode(request, monkeypatch):
    """
    pandas 3 (or 2 with copy-on-write), and pandas 2 without it, its default:
    under pandas 3 the second is forced, as test_pandas_io does. Real pandas
    2.2.2 was run by hand (the phase report)
    """
    if request.param == 'no copy-on-write':
        monkeypatch.setattr(_pandas_io, '_copy_on_write', lambda pd: False)
    return request.param


# ---------------------------------------------------------------- packaging and pandas 2


def test_the_pandas_extra_holds_pandas_alone():
    from geostructures.utils.conditional_imports import _PACKAGE_EXTRAS  # pylint: disable=import-outside-toplevel

    assert _PACKAGE_EXTRAS['pandas'] == 'pandas'
    assert _PACKAGE_EXTRAS['geopandas'] == 'df'


@pytest.mark.filterwarnings('ignore::DeprecationWarning')
def test_pandas_2_is_warned_once(monkeypatch, caplog):
    message = (
        'pandas 2.2.2 is installed. geostructures works with pandas 2, but pandas 3 is '
        'recommended (it needs Python 3.11 or later). (this warning will not repeat)'
    )
    _WARNINGS.discard(message)
    expected = _read(_frame())
    monkeypatch.setattr(pd, '__version__', '2.2.2')
    with caplog.at_level(logging.WARNING, logger='geostructures'):
        col = _read(_frame())
        _read(_frame()).sort_values('speed')
    assert caplog.text.count(message) == 1
    assert col == expected

    caplog.clear()
    _warn_old(SimpleNamespace(__version__='3.1.1'))
    assert not caplog.text


@pytest.mark.parametrize('major', ['2.2.2', '3.1.1'])
def test_copy_false_is_given_to_pandas_2_only(major):
    # pandas 3 deprecates the keyword (Pandas4Warning), and never copies there
    version = SimpleNamespace(__version__=major)
    assert _pandas_io._no_copy(version) == ({'copy': False} if major.startswith('2') else {})


def test_frames_put_together_without_copy_on_write_give_no_warning(monkeypatch):
    monkeypatch.setattr(_pandas_io, '_copy_on_write', lambda pd: False)
    df = _frame()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        data = _pandas_io._data(pd, df, ['speed'])
        joined = _pandas_io._joined(pd, [df['speed'], df['lon']], df.index)
    assert list(data.columns) == ['speed'] and list(joined.columns) == ['speed', 'lon']


# ---------------------------------------------------------------- the lent columns


def test_lent_columns_are_the_sources_names(fcol, strict):
    assert fcol.columns.tolist() == ['id', 'name', 'speed', 'kind', 'track', 'lon', 'lat', 't']
    assert fcol.dtypes['t'] == 'datetime64[us, UTC]'
    assert fcol.shape == (N, 8)
    _no_row(fcol.head(3))
    assert fcol['lon'].tolist() == _frame()['lon'].tolist()


def test_lent_coordinates_copy_nothing_and_cannot_be_written(fcol):
    calls = fcol._shapes._source.properties.frame_calls
    lons = fcol._shapes._source.geometries.longitudes
    _same_points(fcol.assign(x=1), fcol)

    rows = fcol._shapes._source.properties
    first = rows.kept(pd, lons, rows.frame.index)
    assert rows.kept(pd, lons, rows.frame.index) is first
    assert np.shares_memory(first.to_numpy(), lons)
    with pytest.raises(ValueError, match='read-only'):
        first.to_numpy()[0] = 1.0
    assert isinstance(calls, _PandasFrameCalls)


def test_lent_times():
    frame = _frame()
    frame['t'] = frame['t'].dt.tz_convert('Europe/Paris')
    col = _read(frame)
    assert str(col.dtypes['t']) == 'datetime64[us, Europe/Paris]'
    assert col['t'].tolist() == frame['t'].tolist()

    two = _frame().assign(end=lambda x: x['t'] + timedelta(minutes=5))
    col = two.pipe(FeatureCollection.from_pandas, lon_field='lon', lat_field='lat',
                   time_start_field='t', time_end_field='end')
    assert col['end'].tolist() == two['end'].tolist()


def test_times_without_a_zone_are_lent_without_one(strict):
    """F4: a naive source is lent naive, so a naive comparison works as on the bare frame"""
    frame = _frame()
    frame['t'] = frame['t'].dt.tz_localize(None)
    col = _read(frame)
    assert str(col.dtypes['t']) == 'datetime64[us]'
    assert col['t'].tolist() == frame['t'].tolist()
    out = col[col['t'] > pd.Timestamp('2024-01-01 10:00')]
    assert _ids(out) == frame[frame['t'] > pd.Timestamp('2024-01-01 10:00')]['id'].tolist()
    assert out[0].dt.start == T0 + timedelta(hours=11)
    assert str(_read(_frame()).dtypes['t']) == 'datetime64[us, UTC]'


def test_rows_without_a_time_are_lent_as_missing(strict):
    frame = _frame()
    frame['t'] = frame['t'].where(frame['id'] % 4 != 0)
    col = _read(frame)
    assert col['t'].isna().tolist() == (frame['id'] % 4 == 0).tolist()
    assert _ids(col.query('speed > 10')) == frame.query('speed > 10')['id'].tolist()


def test_a_frame_without_data_columns(strict):
    frame = pd.DataFrame({'lon': [1.0, 2.0, 3.0], 'lat': [4.0, 5.0, 6.0]})
    col = FeatureCollection.from_pandas(frame, lon_field='lon', lat_field='lat')
    out = col.query('lon > 1.5')
    assert _lons(out) == [2.0, 3.0]
    assert out.columns.tolist() == ['lon', 'lat']
    assert out[0].properties == {}


def test_data_columns_with_both_lent_names(strict):
    """F5: the data's '__row' and 'gs_row' both stay, and '__row' is lent as 'gs_row_1'"""
    before = set(_WARNINGS)
    frame = _frame().assign(__row=lambda x: x['id'] * 2, gs_row=lambda x: x['id'] * 3)
    col = _read(frame)
    assert {'__row', 'gs_row'} <= set(col.columns) and 'gs_row_1' not in col.columns
    out = col.assign(z=1).query('speed > 10')
    assert [(x.properties['__row'], x.properties['gs_row']) for x in out] == [
        (x.properties['id'] * 2, x.properties['id'] * 3) for x in out
    ]
    _matched(out)
    assert col.pipe(lambda x: 'gs_row_1' in x.columns)
    # The once-only warning is left for the tests that read it
    _WARNINGS.intersection_update(before)


# ---------------------------------------------------------------- the cycle


def test_the_chain_matches_polars_and_the_bare_frame(mode, strict):
    """DIRECTION.md section 4's pandas chain, without step 6's speed"""
    pl = pytest.importorskip('polars')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', COPY_KEYWORD)
        # The copy-on-write option the pandas 2 path sets, under pandas 3
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        col = _read(_frame())
        col['knots'] = col['speed'] * 1.944
    out = (col.query("kind == 'cargo'")
              .sort_values(['track', 't'])
              .assign(double=lambda x: x['knots'] * 2)
              .query('knots < 40'))
    assert type(out) is FeatureCollection
    _matched(out)

    bare = _frame()
    bare['knots'] = bare['speed'] * 1.944
    bare = bare.query("kind == 'cargo'").sort_values(['track', 't']).query('knots < 40')
    assert _ids(out) == bare['id'].tolist()
    assert [x.properties['double'] for x in out] == (bare['knots'] * 2).tolist()

    polars = FeatureCollection.from_polars(
        pl.from_dict({k: v.tolist() for k, v in _frame().items()}),
        lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t',
    )
    polars = (polars.with_columns(knots=pl.col('speed') * 1.944)
                    .filter(pl.col('kind') == 'cargo')
                    .sort('track', 't')
                    .with_columns(double=pl.col('knots') * 2)
                    .filter(pl.col('knots') < 40))
    assert out == polars


def test_a_call_that_adds_a_column_takes_nothing(fcol, strict):
    out = fcol.assign(x=1)
    _same_points(out, fcol)
    _matched(out)
    assert [x.properties['x'] for x in out] == [1] * N


def test_unchanged_is_false_for_any_other_row_numbers(fcol):
    lent, lent_names, calls = _frame_calls._lend(fcol)
    row = lent_names.row
    if _pandas_io._copy_on_write(pd):
        # Without copy-on-write, pandas 2 copies every column for assign, so
        # the rows are read back instead (and come out the same)
        assert calls.unchanged(lent.assign(x=1), lent, row)
    for result in (
        lent.drop(columns=row),
        lent.assign(**{row: lent[row].astype(object)}),
        pd.concat([lent, lent[[row]]], axis=1),  # two columns of that name
        lent.iloc[::-1],
        lent.iloc[:-1],
    ):
        assert not calls.unchanged(result, lent, row)


def test_a_change_to_a_lent_column_is_not_kept(fcol, strict):
    out = fcol.assign(lon=0.0).query('lon > 0')
    assert _lons(out) == [x for x in _frame()['lon'] if x > 0]
    _matched(out)


def test_a_left_join_repeats_points(fcol, strict):
    other = pd.DataFrame({'track': [0, 0, 1], 'tag': ['a', 'b', 'c']})
    out = fcol.merge(other, on='track', how='left')
    _matched(out)
    assert len(out) == N + N // 4


def test_rows_with_no_point_are_refused(fcol):
    for call in (
        lambda: fcol.merge(pd.DataFrame({'id': [999]}), how='outer'),
        lambda: fcol.shift(1),
    ):
        with pytest.warns(RowsRefusedWarning, match='so it was refused'):
            assert call() is fcol


# ---------------------------------------------------------------- value calls over the whole frame


def _numbers(n=10):
    """Numbers alone (so every call below works on the bare frame), each row's lon its position"""
    return pd.DataFrame({
        'speed': np.arange(float(n)),
        'k': np.arange(n) % 3,
        'lon': np.arange(float(n)),
        'lat': np.zeros(n),
    }, index=np.arange(n) * 10)


def _where_in_place(x):
    x.where(x['speed'] < 5, 5, inplace=True)


def _whole_row(x):
    x.loc[0] = 1


@pytest.mark.parametrize('call', [
    lambda x: x.clip(0, 5),
    lambda x: x.where(x['speed'] < 5, 5),
    lambda x: x.where(x['speed'] > 1),
    lambda x: x.mask(x['speed'] > 5, 5),
    lambda x: x.replace(0, np.nan),
    lambda x: x.replace(3.0, 30.0),
    lambda x: x.round(-1),
    lambda x: x.diff(),
    lambda x: x.pct_change(),
    lambda x: x.abs(),
    lambda x: x.mul(2),
    lambda x: x.rsub(1),
    lambda x: x.cumsum(),
    lambda x: x.where(x['speed'] > 2).fillna(0),
    lambda x: x.where(x['speed'] > 2).ffill(),
    lambda x: x.where(x['speed'] > 2).interpolate(),
    lambda x: x.astype(float),
    lambda x: x.transform(np.log1p),
    lambda x: x.transform(lambda c: c),
    lambda x: x.apply(lambda c: c * 2),
    lambda x: x.sort_values('speed', ascending=False).clip(0, 5),
    lambda x: x.query('speed > 3').round(-1),
])
def test_value_calls_change_the_data_alone(call, mode):
    """F1, F2: every row keeps its point, and the data is what the bare frame gives"""
    bare = call(_numbers())
    col = FeatureCollection.from_pandas(_numbers(), lon_field='lon', lat_field='lat')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out = call(col)
    assert type(out) is FeatureCollection
    assert _lons(out) == (bare.index // 10).astype(float).tolist()
    pd.testing.assert_frame_equal(
        out._shapes._source.properties.frame, bare.drop(columns=['lon', 'lat'])
    )


@pytest.mark.parametrize('call', [_where_in_place, _whole_row])
def test_value_calls_in_place_change_the_data_alone(call, mode):
    bare = _numbers()
    call(bare)
    col = FeatureCollection.from_pandas(_numbers(), lon_field='lon', lat_field='lat')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        call(col)
    assert _lons(col) == np.arange(10.0).tolist()
    pd.testing.assert_frame_equal(
        col._shapes._source.properties.frame, bare.drop(columns=['lon', 'lat'])
    )


def test_a_cast_naming_the_row_numbers_keeps_the_rows(fcol, strict):
    out = fcol.astype({'__row': float})
    assert type(out) is FeatureCollection
    _matched(out)


@pytest.mark.parametrize('call', [
    lambda x: x.set_index('__row'),
    lambda x: x.drop(columns=['__row'], errors='ignore'),
])
def test_a_frame_that_is_not_the_rows_is_the_tools_own(fcol, call):
    with pytest.warns(NotACollectionWarning, match='plain pandas frame'):
        out = call(fcol)
    assert isinstance(out, pd.DataFrame)
    _no_row(out)


def test_results_that_are_not_frames_are_the_tools_own(fcol, strict):
    assert isinstance(fcol.apply(lambda row: row['speed'], axis=1), pd.Series)
    assert fcol.memory_usage().shape[0] == 9
    assert isinstance(fcol.groupby('track').size(), pd.Series)


def test_the_tools_own_errors_come_through(fcol):
    with pytest.raises(AttributeError, match="'DataFrame' object has no attribute 'with_columns'"):
        fcol.with_columns()
    with pytest.raises(KeyError):
        fcol.sort_values('nope')
    with pytest.raises(KeyError):
        _ = fcol['nope']


def test_a_row_or_a_result_per_column_has_no_row_numbers(fcol, strict):
    """F3: a Series indexed by the columns has no '__row' entry, and is typed as on the bare frame"""
    bare = _frame()[fcol.columns.tolist()]
    for out, expected in (
        (fcol.iloc[0], bare.iloc[0]),
        (fcol.head(1).squeeze(), bare.head(1).squeeze()),
        (fcol.apply(lambda x: x.max()), bare.apply(lambda x: x.max())),
    ):
        pd.testing.assert_series_equal(out, expected)
    # Numbers alone, with a unique index
    numbers = FeatureCollection.from_pandas(_numbers(), lon_field='lon', lat_field='lat')
    bare = _numbers()[numbers.columns]
    for out, expected in (
        (numbers.iloc[3], bare.iloc[3]),
        (numbers.loc[30], bare.loc[30]),
        (numbers.xs(30), bare.xs(30)),
        (numbers.apply(lambda x: x.sum()), bare.apply(lambda x: x.sum())),
    ):
        pd.testing.assert_series_equal(out, expected)


def test_functions_given_the_frame(fcol, strict):
    """pipe and apply give the user's function the lent frame; what comes back never shows '__row'"""
    assert fcol.pipe(lambda x: '__row' in x.columns)
    out = fcol.pipe(lambda x: x.query('speed > 10'))
    assert type(out) is FeatureCollection
    _matched(out)
    with pytest.warns(NotACollectionWarning):
        out = fcol.apply(lambda row: row, axis=1)
    _no_row(out)


def test_a_whole_row_is_written_to_the_data_alone(strict):
    """A row written whole (a row Series, or a value per column) leaves the points as they were"""
    col = _read(_frame().reset_index(drop=True))
    col.iloc[0] = col.iloc[2]
    col.loc[1] = [99, 'q', 1.0, 'cargo', 0, -1.0, -2.0, T0]
    col.loc[3, :] = col.loc[4]
    col.iloc[5, :] = col.iloc[6]
    assert [x.properties['id'] for x in col][:7] == [2, 99, 2, 4, 4, 6, 6]
    assert _lons(col)[:3] == [-30.0, -28.5, -27.0]
    col.loc[7, ['name', 'speed']] = ['z', 0.5]
    assert col[7].properties['name'] == 'z'


@pytest.mark.parametrize('indexer', ('loc', 'iloc'))
def test_a_write_through_an_indexer_runs_once(indexer, strict):
    """A key that is a function of the frame picks its rows from the values before the write"""
    bare = _frame().reset_index(drop=True)
    col = _read(bare)
    asked = []

    def _slowest(frame):
        asked.append(len(frame))
        return (frame['speed'] == frame['speed'].min()).to_numpy()

    # The points are lent after the data, so a column's position is each frame's own
    getattr(col, indexer)[_slowest, 'speed' if indexer == 'loc' else list(col.columns).index('speed')] = 99.0
    assert asked == [len(bare)]
    bare.loc[_slowest, 'speed'] = 99.0
    assert [x.properties['speed'] for x in col] == bare['speed'].tolist()
    assert _lons(col) == bare['lon'].tolist()


def test_calls_that_name_the_row_numbers_fail_as_on_the_bare_frame(fcol):
    """'__row' is not there for query, eval and drop; set_axis counts the data and lent columns"""
    for call, error in (
        (lambda x: x.query('__row > 0'), Exception),
        (lambda x: x.eval('__row + 1'), Exception),
        (lambda x: x.drop(columns='__row'), KeyError),
        (lambda x: x.drop(columns=['speed', '__row']), KeyError),
        (lambda x: x.set_axis(['a', 'b'], axis=1), ValueError),
    ):
        with pytest.raises(error) as raised:
            call(fcol)
        assert 'gs_row' not in str(raised.value)
    names = [f'c{i}' for i in range(len(fcol.columns))]
    for out in (fcol.set_axis(names, axis=1), fcol.set_axis(labels=names, axis='columns')):
        assert type(out) is FeatureCollection
        assert list(out.columns)[:5] == names[:5]
    assert type(fcol.set_axis(list(range(N)))) is FeatureCollection
    assert type(fcol.drop(columns=['speed'])) is FeatureCollection


def test_pandas_has_no_struct_fields(fcol):
    calls = _frame_calls._lend(fcol)[2]
    frame = pd.DataFrame({'a': [1]})
    assert calls.fields(frame) == {}
    assert calls.kept_fields(frame, {}) is frame


def test_columns_with_reserved_names_are_dropped_silently(fcol, caplog, strict):
    """F3: a new column named '__gs_...' or '__row...' never reaches the data (reserved prefixes)"""
    with caplog.at_level(logging.WARNING, logger='geostructures'):
        out = fcol.assign(__gs_flag=1, __rowid=2, flag=3)
    assert type(out) is FeatureCollection
    assert '__gs_flag' not in out.columns and '__rowid' not in out.columns and 'flag' in out.columns
    assert not caplog.text


def test_grouping_gives_no_row_numbers(fcol, strict):
    """F3: step 5 designs grouping; until then a group's result never holds '__row'"""
    for out in (
        fcol.groupby('track').sum(numeric_only=True),
        fcol.groupby('track').first(),
        fcol.groupby('track').agg('max'),
        fcol.resample('6h', on='t').size(),
        fcol.rolling(2).sum(numeric_only=True),
        fcol.expanding().mean(numeric_only=True),
        fcol.ewm(2).mean(numeric_only=True),
    ):
        assert '__row' not in getattr(out, 'columns', out.index)
    assert fcol.groupby('track').first().columns.tolist() == fcol.columns.tolist()[:1] + [
        'name', 'speed', 'kind', 'lon', 'lat', 't'
    ]
    assert '__row' not in fcol.keys() and fcol.get('__row') is None


def test_summaries_are_the_tools_own(fcol, strict):
    for name in ('describe', 'min', 'max', 'sum', 'count', 'nunique', 'mean'):
        kwargs = {'numeric_only': True} if name in ('sum', 'mean') else {}
        out = getattr(fcol, name)(**kwargs)
        assert '__row' not in out.index and '__row' not in getattr(out, 'columns', [])
    assert fcol.count()['lon'] == N
    assert not fcol.duplicated().any()


def test_drop_duplicates_ignores_the_row_numbers(strict):
    frame = pd.concat([_frame(4), _frame(4)], ignore_index=True)
    col = _read(frame)
    assert len(col.drop_duplicates()) == 4
    assert len(col.drop_duplicates(subset=['name'])) == 4


def test_exports_have_no_row_numbers(fcol, tmp_path, strict):
    path = tmp_path / 'out.csv'
    fcol.to_csv(path, index=False)
    back = pd.read_csv(path)
    assert back.columns.tolist() == fcol.columns.tolist()
    assert '__row' not in fcol.to_dict()
    assert fcol.to_numpy().shape == (N, 8)


def test_the_callers_frame_is_unchanged(mode):
    frame = _frame()
    before = frame.copy(deep=True)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', COPY_KEYWORD)
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        col = _read(frame)
        col['speed'] = 0.0
        col['new'] = 1
        col.loc[col['id'] > 5, 'name'] = 'x'
        col.iloc[0, 0] = -1
        col.sort_values('speed', inplace=True)
        col.replace({'track': {0: 9}}, inplace=True)
        col.drop_duplicates(inplace=True)
        col.fillna({'lon': 0}, inplace=True)
        col.loc[col['id'] > 5, 'lon'] = 99.0
    pd.testing.assert_frame_equal(frame, before)
    assert sorted(_lons(col)) == sorted(_frame()['lon'])


def test_empty_results(fcol, strict):
    out = fcol.query('speed > 1e9')
    assert type(out) is FeatureCollection and len(out) == 0


def test_to_methods_after_a_chain(fcol, strict):
    out = fcol.query('speed > 5').sort_values('speed')
    assert out.to_geojson()['features'][0]['properties']['speed'] == 6.0
    assert len(FeatureCollection.from_geojson(out.to_geojson())) == len(out)


def test_frame_calls_and_geostructures_methods_mix(fcol, strict):
    window = TimeInterval(T0 + timedelta(hours=5), T0 + timedelta(hours=30))
    out = fcol.query('speed > 5').filter_by_dt(window).sort_values('speed')
    _matched(out)
    assert all(window.intersects(x.dt) for x in out)


def test_frame_calls_without_polars_or_geopandas(monkeypatch, fcol, strict):
    for name in ('polars', 'geopandas'):
        monkeypatch.setitem(sys.modules, name, None)
    col = _read(_frame())
    col['knots'] = col['speed'] * 2
    _matched(col.query('speed > 5').sort_values('speed').assign(x=1))
    assert fcol.loc[fcol['speed'] > 5].shape[0] == len(fcol.query('speed > 5'))


# ---------------------------------------------------------------- fc[...]


def test_item_access(fcol, strict):
    assert fcol['speed'].tolist() == _frame()['speed'].tolist()
    assert fcol['t'].tolist() == _frame()['t'].tolist()
    mask = fcol['speed'] > 20
    _matched(fcol[mask])
    assert len(fcol[mask]) == int(mask.sum())
    assert isinstance(fcol[0], GeoPoint)
    assert len(fcol[2:5]) == 3


def test_a_list_of_columns_keeps_the_rows(fcol, strict):
    out = fcol[['id', 'speed']]
    assert type(out) is FeatureCollection
    assert out.columns.tolist() == ['id', 'speed', 'lon', 'lat', 't']
    assert {k: out[3].properties[k] for k in ('id', 'speed')} == {'id': 3, 'speed': _frame()['speed'].iloc[3]}
    assert 'name' not in out[3].properties
    _matched(out)


def test_track_item_access(strict):
    track = _read(_frame(), Track)
    assert isinstance(track['speed'], pd.Series)
    assert type(track[track['speed'] > 5]) is Track
    assert len(track[T0:T0 + timedelta(hours=3)]) == 3


# ---------------------------------------------------------------- changes in place


def test_item_assignment(fcol, strict):
    fcol['knots'] = fcol['speed'] * 1.944
    fcol['speed'] = fcol['speed'] + 1
    assert [x.properties['knots'] for x in fcol] == (_frame()['speed'] * 1.944).tolist()
    assert [x.properties['speed'] for x in fcol] == (_frame()['speed'] + 1).tolist()
    assert fcol.columns.tolist()[-1] == 't'
    _matched(fcol.drop(columns=['speed']))


def test_item_assignment_to_a_lent_name_raises(fcol):
    for key in ('lon', 't', '__row', ['speed', 'lat']):
        with pytest.raises(ValueError, match="cannot be assigned to; change points and times"):
            fcol[key] = 1.0
    _matched(fcol)
    assert 'speed' in fcol.columns


def test_item_assignment_on_a_track(strict):
    track = _read(_frame(), Track)
    track['x'] = 1
    assert type(track) is Track and track[0].properties['x'] == 1


def test_in_place_calls(fcol, mode):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        assert fcol.sort_values('speed', inplace=True) is None
        assert [x.properties['speed'] for x in fcol] == sorted(_frame()['speed'])
        _matched(fcol)

        assert fcol.query('speed > 5', inplace=True) is None
        assert len(fcol) == N - 6
        _matched(fcol)

        fcol.drop(columns=['name'], inplace=True)
        assert 'name' not in fcol[0].properties

        fcol.replace({'lon': {-30.0: 99.0}}, inplace=True)
        _matched(fcol)


def test_pop_insert_and_update(strict):
    fcol = _read(_frame().reset_index(drop=True))
    popped = fcol.pop('name')
    assert isinstance(popped, pd.Series) and popped.tolist() == _frame()['name'].tolist()
    assert 'name' not in fcol.columns and 'name' not in fcol[0].properties

    assert fcol.insert(0, 'z', 7) is None
    assert fcol.columns[0] == 'z' and fcol[1].properties['z'] == 7

    fcol.update(pd.DataFrame({'speed': [1.0] * N}))
    assert {x.properties['speed'] for x in fcol} == {1.0}
    _matched(fcol.drop(columns=['speed']))

    shape = fcol[-1]
    assert fcol.pop() == shape and len(fcol) == N - 1


@pytest.mark.filterwarnings('ignore::DeprecationWarning')
def test_in_place_calls_that_lose_the_rows_are_refused(fcol):
    before = _ids(fcol)
    with pytest.warns(NotACollectionWarning, match="'__row' column is gone or was changed"):
        fcol.drop(columns=['__row'], inplace=True)
    with pytest.warns(RowsRefusedWarning, match='rows that have no point or time, so it was not applied'):
        fcol.loc[999, 'speed'] = 1.0
    assert _ids(fcol) == before


def test_an_in_place_call_on_a_track(strict):
    track = _read(_frame(), Track)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        track.query('speed > 5', inplace=True)
        assert type(track) is Track and len(track) == N - 6
        with pytest.warns(TrackOrderWarning, match='a Track cannot become a FeatureCollection in place'):
            track.sort_values('speed', inplace=True)
    assert type(track) is Track and len(track) == N - 6
    assert _ids(track) == sorted(_ids(track))


def test_cached_values_are_forgotten(fcol, strict):
    _ = fcol.bounds, fcol.geoshapes
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        fcol.query('lon > 0', inplace=True)
    assert fcol.bounds[0] > 0
    assert len(fcol.geoshapes) == len(fcol)


# ---------------------------------------------------------------- loc, iloc, at, iat


def test_indexers_read(fcol, strict):
    assert isinstance(fcol.loc, Indexer)
    mask = fcol['speed'] > 20
    _matched(fcol.loc[mask])
    assert type(fcol.iloc[3:8]) is FeatureCollection and _ids(fcol.iloc[3:8]) == [3, 4, 5, 6, 7]
    assert isinstance(fcol.loc[mask, 'speed'], pd.Series)
    assert fcol.iat[2, 0] == 2
    assert fcol.iloc[2]['speed'] == _frame()['speed'].iloc[2]


def test_a_columns_position_counts_the_data_and_lent_columns(fcol, strict):
    """F3: no position reaches '__row', and it is not a label to [], loc or at either"""
    for i, name in enumerate(fcol.columns):
        assert fcol.iloc[:, i].name == name
        assert fcol.iat[3, i] == fcol[name].iloc[3]
    assert fcol.iloc[:, -1].name == 't' and fcol.iat[0, -1] == _frame()['t'].iloc[0]
    for key in (slice(None), slice(0, None)):
        out = fcol.iloc[1:4, key]
        assert type(out) is FeatureCollection and _ids(out) == [1, 2, 3]
    with pytest.warns(NotACollectionWarning):
        out = fcol.iloc[:, [0, 2]]
    assert out.columns.tolist() == [fcol.columns[0], fcol.columns[2]]
    for indexer in (fcol.iloc, fcol.iat):
        with pytest.raises(IndexError):
            indexer[0, len(fcol.columns)]  # pylint: disable=pointless-statement
    for key in ('__row', ['id', '__row']):
        with pytest.raises(KeyError):
            fcol.loc[:, key]  # pylint: disable=pointless-statement
    with pytest.raises(KeyError):
        fcol.at[_frame().index[0], '__row']  # pylint: disable=pointless-statement
    for key in ('__row', ('id', 'speed')):
        with pytest.raises(KeyError):
            fcol[key]  # pylint: disable=pointless-statement


def test_a_mask_with_missing_values(fcol):
    """F7: the error says what to do"""
    mask = pd.array([True, None] * (N // 2), dtype='boolean')
    for key in (mask, pd.Series(mask)):
        with pytest.raises(ValueError, match='has missing values.*Fill them first'):
            fcol[key]  # pylint: disable=pointless-statement
    assert len(fcol[mask.fillna(False)]) == N // 2


def test_the_tools_warnings_point_at_the_users_line(fcol, monkeypatch):
    """F7: a warning pandas gives during a call is shown at the line making it"""
    def _warned(name):
        method = getattr(pd.DataFrame, name)

        def _call(self, *args, **kwargs):
            warnings.warn(f'{name} is deprecated', FutureWarning, stacklevel=2)
            return method(self, *args, **kwargs)
        monkeypatch.setattr(pd.DataFrame, name, _call)

    for name in ('query', 'insert'):
        _warned(name)
    for call in (lambda: fcol.query('speed > 3'), lambda: fcol.insert(0, 'x', 1)):
        with pytest.warns(FutureWarning) as caught:
            call()
        assert {x.filename for x in caught} == {__file__}


def test_indexers_without_the_rows_are_the_tools_own(fcol):
    with pytest.warns(NotACollectionWarning):
        out = fcol.loc[:, ['id', 'speed']]
    _no_row(out)


def test_indexers_write(fcol, mode):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        fcol.loc[fcol['id'] > 30, 'speed'] = -1.0
        fcol.iloc[0, 0] = 100
        fcol.at[_frame().index[1], 'name'] = 'renamed'
        fcol.iat[2, 1] = 'again'
        fcol.loc[fcol['id'] > 30, 'lon'] = 99.0
    assert [x.properties['speed'] for x in fcol][31:] == [-1.0] * (N - 31)
    assert fcol[0].properties['id'] == 100
    assert [fcol[1].properties['name'], fcol[2].properties['name']] == ['renamed', 'again']
    assert _lons(fcol) == _frame()['lon'].tolist()


# ---------------------------------------------------------------- names that clash


def test_clashing_names_on_a_pandas_held_collection(fcol, strict):
    shape = fcol[4]
    assert fcol.count(shape) == 1
    assert fcol.index(shape) == 4
    assert isinstance(fcol.count(), pd.Series)
    assert fcol.copy() == fcol and type(fcol.copy()) is FeatureCollection
    with pytest.raises(AttributeError, match="'DataFrame' object has no attribute 'remove'"):
        fcol.remove(pd.Series([1]))
    with pytest.raises(AttributeError, match="'DataFrame' object has no attribute 'extend'"):
        fcol.extend(_frame())
    fcol.remove(shape)
    assert len(fcol) == N - 1


def test_clashing_names_without_a_frame(strict):
    col = FeatureCollection([GeoPoint(Coordinate(1.0, 2.0)), GeoPoint(Coordinate(3.0, 4.0))])
    with pytest.raises(TypeError):
        col['x'] = 1
    with pytest.raises(TypeError):
        col.pop('x')
    with pytest.raises(TypeError, match='only contain shapes'):
        col.insert(0, 'x', 1)
    col.insert(0, GeoPoint(Coordinate(5.0, 6.0)))
    assert len(col) == 3 and col.pop(0).coordinate.longitude == 5.0


def test_polars_item_assignment_is_polars_own():
    pl = pytest.importorskip('polars')
    frame = pl.DataFrame({'lon': [1.0, 2.0], 'lat': [3.0, 4.0], 'speed': [1.0, 2.0]})
    col = FeatureCollection.from_polars(frame, lon_field='lon', lat_field='lat')
    with pytest.raises(TypeError, match='does not support `Series` assignment by index'):
        col['x'] = 1
    col[0, 'speed'] = 50.0
    col[0, 'lon'] = 99.0
    assert col[0].properties == {'speed': 50.0} and _lons(col) == [1.0, 2.0]
    assert frame['speed'].to_list() == [1.0, 2.0]
    with pytest.raises(AttributeError, match="no attribute 'pop'"):
        col.pop('speed')
    lazy = col.lazy()
    with pytest.raises(TypeError, match='cannot be changed in place'):
        lazy['speed'] = 1
    assert col.pop(0).coordinate.longitude == 1.0


# ---------------------------------------------------------------- the adapter


def test_the_adapter_reads_row_numbers():
    from geostructures._pandas_row import RowArray  # pylint: disable=import-outside-toplevel

    calls = _PandasFrameCalls(_PandasRows(_frame()))
    frame = pd.DataFrame({'__row': RowArray(np.arange(3))})
    status, positions = calls.positions(frame, '__row')
    assert status == 'ok' and positions.tolist() == [0, 1, 2]
    assert calls.positions(frame.iloc[:0], '__row')[0] == 'ok'
    assert calls.positions(frame, 'other') == ('changed', None)
    assert calls.positions(frame.shift(1), '__row') == ('nulls', None)
    assert calls.positions(pd.DataFrame({'__row': [0, 1, 2]}), '__row') == ('changed', None)
    assert calls.positions(frame.astype(object), '__row') == ('changed', None)
    assert calls.positions(pd.concat([frame, frame], axis=1), '__row') == ('changed', None)


def test_the_adapter_with_repeated_column_names():
    calls = _PandasFrameCalls(_PandasRows(_frame()))
    frame = pd.DataFrame([[1, 2, 3]], columns=['a', 'a', '__row'])
    assert calls.data(frame, ['__row']).columns.tolist() == ['a', 'a']
    lent = calls.lend(frame.iloc[:, :2], [])
    assert lent.columns.tolist() == ['a', 'a']
    assert calls.described('size', frame, 1) == (False, None)


# ---------------------------------------------------------------- __getattr__ itself


def test_copy_pickle_and_dir(fcol, strict):
    for other in (pickle.loads(pickle.dumps(fcol)), copy.copy(fcol), copy.deepcopy(fcol), fcol.copy()):
        _matched(other.query('speed > 10').sort_values('speed'))
    assert {'sort_values', 'query', 'loc', 'filter_by_dt', 'bounds'} <= set(dir(fcol))


def test_private_names_are_not_handed_on(fcol):
    for name in ('_private', '__geo_interface__', '__array__', '__dataframe__'):
        assert not hasattr(fcol, name)


def test_columns_as_attributes(fcol, strict):
    assert fcol.speed.tolist() == _frame()['speed'].tolist()
    assert fcol.lon.tolist() == _frame()['lon'].tolist()

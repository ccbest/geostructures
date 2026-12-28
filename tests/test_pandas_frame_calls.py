"""
pipe on a collection holding a pandas DataFrame: the user's function is given
the held frame with '__row' and the lent columns, in pandas' own syntax, and a
result that is the collection's rows is a collection again, with every point
and time still matched to its row. Neither the caller's frame, nor the
collection's, nor the stored points are changed by what the function does.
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
from geostructures._frame_calls import NotACollectionWarning, RowsRefusedWarning
from geostructures._pandas_io import _PandasFrameCalls, _PandasRows, _warn_old
from geostructures.time import TimeInterval
from geostructures.utils.logging import _WARNINGS
from tests.functions import lent_names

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
        _read(_frame()).pipe(lambda d: d.sort_values('speed'))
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
    assert lent_names(fcol) == ['id', 'name', 'speed', 'kind', 'track', 'lon', 'lat', 't']
    assert fcol['t'].dtype == 'datetime64[us, UTC]'
    _no_row(fcol.pipe(lambda d: d.head(3))._shapes._source.properties.frame)
    assert fcol['lon'].tolist() == _frame()['lon'].tolist()


def test_lent_coordinates_copy_nothing_and_cannot_be_written(fcol):
    calls = fcol._shapes._source.properties.frame_calls
    lons = fcol._shapes._source.geometries.longitudes
    _same_points(fcol.pipe(lambda d: d.assign(x=1)), fcol)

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
    assert str(col['t'].dtype) == 'datetime64[us, Europe/Paris]'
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
    assert str(col['t'].dtype) == 'datetime64[us]'
    assert col['t'].tolist() == frame['t'].tolist()
    out = col.pipe(lambda d: d[d['t'] > pd.Timestamp('2024-01-01 10:00')])
    assert _ids(out) == frame[frame['t'] > pd.Timestamp('2024-01-01 10:00')]['id'].tolist()
    assert out[0].dt.start == T0 + timedelta(hours=11)
    assert str(_read(_frame())['t'].dtype) == 'datetime64[us, UTC]'


def test_rows_without_a_time_are_lent_as_missing(strict):
    frame = _frame()
    frame['t'] = frame['t'].where(frame['id'] % 4 != 0)
    col = _read(frame)
    assert col['t'].isna().tolist() == (frame['id'] % 4 == 0).tolist()
    assert _ids(col.pipe(lambda d: d.query('speed > 10'))) == frame.query('speed > 10')['id'].tolist()


def test_a_frame_without_data_columns(strict):
    frame = pd.DataFrame({'lon': [1.0, 2.0, 3.0], 'lat': [4.0, 5.0, 6.0]})
    col = FeatureCollection.from_pandas(frame, lon_field='lon', lat_field='lat')
    out = col.pipe(lambda d: d.query('lon > 1.5'))
    assert _lons(out) == [2.0, 3.0]
    assert lent_names(out) == ['lon', 'lat']
    assert out[0].properties == {}


def test_data_columns_with_both_lent_names(strict):
    """F5: the data's '__row' and 'gs_row' both stay, and '__row' is lent as 'gs_row_1'"""
    before = set(_WARNINGS)
    frame = _frame().assign(__row=lambda x: x['id'] * 2, gs_row=lambda x: x['id'] * 3)
    col = _read(frame)
    assert {'__row', 'gs_row', 'gs_row_1'} <= set(col.pipe(lambda d: list(d.columns)))
    out = col.pipe(lambda d: d.assign(z=1).query('speed > 10'))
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

    def _chain(d):
        d['knots'] = d['speed'] * 1.944
        return (d.query("kind == 'cargo'")
                 .sort_values(['track', 't'])
                 .assign(double=lambda x: x['knots'] * 2)
                 .query('knots < 40'))

    col = _read(_frame())
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', COPY_KEYWORD)
        # The copy-on-write option the pandas 2 path sets, under pandas 3
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        out = col.pipe(_chain)
    assert type(out) is FeatureCollection
    _matched(out)
    assert 'knots' not in col[0].properties

    bare = _chain(_frame())
    assert _ids(out) == bare['id'].tolist()
    assert [x.properties['double'] for x in out] == (bare['knots'] * 2).tolist()

    polars = FeatureCollection.from_polars(
        pl.from_dict({k: v.tolist() for k, v in _frame().items()}),
        lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t',
    ).pipe(
        lambda d: d.with_columns(knots=pl.col('speed') * 1.944)
        .filter(pl.col('kind') == 'cargo')
        .sort('track', 't')
        .with_columns(double=pl.col('knots') * 2)
        .filter(pl.col('knots') < 40)
    )
    assert out == polars


def test_a_call_that_adds_a_column_takes_nothing(fcol, strict):
    out = fcol.pipe(lambda d: d.assign(x=1))
    _same_points(out, fcol)
    _matched(out)
    assert [x.properties['x'] for x in out] == [1] * N


def test_unchanged_is_false_for_any_other_row_numbers(fcol):
    lent, names, calls = _frame_calls._lend(fcol)
    row = names.row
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


def test_a_left_join_repeats_points(fcol, strict):
    other = pd.DataFrame({'track': [0, 0, 1], 'tag': ['a', 'b', 'c']})
    out = fcol.pipe(lambda d: d.merge(other, on='track', how='left'))
    _matched(out)
    assert len(out) == N + N // 4


def test_rows_with_no_point_are_refused(fcol):
    for call in (
        lambda: fcol.pipe(lambda d: d.merge(pd.DataFrame({'id': [999]}), how='outer')),
        lambda: fcol.pipe(lambda d: d.shift(1)),
    ):
        with pytest.warns(RowsRefusedWarning, match='so it was refused'):
            assert call() is fcol


# ---------------------------------------------------------------- calls that change every value


def _numbers(n=10):
    """Numbers alone (so every call below works on the bare frame), each row's lon its position"""
    return pd.DataFrame({
        'speed': np.arange(float(n)),
        'k': np.arange(n) % 3,
        'lon': np.arange(float(n)),
        'lat': np.zeros(n),
    }, index=np.arange(n) * 10)


def _in_place(change):
    """A function given to pipe that changes its frame in place, and returns it"""
    def _function(d):
        change(d)
        return d
    return _function


@pytest.mark.parametrize('call', [
    lambda d: d.clip(0, 5),
    lambda d: d.where(d['speed'] < 5, 5),
    lambda d: d.where(d['speed'] > 1),
    lambda d: d.mask(d['speed'] > 5, 5),
    lambda d: d.replace(0, np.nan),
    lambda d: d.replace(3.0, 30.0),
    lambda d: d.round(-1),
    lambda d: d.diff(),
    lambda d: d.pct_change(),
    lambda d: d.abs(),
    lambda d: d.mul(2),
    lambda d: d.rsub(1),
    lambda d: d.cumsum(),
    lambda d: d.where(d['speed'] > 2).fillna(0),
    lambda d: d.where(d['speed'] > 2).ffill(),
    lambda d: d.where(d['speed'] > 2).interpolate(),
    lambda d: d.astype(float),
    lambda d: d.transform(np.log1p),
    lambda d: d.transform(lambda c: c),
    lambda d: d.apply(lambda c: c * 2),
    lambda d: d.sort_values('speed', ascending=False).clip(0, 5),
    lambda d: d.query('speed > 3').round(-1),
    _in_place(lambda d: d.where(d['speed'] < 5, 5, inplace=True)),
    _in_place(lambda d: d.loc.__setitem__(0, 1)),
])
def test_value_calls_leave_the_row_numbers_alone(call, mode):
    """
    F1, F2: '__row' comes through every call that changes a frame's values,
    so every row keeps its point, and the data is what the bare frame gives.
    The function drops the lent columns first: a change to them raises
    """
    bare = call(_numbers().drop(columns=['lon', 'lat']))
    col = FeatureCollection.from_pandas(_numbers(), lon_field='lon', lat_field='lat')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # pandas 3's own, for inplace=True
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        out = col.pipe(lambda d: call(d.drop(columns=['lon', 'lat'])))
    assert type(out) is FeatureCollection
    assert _lons(out) == (bare.index // 10).astype(float).tolist()
    pd.testing.assert_frame_equal(out._shapes._source.properties.frame, bare)
    assert _lons(col) == np.arange(10.0).tolist()


def test_a_cast_naming_the_row_numbers_keeps_the_rows(fcol, strict):
    out = fcol.pipe(lambda d: d.astype({'__row': float}))
    assert type(out) is FeatureCollection
    _matched(out)


@pytest.mark.parametrize('call', [
    lambda x: x.pipe(lambda d: d.set_index('__row')),
    lambda x: x.pipe(lambda d: d.drop(columns=['__row'], errors='ignore')),
])
def test_a_frame_that_is_not_the_rows_is_the_tools_own(fcol, call):
    with pytest.warns(NotACollectionWarning, match='plain pandas frame'):
        out = call(fcol)
    assert isinstance(out, pd.DataFrame)
    _no_row(out)


def test_results_that_are_not_frames_are_the_tools_own(fcol, strict):
    assert isinstance(fcol.pipe(lambda d: d.apply(lambda row: row['speed'], axis=1)), pd.Series)
    assert isinstance(fcol.pipe(lambda d: d.groupby('track').size()), pd.Series)
    assert fcol.pipe(lambda d: d['speed'].max()) == _frame()['speed'].max()


def test_the_tools_own_errors_come_through(fcol):
    with pytest.raises(AttributeError, match="'DataFrame' object has no attribute 'with_columns'"):
        fcol.pipe(lambda d: d.with_columns())
    with pytest.raises(KeyError):
        fcol.pipe(lambda d: d.sort_values('nope'))
    with pytest.raises(KeyError):
        _ = fcol['nope']


def test_a_row_or_a_result_per_column_has_no_row_numbers(fcol, strict):
    """F3: a Series indexed by the columns has no '__row' entry, and is typed as on the bare frame"""
    bare = _frame()[lent_names(fcol)]
    for out, expected in (
        (fcol.pipe(lambda d: d.iloc[0]), bare.iloc[0]),
        (fcol.pipe(lambda d: d.head(1).squeeze()), bare.head(1).squeeze()),
        (fcol.pipe(lambda d: d.apply(lambda x: x.max())), bare.apply(lambda x: x.max())),
    ):
        pd.testing.assert_series_equal(out, expected)
    # Numbers alone, with a unique index
    numbers = FeatureCollection.from_pandas(_numbers(), lon_field='lon', lat_field='lat')
    bare = _numbers()[lent_names(numbers)]
    for out, expected in (
        (numbers.pipe(lambda d: d.iloc[3]), bare.iloc[3]),
        (numbers.pipe(lambda d: d.loc[30]), bare.loc[30]),
        (numbers.pipe(lambda d: d.xs(30)), bare.xs(30)),
        (numbers.pipe(lambda d: d.apply(lambda x: x.sum())), bare.apply(lambda x: x.sum())),
    ):
        pd.testing.assert_series_equal(out, expected)


def test_functions_given_the_frame(fcol, strict):
    """What comes back never shows '__row'"""
    assert fcol.pipe(lambda x: '__row' in x.columns)
    out = fcol.pipe(lambda x: x.query('speed > 10'))
    assert type(out) is FeatureCollection
    _matched(out)
    with pytest.warns(NotACollectionWarning):
        out = fcol.pipe(lambda d: d.apply(lambda row: row, axis=1))
    _no_row(out)


def test_rows_and_values_written_by_place(mode):
    """loc, iloc, at and iat inside the function: its result has the writes, the collection does not"""
    frame = _frame().reset_index(drop=True)
    col = _read(frame)

    def _write(d):
        d.loc[d['id'] > 30, 'speed'] = -1.0
        d.loc[7, ['name', 'speed']] = ['z', 0.5]
        d.iloc[0, 0] = 100
        d.at[1, 'name'] = 'renamed'
        d.iat[2, list(d.columns).index('name')] = 'again'
        d['new'] = d['speed'] * 2
        return d

    out = col.pipe(_write)
    expected = _write(_frame().reset_index(drop=True))
    pd.testing.assert_frame_equal(
        out._shapes._source.properties.frame, expected.drop(columns=['lon', 'lat', 't'])
    )
    assert _lons(out) == frame['lon'].tolist()
    _matched(col)
    assert _ids(col) == list(range(N)) and 'new' not in lent_names(col)


def test_every_column_named_anew(fcol, strict):
    names = fcol.pipe(lambda d: [f'c{i}' for i in range(len(d.columns))])
    out = fcol.pipe(lambda d: d.set_axis(names, axis=1))
    assert type(out) is FeatureCollection
    assert lent_names(out) == [*names[:5], 'lon', 'lat', 't']
    assert [x.properties['c0'] for x in out] == _ids(fcol)
    assert type(fcol.pipe(lambda d: d.set_axis(list(range(N))))) is FeatureCollection


def test_pandas_has_no_struct_fields(fcol):
    calls = _frame_calls._lend(fcol)[2]
    frame = pd.DataFrame({'a': [1]})
    assert calls.fields(frame) == {}
    assert calls.kept_fields(frame, {}) is frame


def test_columns_with_reserved_names_are_dropped_silently(fcol, caplog, strict):
    """F3: a new column named '__gs_...' or '__row...' never reaches the data (reserved prefixes)"""
    with caplog.at_level(logging.WARNING, logger='geostructures'):
        out = fcol.pipe(lambda d: d.assign(__gs_flag=1, __rowid=2, flag=3))
    assert type(out) is FeatureCollection
    assert '__gs_flag' not in lent_names(out) and '__rowid' not in lent_names(out) and 'flag' in lent_names(out)
    assert not caplog.text


def test_grouping_gives_no_row_numbers(fcol):
    """F3: step 5 designs grouping; until then a group's result never shows '__row'"""
    for call in (
        lambda d: d.groupby('track').sum(numeric_only=True),
        lambda d: d.groupby('track').agg({'speed': 'max'}),
        lambda d: d.resample('6h', on='t').size(),
        lambda d: d.rolling(2).sum(numeric_only=True),
        lambda d: d.expanding().mean(numeric_only=True),
        lambda d: d.ewm(2).mean(numeric_only=True),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', NotACollectionWarning)
            out = fcol.pipe(call)
        assert not isinstance(out, FeatureCollection)
        assert '__row' not in getattr(out, 'columns', out.index)


def test_a_summary_joined_back_in_one_pipe(fcol, strict):
    """A result by group, put beside the rows inside the function"""
    out = fcol.pipe(lambda d: d.assign(top=d.groupby('track')['speed'].transform('max')))
    assert [x.properties['top'] for x in out] == _frame().groupby('track')['speed'].transform('max').tolist()
    _matched(out)


def test_summaries_are_the_tools_own(fcol, strict):
    """Of the data columns, or of the frame without '__row'"""
    for name in ('describe', 'min', 'max', 'sum', 'count', 'nunique', 'mean'):
        kwargs = {'numeric_only': True} if name in ('sum', 'mean') else {}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', NotACollectionWarning)
            out = fcol.pipe(lambda d: getattr(d.drop(columns='__row'), name)(**kwargs))  # pylint: disable=cell-var-from-loop
        assert '__row' not in out.index and '__row' not in getattr(out, 'columns', [])
    assert fcol.pipe(lambda d: d.count())['lon'] == N


def test_drop_duplicates_by_name(strict):
    col = _read(pd.concat([_frame(4), _frame(4)], ignore_index=True))
    out = col.pipe(lambda d: d.drop_duplicates(subset=['name', 'lon', 'lat', 't']))
    assert _ids(out) == [0, 1, 2, 3]
    _matched(out, _frame(4))


def _change_everything(d):
    d['speed'] = 0.0
    d['new'] = 1
    d.loc[d['id'] > 5, 'name'] = 'x'
    d.iloc[0, 0] = -1
    d.sort_values('speed', inplace=True)
    d.replace({'track': {0: 9}}, inplace=True)
    d.drop(columns=['kind'], inplace=True)
    d.insert(0, 'z', 7)
    d.pop('name')
    d.update(pd.DataFrame({'speed': [1.0] * N}))
    return d


@pytest.mark.filterwarnings('ignore::DeprecationWarning')
def test_the_callers_frame_is_unchanged(mode):
    """Whatever the function changes in place, the caller's frame and the collection keep what they had"""
    frame = _frame().reset_index(drop=True)
    before = frame.copy(deep=True)
    col = _read(frame)
    out = col.pipe(_change_everything)
    expected = _change_everything(frame.copy(deep=True))
    pd.testing.assert_frame_equal(
        out._shapes._source.properties.frame, expected.drop(columns=['lon', 'lat', 't'])
    )
    assert _lons(out) == expected['lon'].tolist()
    pd.testing.assert_frame_equal(frame, before)
    _matched(col)
    assert _ids(col) == list(range(N)) and col == _read(before)


@pytest.mark.filterwarnings('ignore::DeprecationWarning')
def test_a_function_writing_to_a_lent_column_raises(mode):
    col = _read(_frame())
    with pytest.raises(ValueError, match="changed 'lon', which"):
        col.pipe(_in_place(lambda d: d.loc.__setitem__((d['id'] > 5, 'lon'), 99.0)))
    _matched(col)


def test_empty_results(fcol, strict):
    out = fcol.pipe(lambda d: d.query('speed > 1e9'))
    assert type(out) is FeatureCollection and len(out) == 0


def test_to_methods_after_a_chain(fcol, strict):
    out = fcol.pipe(lambda d: d.query('speed > 5').sort_values('speed'))
    assert out.to_geojson()['features'][0]['properties']['speed'] == 6.0
    assert len(FeatureCollection.from_geojson(out.to_geojson())) == len(out)


def test_frame_calls_and_geostructures_methods_mix(fcol, strict):
    window = TimeInterval(T0 + timedelta(hours=5), T0 + timedelta(hours=30))
    out = fcol.pipe(lambda d: d.query('speed > 5')).filter_by_dt(window).pipe(lambda d: d.sort_values('speed'))
    _matched(out)
    assert all(window.intersects(x.dt) for x in out)


def test_frame_calls_without_polars_or_geopandas(monkeypatch, fcol, strict):
    for name in ('polars', 'geopandas'):
        monkeypatch.setitem(sys.modules, name, None)
    col = _read(_frame())
    _matched(col.pipe(lambda d: d.query('speed > 5').sort_values('speed').assign(x=1)))
    assert len(fcol.pipe(lambda d: d.loc[d['speed'] > 5])) == len(fcol.pipe(lambda d: d.query('speed > 5')))


# ---------------------------------------------------------------- fc[...]


def test_item_access(fcol, strict):
    assert fcol['speed'].tolist() == _frame()['speed'].tolist()
    assert fcol['t'].tolist() == _frame()['t'].tolist()
    assert isinstance(fcol[0], GeoPoint)
    assert len(fcol[2:5]) == 3
    out = fcol.pipe(lambda d: d[d['speed'] > 20])
    _matched(out)
    assert len(out) == int((fcol['speed'] > 20).sum())


def test_a_list_of_columns_with_row_keeps_the_rows(fcol, strict):
    out = fcol.pipe(lambda d: d[['__row', 'id', 'speed']])
    assert type(out) is FeatureCollection
    assert lent_names(out) == ['id', 'speed', 'lon', 'lat', 't']
    assert {k: out[3].properties[k] for k in ('id', 'speed')} == {'id': 3, 'speed': _frame()['speed'].iloc[3]}
    assert 'name' not in out[3].properties
    _matched(out)


def test_a_list_of_columns_without_row_is_a_plain_frame(fcol):
    for call in (lambda d: d[['id', 'speed']], lambda d: d.loc[:, ['id', 'speed']]):
        with pytest.warns(NotACollectionWarning):
            out = fcol.pipe(call)
        pd.testing.assert_frame_equal(out, _frame()[['id', 'speed']])


def test_track_item_access(strict):
    track = _read(_frame(), Track)
    assert isinstance(track['speed'], pd.Series)
    assert type(track.pipe(lambda d: d[d['speed'] > 5])) is Track
    assert len(track[T0:T0 + timedelta(hours=3)]) == 3


# ---------------------------------------------------------------- item assignment and indexers


def test_item_assignment_points_to_pipe(fcol):
    """fc['x'] = ... gives no column, on a collection or a Track; a function given to pipe adds it"""
    for col in (fcol, _read(_frame(), Track)):
        for key in ('x', 'speed', 'lon', '__row', ['speed', 'kind']):
            with pytest.raises(TypeError, match='pipe'):
                col[key] = 1.0
        _matched(col)
        assert 'x' not in lent_names(col)
        out = col.pipe(lambda d: d.assign(x=1.0))
        assert type(out) is type(col) and {x.properties['x'] for x in out} == {1.0}


def test_indexers_inside_the_function(fcol, strict):
    _matched(fcol.pipe(lambda d: d.loc[d['speed'] > 20]))
    out = fcol.pipe(lambda d: d.iloc[3:8])
    assert type(out) is FeatureCollection and _ids(out) == [3, 4, 5, 6, 7]
    assert isinstance(fcol.pipe(lambda d: d.loc[d['speed'] > 20, 'speed']), pd.Series)
    assert _ids(fcol.pipe(lambda d: d.iloc[[6, 1, 1]])) == [6, 1, 1]


def test_the_tools_warnings_point_at_the_users_line(fcol, monkeypatch):
    """F7: a warning pandas gives during a call is shown at the line making it"""
    query = pd.DataFrame.query

    def _call(self, *args, **kwargs):
        warnings.warn('query is deprecated', FutureWarning, stacklevel=2)
        return query(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, 'query', _call)
    with pytest.warns(FutureWarning) as caught:
        fcol.pipe(lambda d: d.query('speed > 3'))
    assert {x.filename for x in caught} == {__file__}


# ---------------------------------------------------------------- names that clash


def test_clashing_names_on_a_pandas_held_collection(fcol, strict):
    """The collection's own names are its own, and the frame's are inside pipe"""
    shape = fcol[4]
    assert fcol.count(shape) == 1
    assert fcol.index(shape) == 4
    assert isinstance(fcol.pipe(lambda d: d.count()), pd.Series)
    assert fcol.copy() == fcol and type(fcol.copy()) is FeatureCollection
    fcol.remove(shape)
    assert len(fcol) == N - 1
    assert fcol.pop() == _read(_frame())[-1] and len(fcol) == N - 2


def test_clashing_names_without_a_frame(strict):
    col = FeatureCollection([GeoPoint(Coordinate(1.0, 2.0)), GeoPoint(Coordinate(3.0, 4.0))])
    with pytest.raises(TypeError):
        col['x'] = 1
    with pytest.raises(TypeError):
        col.pop('x')
    with pytest.raises(TypeError, match='positional arguments'):
        col.insert(0, 'x', 1)
    col.insert(0, GeoPoint(Coordinate(5.0, 6.0)))
    assert len(col) == 3 and col.pop(0).coordinate.longitude == 5.0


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


# ---------------------------------------------------------------- __getattr__ itself


def test_copy_and_pickle(fcol, strict):
    for other in (pickle.loads(pickle.dumps(fcol)), copy.copy(fcol), copy.deepcopy(fcol), fcol.copy()):
        _matched(other.pipe(lambda d: d.query('speed > 10').sort_values('speed')))


def test_no_name_is_handed_on(fcol):
    for name in ('_private', 'speed', 'sort_values', 'loc', '__geo_interface__', '__array__', '__dataframe__'):
        assert not hasattr(fcol, name)

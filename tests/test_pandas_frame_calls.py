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
    lons, before = out._shapes._source.geometries[0], col._shapes._source.geometries[0]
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


# ---------------------------------------------------------------- the lent columns


def test_lent_columns_are_the_sources_names(fcol, strict):
    assert fcol.columns.tolist() == ['id', 'name', 'speed', 'kind', 'track', 'lon', 'lat', 't']
    assert fcol.dtypes['t'] == 'datetime64[us, UTC]'
    assert fcol.shape == (N, 8)
    _no_row(fcol.head(3))
    assert fcol['lon'].tolist() == _frame()['lon'].tolist()


def test_lent_coordinates_copy_nothing_and_cannot_be_written(fcol):
    calls = fcol._shapes._source.properties.frame_calls
    lons = fcol._shapes._source.geometries[0]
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
    assert calls.unchanged(lent.assign(x=1), lent, row)
    for result in (
        lent.drop(columns=row),
        lent.assign(**{row: lent[row].astype('float64')}),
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


@pytest.mark.parametrize('call', [
    lambda x: x.astype({'__row': float}),
    lambda x: x.set_index('__row'),
    lambda x: x.drop(columns=['__row']),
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
    with pytest.warns(RowsRefusedWarning, match='rows that have no point or time, so it was not applied'):
        fcol.where(fcol['speed'] > 5, inplace=True)
    with pytest.warns(NotACollectionWarning, match="'__row' column is gone or was changed"):
        fcol.drop(columns=['__row'], inplace=True)
    with pytest.warns(RowsRefusedWarning):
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
    calls = _PandasFrameCalls(_PandasRows(_frame()))
    frame = pd.DataFrame({'__row': [0, 1, 2]})
    assert calls.positions(frame, '__row')[0] == 'ok'
    assert calls.positions(frame, 'other') == ('changed', None)
    assert calls.positions(frame.astype('Int64').shift(1), '__row') == ('nulls', None)
    assert calls.positions(frame.astype(float), '__row') == ('changed', None)
    assert calls.positions(frame.astype(float).shift(1), '__row') == ('nulls', None)
    assert calls.positions(frame.astype(str), '__row') == ('changed', None)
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

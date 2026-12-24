"""
pipe on a collection holding a pandas DataFrame: the user's function is given
the held frame with each point's columns and its times, in pandas' own syntax,
and the frame it gives back is read as a collection. Neither the caller's
frame, nor the collection's, nor the stored points are changed by what the
function does.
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
from geostructures import _pandas_io
from geostructures._pandas_io import _PandasFrameCalls, _warn_old
from geostructures.time import TimeInterval
from geostructures.utils.logging import _WARNINGS
from tests.functions import handed_names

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
    """out holds col's very points: the function left the columns they are in alone"""
    assert out._shapes._source.geometries is col._shapes._source.geometries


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


# ---------------------------------------------------------------- the columns handed


def test_handed_columns_are_the_sources_names(fcol, strict):
    assert handed_names(fcol) == ['id', 'name', 'speed', 'kind', 'track', 't', 'lon', 'lat']
    assert fcol['t'].dtype == 'datetime64[us, UTC]'
    assert fcol['lon'].tolist() == _frame()['lon'].tolist()


def test_handed_coordinates_copy_nothing_and_cannot_be_written(fcol, mode):
    lons = fcol._shapes._source.geometries.longitudes
    with warnings.catch_warnings():
        # The copy-on-write option the pandas 2 path sets, under pandas 3
        warnings.simplefilter('ignore', DeprecationWarning)
        _same_points(fcol.pipe(lambda d: d.assign(x=1)), fcol)

    rows = fcol._shapes._source.properties
    first = rows.kept(pd, lons, rows.frame.index)
    assert rows.kept(pd, lons, rows.frame.index) is first
    assert np.shares_memory(first.to_numpy(), lons)
    with pytest.raises(ValueError, match='read-only'):
        first.to_numpy()[0] = 1.0
    assert isinstance(rows.frame_calls, _PandasFrameCalls)


def test_handed_times():
    frame = _frame()
    frame['t'] = frame['t'].dt.tz_convert('Europe/Paris')
    col = _read(frame)
    assert str(col['t'].dtype) == 'datetime64[us, Europe/Paris]'
    assert col['t'].tolist() == frame['t'].tolist()

    two = _frame().assign(end=lambda x: x['t'] + timedelta(minutes=5))
    col = two.pipe(FeatureCollection.from_pandas, lon_field='lon', lat_field='lat',
                   time_start_field='t', time_end_field='end')
    assert col['end'].tolist() == two['end'].tolist()


def test_times_without_a_zone_are_handed_without_one(strict):
    """A naive source is handed naive, so a naive comparison works as on the bare frame"""
    frame = _frame()
    frame['t'] = frame['t'].dt.tz_localize(None)
    col = _read(frame)
    assert str(col['t'].dtype) == 'datetime64[us]'
    assert col['t'].tolist() == frame['t'].tolist()
    out = col.pipe(lambda d: d[d['t'] > pd.Timestamp('2024-01-01 10:00')])
    assert _ids(out) == frame[frame['t'] > pd.Timestamp('2024-01-01 10:00')]['id'].tolist()
    assert out[0].dt.start == T0 + timedelta(hours=11)
    assert str(_read(_frame())['t'].dtype) == 'datetime64[us, UTC]'


def test_rows_without_a_time_are_handed_as_missing(strict):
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
    assert handed_names(out) == ['lon', 'lat']
    assert out[0].properties == {}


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


def test_a_left_join_repeats_points(fcol, strict):
    other = pd.DataFrame({'track': [0, 0, 1], 'tag': ['a', 'b', 'c']})
    out = fcol.pipe(lambda d: d.merge(other, on='track', how='left'))
    _matched(out)
    assert len(out) == N + N // 4


def test_rows_with_no_point_raise(fcol):
    for call in (
        lambda d: d.merge(pd.DataFrame({'id': [999]}), how='outer'),
        lambda d: d.shift(1),
    ):
        with pytest.raises(ValueError, match="row [0-9]+ has no 'lon', and every row needs a point"):
            fcol.pipe(call)
    _matched(fcol)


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
def test_value_calls_on_the_data_columns(call, mode):
    """
    Calls that change a frame's values, on the data columns: the data is
    what the bare frame gives, and every row keeps its point
    """
    bare = call(_numbers()[['speed', 'k']].copy())
    col = FeatureCollection.from_pandas(_numbers(), lon_field='lon', lat_field='lat')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # pandas 3's own, for inplace=True
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        out = col.pipe(lambda d: call(d[['speed', 'k']].copy()).join(d[['lon', 'lat']]))
    assert type(out) is FeatureCollection
    assert _lons(out) == (bare.index // 10).astype(float).tolist()
    pd.testing.assert_frame_equal(out._shapes._source.properties.frame, bare)
    assert _lons(col) == np.arange(10.0).tolist()


def test_the_tools_own_errors_come_through(fcol):
    with pytest.raises(AttributeError, match="'DataFrame' object has no attribute 'with_columns'"):
        fcol.pipe(lambda d: d.with_columns())
    with pytest.raises(KeyError):
        fcol.pipe(lambda d: d.sort_values('nope'))
    with pytest.raises(KeyError):
        _ = fcol['nope']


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
    assert _ids(col) == list(range(N)) and 'new' not in handed_names(col)


def test_a_renamed_point_column_raises(fcol, strict):
    """Its name is how it is known: a data column takes any new one, and the index any labels"""
    for call in (
        lambda d: d.set_axis([f'c{i}' for i in range(len(d.columns))], axis=1),
        lambda d: d.add_suffix('_x'),
        lambda d: d.rename(columns={'lon': 'x'}),
    ):
        with pytest.raises(ValueError, match="returned a frame without 'lon'.*must keep the columns"):
            fcol.pipe(call)
    out = fcol.pipe(lambda d: d.rename(columns={'speed': 'SPEED'}).set_axis(list(range(N))))
    assert handed_names(out) == ['id', 'name', 'SPEED', 'kind', 'track', 't', 'lon', 'lat']


def test_a_point_or_time_in_the_index(fcol, strict):
    """groupby and set_index put the columns they are given in the index: the error says how to get them back"""
    for call, name in (
        (lambda d: d.groupby(['lon', 'lat']).first(), 'lon'),
        (lambda d: d.set_index('t'), 't'),
    ):
        with pytest.raises(ValueError, match=rf"without '{name}'.*is in the index: add reset_index\(\)"):
            fcol.pipe(call)
        assert fcol.pipe(lambda d, call=call: call(d).reset_index()) == fcol


def test_a_summary_joined_back_in_one_pipe(fcol, strict):
    """A result by group, put beside the rows inside the function"""
    out = fcol.pipe(lambda d: d.assign(top=d.groupby('track')['speed'].transform('max')))
    assert [x.properties['top'] for x in out] == _frame().groupby('track')['speed'].transform('max').tolist()
    _matched(out)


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
    d.insert(0, 'extra', 7)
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


def test_a_function_writing_to_a_handed_column(mode):
    """The write is the function's result; the collection keeps its own points"""
    col = _read(_frame().reset_index(drop=True))
    out = col.pipe(_in_place(lambda d: d.loc.__setitem__((d['id'] > 5, 'lon'), 99.0)))
    assert _lons(out) == _frame()['lon'].tolist()[:6] + [99.0] * (N - 6)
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


def test_a_list_of_columns(fcol, strict):
    out = fcol.pipe(lambda d: d[['id', 'speed', 'lon', 'lat', 't']])
    assert type(out) is FeatureCollection
    assert handed_names(out) == ['id', 'speed', 't', 'lon', 'lat']
    assert {k: out[3].properties[k] for k in ('id', 'speed')} == {'id': 3, 'speed': _frame()['speed'].iloc[3]}
    assert 'name' not in out[3].properties
    _matched(out)


def test_track_item_access(strict):
    track = _read(_frame(), Track)
    assert isinstance(track['speed'], pd.Series)
    assert type(track.pipe(lambda d: d[d['speed'] > 5])) is Track
    assert len(track[T0:T0 + timedelta(hours=3)]) == 3


# ---------------------------------------------------------------- item assignment and indexers


def test_item_assignment_points_to_pipe(fcol):
    """fc['x'] = ... gives no column, on a collection or a Track; a function given to pipe adds it"""
    for col in (fcol, _read(_frame(), Track)):
        for key in ('x', 'speed', 'lon', ['speed', 'kind']):
            with pytest.raises(TypeError, match='pipe'):
                col[key] = 1.0
        _matched(col)
        assert 'x' not in handed_names(col)
        out = col.pipe(lambda d: d.assign(x=1.0))
        assert type(out) is type(col) and {x.properties['x'] for x in out} == {1.0}


def test_indexers_inside_the_function(fcol, strict):
    _matched(fcol.pipe(lambda d: d.loc[d['speed'] > 20]))
    out = fcol.pipe(lambda d: d.iloc[3:8])
    assert type(out) is FeatureCollection and _ids(out) == [3, 4, 5, 6, 7]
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


# ---------------------------------------------------------------- __getattr__ itself


def test_copy_and_pickle(fcol, strict):
    for other in (pickle.loads(pickle.dumps(fcol)), copy.copy(fcol), copy.deepcopy(fcol), fcol.copy()):
        _matched(other.pipe(lambda d: d.query('speed > 10').sort_values('speed')))


def test_no_name_is_handed_on(fcol):
    for name in ('_private', 'speed', 'sort_values', 'loc', '__geo_interface__', '__array__', '__dataframe__'):
        assert not hasattr(fcol, name)

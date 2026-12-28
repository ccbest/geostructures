"""The strict checks on pipe: a changed point or time, and a missing return, raise"""

from datetime import datetime, timedelta, timezone
import pickle

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoPoint, Track
from geostructures.errors import NotACollectionWarning, RowsRefusedWarning, TrackOrderWarning

pl = pytest.importorskip('polars')
pd = pytest.importorskip('pandas')

_T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
_FIELDS = {'lon_field': 'lon', 'lat_field': 'lat', 'time_start_field': 't', 'time_end_field': 't'}
_N = 6


def _data():
    return {
        'id': list(range(_N)),
        'speed': [3.0, 1.0, 5.0, 2.0, 6.0, 4.0],
        'lon': [10.25 + i for i in range(_N)],
        'lat': [50.25 + i for i in range(_N)],
        't': [_T0 + timedelta(minutes=17 * i) for i in range(_N)],
    }


def _polars(cls=FeatureCollection, lazy=False, **changes):
    frame = pl.DataFrame({**_data(), **changes})
    return cls.from_polars(frame.lazy() if lazy else frame, **_FIELDS)


def _pandas(cls=FeatureCollection, **changes):
    return cls.from_pandas(pd.DataFrame({**_data(), **changes}), **_FIELDS)


def _matched(fc, ids=None):
    """Every row has the point and time it started with"""
    found = [x.properties['id'] for x in fc]
    assert found == (list(range(_N)) if ids is None else ids)
    for shape, i in zip(fc, found):
        assert shape.centroid == Coordinate(10.25 + i, 50.25 + i)
        assert shape.dt.start == _T0 + timedelta(minutes=17 * i)


@pytest.fixture(params=['eager', 'lazy'])
def polars_fc(request):
    return _polars(lazy=request.param == 'lazy')


_LON = pl.col('lon')
_T = pl.col('t')

# What a function did, and the lent columns the error names
_POLARS_CHANGES = {
    'lon moved': (lambda d: d.with_columns(_LON + 1), "'lon'"),
    'one lon moved': (lambda d: d.with_columns(pl.when(pl.col('id') == 3).then(0.0).otherwise(_LON).alias('lon')), "'lon'"),
    'lon and lat rounded': (lambda d: d.with_columns(pl.col('lon', 'lat').round(0)), "'lon', 'lat'"),
    'lon missing': (lambda d: d.with_columns(pl.when(pl.col('id') > 0).then(_LON).alias('lon')), "'lon'"),
    'lon as text': (lambda d: d.with_columns(_LON.cast(pl.String)), "'lon'"),
    't binned': (lambda d: d.with_columns(_T.dt.truncate('1h')), "'t'"),
    't as a day': (lambda d: d.with_columns(_T.dt.date()), "'t'"),
    't as text': (lambda d: d.with_columns(_T.dt.to_string('%Y')), "'t'"),
    't missing': (lambda d: d.with_columns(pl.when(pl.col('id') > 0).then(_T).alias('t')), "'t'"),
    'filtered, then moved': (lambda d: d.filter(pl.col('id') > 2).sort('speed').with_columns(_LON * 2), "'lon'"),
    'shifted': (lambda d: d.with_columns(_LON.shift(1, fill_value=0.0)), "'lon'"),
    'lon and lat swapped': (lambda d: d.rename({'lon': 'lat', 'lat': 'lon'}), "'lon', 'lat'"),
    'renamed, then moved': (lambda d: d.rename({'lon': 'x'}).with_columns(pl.col('x') + 1), "'lon'"),
    'a data column in its place': (lambda d: d.drop('lon').rename({'speed': 'lon'}), "'lon'"),
}


@pytest.mark.parametrize('name', list(_POLARS_CHANGES))
def test_a_changed_point_or_time_raises_on_polars(polars_fc, name):
    change, names = _POLARS_CHANGES[name]
    with pytest.raises(ValueError, match=f'The function given to pipe changed {names}, which'):
        len(polars_fc.pipe(change))
    _matched(polars_fc)


def _in_place(change):
    def _function(d):
        change(d)
        return d
    return _function


_PANDAS_CHANGES = {
    'lon moved': (lambda d: d.assign(lon=d['lon'] + 1), "'lon'"),
    'every number rounded': (lambda d: d.round(0), "'lon', 'lat'"),
    'lon as text': (lambda d: d.assign(lon=d['lon'].astype(str)), "'lon'"),
    'lon missing': (lambda d: d.assign(lon=d['lon'].where(d['id'] > 0)), "'lon'"),
    't binned': (lambda d: d.assign(t=d['t'].dt.floor('h')), "'t'"),
    't as text': (lambda d: d.assign(t=d['t'].dt.strftime('%Y-%m-%d %H:%M')), "'t'"),
    't missing': (lambda d: d.assign(t=d['t'].where(d['id'] > 0)), "'t'"),
    'filtered, then moved': (lambda d: d[d['id'] > 2].sort_values('speed').assign(lat=0.0), "'lat'"),
    'lon and lat swapped': (lambda d: d.rename(columns={'lon': 'lat', 'lat': 'lon'}), "'lon', 'lat'"),
    'renamed, then moved': (lambda d: d.rename(columns={'lon': 'x'}).assign(x=0.0), "'lon'"),
    'two columns of the name': (lambda d: pd.concat([d, d[['lon']]], axis=1), "'lon'"),
    'lon assigned': (_in_place(lambda d: d.__setitem__('lon', 0.0)), "'lon'"),
    'lon written': (_in_place(lambda d: d.loc.__setitem__((0, 'lon'), 0.0)), "'lon'"),
    't written': (_in_place(lambda d: d.loc.__setitem__((0, 't'), d['t'].iloc[1])), "'t'"),
}


@pytest.mark.parametrize('name', list(_PANDAS_CHANGES))
def test_a_changed_point_or_time_raises_on_pandas(name):
    change, names = _PANDAS_CHANGES[name]
    fc = _pandas()
    with pytest.raises(ValueError, match=f'The function given to pipe changed {names}, which'):
        fc.pipe(change)
    _matched(fc)


@pytest.mark.parametrize('change, ids', [
    (lambda d: d, None),
    (lambda d: d.filter(pl.col('lon') > 12).sort('speed', descending=True), [4, 2, 5, 3]),
    (lambda d: d.with_columns(hour=_T.dt.truncate('1h'), x=_LON + 1), None),
    (lambda d: d.drop('lon', 't'), None),
    (lambda d: d.rename({'lon': 'x'}), None),
    (lambda d: d.rename({'lon': 'x', 'speed': 'v'}), None),
    (lambda d: d.select(pl.all().name.suffix('_x')).rename({'id_x': 'id'}), None),
    (lambda d: d.select('id', 'speed', 'lat', 'lon', 't', '__row'), None),
    (lambda d: d.with_columns(_T.dt.convert_time_zone('Asia/Tokyo')), None),
    (lambda d: d.with_columns(_T.dt.replace_time_zone(None)), None),
    (lambda d: d.with_columns(_T.dt.cast_time_unit('ns')), None),
    (lambda d: d.join(d.select('id', 'lon'), on='id', how='left', maintain_order='left'), None),
    (lambda d: d.filter(pl.col('id') > 99), []),
])
def test_what_leaves_points_and_times_alone_is_a_collection_on_polars(polars_fc, change, ids):
    out = polars_fc.pipe(change)
    assert type(out) is FeatureCollection
    _matched(out, ids)


@pytest.mark.parametrize('change, ids', [
    (lambda d: d, None),
    (lambda d: d.query('lon > 12').sort_values('speed', ascending=False), [4, 2, 5, 3]),
    (lambda d: d.assign(hour=d['t'].dt.floor('h'), x=d['lon'] + 1), None),
    (lambda d: d.drop(columns=['lon', 't']), None),
    (lambda d: d.rename(columns={'lon': 'x'}), None),
    (lambda d: d.assign(t=d['t'].dt.tz_convert('Asia/Tokyo')), None),
    (lambda d: d.assign(t=d['t'].dt.as_unit('ns')), None),
    (lambda d: d.assign(lon=d['lon'].astype(object), t=d['t'].astype(object)), None),
    (lambda d: d.convert_dtypes(), None),
    (lambda d: pd.concat([d, d.iloc[:1]]), [0, 1, 2, 3, 4, 5, 0]),
    (_in_place(lambda d: d.sort_values('speed', inplace=True)), [1, 3, 0, 5, 2, 4]),
    (_in_place(lambda d: d.drop(index=0, inplace=True)), [1, 2, 3, 4, 5]),
])
def test_what_leaves_points_and_times_alone_is_a_collection_on_pandas(change, ids):
    out = _pandas().pipe(change)
    assert type(out) is FeatureCollection
    _matched(out, ids)


@pytest.mark.skipif(pd.__version__ >= '3', reason='pandas 3 always copies on write')
@pytest.mark.parametrize('copy_on_write', [False, True])
def test_a_function_changing_its_frame_in_place_leaves_the_callers_alone(copy_on_write):
    naive = [x.replace(tzinfo=None) for x in _data()['t']]
    with pd.option_context('mode.copy_on_write', copy_on_write):
        frame = pd.DataFrame({**_data(), 't': naive})
        frame['t'] = frame['t'].astype('datetime64[us]')
        before = frame.copy()
        fc = FeatureCollection.from_pandas(frame, **_FIELDS)
        out = fc.pipe(_in_place(lambda d: d.loc.__setitem__((0, 'speed'), 99.0)))
        assert out['speed'].iloc[0] == 99.0
        with pytest.raises(ValueError, match="changed 't'"):
            fc.pipe(_in_place(lambda d: d.loc.__setitem__((0, 't'), datetime(2030, 1, 1))))
        _matched(fc.pipe(_in_place(lambda d: d.sort_values('speed', inplace=True))), [1, 3, 0, 5, 2, 4])
        _matched(fc)
        pd.testing.assert_frame_equal(frame, before)


def test_no_return_raises(polars_fc):
    for fc in (polars_fc, _pandas()):
        with pytest.raises(TypeError, match='returned None.*missing its return statement'):
            fc.pipe(lambda d: None)
        _matched(fc)


_OTHER_KINDS = {
    'lazy to eager': (True, lambda d: d.collect(), 'returned a Polars DataFrame.*given a Polars LazyFrame.*collect'),
    'lazy to eager, lon moved': (True, lambda d: d.with_columns(_LON + 10).collect(), 'returned a Polars DataFrame'),
    'lazy to eager, without the rows': (True, lambda d: d.drop('__row').collect(), "leave out '__gs_lon', '__gs_lat'"),
    'eager to lazy': (False, lambda d: d.lazy(), r'returned a Polars LazyFrame.*given a Polars DataFrame.*lazy\(\)'),
    'eager to lazy, t moved': (False, lambda d: d.lazy().with_columns(_T.dt.truncate('1h')), 'a Polars LazyFrame'),
    'Polars to pandas': (
        False, lambda d: pd.DataFrame(d.to_dict(as_series=False)), 'returned a pandas DataFrame.*Return the kind',
    ),
}


@pytest.mark.parametrize('name', list(_OTHER_KINDS))
def test_another_kind_of_frame_raises(name):
    lazy, change, message = _OTHER_KINDS[name]
    fc = _polars(lazy=lazy)
    with pytest.raises(TypeError, match=message):
        fc.pipe(change)
    _matched(fc)


def test_pandas_to_polars_raises():
    with pytest.raises(TypeError, match='returned a Polars DataFrame.*given a pandas DataFrame'):
        _pandas().pipe(lambda d: pl.DataFrame(d.assign(__row=0).to_dict('list')))


def test_the_kind_is_changed_on_the_collection_instead():
    def _fast(d):
        return d.filter(pl.col('speed') > 2)

    for out in (_polars(lazy=True).pipe(_fast).collect(), _polars(lazy=True).collect().pipe(_fast),
                _polars().lazy().pipe(_fast), _polars().pipe(_fast).lazy()):
        _matched(out, [0, 2, 4, 5])


def test_a_summary_of_another_kind_is_the_functions_own():
    out = _polars(lazy=True).pipe(lambda d: d.select(pl.col('speed').max()).collect())
    assert isinstance(out, pl.DataFrame) and out.item() == 6.0
    out = _polars().pipe(lambda d: d.lazy().select(pl.col('speed').max()))
    assert isinstance(out, pl.LazyFrame) and out.collect().item() == 6.0


def test_a_lent_column_renamed_beside_a_new_column_is_data(polars_fc):
    """The documented limit: it can no longer be told apart, so it is a data column; the points stay"""
    out = polars_fc.pipe(lambda d: d.rename({'lon': 'x'}).with_columns(pl.col('x') + 1, knots=pl.col('speed') * 1.944))
    _matched(out)
    assert out[0].properties['x'] == 11.25


def test_other_results_are_as_they_were(polars_fc):
    assert _polars().pipe(lambda d: d.height) == _N
    assert polars_fc.pipe(lambda d, k: k, 3) == 3
    assert _pandas().pipe((lambda k, d: len(d) + k, 'd'), 1) == _N + 1
    # A frame that is not the collection's rows keeps what the function did
    with pytest.warns(NotACollectionWarning):
        out = _polars().pipe(lambda d: d.select(_LON + 1))
    assert out['lon'].to_list() == [11.25 + i for i in range(_N)]
    # Rows without a point are refused before anything is compared
    fc = _polars()
    with pytest.warns(RowsRefusedWarning):
        assert fc.pipe(lambda d: pl.concat([d, d.clear(1).with_columns(lon=1.0)])) is fc
    lazy = _polars(lazy=True)
    with pytest.raises(ValueError, match='no point or time'):
        len(lazy.pipe(lambda d: pl.concat([d, d.clear().collect().clear(1).lazy()])))


def test_missing_times(polars_fc):
    times = [None, *_data()['t'][1:]]
    for fc in (_polars(t=times), _polars(lazy=True, t=times)):
        assert [x.dt is None for x in fc.pipe(lambda d: d.sort('id', descending=True))] == [False] * 5 + [True]
        with pytest.raises(ValueError, match="changed 't'"):
            len(fc.pipe(lambda d: d.with_columns(_T.fill_null(_T0))))
    fc = _pandas(t=times)
    assert [x.dt is None for x in fc.pipe(lambda d: d[::-1])] == [False] * 5 + [True]
    with pytest.raises(ValueError, match="changed 't'"):
        fc.pipe(lambda d: d.assign(t=d['t'].fillna(_T0)))


def test_whole_days_as_dates_are_the_same_times():
    days = [_T0 + timedelta(days=i) for i in range(_N)]
    for lazy in (False, True):
        assert len(_polars(lazy=lazy, t=days).pipe(lambda d: d.with_columns(_T.dt.date()))) == _N


@pytest.mark.parametrize('need', [
    len, lambda fc: fc.collect(), lambda fc: fc.to_polars(), lambda fc: fc.to_polars(lazy=True).collect(),
    lambda fc: fc.pipe(lambda d: d.filter(pl.col('speed') > 0)).collect(), lambda fc: fc.pipe(lambda d: d.describe()),
    lambda fc: fc[0],
    lambda fc: fc.pipe(lambda d: d.sort('id'))[0],
])
def test_a_lazy_change_is_found_by_whatever_runs_the_plan(need):
    out = _polars(lazy=True).pipe(lambda d: d.with_columns(_LON + 1))
    with pytest.raises(ValueError, match="changed 'lon'"):
        need(out)


def test_a_lazy_pipe_runs_nothing_and_pickles():
    ran = []

    def _seen(values):
        ran.append(len(values))
        return values

    out = _polars(lazy=True).pipe(
        lambda d: d.with_columns(pl.col('speed').map_batches(_seen, return_dtype=pl.Float64))
    )
    assert not ran
    pytest.importorskip('cloudpickle')
    out = _polars(lazy=True).pipe(lambda d: d.filter(pl.col('speed') > 2))
    _matched(pickle.loads(pickle.dumps(out)), [0, 2, 4, 5])


def test_tracks():
    for track in (_polars(Track), _polars(Track, lazy=True), _pandas(Track)):
        assert type(track.pipe(lambda d: d.head(3))) is Track
    for track in (_polars(Track), _polars(Track, lazy=True)):
        with pytest.warns(TrackOrderWarning):
            assert type(track.pipe(lambda d: d.sort('speed'))) is FeatureCollection
        with pytest.raises(ValueError, match="changed 't'"):
            track.pipe(lambda d: d.with_columns(_T + timedelta(hours=1)))


def test_a_changed_collection_is_compared_with_its_own_points():
    for fc in (_polars(), _pandas()):
        fc[0] = GeoPoint(Coordinate(-5.0, 6.0), dt=fc[0].dt, properties=fc[0].properties)
        out = fc.pipe(lambda d: d.head(2))
        assert out[0].centroid == Coordinate(-5.0, 6.0)


def test_a_source_in_another_crs():
    pytest.importorskip('pyproj')
    data = {**_data(), 'x': [500000.0 + 1000 * i for i in range(_N)], 'y': [5500000.0] * _N}
    del data['lon'], data['lat']
    fields = {**_FIELDS, 'lon_field': 'x', 'lat_field': 'y', 'crs': 'EPSG:32631'}
    frame = pl.DataFrame(data)
    for source in (frame, frame.lazy()):
        fc = FeatureCollection.from_polars(source, **fields)
        out = fc.pipe(lambda d: d.filter(pl.col('id') > 2))
        assert np.allclose([x.centroid.longitude for x in out], [x.centroid.longitude for x in fc][3:])
        with pytest.raises(ValueError, match="changed 'longitude'"):
            len(fc.pipe(lambda d: d.with_columns(pl.col('longitude') + 1)))


# STEP-2.md section 10's list: each step in Polars' syntax and in pandas', and
# the ids of the rows it gives (None for every row in order)
_JOINED = {'speed': [1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 'port': list('abcdefg')}
_STEPS = {
    'a new column': (
        lambda d, _: d.with_columns(knots=pl.col('speed') * 1.944),
        lambda d, _: d.assign(knots=d['speed'] * 1.944),
        None,
    ),
    'a filter': (
        lambda d, _: d.filter((pl.col('speed') > 2) & (_LON > 11)),
        lambda d, _: d.query('speed > 2 and lon > 11'),
        [2, 4, 5],
    ),
    'a sort': (
        lambda d, _: d.sort('speed'),
        lambda d, _: d.sort_values('speed'),
        [1, 3, 0, 5, 2, 4],
    ),
    'a left join that repeats a row': (
        lambda d, other: d.join(other, on='speed', how='left', maintain_order='left_right'),
        lambda d, other: d.merge(other, on='speed', how='left'),
        [0, 1, 1, 2, 3, 4, 5],
    ),
    'a slice': (
        lambda d, _: d.slice(1, 3),
        lambda d, _: d.iloc[1:4],
        [1, 2, 3],
    ),
    'a mask': (
        lambda d, _: d.filter(pl.Series([True, False, True, True, False, True])),
        lambda d, _: d[np.array([True, False, True, True, False, True])],
        [0, 2, 3, 5],
    ),
}
_STEPS['a chain of them all'] = (
    lambda d, other: _STEPS['a mask'][0](_STEPS['a new column'][0](d, other), other)
    .filter(pl.col('speed') > 1.5).sort('speed', descending=True)
    .join(other, on='speed', how='left', maintain_order='left_right').slice(0, 3),
    lambda d, other: _STEPS['a mask'][1](_STEPS['a new column'][1](d, other), other)
    .query('speed > 1.5').sort_values('speed', ascending=False)
    .merge(other, on='speed', how='left').iloc[0:3],
    [2, 5, 0],
)


@pytest.fixture(params=['copy-on-write', 'no copy-on-write'])
def _pandas_mode(request):
    """pandas 3, or pandas 2 with copy-on-write on and off (off is its default)"""
    if pd.__version__ >= '3':
        if request.param == 'no copy-on-write':
            pytest.skip('pandas 3 always copies on write')
        yield
    else:
        with pd.option_context('mode.copy_on_write', request.param == 'copy-on-write'):
            yield


@pytest.mark.parametrize('name', list(_STEPS))
def test_each_step_matches_the_bare_polars_frame(polars_fc, name):
    step, _, ids = _STEPS[name]
    lazy = polars_fc.pipe(lambda d: isinstance(d, pl.LazyFrame))
    other = pl.LazyFrame(_JOINED) if lazy else pl.DataFrame(_JOINED)
    out = polars_fc.pipe(step, other)
    assert type(out) is FeatureCollection
    _matched(out, ids)
    bare = step(pl.DataFrame(_data()), pl.DataFrame(_JOINED))
    held = out.collect() if lazy else out
    for column in bare.columns:
        assert held[column].equals(bare[column])
    _matched(polars_fc)


@pytest.mark.parametrize('name', list(_STEPS))
def test_each_step_matches_the_bare_pandas_frame_and_polars(_pandas_mode, name):
    polars_step, step, ids = _STEPS[name]
    frame = pd.DataFrame(_data())
    before = frame.copy()
    fc = FeatureCollection.from_pandas(frame, **_FIELDS)
    out = fc.pipe(step, pd.DataFrame(_JOINED))
    assert type(out) is FeatureCollection
    _matched(out, ids)
    bare = step(pd.DataFrame(_data()), pd.DataFrame(_JOINED))
    for column in bare.columns:
        assert out[column].tolist() == bare[column].tolist()
        assert out[column].index.equals(bare.index)
    assert _polars().pipe(polars_step, pl.DataFrame(_JOINED)).to_geojson() == out.to_geojson()
    _matched(fc)
    pd.testing.assert_frame_equal(frame, before)

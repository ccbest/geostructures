"""
pipe on a Track holding a frame: it gives a new Track, its rows in order of
their starts whatever order the function gave them, and the original track is
never changed. On a Polars DataFrame,
a Polars LazyFrame and a pandas DataFrame.
"""
# pylint: disable=protected-access
from datetime import datetime, timedelta, timezone
import math
import warnings

import pytest

from geostructures import Coordinate, FeatureCollection, GeoPoint, Track
from geostructures._frame_calls import holds_frame
from geostructures._shapely_io import LazyPoints
from geostructures.time import TimeInterval

pl = pytest.importorskip('polars')
pd = pytest.importorskip('pandas')
from geostructures import _pandas_io  # noqa: E402  pylint: disable=wrong-import-position

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)
N = 12
TOOLS = ('polars', 'lazy', 'pandas')


def _columns(n=N, hours=None):
    """
    n points in time order (hours after T0, one each by default), each row
    distinguishable by its id; speed is not in time order
    """
    hours = list(range(n)) if hours is None else hours
    ids = list(range(n))
    return {
        'id': ids,
        'lon': [i * 1.5 - 30.0 for i in ids],
        'lat': [i * 0.5 - 10.0 for i in ids],
        't': [T0 + timedelta(hours=h) for h in hours],
        'name': [f'p{i % 5}' for i in ids],
        'speed': [float((i * 7) % n) for i in ids],
    }


def _source(tool, columns=None):
    columns = _columns() if columns is None else columns
    if tool == 'pandas':
        frame = pd.DataFrame(columns)
        frame['t'] = frame['t'].astype('datetime64[us, UTC]')
        return frame
    frame = pl.DataFrame(columns, schema_overrides={'t': pl.Datetime('us', 'UTC')})
    return frame.lazy() if tool == 'lazy' else frame


def _read(tool, cls=Track, columns=None):
    frame = _source(tool, columns)
    reader = cls.from_pandas if tool == 'pandas' else cls.from_polars
    return reader(frame, lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t')


def _ids(col):
    return [x.properties['id'] for x in col]


def _matched(col, columns=None, data=True):
    """
    Every shape's point and time are those of its source row (found by its
    id), and its data too unless a call changed it
    """
    columns = _columns() if columns is None else columns
    for shape in col:
        i = columns['id'].index(shape.properties['id'])
        assert (shape.coordinate.longitude, shape.coordinate.latitude) == (columns['lon'][i], columns['lat'][i])
        assert shape.dt == TimeInterval(columns['t'][i], columns['t'][i])
        for key in ('name', 'speed') if data else ():
            value = shape.properties.get(key)
            if value is not None and not (isinstance(value, float) and math.isnan(value)):
                assert value == columns[key][i]


def _unchanged(track, columns=None):
    """track is the Track it was read as: every row, in order, matched, holding only its data"""
    columns = _columns() if columns is None else columns
    assert type(track) is Track
    assert _ids(track) == columns['id']
    _matched(track, columns)
    frame = track._shapes._source.properties.frame
    names = frame.collect_schema().names() if isinstance(frame, pl.LazyFrame) else list(frame.columns)
    assert names == ['id', 'name', 'speed']


def _held(col):
    """col holds its rows in a frame, which pipe hands on"""
    assert isinstance(col._shapes, LazyPoints)
    assert holds_frame(col)


@pytest.fixture(params=TOOLS)
def tool(request):
    return request.param


@pytest.fixture
def strict():
    """Any warning is an error"""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        yield


@pytest.fixture(params=['pandas 3', 'no copy-on-write'])
def mode(request, monkeypatch):
    """pandas 3 (or 2 with copy-on-write), and pandas 2 without it, forced as test_pandas_io does"""
    if request.param == 'no copy-on-write':
        monkeypatch.setattr(_pandas_io, '_copy_on_write', lambda pd: False)
    return request.param


def _joined(tool):
    """A small table to join on id: id 3 twice, so a left join repeats a row"""
    table = {'id': [3, 3, 5], 'port': ['a', 'b', 'c']}
    if tool == 'pandas':
        return pd.DataFrame(table)
    frame = pl.DataFrame(table)
    return frame.lazy() if tool == 'lazy' else frame


def _piped(function):
    """A call that gives a collection's frame to function"""
    return lambda t: t.pipe(function)


# Each kind of call, in each tool's own syntax
POLARS = {
    'a new column': _piped(lambda d: d.with_columns(x=pl.lit(1))),
    'a filter': _piped(lambda d: d.filter(pl.col('speed') > 3)),
    'a sort on time': _piped(lambda d: d.sort('t')),
    'a sort on another column': _piped(lambda d: d.sort('speed')),
    'a sort on time, descending': _piped(lambda d: d.sort('t', descending=True)),
    'reversed': _piped(lambda d: d.reverse()),
    'head': _piped(lambda d: d.head(4)),
    'tail': _piped(lambda d: d.tail(4)),
    'a slice': _piped(lambda d: d.slice(2, 5)),
    'unique rows': _piped(lambda d: d.unique(subset='name', keep='first', maintain_order=True)),
    'a select': _piped(lambda d: d.select('id', 'speed', 'lon', 'lat', 't')),
    'a left join that repeats a row': _piped(lambda d: d.join(_joined('polars'), on='id', how='left')),
    'a join in the other side\'s order': _piped(
        lambda d: d.join(_joined('polars').reverse(), on='id', how='inner', maintain_order='right')
    ),
    'a mask': _piped(lambda d: d.filter(d['speed'] > 3)),
    'a list of positions in order': _piped(lambda d: d[[1, 4, 6]]),
    'a list of positions out of order': _piped(lambda d: d[[6, 1, 4]]),
    'shuffled': _piped(lambda d: d.sample(fraction=1.0, shuffle=True, seed=3)),
    'a chain in order': _piped(lambda d: d.filter(pl.col('speed') > 1).with_columns(x=pl.lit(1)).sort('t')),
    'a chain ending out of order': _piped(lambda d: d.filter(pl.col('speed') > 1).sort('speed').head(5)),
}

LAZY = {
    'a new column': POLARS['a new column'],
    'a filter': POLARS['a filter'],
    'a sort on time': POLARS['a sort on time'],
    'a sort on another column': POLARS['a sort on another column'],
    'a sort on time, descending': POLARS['a sort on time, descending'],
    'reversed': POLARS['reversed'],
    'head': POLARS['head'],
    'tail': POLARS['tail'],
    'a slice': POLARS['a slice'],
    'unique rows': POLARS['unique rows'],
    'a select': POLARS['a select'],
    'a left join that repeats a row': _piped(lambda d: d.join(_joined('lazy'), on='id', how='left')),
    'a join in the other side\'s order': _piped(
        lambda d: d.join(_joined('lazy').reverse(), on='id', how='inner', maintain_order='right')
    ),
    'collect': lambda t: t.collect(),
    'lazy': lambda t: t.lazy(),
    'a chain in order': POLARS['a chain in order'],
    'a chain ending out of order': POLARS['a chain ending out of order'],
    'a chain collected': lambda t: t.pipe(lambda d: d.filter(pl.col('speed') > 1).sort('speed')).collect(),
}

PANDAS = {
    'a new column': _piped(lambda d: d.assign(x=1)),
    'a query': _piped(lambda d: d.query('speed > 3')),
    'a sort on time': _piped(lambda d: d.sort_values('t')),
    'a sort on another column': _piped(lambda d: d.sort_values('speed')),
    'a sort on time, descending': _piped(lambda d: d.sort_values('t', ascending=False)),
    'a sort on the index, descending': _piped(lambda d: d.sort_index(ascending=False)),
    'head': _piped(lambda d: d.head(4)),
    'tail': _piped(lambda d: d.tail(4)),
    'unique rows': _piped(lambda d: d.drop_duplicates(subset='name')),
    'a list of columns': _piped(lambda d: d[['id', 'speed', 'lon', 'lat', 't']]),
    'a left merge that repeats a row': _piped(lambda d: d.merge(_joined('pandas'), on='id', how='left')),
    'a mask': _piped(lambda d: d[d['speed'] > 3]),
    'a slice': _piped(lambda d: d.iloc[2:7]),
    'loc with a mask': _piped(lambda d: d.loc[d['speed'] > 3]),
    'iloc reversed': _piped(lambda d: d.iloc[::-1]),
    'iloc out of order': _piped(lambda d: d.iloc[[6, 1, 4]]),
    'shuffled': _piped(lambda d: d.sample(frac=1.0, random_state=3)),
    'a chain in order': _piped(lambda d: d.query('speed > 1').assign(x=1).sort_values('t')),
    'a chain ending out of order': _piped(lambda d: d.query('speed > 1').sort_values('speed').head(5)),
}

CALLS = {'polars': POLARS, 'lazy': LAZY, 'pandas': PANDAS}
CASES = [(tool, name) for tool, calls in CALLS.items() for name in calls]


# ---------------------------------------------------------------- what the function gives back


@pytest.mark.parametrize('tool, name', CASES)
def test_each_kind_of_call(tool, name, strict):
    """A Track, of the rows a FeatureCollection would have, in order of their starts"""
    call = CALLS[tool][name]
    track, fc = _read(tool), _read(tool, FeatureCollection)
    out, rows = call(track), call(fc)
    assert type(out) is Track and type(rows) is FeatureCollection
    # A row's id is its place in time order
    assert _ids(out) == sorted(_ids(rows)) and _ids(out)
    _held(out)
    _matched(out)
    _unchanged(track)


def test_a_sort_has_no_effect_on_a_tracks_order(tool, strict):
    """A sort inside the function orders a FeatureCollection, and a Track stays in order of its starts"""
    def _by_speed(d):
        return d.sort_values('speed') if tool == 'pandas' else d.sort('speed')

    track = _read(tool)
    out = track.pipe(_by_speed)
    assert type(out) is Track and out == track and _ids(out) == list(range(N))
    if tool == 'lazy':
        # In the plan the next pipe is handed too, and the lazy output
        assert track.pipe(_by_speed).to_polars(lazy=True).collect()['id'].to_list() == list(range(N))
        assert track.pipe(_by_speed).pipe(lambda d: d.head(3)).collect() == track.collect()[:T0 + timedelta(hours=3)]
    fc = _read(tool, FeatureCollection)
    assert _ids(fc.pipe(_by_speed)) == sorted(range(N), key=lambda i: (i * 7) % N) != _ids(fc)


def test_changed_times_put_a_track_in_their_order(tool, strict):
    times = _columns()['t'][::-1]
    if tool == 'pandas':
        out = _read(tool).pipe(lambda d: d.assign(t=d['t'].iloc[::-1].reset_index(drop=True)))
    else:
        out = _read(tool).pipe(lambda d: d.with_columns(pl.col('t').reverse()))
    assert type(out) is Track and _ids(out) == list(range(N))[::-1]
    assert [x.dt.start for x in out] == times[::-1]


def test_rows_sharing_a_start_keep_the_order_given(tool, strict):
    # Pairs of rows share a start, and speed reorders each pair
    columns = _columns(hours=[i // 2 for i in range(N)])
    columns['speed'] = [float(i if i % 2 else N - i) for i in range(N)]
    track = _read(tool, columns=columns)

    out = track.pipe(lambda d: d.sort_values('speed') if tool == 'pandas' else d.sort('speed'))
    assert type(out) is Track
    assert _ids(out)[:4] == [1, 0, 3, 2]
    _matched(out, columns)
    _unchanged(track, columns)


def test_one_row_and_none_keep_a_track(tool, strict):
    track = _read(tool)
    if tool == 'pandas':
        one, none = track.pipe(lambda d: d.query('id == 5')), track.pipe(lambda d: d.query('id < 0'))
    else:
        one, none = track.pipe(lambda d: d.filter(pl.col('id') == 5)), track.pipe(lambda d: d.filter(pl.col('id') < 0))
    assert type(one) is Track and _ids(one) == [5]
    assert type(none) is Track and len(none) == 0
    _unchanged(track)


def test_a_row_without_a_time_raises(tool):
    track = _read(tool)
    if tool == 'pandas':
        def _gap(d):
            return d.assign(t=d['t'].where(d['id'] != 4))
    else:
        def _gap(d):
            return d.with_columns(pl.when(pl.col('id') != 4).then(pl.col('t')))
    message = "cannot be read as points: row [0-9]+ has no 't', and every row of a Track needs a time"
    with pytest.raises(ValueError, match=message):
        len(track.pipe(_gap))
    if tool == 'lazy':
        with pytest.raises(ValueError, match=message):
            track.pipe(_gap).collect()
        with pytest.raises(ValueError, match="a row has no 't', and every row of a Track needs a time"):
            track.pipe(_gap).to_polars(lazy=True).collect()
    # A FeatureCollection's row may have none
    fc = _read(tool, FeatureCollection).pipe(_gap)
    assert [x.dt is None for x in fc] == [i == 4 for i in range(N)]
    _unchanged(track)


def test_a_lazy_track_of_a_collected_track(strict):
    track = _read('polars')
    lazy = track.lazy()
    assert type(lazy) is Track
    assert lazy.pipe(lambda d: d.sort('speed')) == track
    assert type(lazy.pipe(lambda d: d.filter(pl.col('speed') > 3)).collect()) is Track
    _unchanged(track)


# ---------------------------------------------------------------- in place


PANDAS_IN_PLACE = {
    'a query': lambda d: d.query('speed > 3', inplace=True),
    'dropped rows': lambda d: d.drop(index=[2, 3], inplace=True),
    'a sort on time': lambda d: d.sort_values('t', inplace=True),
    'a new column': lambda d: d.__setitem__('x', 1),
    'a column inserted': lambda d: d.insert(0, 'x', 1),
    'a column popped': lambda d: d.pop('name'),
    'an update': lambda d: d.update(pd.DataFrame({'speed': [1.0] * N})),
    'a write through loc': lambda d: d.loc.__setitem__((2, 'speed'), 99.0),
    'a reset index': lambda d: d.reset_index(drop=True, inplace=True),
    'a sort on another column': lambda d: d.sort_values('speed', inplace=True),
    'a sort on time, descending': lambda d: d.sort_values('t', ascending=False, inplace=True),
    'a sort on the index, descending': lambda d: d.sort_index(ascending=False, inplace=True),
}


@pytest.mark.filterwarnings('ignore::DeprecationWarning')
@pytest.mark.parametrize('name', PANDAS_IN_PLACE)
def test_each_function_changing_its_frame_in_place(name, mode):
    track = _read('pandas')

    def _function(d):
        PANDAS_IN_PLACE[name](d)
        return d

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # pandas 3 gives its own DeprecationWarning on every inplace=True call
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        out = track.pipe(_function)

    assert type(out) is Track and _ids(out) == sorted(_ids(out))
    _held(out)
    _matched(out, data=False)
    _unchanged(track)


def test_in_place_methods_keep_a_track_in_order(tool, strict):
    """geostructures' own in-place methods put an added point in its time order (phase 2.5's tests have the rest)"""
    track = _read(tool)
    early = GeoPoint(Coordinate(1.0, 2.0), dt=T0 - timedelta(days=1), properties={'id': 99})
    if tool == 'lazy':
        with pytest.raises(TypeError, match='lazy'):
            track.append(early)
        _unchanged(track)
        return
    track.append(early)
    assert type(track) is Track and _ids(track) == [99] + list(range(N))
    _held(track)

"""
pipe on a Track holding a frame: it gives a new object, a Track when its rows
are still in time order and a FeatureCollection with a TrackOrderWarning when
they are not, and the original track is never changed. On a Polars DataFrame,
a Polars LazyFrame and a pandas DataFrame.
"""
# pylint: disable=protected-access
from datetime import datetime, timedelta, timezone
import math
import warnings

import pytest

from geostructures import Coordinate, FeatureCollection, GeoPoint, Track
from geostructures._frame_calls import (
    NotACollectionWarning, RowsRefusedWarning, TrackOrderWarning, holds_frame
)
from geostructures._shapely_io import LazyPoints
from geostructures.time import TimeInterval

pl = pytest.importorskip('polars')
pd = pytest.importorskip('pandas')
from geostructures import _pandas_io  # noqa: E402  pylint: disable=wrong-import-position

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)
N = 12
TOOLS = ('polars', 'lazy', 'pandas')
TO_A_COLLECTION = 'is a FeatureCollection, not a Track. The original track is unchanged'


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


def _in_order(col):
    starts = [x.dt.start for x in col]
    return starts == sorted(starts)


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
    """track is the Track it was read as: every row, in order, matched, holding no lent column"""
    columns = _columns() if columns is None else columns
    assert type(track) is Track
    assert _ids(track) == columns['id']
    _matched(track, columns)
    frame = track._shapes._source.properties.frame
    names = frame.collect_schema().names() if isinstance(frame, pl.LazyFrame) else list(frame.columns)
    assert not {'__row', 'lon', 'lat', 't'} & set(names)


def _held(col):
    """col holds its rows in a frame, and lends it to pipe"""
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


# Each kind of call, in each tool's own syntax, and whether its rows stay in
# time order (a Track) or not (a FeatureCollection, with the warning)
POLARS = {
    'a new column': (_piped(lambda d: d.with_columns(x=pl.lit(1))), True),
    'a filter': (_piped(lambda d: d.filter(pl.col('speed') > 3)), True),
    'a sort on time': (_piped(lambda d: d.sort('t')), True),
    'a sort on another column': (_piped(lambda d: d.sort('speed')), False),
    'a sort on time, descending': (_piped(lambda d: d.sort('t', descending=True)), False),
    'reversed': (_piped(lambda d: d.reverse()), False),
    'head': (_piped(lambda d: d.head(4)), True),
    'tail': (_piped(lambda d: d.tail(4)), True),
    'a slice': (_piped(lambda d: d.slice(2, 5)), True),
    'unique rows': (_piped(lambda d: d.unique(subset='name', keep='first', maintain_order=True)), True),
    'a select': (_piped(lambda d: d.select('__row', 'id', 'speed')), True),
    'a left join that repeats a row': (_piped(lambda d: d.join(_joined('polars'), on='id', how='left')), True),
    'a join in the other side\'s order': (
        _piped(lambda d: d.join(_joined('polars').reverse(), on='id', how='inner', maintain_order='right')), False
    ),
    'a mask': (_piped(lambda d: d.filter(d['speed'] > 3)), True),
    'a list of positions in order': (_piped(lambda d: d[[1, 4, 6]]), True),
    'a list of positions out of order': (_piped(lambda d: d[[6, 1, 4]]), False),
    'shuffled': (_piped(lambda d: d.sample(fraction=1.0, shuffle=True, seed=3)), False),
    'a chain in order': (_piped(lambda d: d.filter(pl.col('speed') > 1).with_columns(x=pl.lit(1)).sort('t')), True),
    'a chain ending out of order': (_piped(lambda d: d.filter(pl.col('speed') > 1).sort('speed').head(5)), False),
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
    'a left join that repeats a row': (_piped(lambda d: d.join(_joined('lazy'), on='id', how='left')), True),
    'a join in the other side\'s order': (
        _piped(lambda d: d.join(_joined('lazy').reverse(), on='id', how='inner', maintain_order='right')), False
    ),
    'collect': (lambda t: t.collect(), True),
    'lazy': (lambda t: t.lazy(), True),
    'a chain in order': POLARS['a chain in order'],
    'a chain ending out of order': POLARS['a chain ending out of order'],
    'a chain collected': (lambda t: t.pipe(lambda d: d.filter(pl.col('speed') > 1).sort('speed')).collect(), False),
}

PANDAS = {
    'a new column': (_piped(lambda d: d.assign(x=1)), True),
    'a query': (_piped(lambda d: d.query('speed > 3')), True),
    'a sort on time': (_piped(lambda d: d.sort_values('t')), True),
    'a sort on another column': (_piped(lambda d: d.sort_values('speed')), False),
    'a sort on time, descending': (_piped(lambda d: d.sort_values('t', ascending=False)), False),
    'a sort on the index, descending': (_piped(lambda d: d.sort_index(ascending=False)), False),
    'head': (_piped(lambda d: d.head(4)), True),
    'tail': (_piped(lambda d: d.tail(4)), True),
    'unique rows': (_piped(lambda d: d.drop_duplicates(subset='name')), True),
    'a list of columns': (_piped(lambda d: d[['__row', 'id', 'speed']]), True),
    'a left merge that repeats a row': (_piped(lambda d: d.merge(_joined('pandas'), on='id', how='left')), True),
    'a mask': (_piped(lambda d: d[d['speed'] > 3]), True),
    'a slice': (_piped(lambda d: d.iloc[2:7]), True),
    'loc with a mask': (_piped(lambda d: d.loc[d['speed'] > 3]), True),
    'iloc reversed': (_piped(lambda d: d.iloc[::-1]), False),
    'iloc out of order': (_piped(lambda d: d.iloc[[6, 1, 4]]), False),
    'shuffled': (_piped(lambda d: d.sample(frac=1.0, random_state=3)), False),
    'a chain in order': (_piped(lambda d: d.query('speed > 1').assign(x=1).sort_values('t')), True),
    'a chain ending out of order': (_piped(lambda d: d.query('speed > 1').sort_values('speed').head(5)), False),
}

CALLS = {'polars': POLARS, 'lazy': LAZY, 'pandas': PANDAS}
CASES = [(tool, name) for tool, calls in CALLS.items() for name in calls]


# ---------------------------------------------------------------- what the function gives back


@pytest.mark.parametrize('tool, name', CASES)
def test_each_kind_of_call(tool, name, strict):
    call, in_order = CALLS[tool][name]
    track = _read(tool)
    if in_order:
        out = call(track)
        assert type(out) is Track
    else:
        with pytest.warns(TrackOrderWarning, match=TO_A_COLLECTION) as record:
            out = call(track)
        assert type(out) is FeatureCollection
        # The warning points to the caller's line
        assert [w.filename for w in record] == [__file__]

    assert _in_order(out) is in_order
    assert '_pending' not in out.__dict__  # a Track's rows are resolved at once
    _held(out)
    _matched(out)
    _unchanged(track)


def test_a_feature_collection_never_warns(tool, strict):
    for name, (call, in_order) in CALLS[tool].items():
        if in_order is False:
            out = call(_read(tool, FeatureCollection))
            assert type(out) is FeatureCollection, name
            assert not _in_order(out), name


def test_rows_sharing_a_start_keep_a_track(tool, strict):
    # Pairs of rows share a start, and speed reorders each pair
    columns = _columns(hours=[i // 2 for i in range(N)])
    columns['speed'] = [float(i if i % 2 else N - i) for i in range(N)]
    track = _read(tool, columns=columns)

    out = track.pipe(lambda d: d.sort_values(['t', 'speed']) if tool == 'pandas' else d.sort('t', 'speed'))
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


def test_what_is_not_rows_is_the_tools_own(tool, strict):
    track = _read(tool)
    if tool == 'pandas':
        summary = track['speed'].sort_values()
        assert isinstance(summary, pd.Series)
    else:
        with pytest.warns(NotACollectionWarning):
            summary = track.pipe(lambda d: d.select(pl.col('speed').max()))
        assert isinstance(summary, pl.DataFrame if tool == 'polars' else pl.LazyFrame)
    _unchanged(track)


def test_rows_that_cannot_be_matched(tool):
    track = _read(tool)
    if tool == 'lazy':
        # The lazy rule: found when the rows are worked out, which a Track does at once
        with pytest.raises(ValueError, match="rows of the lazy pipe cannot be matched to points"):
            track.pipe(lambda d: d.shift(1))
    else:
        with pytest.warns(RowsRefusedWarning):
            out = track.pipe(lambda d: d.shift(1))
        assert out is track
    _unchanged(track)


def test_a_lazy_track_of_a_collected_track(strict):
    track = _read('polars')
    lazy = track.lazy()
    assert type(lazy) is Track
    with pytest.warns(TrackOrderWarning, match=TO_A_COLLECTION):
        out = lazy.pipe(lambda d: d.sort('speed'))
    assert type(out) is FeatureCollection
    _matched(out)
    assert type(lazy.pipe(lambda d: d.filter(pl.col('speed') > 3)).collect()) is Track
    _unchanged(track)


# ---------------------------------------------------------------- in place


PANDAS_IN_PLACE = {
    'a query': (lambda d: d.query('speed > 3', inplace=True), True),
    'dropped rows': (lambda d: d.drop(index=[2, 3], inplace=True), True),
    'a sort on time': (lambda d: d.sort_values('t', inplace=True), True),
    'a new column': (lambda d: d.__setitem__('x', 1), True),
    'a column inserted': (lambda d: d.insert(0, 'x', 1), True),
    'a column popped': (lambda d: d.pop('name'), True),
    'an update': (lambda d: d.update(pd.DataFrame({'speed': [1.0] * N})), True),
    'a write through loc': (lambda d: d.loc.__setitem__((2, 'speed'), 99.0), True),
    'a reset index': (lambda d: d.reset_index(drop=True, inplace=True), True),
    'a sort on another column': (lambda d: d.sort_values('speed', inplace=True), False),
    'a sort on time, descending': (lambda d: d.sort_values('t', ascending=False, inplace=True), False),
    'a sort on the index, descending': (lambda d: d.sort_index(ascending=False, inplace=True), False),
}


@pytest.mark.filterwarnings('ignore::DeprecationWarning')
@pytest.mark.parametrize('name', PANDAS_IN_PLACE)
def test_each_function_changing_its_frame_in_place(name, mode):
    change, in_order = PANDAS_IN_PLACE[name]
    track = _read('pandas')

    def _function(d):
        change(d)
        return d

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # pandas 3 gives its own DeprecationWarning on every inplace=True call
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        if in_order:
            out = track.pipe(_function)
        else:
            with pytest.warns(TrackOrderWarning, match=TO_A_COLLECTION) as record:
                out = track.pipe(_function)
            # pandas 3 also warns of the copy-on-write option the second mode forces
            assert [w.filename for w in record if w.category is TrackOrderWarning] == [__file__]

    assert type(out) is (Track if in_order else FeatureCollection)
    assert _in_order(out) is in_order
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

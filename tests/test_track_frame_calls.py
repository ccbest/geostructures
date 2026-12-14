"""
A Track holding a frame, across every kind of call (step 2, phase 2.6): a
frame call gives a new object, a Track when its rows are still in time order
and a FeatureCollection with a TrackOrderWarning when they are not, and the
original track is never changed. On a Polars DataFrame, a Polars LazyFrame
and a pandas DataFrame; then the calls that change a track in place.
"""
# pylint: disable=protected-access
from datetime import datetime, timedelta, timezone
import math
import warnings

import pytest

from geostructures import Coordinate, FeatureCollection, GeoPoint, Track
from geostructures._frame_calls import (
    NotACollectionWarning, RowsRefusedWarning, TrackOrderWarning, takes_frame_calls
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
NOT_IN_PLACE = 'a Track cannot become a FeatureCollection in place'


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
    names = track.collect_schema().names() if isinstance(frame, pl.LazyFrame) else list(track.columns)
    assert '__row' not in names


def _held(col):
    """col holds its rows in a frame, and takes frame calls"""
    assert isinstance(col._shapes, LazyPoints)
    assert takes_frame_calls(col)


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


# Each kind of call, in each tool's own syntax, and whether its rows stay in
# time order (a Track) or not (a FeatureCollection, with the warning)
POLARS = {
    'a new column': (lambda t: t.with_columns(x=pl.lit(1)), True),
    'a filter': (lambda t: t.filter(pl.col('speed') > 3), True),
    'a sort on time': (lambda t: t.sort('t'), True),
    'a sort on another column': (lambda t: t.sort('speed'), False),
    'a sort on time, descending': (lambda t: t.sort('t', descending=True), False),
    'reversed': (lambda t: t.reverse(), False),
    'head': (lambda t: t.head(4), True),
    'tail': (lambda t: t.tail(4), True),
    'a slice': (lambda t: t.slice(2, 5), True),
    'unique rows': (lambda t: t.unique(subset='name', keep='first', maintain_order=True), True),
    'a select': (lambda t: t.select('id', 'speed'), True),
    'a left join that repeats a row': (lambda t: t.join(_joined('polars'), on='id', how='left'), True),
    'a join in the other side\'s order': (
        lambda t: t.join(_joined('polars').reverse(), on='id', how='inner', maintain_order='right'), False
    ),
    'a mask': (lambda t: t[(t['speed'] > 3).to_numpy()], True),
    'a list of positions in order': (lambda t: t[[1, 4, 6]], True),
    'a list of positions out of order': (lambda t: t[[6, 1, 4]], False),
    'shuffled': (lambda t: t.sample(fraction=1.0, shuffle=True, seed=3), False),
    'a chain in order': (lambda t: t.filter(pl.col('speed') > 1).with_columns(x=pl.lit(1)).sort('t'), True),
    'a chain ending out of order': (lambda t: t.filter(pl.col('speed') > 1).sort('speed').head(5), False),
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
    'a left join that repeats a row': (lambda t: t.join(_joined('lazy'), on='id', how='left'), True),
    'a join in the other side\'s order': (
        lambda t: t.join(_joined('lazy').reverse(), on='id', how='inner', maintain_order='right'), False
    ),
    'collect': (lambda t: t.collect(), True),
    'lazy': (lambda t: t.lazy(), True),
    'a chain in order': POLARS['a chain in order'],
    'a chain ending out of order': POLARS['a chain ending out of order'],
    'a chain collected': (lambda t: t.filter(pl.col('speed') > 1).sort('speed').collect(), False),
}

PANDAS = {
    'a new column': (lambda t: t.assign(x=1), True),
    'a query': (lambda t: t.query('speed > 3'), True),
    'a sort on time': (lambda t: t.sort_values('t'), True),
    'a sort on another column': (lambda t: t.sort_values('speed'), False),
    'a sort on time, descending': (lambda t: t.sort_values('t', ascending=False), False),
    'a sort on the index, descending': (lambda t: t.sort_index(ascending=False), False),
    'head': (lambda t: t.head(4), True),
    'tail': (lambda t: t.tail(4), True),
    'unique rows': (lambda t: t.drop_duplicates(subset='name'), True),
    'a list of columns': (lambda t: t[['id', 'speed']], True),
    'a left merge that repeats a row': (lambda t: t.merge(_joined('pandas'), on='id', how='left'), True),
    'a mask': (lambda t: t[t['speed'] > 3], True),
    'loc with a mask': (lambda t: t.loc[t['speed'] > 3], True),
    'iloc reversed': (lambda t: t.iloc[::-1], False),
    'iloc out of order': (lambda t: t.iloc[[6, 1, 4]], False),
    'shuffled': (lambda t: t.sample(frac=1.0, random_state=3), False),
    'a chain in order': (lambda t: t.query('speed > 1').assign(x=1).sort_values('t'), True),
    'a chain ending out of order': (lambda t: t.query('speed > 1').sort_values('speed').head(5), False),
}

CALLS = {'polars': POLARS, 'lazy': LAZY, 'pandas': PANDAS}
CASES = [(tool, name) for tool, calls in CALLS.items() for name in calls]


# ---------------------------------------------------------------- frame calls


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
    sort = (lambda t: t.sort_values(['t', 'speed'])) if tool == 'pandas' else (lambda t: t.sort('t', 'speed'))

    out = sort(track)
    assert type(out) is Track
    assert _ids(out)[:4] == [1, 0, 3, 2]
    _matched(out, columns)
    _unchanged(track, columns)


def test_one_row_and_none_keep_a_track(tool, strict):
    track = _read(tool)
    if tool == 'pandas':
        one, none = track.query('id == 5'), track.query('id < 0')
    else:
        one, none = track.filter(pl.col('id') == 5), track.filter(pl.col('id') < 0)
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
            summary = track.select(pl.col('speed').max())
        assert isinstance(summary, pl.DataFrame if tool == 'polars' else pl.LazyFrame)
    _unchanged(track)


def test_rows_that_cannot_be_matched(tool):
    track = _read(tool)
    if tool == 'lazy':
        # The lazy rule: found when the rows are worked out, which a Track does at once
        with pytest.raises(ValueError, match="rows cannot be matched to points"):
            track.shift(1)
    else:
        with pytest.warns(RowsRefusedWarning):
            out = track.shift(1)
        assert out is track
    _unchanged(track)


def test_a_lazy_track_of_a_collected_track(strict):
    track = _read('polars')
    lazy = track.lazy()
    assert type(lazy) is Track
    with pytest.warns(TrackOrderWarning, match=TO_A_COLLECTION):
        out = lazy.sort('speed')
    assert type(out) is FeatureCollection
    _matched(out)
    assert type(lazy.filter(pl.col('speed') > 3).collect()) is Track
    _unchanged(track)


# ---------------------------------------------------------------- in place


PANDAS_IN_PLACE = {
    'a query': (lambda t: t.query('speed > 3', inplace=True), True),
    'dropped rows': (lambda t: t.drop(index=[2, 3], inplace=True), True),
    'a sort on time': (lambda t: t.sort_values('t', inplace=True), True),
    'a new column': (lambda t: t.__setitem__('x', 1), True),
    'a column inserted': (lambda t: t.insert(0, 'x', 1), True),
    'a column popped': (lambda t: t.pop('name'), True),
    'an update': (lambda t: t.update(pd.DataFrame({'speed': [1.0] * N})), True),
    'a write through loc': (lambda t: t.loc.__setitem__((2, 'speed'), 99.0), True),
    'a write to the time through loc': (
        lambda t: t.loc.__setitem__((0, 't'), pd.Timestamp('2030-01-01', tz='UTC')), True
    ),
    'a reset index': (lambda t: t.reset_index(drop=True, inplace=True), True),
    'a sort on another column': (lambda t: t.sort_values('speed', inplace=True), False),
    'a sort on time, descending': (lambda t: t.sort_values('t', ascending=False, inplace=True), False),
    'a sort on the index, descending': (lambda t: t.sort_index(ascending=False, inplace=True), False),
}


@pytest.mark.filterwarnings('ignore::DeprecationWarning')
@pytest.mark.parametrize('name', PANDAS_IN_PLACE)
def test_each_in_place_call(name, mode):
    change, in_order = PANDAS_IN_PLACE[name]
    track = _read('pandas')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        # pandas 3 gives its own DeprecationWarning on every inplace=True call
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        if in_order:
            change(track)
        else:
            with pytest.warns(TrackOrderWarning, match=NOT_IN_PLACE) as record:
                change(track)
            # pandas 3 also warns of the copy-on-write option the second mode forces
            assert [w.filename for w in record if w.category is TrackOrderWarning] == [__file__]

    # The track is never another class, and stays in time order
    assert type(track) is Track
    assert _in_order(track)
    _held(track)
    if in_order:
        _matched(track, data=False)
    else:
        _unchanged(track)


def test_in_place_calls_on_polars(strict):
    track = _read('polars')
    track[0, 'speed'] = 99.0
    track[0, 't'] = datetime(2030, 1, 1, tzinfo=UTC)  # lent: discarded
    assert type(track) is Track and track[0].properties['speed'] == 99.0
    assert _ids(track) == list(range(N)) and track[0].dt.start == T0
    _held(track)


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

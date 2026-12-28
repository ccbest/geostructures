"""
geostructures' own in-place methods on a collection holding a frame (step 2,
phase 2.5): append, extend, insert, pop, remove, clear, del, item assignment
by position, the geoshapes setter, + and += add or remove the same rows in the
data, the points and the times, and the collection keeps its frame. Each gives
the same shapes as on a collection built from a list.
"""
# pylint: disable=protected-access
from datetime import datetime, timedelta, timezone
import math
import sys
import warnings
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoCircle, GeoPoint, Track
from geostructures._frame_calls import holds_frame
from geostructures._frame_in_place import FrameDroppedWarning
from geostructures._shapely_io import LazyPoints
from geostructures.time import TimeInterval, _TimeColumns, _Zones

pl = pytest.importorskip('polars')
pd = pytest.importorskip('pandas')

UTC = timezone.utc
PARIS = ZoneInfo('Europe/Paris')
T0 = datetime(2024, 1, 1, tzinfo=UTC)
N = 12
TOOLS = ('polars', 'pandas')


def _columns(n=N):
    """n points in time order, each row distinguishable by its id"""
    ids = list(range(n))
    return {
        'id': ids,
        'lon': [i * 1.5 - 30.0 for i in ids],
        'lat': [i * 0.5 - 10.0 for i in ids],
        't': [T0 + timedelta(hours=i) for i in ids],
        'name': [f'p{i % 5}' for i in ids],
        'speed': [float((i * 7) % n) for i in ids],
    }


def _source(tool, n=N):
    columns = _columns(n)
    if tool == 'polars':
        return pl.DataFrame(columns, schema_overrides={'t': pl.Datetime('us', 'UTC')})
    frame = pd.DataFrame(columns)
    frame['t'] = frame['t'].astype('datetime64[us, UTC]')
    return frame


def _read(tool, cls=FeatureCollection, frame=None):
    frame = _source(tool) if frame is None else frame
    reader = cls.from_polars if tool == 'polars' else cls.from_pandas
    return reader(frame, lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t')


def _point(i, hours, **properties):
    """A point that is not one of the source's, starting hours after T0"""
    return GeoPoint(
        Coordinate(100.0 + i, 50.0 + i), dt=T0 + timedelta(hours=hours),
        properties={'id': 1000 + i, **properties},
    )


def _present(value):
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def _properties(shape):
    """A shape's properties without missing values, which a frame adds for its columns"""
    return {k: v for k, v in shape.properties.items() if _present(v)}


def _same(col, listed):
    """col holds a frame, and its shapes (with their properties) are listed's"""
    assert holds_frame(col)
    assert isinstance(col._shapes, LazyPoints)
    assert type(col) is type(listed)
    assert list(col) == list(listed)
    assert [_properties(x) for x in col] == [_properties(x) for x in listed]


def _pair(tool, cls=FeatureCollection):
    """A collection holding a frame, and the same shapes in one built from a list"""
    col = _read(tool, cls)
    return col, cls(list(col))


@pytest.fixture(params=TOOLS)
def tool(request):
    return request.param


@pytest.fixture
def strict():
    """Any warning is an error"""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        yield


NEW = [_point(0, 2.5, note='a'), _point(1, 3, note='b'), _point(2, -1)]


def _set_slice(x):
    x[2:4] = NEW


def _set_extended(x):
    x[::4] = NEW


def _set_shrink(x):
    x[1:6] = NEW[:1]


def _set_empty(x):
    x[5:2] = NEW[:2]


def _set_geoshapes(x):
    x.geoshapes = NEW


def _set_position(x):
    x[-3] = NEW[1]


def _del_position(x):
    del x[-2]


def _del_slice(x):
    del x[3:7]


def _del_extended(x):
    del x[::3]


def _iadd(x):
    x += NEW


CHANGES = {
    'append': lambda x: x.append(NEW[0]),
    'append equal start': lambda x: x.append(NEW[1]),
    'extend': lambda x: x.extend(NEW),
    'extend nothing': lambda x: x.extend([]),
    'insert': lambda x: x.insert(3, NEW[0]),
    'insert negative': lambda x: x.insert(-2, NEW[0]),
    'insert far negative': lambda x: x.insert(-99, NEW[0]),
    'insert past the end': lambda x: x.insert(99, NEW[0]),
    'pop': lambda x: x.pop(),
    'pop position': lambda x: x.pop(3),
    'pop negative': lambda x: x.pop(-4),
    'pop numpy integer': lambda x: x.pop(np.int64(2)),
    'remove': lambda x: x.remove(x[5]),
    'clear': lambda x: x.clear(),
    'del position': _del_position,
    'del slice': _del_slice,
    'del extended slice': _del_extended,
    'set position': _set_position,
    'set slice': _set_slice,
    'set extended slice': _set_extended,
    'set shrinking slice': _set_shrink,
    'set empty slice': _set_empty,
    'geoshapes setter': _set_geoshapes,
    '+=': _iadd,
}

# Track has no insert of its own (it goes to the frame)
TRACK_CHANGES = {k: v for k, v in CHANGES.items() if not k.startswith('insert')}


# ---------------------------------------------------------------- each method


@pytest.mark.parametrize('change', CHANGES)
def test_each_method_on_a_feature_collection(tool, change, strict):
    source = _source(tool)
    col = _read(tool, frame=source)
    listed = FeatureCollection(list(col))
    assert CHANGES[change](col) == CHANGES[change](listed)
    _same(col, listed)
    # The caller's frame is never changed
    assert source.equals(_source(tool))


@pytest.mark.parametrize('change', TRACK_CHANGES)
def test_each_method_on_a_track(tool, change, strict):
    col, listed = _pair(tool, Track)
    assert TRACK_CHANGES[change](col) == TRACK_CHANGES[change](listed)
    _same(col, listed)
    starts = [x.dt.start for x in col]
    assert starts == sorted(starts)


def test_a_point_starting_with_another_goes_after_it(tool, strict):
    col, listed = _pair(tool, Track)
    for x in (col, listed):
        x.append(_point(0, 3))
        x[0] = _point(1, 5)
    _same(col, listed)
    assert [x.properties['id'] for x in col][:6] == [1, 2, 3, 1000, 4, 5]
    assert [x.properties['id'] for x in col][6:8] == [1001, 6]


def test_adding_collections(tool, strict):
    col, listed = _pair(tool)
    other, other_listed = _pair(tool)
    out, out_listed = col + other, listed + other_listed
    _same(out, out_listed)
    _same(col + NEW[0], listed + NEW[0])
    # Neither side changes
    _same(col, listed)
    assert len(other) == N

    col += other
    _same(col, out_listed)

    track, track_listed = _pair(tool, Track)
    _same(track + _pair(tool, Track)[0], track_listed + _pair(tool, Track)[1])
    _same(track + NEW[1], track_listed + NEW[1])


def test_adding_collections_of_another_kind(tool, strict):
    col, listed = _pair(tool)
    for other in (
        _read('pandas' if tool == 'polars' else 'polars'),
        FeatureCollection(NEW),
        _read('polars').lazy() if tool == 'polars' else FeatureCollection([]),
    ):
        _same(col + other, listed + FeatureCollection(list(other)))
    col.extend(FeatureCollection(NEW))
    listed.extend(NEW)
    _same(col, listed)


def test_a_copy_is_not_changed(tool, strict):
    col = _read(tool)
    copied = col.copy()
    col.append(NEW[0])
    del col[0]
    assert len(copied) == N
    assert [x.properties['id'] for x in copied] == list(range(N))


def test_frame_calls_after_changes(tool, strict):
    col = _read(tool)
    col.append(NEW[0])
    col.extend(NEW[1:])
    del col[0]
    if tool == 'polars':
        out = col.pipe(lambda d: d.filter(pl.col('speed') > 4).sort('lon'))
        assert col['note'].to_list()[-3:] == ['a', 'b', None]
    else:
        out = col.pipe(lambda d: d.query('speed > 4').sort_values('lon'))
        assert col['note'].tolist()[-3:-1] == ['a', 'b']
    expected = sorted((x for x in list(col) if _present(x.properties['speed']) and x.properties['speed'] > 4),
                      key=lambda x: x.coordinate.longitude)
    assert list(out) == expected
    # Lent columns hold the added points and times
    lons = col['lon']
    assert list(lons)[-3:] == [100.0, 101.0, 102.0]


# ---------------------------------------------------------------- properties


def test_properties_are_matched_to_columns_by_name(tool, strict):
    col = _read(tool)
    col.append(_point(0, 1, name='new', note='x'))
    col.append(_point(1, 1, speed=2.5))
    frame = col._shapes._source.properties.frame
    assert list(frame.columns) == ['id', 'name', 'speed', 'note']
    added = [x.properties for x in col][-2:]
    assert added[0]['name'] == 'new' and added[0]['note'] == 'x'
    assert not _present(added[0]['speed'])
    assert added[1]['speed'] == 2.5
    assert not _present(added[1]['name']) and not _present(added[1]['note'])
    assert not any(_present(x.properties['note']) for x in list(col)[:N])


def test_a_value_a_polars_column_cannot_hold_raises(strict):
    col = _read('polars')
    with pytest.raises(TypeError, match='unexpected value while building Series of type Int64'):
        col.append(GeoPoint(Coordinate(1.0, 2.0), dt=T0, properties={'id': 'x'}))
    with pytest.raises(TypeError, match='unexpected value'):
        col.extend([NEW[0], GeoPoint(Coordinate(1.0, 2.0), properties={'speed': 'fast'})])
    assert len(col) == N
    assert [x.properties['id'] for x in col] == list(range(N))
    # A wider value the column's type holds is taken
    col.append(GeoPoint(Coordinate(1.0, 2.0), dt=T0, properties={'speed': 3}))
    assert col[-1].properties['speed'] == 3.0
    # A new property Polars cannot hold in one type is an object column
    col.extend([
        GeoPoint(Coordinate(1.0, 2.0), dt=T0, properties={'mixed': 1}),
        GeoPoint(Coordinate(1.0, 2.0), dt=T0, properties={'mixed': 'a'}),
    ])
    assert [x.properties['mixed'] for x in col][-2:] == [1, 'a']
    assert col['mixed'].dtype == pl.Object


def test_pandas_widens_a_column_as_concat_does(strict):
    col = _read('pandas')
    col.append(GeoPoint(Coordinate(1.0, 2.0), dt=T0, properties={'id': 'x'}))
    assert col[-1].properties['id'] == 'x'
    assert col[0].properties['id'] == 0
    col = _read('pandas')
    col.append(GeoPoint(Coordinate(1.0, 2.0), dt=T0))
    assert col['id'].dtype == np.float64


def test_a_collection_of_points_without_data_columns(tool, strict):
    frame = _source(tool)[['lon', 'lat']] if tool == 'pandas' else _source(tool).select('lon', 'lat')
    reader = FeatureCollection.from_polars if tool == 'polars' else FeatureCollection.from_pandas
    col = reader(frame, lon_field='lon', lat_field='lat')
    listed = FeatureCollection(list(col))
    for x in (col, listed):
        x.append(GeoPoint(Coordinate(1.0, 2.0)))
    _same(col, listed)
    for x in (col, listed):
        x.extend([GeoPoint(Coordinate(3.0, 4.0), properties={'a': 1})])
        x.extend([GeoPoint(Coordinate(3.0, 4.0))])
    _same(col, listed)
    assert [_present(x.properties.get('a')) for x in col][-3:] == [False, True, False]

    both = reader(frame, lon_field='lon', lat_field='lat')
    _same(both + reader(frame, lon_field='lon', lat_field='lat'), listed[:N] + listed[:N])


def test_pandas_labels_added_rows_after_the_largest(strict):
    frame = _source('pandas')
    frame.index = [5, 50, 7] * 4
    col = _read('pandas', frame=frame)
    col.extend(NEW[:2])
    assert col._shapes._source.properties.frame.index.tolist()[-2:] == [51, 52]

    frame.index = [f'r{i}' for i in range(N)]
    col = _read('pandas', frame=frame)
    col.append(NEW[0])
    assert col._shapes._source.properties.frame.index.tolist()[-1] == 0

    empty = _read('pandas', frame=_source('pandas').iloc[:0])
    empty.append(NEW[0])
    assert empty._shapes._source.properties.frame.index.tolist() == [0]


# ---------------------------------------------------------------- times


def test_added_times_and_zones(tool, strict):
    col = _read(tool)
    paris = GeoPoint(Coordinate(1.0, 2.0), dt=datetime(2024, 1, 2, tzinfo=PARIS), properties={'id': 99})
    untimed = GeoPoint(Coordinate(1.0, 2.0), properties={'id': 98})
    span = GeoPoint(Coordinate(1.0, 2.0), dt=TimeInterval(T0, T0 + timedelta(days=1)), properties={'id': 97})
    col.extend([paris, untimed, span])
    assert [x.dt for x in col][-3:] == [paris.dt, None, span.dt]
    assert col[-3].dt.start.tzinfo is PARIS
    window = TimeInterval(T0, T0 + timedelta(hours=2))
    found = col.filter_by_dt(window)
    assert found == FeatureCollection(list(col)).filter_by_dt(window)
    assert [x.properties['id'] for x in found] == [0, 1, 97]


def test_time_columns_concat():
    timed = _TimeColumns.from_intervals([TimeInterval(T0, T0)] * 2)
    one = _TimeColumns(timed.starts, timed.starts, None, _Zones(UTC), _Zones(UTC))
    both = one.concat(one)
    assert both.ends is both.starts
    assert both._has is None
    assert both._start_zones.shared and both._start_zones.zone is UTC

    untimed = _TimeColumns.untimed(3)
    mixed = one.concat(untimed)
    assert mixed.has_dt.tolist() == [True, True, False, False, False]
    assert mixed._start_zones.zone is UTC
    assert untimed.concat(one)._start_zones.zone is UTC
    assert untimed.concat(untimed)._start_zones.zone is None
    assert _TimeColumns.untimed(0).concat(one)._has is None

    paris = _TimeColumns(timed.starts, timed.starts, None, _Zones(PARIS), _Zones(PARIS))
    zoned = one.concat(paris)
    assert not zoned._start_zones.shared
    assert [zoned._start_zones.at(i) for i in range(4)] == [UTC, UTC, PARIS, PARIS]
    # Rows with codes, then rows without a time, then rows with codes again
    again = zoned.concat(untimed).concat(zoned)
    assert [again._start_zones.at(i) for i in (0, 2, 7, 9, 10)] == [UTC, PARIS, UTC, PARIS, PARIS]
    assert untimed.concat(zoned)._start_zones.at(5) is PARIS


# ---------------------------------------------------------------- shapes the points cannot hold


@pytest.mark.parametrize('shape', [
    GeoCircle(Coordinate(1.0, 2.0), 500, dt=T0),
    GeoPoint(Coordinate(1.0, 2.0, z=5.0), dt=T0),
    GeoPoint(Coordinate(1.0, 2.0, m=5.0), dt=T0),
    type('MyPoint', (GeoPoint,), {})(Coordinate(1.0, 2.0), dt=T0),
])
def test_a_shape_the_points_cannot_hold_gives_a_list(tool, shape):
    col, listed = _pair(tool)
    with pytest.warns(FrameDroppedWarning, match='holds a list of shapes from now on') as record:
        col.append(shape)
    assert record[0].filename == __file__
    listed.append(shape)
    assert isinstance(col._shapes, list)
    assert not holds_frame(col)
    assert col == listed

    col, listed = _pair(tool)
    with pytest.warns(FrameDroppedWarning) as record:
        out = col + shape
    assert record[0].filename == __file__
    assert out == listed + shape
    assert holds_frame(col)

    for change in (
        lambda x: x.insert(0, shape),
        lambda x: x.__setitem__(0, shape),
        lambda x: x.__iadd__([shape]),
        lambda x: x.extend(FeatureCollection([shape])),
    ):
        col, listed = _pair(tool)
        with pytest.warns(FrameDroppedWarning):
            change(col)
        assert isinstance(col._shapes, list)


# ---------------------------------------------------------------- errors


def test_errors_are_a_lists(tool):
    for empty in (_read(tool)[:0], FeatureCollection([])):
        with pytest.raises(IndexError, match='^pop from empty list$'):
            empty.pop()
    for col in _pair(tool):
        with pytest.raises(IndexError, match='^pop index out of range$'):
            col.pop(N)
        with pytest.raises(IndexError, match='^list assignment index out of range$'):
            del col[-N - 1]
        with pytest.raises(IndexError, match='^list assignment index out of range$'):
            col[N] = NEW[0]
        with pytest.raises(ValueError, match='^attempt to assign sequence of size 3 to extended slice of size 6$'):
            col[::2] = NEW
        with pytest.raises(TypeError, match='^list indices must be integers or slices, not str$'):
            del col['speed']
        with pytest.raises(ValueError):
            col.remove(NEW[0])
        assert len(col) == N
    col = _pair(tool)[0]
    with pytest.raises(TypeError, match='^list indices must be integers or slices, not str$'):
        del col['speed']
    assert holds_frame(col)


def test_a_track_checks_times_first(tool):
    col = _read(tool, Track)
    with pytest.raises(ValueError, match='must have an associated time'):
        col.append(GeoPoint(Coordinate(1.0, 2.0)))
    with pytest.raises(ValueError, match='must have an associated time'):
        col[0] = GeoPoint(Coordinate(1.0, 2.0))
    with pytest.raises(ValueError, match='must have an associated time'):
        _ = col + GeoPoint(Coordinate(1.0, 2.0))
    assert len(col) == N and holds_frame(col)


def test_a_lazy_collection_refuses_plus():
    col = _read('polars', frame=_source('polars').lazy())
    with pytest.raises(TypeError, match='holding a lazy Polars frame cannot be changed in place'):
        _ = col + NEW[0]
    with pytest.raises(TypeError, match='holding a lazy Polars frame cannot be changed in place'):
        _ = col.pipe(lambda d: d.sort('speed')) + NEW[0]


# ---------------------------------------------------------------- one tool installed


def test_polars_without_pandas(monkeypatch, strict):
    monkeypatch.setitem(sys.modules, 'pandas', None)
    col, listed = _pair('polars')
    for x in (col, listed):
        x.extend(NEW)
        del x[0]
    _same(col, listed)


def test_pandas_without_polars_or_geopandas(monkeypatch, strict):
    for name in ('polars', 'geopandas'):
        monkeypatch.setitem(sys.modules, name, None)
    col, listed = _pair('pandas')
    for x in (col, listed):
        x.extend(NEW)
        del x[0]
    assert list(col) == list(listed)
    assert holds_frame(col)

"""
Phase 3.3b: a list's table, and as_frame (STEP-3.md sections 4.4 and 4.5)
"""
# pylint: disable=protected-access
from datetime import datetime, timedelta, timezone
import sys
import warnings

import numpy as np
import pytest
from pydantic import ValidationError

from geostructures import Coordinate, FeatureCollection, GeoLineString, GeoPoint, Track
from geostructures import _as_frame, _frame_calls, _pandas_io, _polars_io, _shapely_io
from geostructures._light_table import LightTable
from geostructures._list_table import list_table, table_of
from geostructures._shapely_io import LazyPoints
from geostructures.time import TimeInterval
from tests.test_tables_out import _shown, _states

pl = pytest.importorskip('polars')
pd = pytest.importorskip('pandas')
from polars.testing import assert_frame_equal  # noqa: E402

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
TOOLS = ('light', 'polars', 'pandas')


def _shapes(n=6, z=False):
    """Points with times (one without), properties of several kinds, and a key some lack"""
    out = []
    for i in range(n):
        props = {'id': i, 'name': f'p{i}', 'speed': i * 1.5}
        if i % 2:
            props['odd'] = True
        dt = None if i == 2 else TimeInterval(T0 + timedelta(hours=i), T0 + timedelta(hours=i, minutes=30))
        coordinate = Coordinate(i * 10.0 - 25, i * 5.0 - 10, z=float(i) if z else None)
        out.append(GeoPoint(coordinate, dt=dt, properties=props))
    return out


def _timed_shapes(n=6):
    """Points that all have a time, out of order (for a Track)"""
    return [
        GeoPoint(Coordinate(i, -i), dt=T0 + timedelta(hours=(i * 7) % n), properties={'id': i})
        for i in range(n)
    ]


def _polars_frame(n=6):
    return pl.DataFrame({
        'id': np.arange(n),
        'lon': np.arange(n) * 3.0,
        'lat': np.arange(n) * -2.0,
        'name': [f'p{i}' for i in range(n)],
        't': pl.Series([T0 + timedelta(hours=i) for i in range(n)]).dt.cast_time_unit('us'),
    })


KW = dict(lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t')


def _holders(cls=FeatureCollection):
    """A collection in each holder of the 4.5 table"""
    frame = _polars_frame()
    pandas_frame = pd.DataFrame({x: frame[x].to_list() for x in frame.columns})
    pandas_frame['t'] = pd.to_datetime(pandas_frame['t'], utc=True).dt.as_unit('us')
    shapes = _shapes() if cls is FeatureCollection else _timed_shapes()
    return {
        'list': cls(shapes),
        'light': cls(shapes).as_frame('polars').as_frame('light'),
        'polars': cls.from_polars(frame, **KW),
        'lazy': cls.from_polars(frame.lazy(), **KW),
        'pandas': cls.from_pandas(pandas_frame, **KW),
    }


def _parts(fc):
    """The point store and times of a collection, from its table where it is a list"""
    shapes = fc._shapes
    if isinstance(shapes, list):
        table = list_table(shapes)
        return table.store, table.times
    source = shapes._source
    return source.geometries, source.times


def _same_geometry_and_time(a, b):
    store_a, times_a = _parts(a)
    store_b, times_b = _parts(b)
    for name in ('longitudes', 'latitudes', 'z', 'm'):
        x, y = getattr(store_a, name), getattr(store_b, name)
        assert (x is None) == (y is None), name
        if x is not None:
            np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(times_a.starts, times_b.starts)
    np.testing.assert_array_equal(times_a.ends, times_b.ends)
    assert [times_a.interval(i) for i in range(len(a))] == [times_b.interval(i) for i in range(len(b))]


def _holder_of(fc):
    """Which holder a collection's data is in"""
    shapes = fc.__dict__.get('_shapes')
    if shapes is None or isinstance(shapes, list):
        return 'pending' if shapes is None else 'list'
    data = shapes._source.properties
    if isinstance(data, LightTable):
        return 'light'
    if isinstance(data, _polars_io._FrameRows):
        return 'polars'
    if isinstance(data, _polars_io._LazyFrameRows):
        return 'lazy'
    assert isinstance(data, _pandas_io._PandasRows)
    return 'pandas'


def _props(fc):
    """Each row's data, without the times a shape's properties carry"""
    return [{k: v for k, v in x.properties.items() if not k.startswith('datetime_')} for x in fc]


# ---------------------------------------------------------------- a list's table


def test_a_list_builds_nothing_at_construction_and_keeps_its_shapes():
    shapes = _shapes()
    fc = FeatureCollection(shapes)
    assert '_list_table' not in fc.__dict__
    assert all(fc[i] is shapes[i] for i in range(len(shapes)))
    fc.to_polars()
    assert '_list_table' in fc.__dict__
    assert all(fc[i] is shapes[i] for i in range(len(shapes)))


@pytest.mark.parametrize('output', ['to_polars', 'to_pandas', 'as_frame'])
def test_a_lists_table_is_built_once(output):
    fc = FeatureCollection(_shapes())
    call = (lambda: fc.as_frame('polars')) if output == 'as_frame' else getattr(fc, output)
    call()
    table = fc.__dict__['_list_table']
    call()
    assert fc.__dict__['_list_table'] is table


def test_a_lists_table():
    shapes = _shapes(z=True)
    table = list_table(shapes)
    assert table.points and table.changes == table_of(FeatureCollection(shapes)).changes
    assert [table.data[i] for i in range(len(shapes))] == [x._properties for x in shapes]
    np.testing.assert_array_equal(table.store.longitudes, [x.coordinate.longitude for x in shapes])
    np.testing.assert_array_equal(table.store.z, [x.coordinate.z for x in shapes])
    assert table.store.m is None
    assert [table.times.interval(i) for i in range(len(shapes))] == [x.dt for x in shapes]


def test_a_lists_table_without_a_store():
    line = GeoLineString([Coordinate(0, 0), Coordinate(1, 1)])
    table = list_table([GeoPoint(Coordinate(0, 0)), line])
    assert table.store is None and not table.points
    mixed = list_table([GeoPoint(Coordinate(0, 0, z=1.0)), GeoPoint(Coordinate(1, 1))])
    assert mixed.store is None and mixed.points
    empty = list_table([])
    assert len(empty.data) == 0 and empty.points and len(empty.store) == 0


def _in_place_changes():
    """Each in-place method, with the shapes it leaves (FeatureCollection and Track alike)"""
    extra = GeoPoint(Coordinate(50, 50), dt=T0 + timedelta(hours=99), properties={'id': 99, 'new': 'x'})

    def _setter(fc):
        fc.geoshapes = [*fc.geoshapes[:2], extra]

    def _iadd(fc):
        fc += extra

    def _set_slice(fc):
        fc[0:2] = [extra]

    def _set_one(fc):
        fc[1] = extra

    def _del(fc):
        del fc[0]

    return {
        'append': lambda fc: fc.append(extra),
        'extend': lambda fc: fc.extend([extra]),
        'insert': lambda fc: fc.insert(1, extra),
        'item': _set_one,
        'slice': _set_slice,
        'del': _del,
        'pop': lambda fc: fc.pop(0),
        'remove': lambda fc: fc.remove(fc[0]),
        'clear': lambda fc: fc.clear(),
        '+=': _iadd,
        'geoshapes': _setter,
    }


@pytest.mark.parametrize('cls,method', [
    (cls, method) for cls in (FeatureCollection, Track) for method in _in_place_changes()
    if not (cls is Track and method == 'insert')  # a Track has no insert
])
def test_a_lists_table_is_dropped_and_built_again_by_each_in_place_method(cls, method):
    change = _in_place_changes()[method]
    fc = cls(_timed_shapes())
    fc.to_polars()
    table = fc.__dict__['_list_table']
    change(fc)
    assert '_list_table' not in fc.__dict__
    out = fc.to_polars()
    assert fc.__dict__['_list_table'] is not table
    assert_frame_equal(out, cls(list(fc.geoshapes)).to_polars())


@pytest.mark.parametrize('change', ['set_property', 'set_dt', 'strip_dt', 'assign'])
def test_a_lists_table_follows_a_shape_changed_in_place(change):
    shapes = _shapes()
    fc = FeatureCollection(shapes)
    fc.to_polars()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if change == 'set_property':
            shapes[1].set_property('added', 5, inplace=True)
        elif change == 'set_dt':
            shapes[2].set_dt(T0, inplace=True)
        elif change == 'strip_dt':
            shapes[0].strip_dt(inplace=True)
        else:
            shapes[3]._properties = {'replaced': 1}
            shapes[3].dt = TimeInterval(T0, T0)  # deprecated, still allowed
    assert_frame_equal(fc.to_polars(), FeatureCollection([x.copy() for x in shapes]).to_polars())


# ---------------------------------------------------------------- to_polars and to_pandas from the table


def _old_to_polars_data(shapes):
    """The data to_polars wrote before the table (3.3a): each column by polars_values"""
    from geostructures._light_frames import polars_values

    rows = [x._properties for x in shapes]
    names = list(dict.fromkeys(k for row in rows for k in row))
    return pl.DataFrame([polars_values(pl, x, [row.get(x) for row in rows]) for x in names])


KINDS = {
    'ints and floats': [1, 2.5, None],
    'ints beyond 2**53 and floats': [2 ** 60, 2.5, 1],
    'strings with a missing one': ['a', None, 'c'],
    'ints and strings': [1, 'a', None],
    'bools': [True, False, None],
    'naive datetimes': [datetime(2024, 1, 1), datetime(2024, 1, 2), None],
    'one zone': [T0, T0 + timedelta(hours=1), None],
    'two zones': [T0, datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=2))), None],
    'dicts with the same keys': [{'a': 1}, {'a': 2}, None],
    'dicts with different keys': [{'a': 1}, {'b': 2}, None],
    'lists of one type': [[1], [2, 3], None],
    'lists of mixed items': [[1], [2.5], None],
    'numpy scalars': [np.float32(1.5), np.float32(2.5), None],
    'nan and none': [float('nan'), None, 1.0],
}


@pytest.mark.parametrize('kind', list(KINDS))
@pytest.mark.parametrize('lacking', [False, True])
def test_to_polars_from_the_table_equals_the_rule_before_it(kind, lacking):
    """Same values, and the dtypes 3.3a's rule gives them; times and points as before"""
    values = KINDS[kind]
    shapes = [
        GeoPoint(Coordinate(i, i), dt=T0 + timedelta(hours=i), properties={'x': v, 'k': i})
        for i, v in enumerate(values)
    ]
    if lacking:
        shapes.append(GeoPoint(Coordinate(9, 9), dt=T0, properties={'k': 9}))
    out = FeatureCollection(shapes).to_polars()
    expected = _old_to_polars_data(shapes)
    data = out.select(expected.columns)
    assert data.schema == expected.schema
    assert [repr(x) for x in data.rows()] == [repr(x) for x in expected.rows()]
    assert out['datetime_start'].to_list() == [x.start for x in shapes]
    assert out['longitude'].to_list() == [x.coordinate.longitude for x in shapes]


def test_to_polars_on_a_list_of_other_shapes_and_include_properties():
    line = GeoLineString([Coordinate(0, 0), Coordinate(1, 1)], properties={'a': 1, 'b': 'x'})
    fc = FeatureCollection([line, GeoPoint(Coordinate(2, 2), properties={'b': 'y', 'c': 3})])
    out = fc.to_polars(geometry_as='wkt', include_properties=['c', 'nothing', 'b'])
    assert out.columns == ['c', 'nothing', 'b', 'geometry']
    assert out['b'].to_list() == ['x', 'y'] and out['nothing'].to_list() == [None, None]
    with pytest.raises(ValueError, match="geometry_as='wkt'"):
        fc.to_polars()
    mixed = FeatureCollection([GeoPoint(Coordinate(0, 0, z=1.0)), GeoPoint(Coordinate(1, 1))])
    assert mixed.to_polars()['z'].to_list() == [1.0, None]


def test_to_pandas_from_the_table():
    shapes = _shapes()
    fc = FeatureCollection(shapes)
    out = fc.to_pandas(include_properties=['name', 'odd', 'none'])
    assert list(out.columns) == ['name', 'odd', 'none', 'datetime_start', 'datetime_end', 'geometry']
    assert out['name'].tolist() == [x.properties['name'] for x in shapes]
    assert out['odd'].tolist() == [x.properties.get('odd') for x in shapes]
    # An object column stays object, as the light table's rule has it
    mixed = FeatureCollection([
        GeoPoint(Coordinate(0, 0), properties={'v': 1}), GeoPoint(Coordinate(1, 1), properties={'v': 2.5}),
    ])
    assert mixed.to_pandas()['v'].tolist() == [1, 2.5]
    assert type(mixed.to_pandas()['v'][0]) is int


# ---------------------------------------------------------------- the 4.5 table, cell by cell


CELLS = [(holder, tool) for holder in ('list', 'light', 'polars', 'lazy', 'pandas') for tool in TOOLS]


def _expected_holder(holder, tool):
    if holder == 'list' and tool == 'light':
        return 'list'
    if holder == 'lazy' and tool == 'polars':
        return 'lazy'
    return tool


@pytest.mark.parametrize('cls', [FeatureCollection, Track])
@pytest.mark.parametrize('holder,tool', CELLS)
def test_each_cell(cls, holder, tool):
    fc = _holders(cls)[holder]
    before_holder = _holder_of(fc)
    out = fc.as_frame(tool)
    assert type(out) is cls
    assert _holder_of(out) == _expected_holder(holder, tool)
    assert _holder_of(fc) == before_holder, 'the original is unchanged'
    if _expected_holder(holder, tool) == holder:
        assert out is fc
    _same_geometry_and_time(fc, out)
    assert [x.coordinate for x in out] == [x.coordinate for x in fc]
    assert [x.dt for x in out] == [x.dt for x in fc]
    expected = _props(fc)
    if holder == 'list' and tool != 'light' and cls is FeatureCollection:
        # A key some rows lack is None in a frame (documented)
        expected = [{**x, 'odd': x.get('odd')} for x in expected]
    assert _props(out) == expected
    if cls is Track:
        starts = [x.start for x in out]
        assert starts == sorted(starts)
    takes = tool != 'light' and not (holder == 'list' and tool == 'light')
    assert _frame_calls.holds_frame(out) is takes


@pytest.mark.parametrize('holder', ['polars', 'pandas', 'lazy'])
def test_frame_held_keeps_the_sources_names_and_crs(holder):
    frame = _polars_frame()
    if holder == 'pandas':
        fc = FeatureCollection.from_pandas(pd.DataFrame(frame.to_dict(as_series=False)), **KW)
    else:
        fc = FeatureCollection.from_polars(frame.lazy() if holder == 'lazy' else frame, **KW)
    for tool in TOOLS:
        out = fc.as_frame(tool)
        source = out._shapes._source
        assert source.columns == fc._shapes._source.columns
        names = out.to_polars().columns
        assert 'lon' in names and 'lat' in names and 't' in names, (tool, names)
    projected = FeatureCollection.from_polars(
        pl.DataFrame({'x': [1e5, 2e5], 'y': [1e5, 3e5]}), lon_field='x', lat_field='y', crs='EPSG:3857'
    )
    out = projected.as_frame('pandas').as_frame('light')
    assert out._shapes._source.crs == 'EPSG:3857'
    _same_geometry_and_time(projected, out)


def test_a_list_into_a_frame_takes_the_default_names():
    fc = FeatureCollection(_shapes()).as_frame('polars')
    assert fc._shapes._source.columns is None
    assert fc.to_polars().columns[-5:] == [
        'datetime_start', 'datetime_end', 'geometry_type', 'longitude', 'latitude',
    ]
    lent = fc.pipe(lambda d: d.filter(pl.col('longitude') > 0))
    assert len(lent) == 3


def test_z_survives_each_cell():
    fc = FeatureCollection(_shapes(z=True))
    for first in ('polars', 'pandas'):
        out = fc.as_frame(first)
        for tool in TOOLS:
            again = out.as_frame(tool)
            _same_geometry_and_time(fc, again)
            assert [x.coordinate.z for x in again] == [x.coordinate.z for x in fc]


def test_a_lazy_chain_resolves_and_is_checked():
    frame = _polars_frame(40)
    lazy = FeatureCollection.from_polars(frame.lazy(), **KW)
    chain = lazy.pipe(lambda d: d.filter(pl.col('id') > 10).sort('id', descending=True))
    assert '_pending' in chain.__dict__
    for tool in ('light', 'pandas'):
        out = chain.as_frame(tool)
        assert _holder_of(out) == tool
        assert [x.properties['id'] for x in out] == list(range(39, 10, -1))
    assert chain.as_frame('polars') is chain
    # A plan that gives its rows back in another order is refused, not mismatched
    shuffled = FeatureCollection.from_polars(
        frame.lazy().with_columns(_k=pl.int_range(pl.len()).shuffle()).sort('_k').drop('_k'), **KW
    )
    with pytest.raises(ValueError, match='different points'):
        for _ in range(5):
            shuffled.as_frame('light')


def test_a_lazy_track_stays_a_track():
    frame = _polars_frame()
    track = Track.from_polars(frame.lazy(), **KW)
    for tool in ('light', 'pandas'):
        assert type(track.as_frame(tool)) is Track


# ---------------------------------------------------------------- pipe after as_frame


@pytest.mark.parametrize('holder', ['list', 'light', 'polars', 'lazy', 'pandas'])
def test_frame_calls_after_as_frame(holder):
    fc = _holders()[holder]
    polars_fc = fc.as_frame('polars')
    assert len(polars_fc.pipe(lambda d: d.filter(pl.col('id') > 2))) == 3
    pandas_fc = fc.as_frame('pandas')
    assert len(pandas_fc.pipe(lambda d: d.query('id > 2'))) == 3
    light = fc.as_frame('light')
    with pytest.raises(AttributeError, match=r"use fc.as_frame\('polars'\) or fc.as_frame\('pandas'\) first, and run the frame's methods through pipe\)$"):
        light.head(2)
    with pytest.raises(AttributeError, match=r"use fc.as_frame\('pandas'\) first, and run the frame's methods through pipe\)$"):
        light.query('id > 2')
    with pytest.raises(AttributeError, match=r"use fc.as_frame\('polars'\) first, and run the frame's methods through pipe\)$"):
        light.with_columns()


def test_a_frame_call_on_other_shapes_says_points_only():
    fc = FeatureCollection([GeoLineString([Coordinate(0, 0), Coordinate(1, 1)])])
    with pytest.raises(AttributeError, match='points only in this version.*to_polars'):
        fc.with_columns()
    lazy = FeatureCollection.from_shapely(fc.to_shapely())
    with pytest.raises(AttributeError, match='points only'):
        lazy.with_columns()
    points = FeatureCollection.from_shapely(FeatureCollection(_shapes()).to_shapely())
    with pytest.raises(AttributeError, match=r"as_frame\('polars'\)"):
        points.with_columns()


@pytest.mark.parametrize('tool', ['polars', 'pandas'])
def test_a_shapes_properties_follow_the_frame(tool):
    fc = FeatureCollection(_shapes()).as_frame(tool)
    if tool == 'polars':
        out = fc.pipe(lambda d: d.with_columns(knots=pl.col('speed') * 2))
    else:
        out = fc.pipe(lambda d: d.assign(knots=lambda df: df['speed'] * 2))
    assert [x.properties['knots'] for x in out] == [i * 3.0 for i in range(6)]
    assert 'knots' not in fc[0].properties


# ---------------------------------------------------------------- errors


def test_as_frame_errors():
    fc = FeatureCollection(_shapes())
    with pytest.raises(ValueError, match="'light', 'polars' or 'pandas', not 'arrow'"):
        fc.as_frame('arrow')
    others = FeatureCollection([GeoPoint(Coordinate(0, 0)), GeoLineString([Coordinate(0, 0), Coordinate(1, 1)])])
    assert others.as_frame('light') is others
    for tool in ('polars', 'pandas'):
        with pytest.raises(ValueError, match=r'points only in this version.*to_polars\(\) or to_pandas\(\)'):
            others.as_frame(tool)
    lazy_others = FeatureCollection.from_shapely(others.to_shapely())
    with pytest.raises(ValueError, match='points only'):
        lazy_others.as_frame('polars')
    mixed = FeatureCollection([GeoPoint(Coordinate(0, 0, z=1.0)), GeoPoint(Coordinate(1, 1))])
    with pytest.raises(ValueError, match='some of the points have Z'):
        mixed.as_frame('polars')


def test_as_frame_from_lazily_read_points():
    """Points from from_shapely (a LazyShapes): built into a list's table"""
    shapes = _shapes()
    lazy = FeatureCollection.from_shapely(FeatureCollection(shapes).to_shapely())
    out = lazy.as_frame('polars')
    assert _holder_of(out) == 'polars'
    assert [x.coordinate for x in out] == [x.coordinate for x in shapes]


def test_light_held_from_rows_that_are_not_a_light_table():
    points = LazyPoints(np.array([1.0, 2.0]), np.array([3.0, 4.0]), properties=[{'a': 1}, None])
    fc = FeatureCollection._from_lazy(points)
    out = fc.as_frame('polars')
    assert out.to_polars()['a'].to_list() == [1, None]
    assert fc.as_frame('light') is fc


@pytest.mark.parametrize('blocked,needed', [('polars', 'pandas'), ('pandas', 'polars')])
def test_with_one_tool_only(monkeypatch, blocked, needed):
    fc = FeatureCollection(_shapes())
    held = fc.as_frame(needed)
    for name in (blocked, 'geopandas', 'pyarrow'):
        monkeypatch.setitem(sys.modules, name, None)
    assert fc.as_frame('light') is fc
    assert _holder_of(held.as_frame('light')) == 'light'
    assert _holder_of(fc.as_frame(needed)) == needed
    with pytest.raises(ImportError, match=rf'geostructures\[{blocked}\]'):
        fc.as_frame(blocked)
    with pytest.raises(ImportError, match=rf'geostructures\[{blocked}\]'):
        held.as_frame(blocked)
    with pytest.raises(ImportError, match=rf'geostructures\[{blocked}\]'):
        FeatureCollection(_shapes(), as_frame=blocked)


def test_with_neither_tool(monkeypatch):
    fc = FeatureCollection(_shapes())
    light = fc.as_frame('polars').as_frame('light')
    for name in ('polars', 'pandas', 'geopandas', 'pyarrow'):
        monkeypatch.setitem(sys.modules, name, None)
    assert fc.as_frame('light') is fc
    assert light.as_frame('light') is light
    assert FeatureCollection(_shapes(), as_frame='light')._shapes.__class__ is list
    with pytest.raises(AttributeError, match=r"has no attribute 'query'$"):
        light.query('id > 1')


# ---------------------------------------------------------------- the as_frame keyword


@pytest.mark.parametrize('cls', [FeatureCollection, Track])
@pytest.mark.parametrize('tool', ['polars', 'pandas'])
def test_the_keyword_equals_the_method(cls, tool):
    shapes = _timed_shapes()
    by_keyword = cls(shapes, as_frame=tool)
    by_method = cls(shapes).as_frame(tool)
    assert type(by_keyword) is cls and _holder_of(by_keyword) == tool
    assert_frame_equal(by_keyword.to_polars(), by_method.to_polars())
    assert '_list_table' not in by_keyword.__dict__
    positional = cls(shapes, tool)
    assert_frame_equal(positional.to_polars(), by_method.to_polars())
    if cls is Track:
        starts = [x.start for x in by_keyword]
        assert starts == sorted(starts)


def test_the_keyword_light_is_todays_list():
    shapes = _shapes()
    fc = FeatureCollection(shapes, as_frame='light')
    assert isinstance(fc._shapes, list) and fc[0] is shapes[0]
    with pytest.raises(ValueError, match="not 'arrow'"):
        FeatureCollection(shapes, as_frame='arrow')


def test_the_keyword_keeps_validation():
    with pytest.raises(ValidationError):
        FeatureCollection([1, 2], as_frame='polars')
    with pytest.raises(ValidationError):
        FeatureCollection(_shapes(), as_frame=3)
    with pytest.raises(ValueError, match='must have an associated time'):
        Track(_shapes(), as_frame='polars')
    with pytest.raises(ValueError, match='points only'):
        FeatureCollection([GeoLineString([Coordinate(0, 0), Coordinate(1, 1)])], as_frame='pandas')


# ---------------------------------------------------------------- round trips


@pytest.mark.parametrize('tool', ['polars', 'pandas'])
def test_round_trip_through_a_frame_into_the_light_table(tool):
    shapes = _shapes()
    out = FeatureCollection(shapes).as_frame(tool).as_frame('light')
    data = out._shapes._source.properties
    expected = [{**x._properties} for x in shapes]
    for row in expected:
        # A key some rows lack comes back as None: a frame has no "absent"
        row.setdefault('odd', None)
    assert [data[i] for i in range(len(shapes))] == expected
    _same_geometry_and_time(FeatureCollection(shapes), out)


def test_round_trip_between_the_tools():
    fc = FeatureCollection(_shapes())
    there_and_back = fc.as_frame('polars').as_frame('pandas').as_frame('polars')
    assert_frame_equal(there_and_back.to_polars(), fc.as_frame('polars').to_polars())


# ---------------------------------------------------------------- shapes handed out in bulk


def _row_kinds_frame():
    return pl.DataFrame({
        'i': [1, None, 3],
        'f': [1.5, float('nan'), None],
        's': ['a', None, 'c'],
        'b': [True, None, False],
        't': [T0, None, T0],
        'naive': [datetime(2024, 1, 1), None, datetime(2024, 1, 2)],
        'l': [[1], None, [2, 3]],
        'd': [{'a': 1}, None, {'a': 2}],
        'dur': [timedelta(seconds=1), None, timedelta(1)],
        'c': pl.Series(['x', None, 'y'], dtype=pl.Categorical),
    })


@pytest.mark.parametrize('tool', ['light', 'polars', 'pandas'])
def test_rows_in_bulk_equal_rows_one_at_a_time(tool):
    frame = _row_kinds_frame()
    fc = FeatureCollection.from_polars(frame.with_columns(lon=pl.lit(1.0), lat=pl.lit(2.0)), **{
        'lon_field': 'lon', 'lat_field': 'lat',
    }).as_frame(tool)
    data = fc._shapes._source.properties
    one_by_one = [data[i] for i in range(3)]
    in_bulk = data.rows([0, 1, 2])
    assert repr(in_bulk) == repr(one_by_one)
    assert [type(v) for row in in_bulk for v in row.values()] == [
        type(v) for row in one_by_one for v in row.values()
    ]
    assert repr(data.rows([2, 0])) == repr([one_by_one[2], one_by_one[0]])


def test_rows_in_bulk_of_the_light_table_with_absent_keys_and_nan():
    rows = [{'a': 1, 'f': float('nan'), 'g': 1.0}, {'f': None, 's': 'x', 'g': None}, {'a': None, 'f': 1.0}]
    table = LightTable.from_rows(rows)
    assert table.rows([0, 1, 2])[1] == table[1] == {'f': None, 's': 'x', 'g': None}
    assert 'g' in table._nan_is_none
    assert repr(table.rows([0, 1, 2])) == repr([table[i] for i in range(3)])
    assert table.rows([]) == []


def test_rows_in_bulk_of_frames_without_columns():
    frame = pl.DataFrame({'longitude': [1.0, 2.0], 'latitude': [3.0, 4.0]})
    fc = FeatureCollection.from_polars(frame)
    assert fc._shapes._source.properties.rows([0, 1]) == [{}, {}]
    assert [x.properties for x in fc] == [{}, {}]
    for tool in ('pandas', 'light'):
        out = fc.as_frame(tool)
        assert [x.properties for x in out] == [{}, {}]
        assert out.as_frame('polars').to_polars().columns == ['geometry_type', 'longitude', 'latitude']


@pytest.mark.parametrize('tool', ['light', 'polars', 'pandas'])
def test_every_shape_is_handed_out_in_bulk(monkeypatch, tool):
    monkeypatch.setattr(_shapely_io, '_BATCH', 4)
    fc = FeatureCollection(_shapes(10)).as_frame('polars' if tool == 'light' else tool).as_frame(tool)
    first = fc[5]
    calls = []
    data = fc._shapes._source.properties
    original = type(data).rows

    def _counted(self, idx):
        calls.append(list(idx))
        return original(self, idx)

    monkeypatch.setattr(type(data), 'rows', _counted)
    shapes = list(fc)
    assert calls == [[0, 1, 2, 3], [4, 6, 7], [8, 9]]
    assert shapes[5] is first
    assert fc.geoshapes == tuple(shapes)
    assert [x.properties['id'] for x in shapes] == list(range(10))


def test_a_lazy_frames_shapes_are_handed_out_one_at_a_time():
    fc = FeatureCollection.from_polars(_polars_frame().lazy(), **KW)
    assert [x.properties['id'] for x in fc] == list(range(6))


# ---------------------------------------------------------------- the caller's data is never changed


def test_writes_to_one_holder_never_reach_another():
    polars_fc = FeatureCollection.from_polars(_polars_frame(), **KW)
    pandas_fc = polars_fc.as_frame('pandas')

    def _written(d):
        d['id'] = 0
        d.loc[d['name'] == 'p1', 'name'] = 'changed'
        return d

    changed = pandas_fc.pipe(_written)
    assert pandas_fc.to_pandas()['id'].tolist() == list(range(6))
    assert polars_fc.to_polars()['id'].to_list() == list(range(6))
    assert polars_fc.to_polars()['name'][1] == 'p1'
    again = changed.as_frame('polars')
    assert changed.pipe(lambda d: d.assign(name='later'))['name'].tolist() == ['later'] * 6
    assert again.to_polars()['name'][1] == 'changed'


# ---------------------------------------------------------------- never visible


@pytest.mark.parametrize('state', [
    'eager', 'eager after calls', 'eager track', 'lazy', 'lazy pending', 'lazy resolved',
    'pandas', 'pandas after calls',
])
@pytest.mark.parametrize('tool', TOOLS)
def test_no_as_frame_result_shows_the_row_numbers(state, tool):
    out = _states()[state].as_frame(tool)
    for frame in (out.to_polars(), out.to_pandas(), out.to_polars(lazy=True)):
        shown = _shown(frame)
        assert '__row' not in shown and '__gs' not in shown
    texts = [repr(out), str(out), out._repr_html_() or '']
    held = out._shapes._source.properties
    texts.append(str(list(held.columns)))
    if _holder_of(out) in ('polars', 'pandas'):
        # (A lazy plan's text is the documented exception)
        texts.append(str(held.frame))
    assert not any('__row' in x or '__gs' in x for x in texts)
    assert not any(k.startswith(('__row', '__gs')) for x in out for k in x.properties)


def test_a_list_into_a_frame_shows_no_hidden_column():
    fc = FeatureCollection(_shapes())
    for tool in ('polars', 'pandas'):
        out = fc.as_frame(tool)
        assert list(out._shapes._source.properties.frame.columns) == ['id', 'name', 'speed', 'odd']
        shown = _shown(out.to_polars())
        assert '__row' not in shown and '__gs' not in shown


# ---------------------------------------------------------------- internals


def test_module_constants():
    assert _as_frame.FRAME_TOOLS == ('light', 'polars', 'pandas')
    _as_frame.check_tool('pandas')


# ---------------------------------------------------------------- QA's findings (M1, L2 to L4) and the kept columns


def _projected():
    frame = pl.DataFrame({'x': [1e5, 2e5, 3e5], 'y': [1e5, 3e5, 2e5], 'id': [1, 2, 3]})
    return FeatureCollection.from_polars(frame, lon_field='x', lat_field='y', crs='EPSG:3857')


@pytest.mark.parametrize('crs', [None, 'EPSG:3857'])
def test_a_crs_source_writes_the_same_columns_from_every_holder(crs):
    """A source read with a crs holds WGS84 degrees, written as longitude and latitude (M1)"""
    source = _projected()
    expected = source.to_polars(crs=crs)
    assert expected.columns == ['id', 'geometry_type', 'longitude', 'latitude']
    held = source
    for tool in ('pandas', 'light', 'polars', 'light', 'pandas', 'polars'):
        held = held.as_frame(tool)
        assert_frame_equal(held.to_polars(crs=crs), expected, check_exact=False, rel_tol=1e-12)
        assert_frame_equal(held.to_polars(geometry_as='wkt', crs=crs), source.to_polars(geometry_as='wkt', crs=crs))


def test_a_typo_gets_the_plain_attribute_error():
    """The as_frame hint only for a name a DataFrame has (L3)"""
    fc = FeatureCollection(_shapes())
    with pytest.raises(AttributeError) as error:
        fc.lenght
    assert str(error.value) == "'FeatureCollection' object has no attribute 'lenght'"
    assert error.value.name == 'lenght' and error.value.obj is fc
    track = Track(_timed_shapes())
    with pytest.raises(AttributeError, match=r"as_frame\('pandas'\) first, and run the frame's methods through pipe\)$"):
        track.insert(0, 'k', 1)


@pytest.mark.parametrize('installed', ['polars', 'pandas'])
def test_the_hint_names_only_an_installed_tool(monkeypatch, installed):
    fc = FeatureCollection(_shapes())
    other = 'pandas' if installed == 'polars' else 'polars'
    monkeypatch.setitem(sys.modules, other, None)
    with pytest.raises(AttributeError, match=rf"use fc.as_frame\('{installed}'\) first, and run the frame's methods through pipe\)$"):
        fc.head()


def test_hasattr_on_a_list_does_not_look_at_the_shapes(monkeypatch):
    """The hint is worked out only when the message is read (L2)"""
    fc = FeatureCollection(_shapes())

    def _refused(*args):
        raise AssertionError('the hint was worked out')

    monkeypatch.setattr(_as_frame, 'no_frame_hint', _refused)
    assert not hasattr(fc, 'columns')
    assert getattr(fc, 'shape', None) is None


def test_the_kept_table_is_not_pickled():
    """L4: rebuilt after unpickling, on first need"""
    import pickle

    fc = FeatureCollection(_shapes())
    before = len(pickle.dumps(fc))
    fc.to_polars()
    assert '_list_table' in fc.__dict__
    assert len(pickle.dumps(fc)) == before
    back = pickle.loads(pickle.dumps(fc))
    assert '_list_table' not in back.__dict__
    assert_frame_equal(back.to_polars(), fc.to_polars())


def test_the_converted_columns_are_kept_and_reused():
    from geostructures._light_frames import light_to_polars

    fc = FeatureCollection(_shapes())
    first = fc.to_polars(include_properties=['name'])
    converted = fc.__dict__['_list_table'].converted['polars']
    assert list(converted) == ['name']
    name = converted['name']
    second = fc.to_polars()
    assert sorted(converted) == ['id', 'name', 'odd', 'speed']
    assert converted['name'] is name
    assert_frame_equal(first['name'].to_frame(), second['name'].to_frame())
    # The same as converting the table without keeping anything
    uncached = light_to_polars(fc.__dict__['_list_table'].data)
    assert_frame_equal(second.select(uncached.columns), uncached)
    third = fc.to_polars()
    assert all(third.get_column(x).equals(converted[x]) for x in converted)
    held = fc.as_frame('polars')
    assert_frame_equal(held._shapes._source.properties.frame, uncached)
    # A pipe on the moved collection leaves the kept columns as they were
    held.pipe(lambda d: d.with_columns(pl.col('speed') * 2))
    assert_frame_equal(fc.to_polars(), second)
    fc.append(GeoPoint(Coordinate(0, 0), properties={'id': 99}))
    assert fc.to_polars()['id'].to_list()[-1] == 99


def test_a_point_store_of_an_empty_list_and_with_m():
    table = list_table([GeoPoint(Coordinate(0, 1, m=2.0)), GeoPoint(Coordinate(3, 4, m=5.0))])
    assert table.store.z is None
    np.testing.assert_array_equal(table.store.m, [2.0, 5.0])
    np.testing.assert_array_equal(table.store.latitudes, [1.0, 4.0])


@pytest.mark.parametrize('cls', [FeatureCollection, Track])
@pytest.mark.parametrize('how', ['copy', 'deepcopy'])
@pytest.mark.parametrize('change', ['append', 'item'])
def test_a_copy_changed_in_place_leaves_the_original_and_its_table(cls, how, change):
    """R2-1: copy.copy shared the list, so the original's kept table went stale"""
    import copy

    fc = cls(_timed_shapes())
    expected = fc.to_polars()
    shapes = list(fc.geoshapes)
    other = getattr(copy, how)(fc)
    assert other._shapes is not fc._shapes
    new = GeoPoint(Coordinate(5, 5), dt=T0 + timedelta(days=5), properties={'id': 77})
    if change == 'append':
        other.append(new)
    else:
        other[0] = new
    assert list(fc.geoshapes) == shapes and len(fc) == len(shapes)
    assert_frame_equal(fc.to_polars(), expected)
    assert_frame_equal(other.to_polars(), cls(list(other.geoshapes)).to_polars())
    assert 77 in other.to_polars()['id'].to_list()

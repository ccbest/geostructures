"""
as_frame on collections of any shapes: the data in a frame, the shapes in the
array stores beside it. Every answer is that of the same shapes in a list, no
shape is created that need not be, and nothing that leaves a collection
carries rows it does not hold.
"""
# pylint: disable=protected-access
import copy
import json
import pickle
import subprocess
import sys
from datetime import timedelta

import numpy as np
import pytest

from geostructures import (
    Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoLineString, GeoPoint,
    Track
)
from geostructures import _polars_io
from geostructures._light_table import LightTable
from geostructures._point_store import PointStore
from geostructures._shapely_io import LazyPoints, LazyShapes
from geostructures._stored_shapes import LazyStored
from geostructures.errors import FrameDroppedWarning
from geostructures.time import TimeInterval
from tests.test_line_store import LAYOUTS
from tests.test_stored_holes_objects import _answers, _every, _listed
from tests.test_stored_mixed import MAKERS, _mix
from tests.test_stored_shapes import QUERIES, T0, _stored

pl = pytest.importorskip('polars')
pd = pytest.importorskip('pandas')
for _name in ('shapely', 'geopandas', 'fastkml', 'shapefile'):
    pytest.importorskip(_name)

WINDOW = TimeInterval(T0 + timedelta(hours=5), T0 + timedelta(hours=30))

# Each form of data as_frame can leave a collection of any shapes with
HOLDERS = {
    'polars': lambda fc: fc.as_frame('polars'),
    'lazy': lambda fc: fc.as_frame('polars').lazy(),
    'pandas': lambda fc: fc.as_frame('pandas'),
    'light': lambda fc: fc.as_frame('pandas').as_frame('light'),
}
FRAMES = ('polars', 'lazy', 'pandas')
LINE = GeoLineString([Coordinate(0, 0), Coordinate(1, 1)], dt=T0, properties={'id': 900, 'name': 'added'})


def _timed(shapes):
    """The same shapes, each at a time of its own, out of order"""
    n = len(shapes)
    return [
        x._copy_with(dt=TimeInterval(T0 + timedelta(hours=i * 7 % n), T0 + timedelta(hours=i * 7 % n + 2)))
        for i, x in enumerate(shapes)
    ]


def _plain(value):
    """A property's value, comparable: a frame's numpy and pandas scalars as Python ones"""
    return value.item() if isinstance(value, np.generic) else value


def _rows(fc):
    """Every row's shape, as text (a NaN equals nothing), time and data"""
    return [
        (type(x).__name__, x.to_wkt(), x.dt, {k: _plain(v) for k, v in x._properties.items()}) for x in fc
    ]


def _lacking(shapes):
    """
    The same shapes with none, some or all of three properties; and those a
    frame gives back: None for each one lacked, but objects as they are
    """
    names = ('id', 'name', 'flag')
    kept = [(), ('name',), ('id', 'flag'), names]
    rows = [{**x._properties, 'flag': i % 3 == 0} for i, x in enumerate(shapes)]
    # The first has all, so the columns are in this order
    rows = [{k: row[k] for k in (kept[i % 4] if i else names)} for i, row in enumerate(rows)]
    given = [x._copy_with(dt=x.dt, _properties=row) for x, row in zip(shapes, rows)]
    held = _stored(given)._shapes
    objects = held.geometry.objects() if isinstance(held, LazyStored) else np.zeros(len(held), dtype=bool)
    return given, [
        x if own else x._copy_with(dt=x.dt, _properties={k: row.get(k) for k in names})
        for x, row, own in zip(given, rows, objects)
    ]


def _created(fc):
    """How many shapes have been created that are not held as themselves"""
    held = fc._shapes
    objects = held.geometry.objects() if isinstance(held, LazyStored) else np.zeros(len(held), dtype=bool)
    return int((held.created() & ~objects).sum())


def _holder_of(fc):
    data = fc._shapes._source.properties
    calls = getattr(data, 'frame_calls', None)
    if calls is None:
        assert isinstance(data, LightTable)
        return 'light'
    return 'lazy' if calls.lazy else calls.tool.lower()


def _shapefile(fc, pyshp_round_trip):
    return _rows(pyshp_round_trip(fc))


# ----------------------------------------------------------------- every answer

SETS = {
    **{f'{kind.__name__}, {layout}': (lambda kind=kind, layout=layout: _mix(24, (kind,), (layout,)))
       for kind in MAKERS for layout in LAYOUTS},
    'each type, xy': lambda: _mix(60, layouts=('xy',)),
    'each type and layout': lambda: _mix(80),
    'holes, parts and objects': lambda: _every(60),
}


@pytest.mark.parametrize('holder', HOLDERS)
@pytest.mark.parametrize('make', SETS.values(), ids=SETS)
def test_answers_equal_the_list(make, holder, tmp_path):
    shapes = make()
    listed = FeatureCollection(shapes) if all(type(x) is GeoPoint for x in shapes) else _listed(shapes)
    expected = _answers(listed, tmp_path)
    fc = HOLDERS[holder](FeatureCollection(shapes))
    assert _holder_of(fc) == holder
    assert _rows(fc) == _rows(listed)
    assert fc.bounds == listed.bounds and fc.geospan == listed.geospan
    assert fc._rows_with_m() == [i for i, x in enumerate(shapes) if x.has_m]
    for name, value in _answers(fc, tmp_path).items():
        assert value == expected[name], name


@pytest.mark.parametrize('holder', HOLDERS)
@pytest.mark.parametrize('make', [
    lambda: _mix(24, (GeoPoint,), ('xy',)), lambda: _mix(60, layouts=('xy',)), lambda: _every(60),
], ids=['points', 'each type', 'holes, parts and objects'])
def test_answers_where_shapes_lack_properties(make, holder, tmp_path):
    given, filled = _lacking(make())
    fc = HOLDERS[holder](FeatureCollection(given))
    listed = FeatureCollection(filled)
    assert _rows(fc) == _rows(listed)
    expected = _answers(listed, tmp_path)
    for name, value in _answers(fc, tmp_path).items():
        if name != 'pandas':
            assert value == expected[name], name
    # (A missing value in a table is None or NaN by its column's type)
    mine, theirs = fc.to_pandas(), listed.to_pandas()
    assert list(mine) == list(theirs) and mine.isna().equals(theirs.isna())
    assert mine.astype(object).where(mine.notna(), 0).equals(theirs.astype(object).where(theirs.notna(), 0))


@pytest.mark.parametrize('holder', HOLDERS)
def test_shapefile(holder, pyshp_round_trip):
    shapes = _mix(60, layouts=('xy',))
    assert _shapefile(HOLDERS[holder](FeatureCollection(shapes)), pyshp_round_trip) == _shapefile(
        FeatureCollection(shapes), pyshp_round_trip)


@pytest.mark.parametrize('holder', HOLDERS)
def test_table_types_equal_the_list(holder):
    shapes = _mix(80)
    listed, fc = _listed(shapes), HOLDERS[holder](FeatureCollection(shapes))
    for kwargs in ({}, {'crs': 'EPSG:3857'}, {'return_geometry': False}, {'include_properties': ['name']}):
        table = fc.to_polars(geometry_as='wkt', **kwargs)
        assert table.equals(listed.to_polars(geometry_as='wkt', **kwargs)), kwargs
        assert fc.to_polars(geometry_as='wkt', lazy=True, **kwargs).collect().equals(table)
        pd.testing.assert_frame_equal(fc.to_pandas(**kwargs), listed.to_pandas(**kwargs))
    left, right = fc.to_geopandas(), listed.to_geopandas()
    assert left.dtypes.equals(right.dtypes)
    pd.testing.assert_frame_equal(
        pd.DataFrame(left.drop(columns='geometry')), pd.DataFrame(right.drop(columns='geometry')))


@pytest.mark.parametrize('holder', HOLDERS)
def test_filters(holder):
    shapes = _every(150)
    listed = _listed(shapes)
    for dt in (None, WINDOW):
        for query in QUERIES:
            query = query._copy_with(dt=dt)
            fc = HOLDERS[holder](FeatureCollection(shapes))
            for name in ('filter_by_intersection', 'filter_contained_by', 'filter_contains'):
                try:
                    kept = getattr(listed, name)(query)
                except Exception as exc:  # pylint: disable=broad-except
                    with pytest.raises(type(exc)):
                        getattr(fc, name)(query)
                    continue
                found = getattr(fc, name)(query)
                assert _rows(found) == _rows(kept)
                assert len(found) == 0 or _holder_of(found) == holder
            assert fc.intersects(query) == listed.intersects(query)
    fc = HOLDERS[holder](FeatureCollection(shapes))
    kept = fc.filter_by_dt(WINDOW)
    assert _created(fc) == _created(kept) == 0
    assert _rows(kept) == _rows(listed.filter_by_dt(WINDOW)) and 0 < len(kept) < len(fc)
    odd = lambda x: x.properties['id'] % 2  # noqa: E731
    assert _rows(fc.filter_by_predicate(odd)) == _rows(listed.filter_by_predicate(odd))


@pytest.mark.parametrize('holder', FRAMES)
def test_a_column(holder):
    shapes = _mix(40)
    fc = HOLDERS[holder](FeatureCollection(shapes))
    if holder == 'lazy':
        with pytest.raises(TypeError, match='collect'):
            fc['id']  # pylint: disable=pointless-statement
        fc = fc.collect()
    assert fc['id'].to_list() == [x.properties['id'] for x in shapes]
    part = fc[5:30:3]
    assert part['name'].to_list() == [x.properties['name'] for x in shapes[5:30:3]]
    starts = [None if pd.isna(x) else x for x in fc['datetime_start'].to_list()]
    assert starts == [x.dt.start if x.dt else None for x in shapes]
    with pytest.raises((KeyError, pl.exceptions.ColumnNotFoundError)):
        fc['longitude']  # pylint: disable=pointless-statement


@pytest.mark.parametrize('holder', HOLDERS)
def test_track(holder):
    shapes = _timed(_mix(50, layouts=('xy', 'xyz')))
    listed = Track(shapes)
    fc = HOLDERS[holder](Track(shapes))
    assert type(fc) is Track and _rows(fc) == _rows(listed)
    assert (fc.start, fc.end) == (listed.start, listed.end)
    assert fc.has_duplicate_timestamps == listed.has_duplicate_timestamps
    window = slice(T0 + timedelta(hours=9), T0 + timedelta(hours=30))
    assert _rows(fc[window]) == _rows(listed[window]) and type(fc[window]) is Track
    assert _rows(fc.filter_by_time(T0.time(), (T0 + timedelta(hours=8)).time())) == _rows(
        listed.filter_by_time(T0.time(), (T0 + timedelta(hours=8)).time()))
    assert np.array_equal(fc.centroid_distances, listed.centroid_distances)
    assert _rows(FeatureCollection(shapes, as_frame='polars')) == _rows(shapes)


# ------------------------------------------------------------ how it is held

@pytest.mark.parametrize('tool', ['polars', 'pandas'])
@pytest.mark.parametrize('source', ['list', 'stores', 'a subset', 'geometries'])
def test_what_is_created(source, tool):
    """None by as_frame, bounds, a time filter or a slice, whatever the collection was held as"""
    shapes = _mix(200, layouts=('xy', 'xyz'))
    fc = {
        'list': lambda: FeatureCollection(shapes),
        'stores': lambda: _stored(shapes),
        'a subset': lambda: _stored(_mix(400, layouts=('xy',)))._subset(np.arange(100, 300)),
        'geometries': lambda: FeatureCollection.from_geopandas(FeatureCollection(shapes).to_geopandas()),
    }[source]()
    assert isinstance(fc._shapes, (list, LazyShapes))
    before = 0 if source == 'list' else _created(fc)
    held = fc.as_frame(tool)
    assert isinstance(held._shapes, LazyStored)
    assert source == 'list' or _created(fc) == before == 0
    results = [held, held[10:90:3], held.filter_by_dt(WINDOW), held.copy(), held.as_frame('light')]
    results += [held.as_frame('pandas'), held.as_frame('polars').lazy(), held.as_frame('polars').lazy().collect()]
    for each in results:
        each.bounds  # pylint: disable=pointless-statement
        assert _created(each) == 0
    assert _rows(held) == _rows(fc)


def test_a_list_keeps_its_shapes():
    shapes = _every(20)
    fc = FeatureCollection(shapes)
    held = fc.as_frame('polars')
    assert all(a is b for a, b in zip(fc, shapes))
    objects = held._shapes.geometry.objects()
    assert objects.any() and [a is b for a, b in zip(held, shapes)] == objects.tolist()


@pytest.mark.parametrize('holder', FRAMES)
def test_points_alone_are_a_point_store(holder):
    """However they came to be alone, so pipe takes them"""
    nan = GeoPoint(Coordinate(3, 4, float('nan')), dt=T0, properties={'id': 90, 'name': 'nan'})
    shapes = [*_mix(60, layouts=('xyz',)), nan]
    rows = [i for i, x in enumerate(shapes) if type(x) is GeoPoint]
    points = [shapes[i] for i in rows]
    mixed = HOLDERS[holder](FeatureCollection(shapes))
    for fc in (
        mixed.filter_by_predicate(lambda x: type(x) is GeoPoint), mixed._subset(rows),
        HOLDERS[holder](_stored(shapes)._subset(rows)), HOLDERS[holder](FeatureCollection(points)),
    ):
        assert isinstance(fc._shapes, LazyPoints) and isinstance(fc._shapes.points, PointStore)
        assert _rows(fc.pipe(lambda d: d)) == _rows(points)
        assert fc.to_polars()['longitude'].to_list() == [x.centroid.longitude for x in points]
    assert isinstance(mixed[:0]._shapes, LazyPoints) and len(mixed[:0].pipe(lambda d: d)) == 0
    assert isinstance(_stored([]).as_frame('polars')._shapes, LazyPoints)


@pytest.mark.parametrize('holder', HOLDERS)
def test_points_with_z_on_some(holder):
    shapes = [x for x in _mix(80) if type(x) is GeoPoint]
    listed, fc = FeatureCollection(shapes), HOLDERS[holder](FeatureCollection(shapes))
    assert isinstance(fc._shapes, LazyStored) and _rows(fc) == _rows(listed)
    for form in ('geostructures', 'wkt'):
        assert fc.to_polars(geometry_as=form).equals(listed.to_polars(geometry_as=form))
        assert fc.to_polars(geometry_as=form, lazy=True).collect().equals(listed.to_polars(geometry_as=form))
    if holder != 'light':
        with pytest.raises(ValueError, match='pipe takes points that all have Z .* only some of its points'):
            fc.pipe(lambda d: d)


def test_missing_properties_are_missing_values():
    circle = GeoCircle(Coordinate(1, 1), 50, properties={'a': 1})
    own = type('Mine', (GeoCircle,), {})(Coordinate(2, 2), 50, properties={'b': 'x'})
    fc = FeatureCollection([circle, LINE, own])
    held = fc.as_frame('polars')
    assert held['a'].to_list() == [1, None, None] and held['b'].to_list() == [None, None, 'x']
    assert held[0].properties == {'a': 1, 'id': None, 'name': None, 'b': None}
    # A shape held as itself keeps its own
    assert held[2] is own and own._properties == {'b': 'x'}


@pytest.mark.parametrize('kind', [GeoPoint, GeoLineString])
@pytest.mark.parametrize('chain', [
    ('light',), ('polars',), ('pandas',), ('polars', 'pandas'), ('polars', 'lazy', 'pandas')])
def test_missing_text_is_none(kind, chain):
    """Not pandas 3's NaN, which JSON has no word for and KML would write out"""
    shapes, properties = _mix(3, (kind,), ('xy',)), ({'name': 'a', 'on': True}, {}, {'name': 'c'})
    given = [x._copy_with(_properties=row) for x, row in zip(shapes, properties)]
    fc = FeatureCollection(given)
    for holder in chain:
        fc = HOLDERS[holder](fc)
    for each in (fc, fc[1:], fc.copy(), fc.as_frame('pandas'), fc.as_frame('light')):
        row = each[len(each) - 2]
        assert row._properties == {'name': None, 'on': None}
        text = json.dumps(each.to_geojson())
        assert 'NaN' not in text
        assert json.loads(text)['features'][len(each) - 2]['properties'].items() >= {'name': None, 'on': None}.items()
        written = each.to_fastkml_folder('x').features[len(each) - 2].extended_data.elements
        assert not {'name', 'on'} & {x.name for x in written}
    if chain[-1] == 'pandas' and kind is GeoPoint:
        piped = fc.pipe(lambda d: d.assign(name=d['name'].str.upper(), other=d['name']))
        assert [x.properties['other'] for x in piped] == ['a', None, 'c']
        assert fc['name'].isna().to_list() == [False, True, False]


def test_a_frame_read_keeps_its_missing_text():
    """As pandas' to_dict('records') gives it, before and after this"""
    frame = pd.DataFrame({'longitude': [0., 1.], 'latitude': [0., 1.], 'name': ['a', None]})
    fc = FeatureCollection.from_pandas(frame)
    want = frame[['name']].to_dict('records')
    assert repr([x.properties for x in fc]) == repr(want) and fc['name'].dtype == frame['name'].dtype
    read = FeatureCollection.from_geopandas(fc.to_geopandas())
    assert repr([x.properties for x in read]) == repr(want)


def test_the_data_is_what_the_shapes_say():
    """Shapes changed in place (deprecated) before as_frame, held as arrays or as geometries"""
    for make in (_stored, lambda x: FeatureCollection.from_geopandas(FeatureCollection(x).to_geopandas())):
        shapes = _mix(60, layouts=('xy',))
        fc = make(shapes)
        lines = [i for i, x in enumerate(shapes) if type(x) is GeoLineString]
        fc[lines[0]].set_property('name', 'changed')
        fc[lines[1]].set_dt(T0 + timedelta(days=9))
        fc[lines[2]].vertices = (Coordinate(50, 50), Coordinate(51, 51))
        held = fc.as_frame('polars')
        assert held['name'][lines[0]] == 'changed' and held[lines[1]].dt.start == T0 + timedelta(days=9)
        assert _rows(held) == _rows(fc) and held.bounds == FeatureCollection(list(fc)).bounds
        # And one changed beside the frame, once it moves on
        held[lines[3]].vertices = (Coordinate(-50, 50), Coordinate(-51, 51))
        for moved in (held.as_frame('pandas'), held.lazy(), held.as_frame('light'), held[lines[3]:]):
            assert 'LINESTRING(-50 50' in moved[lines[3] if len(moved) == 60 else 0].to_wkt().replace(', ', ',')


def test_a_changed_point_left_alone():
    fc = FeatureCollection([GeoPoint(Coordinate(1, 2)), LINE]).as_frame('polars')
    fc[0].coordinate = Coordinate(5, 6)
    assert isinstance(fc[:1]._shapes, LazyPoints)
    assert fc[:1].bounds == (5, 6, 5, 6) and fc[:1][0].coordinate == Coordinate(5, 6)


def test_a_geometry_no_shape_can_be_made_of():
    import shapely
    whole = shapely.box(0, 0, 1, 1)
    bad = shapely.multipolygons([whole, shapely.Polygon()])
    fc = FeatureCollection.from_shapely([whole, bad])
    with pytest.raises(IndexError):
        fc.as_frame('polars')
    assert len(fc[:1].as_frame('polars')) == 1


# --------------------------------------------------------- chains, and what leaves

@pytest.mark.parametrize('seed', range(12))
def test_random_chains(seed):
    rng = np.random.default_rng(seed)
    shapes = _every(150, seed=seed)
    fc, listed = FeatureCollection(shapes), _listed(shapes)
    moves = [*HOLDERS.values(), lambda x: x]
    for _ in range(12):
        fc = moves[rng.integers(len(moves))](fc)
        step, n = rng.integers(6), len(fc)
        if step == 0:
            first, last = sorted(rng.integers(0, n + 1, 2).tolist())
            change = lambda x, a=first // 4, b=max(last, n - 5): x[a:b]  # noqa: E731
        elif step == 1:
            change = lambda x: x[::-1]  # noqa: E731
        elif step == 2:
            hours = int(rng.integers(0, 60))
            window = TimeInterval(T0, T0 + timedelta(hours=100 + hours))
            change = lambda x, dt=window: x.filter_by_dt(dt)  # noqa: E731
        elif step == 3:
            query = GeoBox(Coordinate(-179, 85), Coordinate(float(rng.uniform(60, 179)), -85))
            change = lambda x, q=query: x.filter_by_intersection(q)  # noqa: E731
        elif step == 4:
            change = copy.copy
        else:
            change = lambda x: x.copy()  # noqa: E731
        fc, listed = change(fc), change(listed)
        assert _rows(fc) == _rows(listed)
        if not len(fc):
            break
        assert fc.bounds == listed.bounds


@pytest.mark.parametrize('holder', HOLDERS)
def test_pickle_and_copy(holder):
    shapes = _every(40)
    fc = HOLDERS[holder](FeatureCollection(shapes))
    for new in (pickle.loads(pickle.dumps(fc)), copy.copy(fc), copy.deepcopy(fc), fc.copy()):
        assert _holder_of(new) == holder and _rows(new) == _rows(shapes)


@pytest.mark.parametrize('holder', HOLDERS)
def test_a_subset_ships_its_own_rows(holder):
    shapes = _mix(2_000, layouts=('xy',))
    fc = HOLDERS[holder](FeatureCollection(shapes))
    rows = np.arange(0, 2_000, 100)
    part, alone = fc._subset(rows), HOLDERS[holder](FeatureCollection([shapes[i] for i in rows]))

    def _held(x):
        return [len(store) for store in x._shapes.geometry.stores]

    sizes = sorted(_held(alone))
    assert sorted(_held(part.copy())) == sizes and sum(sizes) == len(rows)
    assert sorted(_held(pickle.loads(pickle.dumps(part)))) == sizes
    if holder != 'lazy':
        # (A plan holds the frame it was made from)
        assert len(pickle.dumps(part)) < 1.2 * len(pickle.dumps(alone)) + 500
        assert len(part._shapes._source.properties) == len(rows)
    moved = part.as_frame('pandas' if holder == 'polars' else 'polars')
    assert len(moved) == len(rows) and sorted(_held(moved.copy())) == sizes


def test_a_plan_runs_only_for_its_data(monkeypatch):
    runs = []
    collect = _polars_io._collect
    monkeypatch.setattr(_polars_io, '_collect', lambda plan, **kwargs: runs.append(1) or collect(plan, **kwargs))
    shapes = _mix(60)
    fc = FeatureCollection(shapes).as_frame('polars').lazy()
    part = fc[5:50].filter_by_dt(WINDOW)
    part.bounds  # pylint: disable=pointless-statement
    part.to_shapely()
    assert part.lazy() is not part and len(part.lazy()) == len(part)
    plan = part.to_polars(lazy=True, geometry_as='wkt')
    assert not runs
    assert plan.collect().equals(FeatureCollection(shapes)[5:50].filter_by_dt(WINDOW).to_polars(geometry_as='wkt'))
    assert _rows(part.collect()) == _rows(FeatureCollection(shapes)[5:50].filter_by_dt(WINDOW))


# --------------------------------------------------------------- pipe, and errors

@pytest.mark.parametrize('holder', FRAMES)
def test_pipe_takes_points_only(holder):
    shapes = _mix(20)
    fc = HOLDERS[holder](FeatureCollection(shapes))
    called = []
    with pytest.raises(ValueError, match='pipe takes points only in this version') as error:
        fc.pipe(called.append)
    assert 'as_frame' not in str(error.value) and "to_polars(geometry_as='wkt')" in str(error.value)
    assert not called and _holder_of(fc) == holder and _rows(fc) == _rows(shapes)
    for form in ({}, {'lazy': True}):
        with pytest.raises(ValueError, match='points only in this version'):
            fc.to_polars(**form)


@pytest.mark.parametrize('holder', HOLDERS)
def test_pipe_and_a_class_of_points_of_ones_own(holder):
    own = type('Mine', (GeoPoint,), {})(Coordinate(2, 2), properties={'id': 1, 'name': 'a'})
    fc = HOLDERS[holder](FeatureCollection([own, own._copy_with()]))
    with pytest.raises((ValueError, AttributeError), match='plain GeoPoints only, and some of its'):
        fc.pipe(lambda d: d)


def test_saying_why_pipe_is_refused_creates_no_shape():
    shapely = pytest.importorskip('shapely')
    broken = shapely.multipolygons([shapely.box(0, 0, 1, 1), shapely.Polygon()])
    fc = FeatureCollection.from_shapely([shapely.Point(0, 0), broken])  # whose second shape cannot be made
    with pytest.raises(AttributeError, match='it holds other shapes'):
        fc.pipe(lambda d: d)
    assert not fc._shapes.created().any()

    lines = [shapely.Point(0, 0), shapely.Point(1, 1), shapely.LineString([(0, 0), (1, 1)])]
    for fc in (FeatureCollection.from_shapely(lines), FeatureCollection.from_shapely(lines).as_frame('polars')):
        with pytest.raises((ValueError, AttributeError), match='it holds other shapes'):
            fc.pipe(lambda d: d)
        assert _created(fc) == 0


@pytest.mark.parametrize('holder', HOLDERS)
@pytest.mark.parametrize('write', [lambda fc: fc.to_pandas(), lambda fc: fc.to_polars(geometry_as='wkt')])
def test_shapes_built_for_a_table_are_kept(write, holder):
    """But not beside a plan, which their data would run"""
    shapes = _mix(20)
    fc = HOLDERS[holder](FeatureCollection(shapes))
    write(fc)
    assert _created(fc) == (0 if holder == 'lazy' else len(shapes))
    assert _rows(fc) == _rows(shapes)


@pytest.mark.parametrize('holder', FRAMES)
def test_names_and_keys_say_pipe_takes_points_only(holder):
    fc = HOLDERS[holder](FeatureCollection([LINE]))
    points = HOLDERS[holder](FeatureCollection([GeoPoint(Coordinate(0, 0))]))
    note = 'pipe takes points only'
    for name in ('sort_values' if holder == 'pandas' else 'sort', 'columns'):
        with pytest.raises(AttributeError, match=note):
            getattr(fc, name)
        with pytest.raises(AttributeError) as error:
            getattr(points, name)
        assert note not in str(error.value)
    with pytest.raises(TypeError, match=note):
        fc[['id', 'name']]  # pylint: disable=pointless-statement
    with pytest.raises(TypeError, match=note):
        fc['speed'] = 1


def test_hints_without_a_frame():
    """as_frame is named where it would help: always for collect and lazy, for pipe only with points"""
    some_z = [GeoPoint(Coordinate(0, 0)), GeoPoint(Coordinate(0, 0, 1.0))]
    for shapes, why in (([LINE], 'points only'), (some_z, 'only some of its points')):
        for fc in (FeatureCollection(shapes), _stored(shapes)):
            with pytest.raises(AttributeError, match=r"use fc\.as_frame\('polars'\) first$"):
                fc.lazy()
            for ask in (lambda x: x.pipe(len), lambda x: x.group_by):
                with pytest.raises(AttributeError, match=why) as error:
                    ask(fc)
                assert 'as_frame' not in str(error.value)
    with pytest.raises(AttributeError, match=r"as_frame\('polars'\) first, and run the frame's methods through pipe"):
        FeatureCollection(some_z[:1]).group_by  # pylint: disable=pointless-statement


def test_kinds():
    fc = FeatureCollection(_mix(10))
    with pytest.raises(TypeError, match='holds a pandas frame'):
        fc.as_frame('pandas').lazy()
    with pytest.raises(TypeError, match='already collected'):
        fc.as_frame('polars').collect()
    for tool in ('polars', 'pandas'):
        held = fc.as_frame(tool)
        assert held.as_frame(tool) is held


@pytest.mark.parametrize('blocked, tool', [('polars', 'pandas'), ('pandas', 'polars'), ('shapely', 'polars'),
                                           ('shapely', 'pandas')])
def test_without_another_package(blocked, tool):
    code = f'''
import sys
sys.modules[{blocked!r}] = None
from geostructures import Coordinate, FeatureCollection, GeoCircle, GeoLineString
fc = FeatureCollection([GeoCircle(Coordinate(0, 0), 5, properties={{'a': 1}}),
                        GeoLineString([Coordinate(0, 0), Coordinate(1, 1)], properties={{'a': 2}})])
held = fc.as_frame({tool!r})
assert list(held) == list(fc) and held['a'].to_list() == [1, 2] and held.as_frame('light').bounds == fc.bounds
if {blocked!r} != 'shapely':
    try:
        fc.as_frame({blocked!r})
    except ImportError as exc:
        assert 'geostructures[{blocked}]' in str(exc), exc
    else:
        raise AssertionError
'''
    subprocess.run([sys.executable, '-c', code], check=True)


# ----------------------------------------------------------------------- in place

ADDS = {
    'append': lambda fc: fc.append(LINE),
    'extend': lambda fc: fc.extend([LINE, LINE]),
    'extend by a collection': lambda fc: fc.extend(FeatureCollection([LINE])),
    'insert': lambda fc: fc.insert(3, LINE),
    '+=': lambda fc: fc.__iadd__(LINE),
    'item': lambda fc: fc.__setitem__(2, LINE),
    'slice': lambda fc: fc.__setitem__(slice(2, 6), [LINE]),
}
REMOVALS = {
    'pop': lambda fc: fc.pop(4),
    'remove': lambda fc: fc.remove(fc[3]),
    'del': lambda fc: fc.__delitem__(slice(1, 30, 2)),
    'clear': lambda fc: fc.clear(),
    'an empty slice': lambda fc: fc.__setitem__(slice(2, 6), []),
    'nothing': lambda fc: fc.extend([]),
}


@pytest.mark.parametrize('holder', FRAMES)
@pytest.mark.parametrize('name', [*ADDS, *REMOVALS])
def test_in_place(name, holder):
    """Adding a shape drops the frame, with a warning; taking rows away keeps it"""
    shapes = _mix(40)
    fc, listed = HOLDERS[holder](FeatureCollection(shapes)), FeatureCollection(shapes)
    other = fc.copy()
    change = {**ADDS, **REMOVALS}[name]
    if holder == 'lazy':
        with pytest.raises(TypeError, match='cannot be changed in place'):
            change(fc)
    elif name in ADDS:
        with pytest.warns(FrameDroppedWarning, match='holds a frame beside shapes other than points') as record:
            change(fc)
        assert record[0].filename == __file__ or name == '+='
        assert isinstance(fc._shapes, list)
        change(listed)
    else:
        change(fc)
        change(listed)
        assert _holder_of(fc) == holder
    assert _rows(fc) == _rows(listed) and _rows(other) == _rows(shapes)


@pytest.mark.parametrize('kind', [FeatureCollection, Track])
@pytest.mark.parametrize('tool', ['polars', 'pandas'])
@pytest.mark.parametrize('of', [(GeoPoint,), tuple(MAKERS)], ids=['points', 'a mix'])
@pytest.mark.parametrize('change, error', [
    (lambda fc, x: fc.__setitem__(99, x), IndexError),
    (lambda fc, x: fc.__setitem__(slice(None, None, 2), [x]), ValueError),
    (lambda fc, x: fc.insert('x', x), TypeError),
    (lambda fc, x: fc.append(1), TypeError),
], ids=['item', 'slice', 'insert', 'no shape'])
def test_a_call_that_raises_changes_nothing(change, error, of, tool, kind, recwarn):
    fc = kind(_timed(_mix(20, of, ('xy',)))).as_frame(tool)
    if error is TypeError and not hasattr(fc, 'insert'):
        change = lambda fc, x: fc.append(1)  # noqa: E731
    held, rows = fc._shapes, _rows(fc)
    with pytest.raises(error):
        change(fc, _timed([LINE])[0])
    assert fc._shapes is held and _rows(fc) == rows
    assert not [x for x in recwarn if x.category is FrameDroppedWarning]


@pytest.mark.parametrize('tool', ['polars', 'pandas'])
def test_add(tool):
    shapes = _mix(20)
    fc = FeatureCollection(shapes).as_frame(tool)
    with pytest.warns(FrameDroppedWarning):
        both = fc + LINE
    assert _rows(both) == _rows([*shapes, LINE]) and _holder_of(fc) == tool
    # Onto points beside a frame, and onto arrays alone
    points = FeatureCollection([GeoPoint(Coordinate(0, 0), properties={'id': 1, 'name': 'p'})]).as_frame(tool)
    with pytest.warns(FrameDroppedWarning, match='GeoPoints without Z or M only'):
        points.extend(fc)
    assert _rows(points)[1:] == _rows(shapes)
    stored = _stored(shapes)
    stored.extend(fc)
    assert _rows(stored) == _rows([*shapes, *shapes])


def test_removing_most_rows_lets_them_go():
    fc = FeatureCollection(_mix(400)).as_frame('polars')
    del fc[10:]
    assert sum(map(len, fc._shapes.geometry.stores)) <= 20

"""
In-place methods on collections held in stores (step 4, phase 4.5c): each
against the same call on the same shapes in a list, with the collection still
held in stores, and no shape built for the rows already there.
"""
# pylint: disable=protected-access
import copy
from datetime import datetime, timedelta, timezone
import pickle

import numpy as np
import pytest

from geostructures import (
    Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPoint, GeoPolygon,
    GeoRing, MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon, Track
)
from geostructures import _stored_shapes
from geostructures._light_table import LightTable
from geostructures._object_store import ObjectStore
from geostructures._shapely_io import LazyPoints, ShapesRun
from geostructures._stored_shapes import LazyStored
from geostructures.time import TimeInterval, _TimeColumns
from tests.test_stored_holes_objects import (
    NAN, SQUARE, MyCircle, MyPoint, _answers, _every, _holed, _multis, _numbered, _objects, _whole_text
)
from tests.test_stored_mixed import _mix
from tests.test_stored_shapes import T0, _stored

N = 24


def _of(*kinds):
    return lambda n, seed: _mix(n, list(kinds), seed=seed)


def _nan_points(n, seed):
    rng = np.random.default_rng(seed)
    return _numbered([
        GeoPoint(Coordinate(x, y, NAN if i % 3 else 5.)) for i, (x, y) in enumerate(rng.uniform(-80, 80, (n, 2)).tolist())
    ])


# n shapes of each kind a store holds, of every layout unless it says so
MAKERS = {
    'points, xy': lambda n, seed: _mix(n, [GeoPoint], ['xy'], seed=seed),
    'points, xyzm': lambda n, seed: _mix(n, [GeoPoint], ['xyzm'], seed=seed),
    'points, NaN Z': _nan_points,
    'points': _of(GeoPoint),
    'lines': _of(GeoLineString),
    'polygons, xy': lambda n, seed: _mix(n, [GeoPolygon], ['xy'], seed=seed),
    'polygons': _of(GeoPolygon),
    'multipoints': _of(MultiGeoPoint),
    'multilinestrings': _of(MultiGeoLineString),
    'multipolygons': _of(MultiGeoPolygon),
    'boxes': _of(GeoBox),
    'circles': _of(GeoCircle),
    'ellipses': _of(GeoEllipse),
    'rings': _of(GeoRing),
    'holed': lambda n, seed: _holed(n, seed=seed),
    'multipolygons of any part': lambda n, seed: _multis(n, seed=seed),
    'objects': lambda n, seed: _numbered((_objects() * 3)[seed:seed + n]),
    'every kind': lambda n, seed: _numbered(_every(max(n, 8), seed=seed)[:n]),
}


def _remove(fc, given):
    fc.remove(given.first)


def _delete(item):
    def change(fc, given):
        del fc[item]
    return change


def _set(item, count=None):
    def change(fc, given):
        fc[item] = given.extra[0] if count is None else given.extra[:count]
    return change


def _iadd(fc, given):
    fc += given.extra
    fc += given.extra[0]


class _Given:  # pylint: disable=too-few-public-methods
    """What a change may take: shapes to add, and one the collection holds"""

    def __init__(self, extra, first):
        self.extra, self.first = extra, first


CHANGES = {
    'append': lambda fc, given: fc.append(given.extra[0]),
    'extend': lambda fc, given: fc.extend(given.extra),
    'extend with a generator': lambda fc, given: fc.extend(x for x in given.extra),
    'extend with nothing': lambda fc, given: fc.extend([]),
    'insert first': lambda fc, given: fc.insert(0, given.extra[0]),
    'insert': lambda fc, given: fc.insert(5, given.extra[0]),
    'insert, negative': lambda fc, given: fc.insert(-3, given.extra[0]),
    'insert past the end': lambda fc, given: fc.insert(1_000, given.extra[0]),
    'pop': lambda fc, given: fc.pop(),
    'pop, negative': lambda fc, given: fc.pop(-4),
    'remove': _remove,
    'clear': lambda fc, given: fc.clear(),
    'delete': _delete(0),
    'delete, numpy': _delete(np.int64(-2)),
    'delete slice': _delete(slice(3, 9)),
    'delete steps': _delete(slice(None, None, -3)),
    'delete nothing': _delete(slice(9, 3)),
    'delete all': _delete(slice(None)),
    'set': _set(3),
    'set, negative': _set(-1),
    'set slice, longer': _set(slice(2, 4), 5),
    'set slice, shorter': _set(slice(2, 12), 3),
    'set slice, empty': _set(slice(4, 4), 2),
    'set steps': _set(slice(0, 8, 2), 4),
    'set steps back': _set(slice(8, 0, -2), 4),
    'set geoshapes': lambda fc, given: setattr(fc, 'geoshapes', given.extra),
    '+=': _iadd,
}


def _state(fc):
    """What a collection holds, as text (a NaN equals nothing)"""
    out = {
        'shapes': [_whole_text(x) for x in fc], 'dt': [x.dt for x in fc], 'properties': [x.properties for x in fc],
        'row properties': fc._row_properties(), 'm': fc._rows_with_m(),
        'has dt': fc._columns.has_dt.tolist(), 'starts': fc._columns.starts.tolist(),
        'points': [x.tolist() for x in map(np.nan_to_num, fc._columns._points)],
        'envelopes': fc._columns.envelopes.tolist(),
    }
    if len(fc):
        out['bounds'] = fc.bounds
    return out


def _alike(fc, listed):
    """fc holds what listed does, the same objects where they are given ones"""
    assert _state(fc) == _state(listed)
    assert _state(pickle.loads(pickle.dumps(fc))) == _state(listed)
    assert _state(fc.copy()) == _state(listed)


def _built(monkeypatch):
    """A list that takes each row that a shape is built for from now on"""
    built = []
    for cls in (LazyPoints, LazyStored):
        def shape(self, row, before=cls._shape):
            if not self.created()[row]:
                built.append(row)
            return before(self, row)

        monkeypatch.setattr(cls, '_shape', shape)
    return built


def _held_in_stores(fc):
    return isinstance(fc._shapes, (LazyStored, LazyPoints))


# ------------------------------------------------------------- against a list

@pytest.mark.parametrize('cls', [FeatureCollection, Track])
@pytest.mark.parametrize('kind', MAKERS)
def test_each_method_gives_what_a_list_does(monkeypatch, kind, cls):
    shapes, others = MAKERS[kind](N, 0), MAKERS['every kind'](6, 3)
    if cls is Track:
        shapes, others = (
            [_timed(x, (7 * i) % 11) for i, x in enumerate(each)] for each in (shapes, others)
        )
    for name, change in CHANGES.items():
        if cls is Track and name.startswith('insert'):
            continue
        for extra in (MAKERS[kind](6, 5) if cls is FeatureCollection else shapes[:3] + shapes[5:8], others):
            fc, listed = _stored(shapes, cls), cls(shapes)
            fc.bounds, listed.bounds, fc._columns.envelopes  # pylint: disable=pointless-statement,expression-not-assigned
            given = _Given(list(extra), listed[4])
            built = _built(monkeypatch)
            change(fc, given)
            # The one popped, and those at the place of the one removed (any before it, for
            # multipolygons with curved parts, whose bounds the geodesic algorithm changes)
            assert len(built) <= {'pop': 1, 'pop, negative': 1, 'remove': 5}.get(name, 0), name
            monkeypatch.undo()
            change(listed, given)
            assert _held_in_stores(fc), name
            assert [i for i, x in enumerate(fc) if x is not listed[i] and any(x is y for y in given.extra)] == [], name
            _alike(fc, listed)


def _timed(shape, hours):
    new = copy.copy(shape)
    new.__dict__['dt'] = TimeInterval(T0 + timedelta(hours=hours), T0 + timedelta(hours=hours))
    return new


@pytest.mark.parametrize('kind', MAKERS)
def test_many_changes_in_turn(kind):
    """At random, with some of the shapes created, some not, and parents left as they were"""
    rng = np.random.default_rng(8)
    shapes, spare = MAKERS[kind](N, 0), [*MAKERS[kind](N, 5), *MAKERS['every kind'](N, 3)]
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    names = [x for x in CHANGES if x not in ('clear', 'delete all', 'set geoshapes', 'delete slice')]
    for step in range(60):
        name = names[rng.integers(len(names))]
        if len(listed) < 15:
            name = 'extend'
        extra = [spare[i] for i in rng.integers(len(spare), size=6)]
        parent, before = fc[:], list(listed)
        i = int(rng.integers(len(listed)))
        assert _whole_text(fc[i]) == _whole_text(listed[i])
        kept = fc[i]
        for each in (fc, listed):
            CHANGES[name](each, _Given(extra, listed[4]))
        assert _held_in_stores(fc)
        for j, x in enumerate(listed):
            if x is before[i] and sum(y is x for y in before) == 1 and not any(x is y for y in extra):
                assert fc[j] is kept
        if step % 10 == 0:
            _alike(fc, listed)
            assert [_whole_text(x) for x in parent] == [_whole_text(x) for x in before]
    _alike(fc, listed)
    if isinstance(fc._shapes, LazyStored):
        geometry = fc._shapes.geometry
        assert sum(map(len, geometry.stores)) <= 2 * len(fc)


@pytest.mark.parametrize('kind', MAKERS)
def test_outputs_after_changes(kind, tmp_path):
    for package in ('shapely', 'geopandas', 'polars', 'pandas', 'pyproj'):
        pytest.importorskip(package)
    shapes, extra = MAKERS[kind](N, 0), MAKERS[kind](6, 5)
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    for each in (fc, listed):
        each.append(extra[0])
        del each[3:6]
        each[2] = extra[1]
        each.insert(1, extra[2])
    expected = _answers(listed, tmp_path)
    for name, value in _answers(fc, tmp_path).items():
        assert value == expected[name], name


@pytest.mark.parametrize('cls', [FeatureCollection, Track])
def test_errors_are_a_lists(cls):
    shapes = [_timed(x, i) for i, x in enumerate(MAKERS['polygons, xy'](5, 0))]
    fc, listed = _stored(shapes, cls), cls(shapes)

    def of(change):
        found = []
        for each in (fc, listed):
            with pytest.raises((IndexError, TypeError, ValueError)) as error:
                change(each)
            found.append(error)
            assert [_whole_text(x) for x in each] == [_whole_text(x) for x in shapes]
        assert found[0].type is found[1].type
        return [str(x.value) for x in found]

    changes = [
        lambda x: x.pop(5), lambda x: x.append(4), lambda x: x.extend([shapes[0], 4]),
        lambda x: x.__delitem__(-6), lambda x: x.__delitem__('id'), lambda x: x.__setitem__(7, shapes[0]),
        lambda x: x.__setitem__(slice(0, 4, 2), shapes[:3]),
    ]
    if cls is Track:
        changes += [lambda x: x.append(GeoPoint(Coordinate(1, 1))), lambda x: x.extend(_stored([GeoPolygon(SQUARE)]))]
    for change in changes:
        mine, theirs = of(change)
        assert mine == theirs
    of(lambda x: x.remove(GeoPoint(Coordinate(1, 1), dt=T0)))
    for each in (fc, listed):
        each.clear()
        with pytest.raises(IndexError, match='pop from empty list'):
            each.pop()


# ------------------------------------------------------ what is held afterwards

def test_a_shape_goes_into_its_store():
    fc = _stored(MAKERS['polygons, xy'](10, 0))
    held = fc._shapes.geometry.stores[0]
    fc.append(GeoPolygon(SQUARE))
    assert [len(x) for x in fc._shapes.geometry.stores] == [11]
    fc.append(MyCircle(Coordinate(1, 1), 5))
    fc.append(GeoCircle(Coordinate(1, 1), 5))
    fc.append(GeoCircle(Coordinate(1, 1), 6))
    assert [(type(x).__name__, len(x)) for x in fc._shapes.geometry.stores] == [
        ('PolygonStore', 11), ('ObjectStore', 1), ('CircleStore', 2),
    ]
    assert len(held) == 10


def test_a_large_store_is_not_copied(monkeypatch):
    monkeypatch.setattr(_stored_shapes, '_SMALL', 4)
    shapes, extra = MAKERS['polygons, xy'](40, 0), MAKERS['polygons, xy'](30, 5)
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    held = fc._shapes.geometry.stores[0]
    for shape in extra[:6]:
        fc.append(shape)
        listed.append(shape)
    # Added to the last store of its type while that is small
    assert fc._shapes.geometry.stores[0] is held
    assert [len(x) for x in fc._shapes.geometry.stores] == [40, 6]
    del fc[0], listed[0]
    assert fc._shapes.geometry.stores[0] is held
    other = _stored(extra)
    taken = other._shapes.geometry.stores[0]
    fc.extend(other)
    listed.extend(extra)
    assert [len(x) for x in fc._shapes.geometry.stores] == [40, 6, 30] and fc._shapes.geometry.stores[2] is taken
    _alike(fc, listed)
    # One of each kind again, once most of what they hold is gone
    del fc[:60], listed[:60]
    assert [len(x) for x in fc._shapes.geometry.stores] == [len(fc)]
    _alike(fc, listed)


def test_many_stores_are_made_one_of_each_kind(monkeypatch):
    monkeypatch.setattr(_stored_shapes, '_SMALL', 0)
    monkeypatch.setattr(_stored_shapes, '_MANY', 9)
    fc, listed, most = _stored(MAKERS['every kind'](N, 0)[:4]), FeatureCollection(MAKERS['every kind'](N, 0)[:4]), 0
    for shape in MAKERS['every kind'](N, 5) + MAKERS['lines'](N, 5) + _objects():
        for each in (fc, listed):
            each.insert(2, shape)
        most = max(most, len(fc._shapes.geometry.stores))
    kinds = [(type(x), x.layout) for x in fc._shapes.geometry.stores]
    assert most < len(fc) and len(kinds) < len(set(kinds)) + 9
    _alike(fc, listed)


def test_a_subset_of_a_large_collection_lets_it_go():
    parent = _stored(MAKERS['lines'](300, 0))
    subset = parent[:5]
    subset.append(parent[7])
    assert sum(map(len, subset._shapes.geometry.stores)) == 6
    assert subset[5] is parent[7] and len(parent) == 300


def test_arrays_stay_read_only():
    fc = _stored(MAKERS['every kind'](N, 0))
    fc.extend(MAKERS['every kind'](N, 5))
    for store in fc._shapes.geometry.stores:
        arrays = [getattr(store, x, None) for x in ('coords', 'offsets', 'ring_offsets', 'longitudes', 'latitudes')]
        for array in [x for x in (*arrays, *getattr(store, 'columns', ())) if x is not None]:
            with pytest.raises(ValueError):
                array.flags.writeable = True


def test_points_stay_points():
    points = MAKERS['points, xy'](10, 0)
    fc = _stored(points)
    fc.append(GeoPoint(Coordinate(1, 2)))
    assert isinstance(fc._shapes, LazyPoints)
    # One with Z, or another shape: each in its own store
    fc.append(GeoPoint(Coordinate(1, 2, 3)))
    fc.append(MyPoint(Coordinate(1, 2)))
    assert isinstance(fc._shapes, LazyStored) and len(fc._shapes.geometry.stores) == 3
    # Emptied, it holds whatever comes next
    fc.clear()
    fc.extend(points)
    assert isinstance(fc._shapes, LazyPoints)


def test_points_with_a_nan_z_in_their_store():
    """As from_ragged_array reads them: added to, taken from, and put beside other shapes"""
    coords = np.array([[1., 2., NAN], [3., 4., 5.], [6., 7., NAN]])
    fc = FeatureCollection.from_ragged_array(0, coords)
    fc.extend([GeoPoint(Coordinate(1, 1, NAN)), GeoPoint(Coordinate(1, 1, 2))])
    assert isinstance(fc._shapes, LazyPoints)
    fc.extend([])
    fc.append(GeoPolygon(SQUARE))
    del fc[1]
    expected = [
        GeoPoint(Coordinate(1, 2, NAN)), GeoPoint(Coordinate(6, 7, NAN)), GeoPoint(Coordinate(1, 1, NAN)),
        GeoPoint(Coordinate(1, 1, 2)), GeoPolygon(SQUARE),
    ]
    for _ in range(2):
        assert str(_state(fc)) == str(_state(FeatureCollection(expected)))
        GeoPoint(Coordinate(1, 1)).set_property('any', 1)


def test_a_list_and_geometries_of_a_frame_are_changed_as_before():
    gpd = pytest.importorskip('geopandas')
    listed = FeatureCollection([GeoPolygon(SQUARE)])
    listed.extend(_stored([GeoPolygon(SQUARE)] * 2))
    read = FeatureCollection.from_geopandas(gpd.GeoDataFrame(geometry=listed.to_shapely()))
    read.append(GeoPolygon(SQUARE))
    assert isinstance(listed._shapes, list) and isinstance(read._shapes, list)
    assert len(listed) == 3 and len(read) == 4


def test_points_read_with_names_keep_them():
    pl = pytest.importorskip('polars')
    times = [T0 + timedelta(days=i) for i in range(4)]
    frame = pl.DataFrame({'id': range(4), 'when': times, 'x': [0., 1, 2, 3], 'y': [0., 1, 2, 3]})
    fc = FeatureCollection.from_polars(frame, 'when', 'when', 'x', 'y').as_frame('light')
    columns = fc.to_polars().columns
    assert columns == ['id', 'when', 'geometry_type', 'x', 'y']
    fc.append(GeoPoint(Coordinate(9, 9), dt=T0, properties={'id': 9}))
    del fc[0]
    assert isinstance(fc._shapes, LazyPoints) and fc.to_polars().columns == columns
    assert fc.to_polars()['id'].to_list() == [1, 2, 3, 9]


def test_properties_that_are_not_a_table():
    listed = [{'id': i} for i in range(4)]
    for lazy in (
        LazyPoints(np.arange(4.), np.arange(4.), properties=listed),
        LazyStored.from_lines(np.arange(16.).reshape(8, 2), np.arange(0, 9, 2), properties=listed),
        LazyPoints(np.arange(4.), np.arange(4.)),
    ):
        fc = FeatureCollection._from_lazy(lazy)
        before = [x.properties for x in fc]
        fc.append(GeoPoint(Coordinate(1, 1), properties={'name': 'a'}))
        del fc[1]
        assert [x.properties for x in fc] == [before[0], *before[2:], {'name': 'a'}]


def test_a_column_no_row_has_is_dropped():
    pytest.importorskip('polars')
    fc = _stored([GeoPoint(Coordinate(i, i), properties={'id': i}) for i in range(4)])
    fc.append(GeoPoint(Coordinate(9, 9), properties={'name': 'a'}))
    assert fc.to_polars().columns[:2] == ['id', 'name']
    fc.pop()
    assert 'name' not in fc.to_polars().columns
    assert fc.to_polars()['id'].to_list() == [0, 1, 2, 3]


# ----------------------------------------------------------------------- adding

@pytest.mark.parametrize('cls', [FeatureCollection, Track])
@pytest.mark.parametrize('kind', ['points, xy', 'polygons', 'every kind'])
def test_add(monkeypatch, kind, cls):
    shapes, extra = ([_timed(x, i % 5) for i, x in enumerate(MAKERS[kind](n, n))] for n in (N, 6))
    fc, listed, other = _stored(shapes, cls), cls(shapes), _stored(extra, cls)
    given = other[1]
    built = _built(monkeypatch)
    totals = [fc + other, fc + extra[0]]
    fc.extend(other)
    assert not built
    monkeypatch.undo()
    assert any(x is given for x in totals[0]) and any(x is given for x in fc)
    for total, expected in ((totals[0], listed + cls(extra)), (totals[1], listed + extra[0]), (fc, listed + cls(extra))):
        assert _held_in_stores(total)
        _alike(total, expected)


def test_adding_a_collection_that_holds_a_frame():
    pytest.importorskip('polars')
    points = MAKERS['points, xy'](6, 0)
    fc, framed = _stored(MAKERS['polygons, xy'](4, 0)), FeatureCollection(points, as_frame='polars')
    fc.extend(framed)
    assert _held_in_stores(fc) and list(fc)[4:] == points


# ---------------------------------------------------------------------- looking up

@pytest.mark.parametrize('kind', MAKERS)
def test_index_of_each_shape(monkeypatch, kind):
    shapes = MAKERS[kind](N, 0)
    shapes += shapes[3:5]
    for i, shape in enumerate(shapes):
        fc = _stored(shapes)
        built = _built(monkeypatch)
        same = [j for j, x in enumerate(shapes) if x is shape or x == shape]
        assert fc._shapes.index(shape) == same[0], i
        assert fc._shapes.index(shape, same[-1]) == same[-1]
        if type(shape) is not MultiGeoPolygon and _stored_shapes._shape_rows(shape).store is not ObjectStore:
            assert len(built) <= len(shapes) / 2
        monkeypatch.undo()


def test_index_among_shapes_changed_in_place():
    for make in (lambda x: GeoPoint(Coordinate(x, 1)), lambda x: GeoCircle(Coordinate(x, 1), 5)):
        fc = _stored([make(i) for i in range(5)])
        fc[2].__setattr__('coordinate' if type(fc[2]) is GeoPoint else 'center', Coordinate(50, 1))
        assert fc._shapes.index(make(50)) == 2
        fc.remove(make(50))
        assert len(fc) == 4
        with pytest.raises(ValueError, match='not in the collection'):
            fc.remove(make(2))
    with pytest.raises(ValueError):
        _stored([GeoPolygon(SQUARE)])._shapes.index('a')
    with pytest.raises(ValueError):
        _stored([GeoPoint(Coordinate(1, 1))])._shapes.index('a')


# ------------------------------------------ shapes changed in place (deprecated)

DAY = TimeInterval(datetime(2021, 5, 1, tzinfo=timezone.utc), datetime(2021, 5, 2, tzinfo=timezone.utc))


@pytest.mark.parametrize('kind', MAKERS)
def test_times_follow_a_shape_given_another(kind):
    for package in ('polars', 'pandas'):
        pytest.importorskip(package)
    shapes = MAKERS[kind](N, 0)
    if kind.startswith('points,'):
        # (Those of a LazyPoints are followed once it is next changed in place)
        shapes = [*shapes, GeoPolygon(SQUARE)]
    fc = _stored(copy.deepcopy(shapes))
    listed = FeatureCollection(list(fc))
    fc.to_polars(geometry_as='wkt')
    fc[1].dt, fc[3].dt, fc[2].dt = DAY, None, TimeInterval(DAY.start, DAY.start)
    mine, theirs = fc._subset(np.arange(1, 9)), FeatureCollection(listed.geoshapes[1:9])
    for a, b in ((mine, theirs), (pickle.loads(pickle.dumps(fc)), listed), (fc.copy(), listed), (fc, listed)):
        assert a.to_polars(geometry_as='wkt').to_dicts() == b.to_polars(geometry_as='wkt').to_dicts()
        assert str(a.to_pandas().to_dict('records')) == str(b.to_pandas().to_dict('records'))
        assert a._columns.starts.tolist() == b._columns.starts.tolist()


def test_the_time_of_an_object_never_asked_for():
    """Held as itself, it may be changed by whoever made it"""
    mine = MyPoint(Coordinate(1, 1), dt=T0)
    fc = _stored([mine, GeoPolygon(SQUARE)])
    mine.dt = DAY
    assert fc._shapes.time_columns().interval(0) == DAY
    # What is no interval is left to whoever set it
    mine.dt = 'noon'
    assert fc._shapes.time_columns().interval(0) == DAY


@pytest.mark.parametrize('kind', ['points, xy', 'polygons', 'circles', 'multipolygons', 'holed', 'every kind'])
@pytest.mark.parametrize('change', ['append', 'delete', 'insert', 'set'])
def test_a_change_after_shapes_were_changed_in_place(kind, change):
    def made():
        shapes = MAKERS[kind](N, 0)
        for x in shapes[4:6]:
            x.__dict__['_properties'] = {'id': 4, 'list': np.arange(3)}
        return shapes

    fc, listed = _stored(made()), FeatureCollection(made())
    extra = GeoPolygon(SQUARE)
    for each in (fc, listed):
        for i, shape in enumerate(list(each)[2:8]):
            if i % 2:
                shape.set_property('seen', i)
            else:
                shape.dt = DAY
            for name in ('coordinate', 'center', 'nw_bound'):
                if i > 2 and name in vars(shape):
                    shape.__setattr__(name, Coordinate(-20 - i, 85, 4. if i > 3 else None))
            if i > 2 and isinstance(shape, GeoPolygon):
                shape.outline = GeoPolygon(SQUARE).outline
            if i > 2 and isinstance(shape, MultiGeoPolygon):
                shape.geoshapes = (GeoPolygon(SQUARE), GeoBox(Coordinate(3, 4), Coordinate(4, 3)))
        CHANGES[change](each, _Given([extra], None))
    assert _held_in_stores(fc)
    assert [str(x.properties) for x in fc] == [str(x.properties) for x in listed]
    assert str(_state(fc)) == str(_state(listed))
    # And once more after it
    for each in (fc, listed):
        each[-1].dt = DAY
        each.append(extra)
    assert str(_state(fc)) == str(_state(listed))


def test_a_point_given_another_array_as_a_property():
    fc = _stored([GeoPoint(Coordinate(i, i), properties={'v': np.arange(3)}) for i in range(3)])
    fc[1].set_property('v', np.arange(3) + 5)
    fc.append(GeoPoint(Coordinate(9, 9)))
    assert isinstance(fc._shapes, LazyPoints)
    assert fc._shapes._source.properties[1]['v'].tolist() == [5, 6, 7]


def test_unpickled_shapes_are_not_taken_for_changed_ones():
    """Though they hold no arrays, and some other shape is changed in place"""
    fc = _stored(MAKERS['every kind'](N, 0))
    list(fc)  # pylint: disable=expression-not-assigned
    back = pickle.loads(pickle.dumps(fc))
    GeoPoint(Coordinate(1, 1)).set_property('any', 1)
    assert back._shapes.changed() == fc._shapes.changed() == []
    # An added shape made of Coordinates holds none either
    fc.append(GeoPolygon(SQUARE, holes=[GeoPolygon([Coordinate(1, 1), Coordinate(2, 1), Coordinate(2, 2), Coordinate(1, 1)])]))
    GeoPoint(Coordinate(1, 1)).set_property('any', 1)
    assert fc._shapes.changed() == []


def test_looking_for_changes_builds_nothing(monkeypatch):
    shapes = [*_mix(60), *_holed(30), *_multis(30)]
    fc = _stored(shapes)
    list(fc)  # pylint: disable=expression-not-assigned
    GeoPoint(Coordinate(1, 1)).set_property('any', 1)
    monkeypatch.setattr(_stored_shapes.StoredGeometry, 'shape', None)
    assert fc._shapes.changed() == []


@pytest.mark.parametrize('of, to', [
    (GeoBox(Coordinate(0, 1), Coordinate(1, 0)), {'se_bound': Coordinate(2, 0)}),
    (GeoBox(Coordinate(0, 1), Coordinate(1, 0)), {'se_bound': Coordinate(1, 0, 5)}),
    (GeoCircle(Coordinate(0, 1), 5), {'radius': 6}),
    (GeoCircle(Coordinate(0, 1), 5), {'holes': (GeoCircle(Coordinate(0, 1), 1),)}),
    (GeoCircle(Coordinate(0, 1), 5, holes=[GeoCircle(Coordinate(0, 1), 1)]), {'holes': ()}),
    (GeoPolygon(SQUARE, holes=[GeoBox(Coordinate(0, 1), Coordinate(1, 0))]),
     {'holes': (GeoCircle(Coordinate(0, 1), 1),)}),
    (GeoPolygon(SQUARE), {'holes': (GeoPolygon(SQUARE),)}),
    (GeoPolygon(SQUARE, holes=[GeoPolygon(SQUARE)]), {'holes': ()}),
    (MultiGeoPoint([GeoPoint(Coordinate(0, 1))] * 2), {'geoshapes': (GeoPoint(Coordinate(0, 1)),)}),
    (MultiGeoPoint([GeoPoint(Coordinate(0, 1))] * 2), {'geoshapes': (MyPoint(Coordinate(0, 1)),) * 2}),
    (MultiGeoPolygon([GeoPolygon(SQUARE)] * 2), {'geoshapes': (GeoPolygon(SQUARE),)}),
    (MultiGeoPolygon([GeoPolygon(SQUARE)]), {'geoshapes': (GeoBox(Coordinate(0, 1), Coordinate(1, 0)),)}),
])
def test_what_counts_as_changed(of, to):
    fc = _stored([of._copy_with(), GeoPoint(Coordinate(5, 5))])
    (name, value), = to.items()
    fc[0].dt = DAY
    assert fc._shapes.changed() == []
    fc[0].__setattr__(name, value)
    assert fc._shapes.changed() == [0]


# ---------------------------------------------------------------- tables and times

ROWS = {
    'int': [1, 2], 'big int': [1, 2 ** 70], 'bool': [True, False], 'float': [1.5, 2.5], 'NaN': [1.5, NAN],
    'float or None': [1.5, None], 'NaN or None': [NAN, None], 'string': ['a', 'b'], 'string or None': ['a', None],
    'datetime': [datetime(2020, 1, 1), datetime(2020, 1, 2)], 'datetime or None': [datetime(2020, 1, 1), None],
    'aware': [T0, T0], 'nested': [{'a': 1}, [2]], 'absent': [..., ...], 'int or absent': [1, ...],
    'float or absent': [1.5, ...], 'NaN or absent': [NAN, ...], 'string or absent': ['a', ...], 'none': [None, None],
}


@pytest.mark.parametrize('first', ROWS)
@pytest.mark.parametrize('second', ROWS)
def test_tables_joined_equal_one_made_of_every_row(first, second):
    rows = [{'k': i} if x is ... else {'k': i, 'v': x} for i, x in enumerate([*ROWS[first], *ROWS[second]])]
    joined, whole = LightTable.from_rows(rows[:2]).concat(LightTable.from_rows(rows[2:])), LightTable.from_rows(rows)
    assert str(list(joined)) == str(list(whole)) == str(rows)
    assert str(joined.rows(range(4))) == str(rows)
    assert joined.columns == whole.columns and {x: y.dtype for x, y in joined.frame.items() if x == 'k'} == {
        x: y.dtype for x, y in whole.frame.items() if x == 'k'
    }
    assert [type(x.get('v')) for x in joined] == [type(x.get('v')) for x in rows]


def test_tables_of_no_rows():
    table, empty = LightTable.from_rows([{'a': 1}]), LightTable({}, {}, 0)
    assert table.concat(empty) is table and empty.concat(table) is table
    assert table.used() is table


def test_times_held():
    zone = timezone(timedelta(hours=1))
    times = _TimeColumns.from_intervals([DAY, None])
    assert times.holds(0, DAY) and times.holds(1, None)
    assert not times.holds(0, None) and not times.holds(1, DAY)
    assert not times.holds(0, TimeInterval(DAY.start.astimezone(zone), DAY.end))
    assert not _TimeColumns.from_intervals([DAY]).holds(0, None)


# ------------------------------------------------------- positions, as a list reads them

@pytest.mark.parametrize('cls', [FeatureCollection, Track])
@pytest.mark.parametrize('index', ['1', 1.7, None, [1]])
@pytest.mark.parametrize('kind', ['points, xy', 'lines'])
def test_a_position_that_is_no_integer(kind, index, cls):
    shapes = [x for x in MAKERS[kind](N, 0) if x.dt]
    extra = shapes[0]
    fc, listed = _stored(shapes, cls), cls(shapes)
    before = _state(fc)
    calls = [lambda x: x.pop(index), _delete(index), lambda x: x.__setitem__(index, extra)]
    if cls is FeatureCollection:
        calls.append(lambda x: x.insert(index, extra))
    for call in calls:
        messages = []
        for given in (fc, listed):
            with pytest.raises(TypeError) as error:
                call(given) if call is not calls[1] else call(given, None)
            messages.append(str(error.value))
        assert messages[0] == messages[1]
    assert _state(fc) == before


@pytest.mark.parametrize('index', [np.array(1), np.int32(-2), True])
def test_a_position_that_reads_as_an_integer(index):
    shapes = MAKERS['lines'](N, 0)
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    for x in (fc, listed):
        del x[index]
        x[index] = shapes[0]
        x.insert(index, shapes[1])
        x.pop(index)
    _alike(fc, listed)


# --------------------------------------------------- points changed in place, followed

def _points_of(layout='xy', n=6):
    return _stored(MAKERS['points, ' + layout](n, 0))


POINT_CHANGES = {
    'place': lambda x: setattr(x, 'coordinate', Coordinate(85, 85)),
    'place, with Z': lambda x: setattr(x, 'coordinate', Coordinate(85, 85, 3.)),
    'time': lambda x: setattr(x, 'dt', TimeInterval(T0 + timedelta(days=900), T0 + timedelta(days=901))),
    'no time': lambda x: setattr(x, 'dt', None),
    'property': lambda x: x.set_property('id', 'text'),
    'property of another type': lambda x: x.set_property('id', 1.0),
    'new property': lambda x: x.set_property('zzz', float('nan')),
}


def _outputs(fc):
    """Every output that reads a collection's arrays"""
    out = {
        'bounds': fc.bounds, 'm': fc._rows_with_m(), 'geojson': fc.to_geojson(),
        'starts': fc._columns.starts.tolist(), 'has dt': fc._columns.has_dt.tolist(),
        'ragged': [np.nan_to_num(x).tolist() for x in (fc.to_ragged_array()[1],)],
        'shapely': [x.wkt for x in fc.to_shapely()],
    }
    polars, pandas = fc.to_polars(geometry_as='wkt'), fc.to_pandas()
    out['polars'] = repr({name: polars[name].to_list() for name in sorted(polars.columns)})
    out['schema'] = {name: str(kind) for name, kind in polars.schema.items()}
    out['pandas'] = repr({name: (pandas[name].dtype, pandas[name].tolist()) for name in sorted(pandas.columns)})
    out['geopandas'] = repr(sorted(fc.to_geopandas().to_dict('list').items()))
    return out


@pytest.mark.filterwarnings('ignore')
@pytest.mark.parametrize('rows', ['one', 'every'])
@pytest.mark.parametrize('first', ['nothing', 'append', 'pop'])
@pytest.mark.parametrize('change', POINT_CHANGES)
@pytest.mark.parametrize('layout', ['xy', 'xyzm'])
def test_outputs_follow_a_point_changed_in_place(layout, change, first, rows):
    for name in ('polars', 'pandas', 'geopandas'):
        pytest.importorskip(name)
    fc = _points_of(layout)
    if first == 'append':
        fc.append(MAKERS['points, ' + layout](1, 5)[0])
    elif first == 'pop':
        fc.pop()
    for shape in list(fc) if rows == 'every' else [fc[-1]]:
        POINT_CHANGES[change](shape)
    given = list(fc)
    assert _outputs(fc) == _outputs(FeatureCollection(given))
    # The shapes are the same, and are followed again
    assert all(x is y for x, y in zip(fc, given))
    fc[0].set_property('id', -7)
    assert fc.to_polars()['id'].to_list()[0] in (-7, '-7')


@pytest.mark.filterwarnings('ignore')
def test_arrays_worked_out_after_the_change_follow_it():
    fc = _points_of()
    del fc[3:]
    columns, shape = fc._columns, fc[2]
    shape.coordinate, shape.dt = Coordinate(85, 85), None
    assert columns.bounds() == FeatureCollection(list(fc)).bounds and not columns.has_dt[2]
    assert fc._shapes.unchanged_geometries().tolist() == [True, True, False]


@pytest.mark.filterwarnings('ignore')
def test_points_left_of_a_mix_follow_a_change():
    shapes = [*MAKERS['points, xy'](5, 0), *MAKERS['lines'](5, 0)]
    fc = _stored(shapes)
    fc[1].coordinate = Coordinate(85, 85)
    fc[2].set_property('id', 99)
    del fc[4:]
    assert isinstance(fc._shapes, LazyPoints)
    assert fc.bounds == FeatureCollection(list(fc)).bounds
    assert fc.to_geojson() == FeatureCollection(list(fc)).to_geojson()


@pytest.mark.filterwarnings('ignore')
def test_a_pickled_point_changed_in_place():
    fc = _points_of()
    fc[1].coordinate = Coordinate(85, 85)
    copied = pickle.loads(pickle.dumps(fc))
    assert copied._columns._points[1][1] == 85 and copied.bounds == FeatureCollection(list(fc)).bounds


@pytest.mark.filterwarnings('ignore')
@pytest.mark.parametrize('kind', ['points, xy', 'lines'])
def test_a_change_is_looked_for_once(monkeypatch, kind):
    shapes = MAKERS[kind](N, 0)
    fc = _stored(shapes)
    fc[3].coordinate = Coordinate(1, 1)  # (of a line, an attribute of its own)
    fc[4].set_property('id', 5)
    list(fc)
    looked = []
    cls = type(fc._shapes)
    before = cls._differs
    monkeypatch.setattr(cls, '_differs', lambda self, row, shape: looked.append(row) or before(self, row, shape))
    fc.append(shapes[0])
    assert len(looked) == N
    for _ in range(3):
        fc.append(shapes[0])
        fc.pop()
        fc.pop(0)
        fc.insert(2, shapes[1])
        fc.bounds  # pylint: disable=pointless-statement
    assert len(looked) == N


# ---------------------------------------------------------- removing from either end

@pytest.mark.parametrize('created', [False, True])
@pytest.mark.parametrize('kind', ['points, xyzm', 'polygons, xy', 'every kind'])
def test_emptying_from_the_ends(kind, created):
    shapes = MAKERS[kind](N, 0)
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    if created:
        listed = FeatureCollection(list(fc))
    calls = [lambda x: x.pop(), lambda x: x.pop(0), _delete(0), _delete(-1), _delete(slice(0, 2)), _delete(slice(-2, None))]
    step = 0
    while len(listed):
        call = calls[step % len(calls)]
        for x in (fc, listed):
            call(x) if step % len(calls) < 2 else call(x, None)
        _alike(fc, listed)
        if created:
            assert all(x is y for x, y in zip(fc, listed))
        step += 1
    assert not len(fc)


@pytest.mark.parametrize('kind', ['points, xyzm', 'polygons, xy'])
def test_removing_from_an_end_copies_only_when_half_is_unused(kind):
    fc = _stored(MAKERS[kind](100, 0))
    fc.pop()
    whole = fc._shapes._source.times.starts
    kept = fc[:]
    for _ in range(24):
        fc.pop()
        del fc[0]
    assert np.shares_memory(whole, fc._shapes._source.times.starts)
    del fc[0], fc[0]
    source = fc._shapes._source
    assert len(fc) == 49 and not np.shares_memory(whole, source.times.starts)
    assert not np.shares_memory(whole, source.properties.frame['id'])
    # The collection taken before is as it was, and shares no change
    assert len(kept) == 99
    kept.pop()
    assert len(kept) == 98 and len(fc) == 49


def test_the_shapes_of_a_run_of_rows():
    shapes = MAKERS['points, xy'](6, 0)
    run = ShapesRun.of(dict(enumerate(shapes)), 6, 1, 5)
    assert dict(run) == dict(enumerate(shapes[1:5])) and len(run) == 4
    assert -1 not in run and 4 not in run and run.get(9) is None
    inner = ShapesRun.of(run, 4, 1, 4)
    assert dict(inner) == dict(enumerate(shapes[2:5]))
    assert ShapesRun.of(run, 4, 1, 3) is None
    inner[0] = shapes[0]
    assert run[1] is shapes[0]
    del inner[0]
    assert 1 not in run
    assert type(pickle.loads(pickle.dumps(inner))) is dict


def test_narrowed():
    table = LightTable.from_rows([{'a': 1, 'b': [1]}, {'a': 2}]).concat(LightTable.from_rows([{'a': 'x', 'c': 1.}]))
    left = table.take(np.array([0, 1])).narrowed()
    assert left.frame['a'].dtype == np.int64 and left[0] == {'a': 1, 'b': [1]} and left[1] == {'a': 2}
    held = LightTable({'d': np.array([None, 1.5], dtype=object)}, {}, 2).narrowed()
    assert held.frame['d'].dtype == np.float64 and held[0] == {'d': None}

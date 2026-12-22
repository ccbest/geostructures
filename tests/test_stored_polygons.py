"""
Collections holding polygons in stores (step 4, phase 4.2c), against the same
polygons in a list; ragged arrays of polygons in and out without Shapely,
against the path through Shapely that from_ragged_array took before; and
polygons changed in place (deprecated).
"""
# pylint: disable=protected-access
import copy
import pickle
import subprocess
import sys
from datetime import timedelta

import numpy as np
import pytest

from geostructures import (
    Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoLineString, GeoPoint, GeoPolygon, Track
)
from geostructures._columnar import ShapeColumns, shape_envelope
from geostructures._ragged_io import _GeometryType, polygons_from_ragged
from geostructures._shapely_io import LazyShapes
from geostructures._stored_shapes import LazyStored
from geostructures.time import TimeInterval, _TimeColumns
from tests.test_line_store import LAYOUTS
from tests.test_polygon_store import HOLES, assert_same_polygon, public_polygons, random_rings, ring_arrays
from tests.test_ragged_io import _wkb
from tests.test_stored_shapes import QUERIES, T0, _change, _created, _outputs, _same, _stored, _times

POLYGON = 3


def _polygons(n, layout='xy', seed=0, timed=False, holes=(0, 1, 0, 3)):
    """n distinguishable polygons, made by the public constructor"""
    dts = _times(n) if not timed else [
        TimeInterval(T0 + timedelta(hours=i), T0 + timedelta(hours=i + 1)) for i in range(n)
    ]
    return [
        GeoPolygon(list(x.outline), holes=x.holes, dt=dt, properties={'id': i, 'name': f'polygon {i}'})
        for i, (x, dt) in enumerate(zip(public_polygons(*random_rings(n, layout, seed, holes), layout), dts))
    ]


def _mixed(n, seed=0):
    """n polygons, taking each layout in turn, so each has polygons with and without holes"""
    every = [_polygons(n, layout, seed, holes=(0, 0, 1, 1, 0, 3, 2)) for layout in LAYOUTS]
    return [every[i % 4][i] for i in range(n)]


def _ragged(n=200, layout='xy', seed=0, holes=(0, 1, 0, 3)):
    coords, ring_offsets, offsets = random_rings(n, layout, seed, holes)
    return coords, (ring_offsets, offsets)


def _read(coords, offsets, crs=None):
    fc = FeatureCollection.from_ragged_array(POLYGON, coords, offsets, crs=crs)
    assert isinstance(fc._shapes, LazyStored)
    return fc


def _before(coords, offsets, crs=None):
    """The collection from_ragged_array gave before this phase"""
    shapely = pytest.importorskip('shapely')
    return FeatureCollection.from_shapely(
        shapely.from_ragged_array(shapely.GeometryType.POLYGON, coords, offsets), crs=crs
    )


def _same_ragged(mine, theirs):
    assert mine[0] == theirs[0] == POLYGON
    np.testing.assert_array_equal(mine[1], theirs[1])
    assert mine[1].dtype == theirs[1].dtype and mine[1].flags.c_contiguous
    assert len(mine[2]) == len(theirs[2]) == 2
    for a, b in zip(mine[2], theirs[2]):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype


def _vertices(fc):
    return [([*x.outline], [[*y.outline] for y in x.holes]) for x in fc]


# --------------------------------------------------------------- the two builders

@pytest.mark.parametrize('layout', LAYOUTS)
def test_from_polygons(layout):
    arrays, dts = random_rings(40, layout), _times(40)
    held = LazyStored.from_polygons(
        *arrays, layout, _TimeColumns.from_intervals(dts), [{'id': i} for i in range(40)]
    )
    expected = [
        GeoPolygon(list(x.outline), holes=x.holes, dt=dt, properties={'id': i})
        for i, (x, dt) in enumerate(zip(public_polygons(*arrays, layout), dts))
    ]
    fc = FeatureCollection._from_lazy(held)
    _same(fc, expected)
    assert _vertices(fc) == _vertices(expected)


def test_from_shapes():
    polygons = _mixed(40)
    held = LazyStored.from_shapes(polygons)
    assert [x.layout for x in held.geometry.stores] == list(LAYOUTS)
    fc = FeatureCollection._from_lazy(held)
    _same(fc, polygons)
    assert _vertices(fc) == _vertices(polygons)
    # From polygons that hold arrays, too, which are not made to read them
    again = _stored(list(_stored(polygons)))
    assert _vertices(again) == _vertices(polygons)
    geometry = LazyStored.from_shapes(_polygons(5)).geometry
    assert geometry._which is None and geometry._positions is None


SQUARE = [Coordinate(0, 0), Coordinate(9, 0), Coordinate(9, 9), Coordinate(0, 9), Coordinate(0, 0)]
SMALL = [Coordinate(1, 1), Coordinate(2, 1), Coordinate(2, 2), Coordinate(1, 1)]


@pytest.mark.parametrize('shapes, match', [
    ([GeoPolygon(SQUARE), GeoLineString(SMALL)], 'both lines and polygons'),
    ([GeoPolygon(SQUARE, holes=[GeoCircle(Coordinate(4, 4), 50)])], 'not a GeoPolygon'),
    ([GeoPolygon(SQUARE, holes=[GeoPolygon(SMALL, dt=T0)])], 'a time or properties'),
    ([GeoPolygon(SQUARE, holes=[GeoPolygon(SMALL, properties={'a': 1})])], 'a time or properties'),
    ([GeoPolygon(SQUARE, holes=[GeoPolygon([Coordinate(x.longitude, x.latitude, 1.) for x in SMALL])])],
     'where its outline does'),
    ([GeoPolygon(SQUARE, holes=[GeoPolygon(SMALL[::-1], _is_hole=True)])], 'counter-clockwise'),
    ([GeoPolygon([SMALL[0], SMALL[2], SMALL[0]])], 'four vertices or more'),
    ([type('Mine', (GeoPolygon,), {})(SQUARE)], 'No store holds a Mine'),
])
def test_from_shapes_refuses(shapes, match):
    with pytest.raises(ValueError, match=match):
        LazyStored.from_shapes(shapes)


# --------------------------------------------- bounds, envelopes, filters and rows

@pytest.mark.parametrize('make', [_polygons, _mixed])
def test_bounds_and_envelopes(geodesic_algorithm, make):
    polygons = make(600)
    fc, listed = _stored(polygons), FeatureCollection(polygons)
    assert fc.bounds == listed.bounds and all(type(x) is float for x in fc.bounds)
    np.testing.assert_array_equal(fc._columns.envelopes, [shape_envelope(x) for x in polygons])
    for idx in ([5, 5, 599, 0], list(range(599, 0, -2))):
        part = [polygons[i] for i in idx]
        subset = _stored(polygons)._subset(np.array(idx))
        assert subset.bounds == FeatureCollection(part).bounds
        np.testing.assert_array_equal(subset._columns.envelopes, [shape_envelope(x) for x in part])
        assert _created(subset) == 0
    assert _created(fc) == 0


@pytest.mark.parametrize('query', [*QUERIES, GeoPoint(Coordinate(4.5, 4.5))], ids=lambda x: type(x).__name__)
@pytest.mark.parametrize('dt', [None, TimeInterval(T0 + timedelta(hours=5), T0 + timedelta(hours=30))])
def test_spatial_filters(query, dt):
    polygons = _mixed(500, seed=5)
    # Some the queries hold or are held by, and one with the query in its hole
    polygons[:4] = [
        GeoPolygon(SQUARE, dt=dt, properties={'id': 0}),
        GeoPolygon(SMALL, dt=dt, properties={'id': 1}),
        GeoPolygon(SQUARE, holes=[GeoPolygon([
            Coordinate(4, 4), Coordinate(5, 4), Coordinate(5, 5), Coordinate(4, 5), Coordinate(4, 4)
        ])], dt=dt, properties={'id': 2}),
        GeoPolygon([Coordinate(-179, -80), Coordinate(-1, -80), Coordinate(-1, 80), Coordinate(-179, 80),
                    Coordinate(-179, -80)], dt=dt, properties={'id': 3}),
    ]
    if dt is not None:
        query = query.copy()
        query.set_dt(dt)
    listed = FeatureCollection(polygons)
    for name, rule in {
        'filter_by_intersection': ShapeColumns.time_intersects,
        'filter_contained_by': ShapeColumns.time_within,
        'filter_contains': ShapeColumns.time_contains,
    }.items():
        fc = _stored(polygons)
        kept = getattr(fc, name)(query)
        _same(kept, getattr(listed, name)(query).geoshapes)
        # Only polygons whose envelope and time leave the answer open were created
        candidates = listed._columns.envelope_overlaps(shape_envelope(query))
        if dt is not None:
            candidates &= ~listed._columns.has_dt | rule(listed._columns, dt)
        assert _created(fc) <= candidates.sum() < len(polygons)
        assert isinstance(kept._shapes, LazyStored)
    fc = _stored(polygons)
    assert fc.intersects(query) == listed.intersects(query)


def test_time_filters_create_no_shape():
    polygons = _polygons(300)
    fc = _stored(polygons)
    dt = TimeInterval(T0 + timedelta(hours=3), T0 + timedelta(hours=9))
    kept = fc.filter_by_dt(dt)
    assert _created(fc) == _created(kept) == 0
    _same(kept, FeatureCollection(polygons).filter_by_dt(dt).geoshapes)


@pytest.mark.parametrize('make', [_polygons, _mixed])
def test_rows_stay_matched(make):
    polygons = make(200)
    fc = _stored(polygons)
    first = fc[10]
    assert fc[10] is first
    store = fc._shapes.geometry._store(10)
    assert all(np.shares_memory(x, store.coords) for x in ring_arrays(first))
    rng = np.random.default_rng(0)
    held, expected = fc._shapes, polygons
    for idx in (
        np.flatnonzero(rng.random(200) < .7), rng.permutation(100), np.array([5, 5, 5, *range(80)]),
        np.arange(3, 60, 4),
    ):
        held, expected = held.take(idx), [expected[i] for i in idx]
        assert held.geometry.stores is fc._shapes.geometry.stores
        for each in (held, held.compacted()):
            chain = FeatureCollection._from_lazy(each)
            assert chain.bounds == FeatureCollection(expected).bounds
            _same(chain, expected)
            assert _vertices(chain) == _vertices(expected)
    assert fc._shapes[8:12][2] is first
    _same(fc, polygons)


def test_track():
    polygons = _polygons(60, timed=True)
    shuffled = [polygons[i] for i in np.random.default_rng(2).permutation(60)]
    track, listed = _stored(shuffled, Track), Track(shuffled)
    _same(track, listed.geoshapes)
    window = slice(T0 + timedelta(hours=10), T0 + timedelta(hours=20))
    _same(track[window], listed[window].geoshapes)
    assert isinstance(track[window].copy(), Track)


@pytest.mark.parametrize('name', ['append', 'insert', 'pop', 'remove', 'set slice', 'delete', '+='])
def test_in_place_changes_leave_the_parent_and_siblings(name):
    polygons, extra = _mixed(30), GeoPoint(Coordinate(1, 2), properties={'id': -1})
    parent = _stored(polygons)
    subset, sibling = parent._subset(np.arange(5, 25)), parent._subset(np.arange(20))
    listed = FeatureCollection(polygons[5:25])
    _change(subset, name, extra)
    _change(listed, name, extra)
    _same(subset, listed.geoshapes)
    assert subset.bounds == listed.bounds
    _same(parent, polygons)
    _same(sibling, polygons[:20])


@pytest.mark.parametrize('make', [_polygons, _mixed])
def test_outputs_equal_the_list(make, tmp_path):
    for package in ('shapely', 'geopandas', 'polars', 'pandas', 'fastkml'):
        pytest.importorskip(package)
    polygons = make(40)
    stored = _outputs(_stored(polygons), tmp_path)
    listed = _outputs(FeatureCollection(polygons), tmp_path)
    for name, value in listed.items():
        assert stored[name] == value, name


def test_shapefile_light_frame_and_m(pyshp_round_trip):
    pytest.importorskip('shapefile')
    polygons = _polygons(40, 'xyz')
    fc, listed = _stored(polygons), FeatureCollection(polygons)
    assert list(pyshp_round_trip(fc)) == list(pyshp_round_trip(listed))
    assert fc.as_frame('light') is fc
    assert _stored(_mixed(8))._rows_with_m() == FeatureCollection(_mixed(8))._rows_with_m() == [2, 3, 6, 7]


# ------------------------------------------------------- ragged arrays, no Shapely

def test_without_shapely():
    script = '''
import sys
sys.modules['shapely'] = None
import pickle
import numpy as np
from geostructures import Coordinate, FeatureCollection, GeoBox
square = np.array([[0., 0.], [9., 0.], [9., 9.], [0., 9.], [0., 0.]])
hole = np.array([[1., 1.], [1., 2.], [2., 2.], [1., 1.]])
coords = np.concatenate([square, hole, square + 50])
fc = FeatureCollection.from_ragged_array(3, coords, (np.array([0, 5, 9, 14]), np.array([0, 2, 3])))
assert fc.bounds == (0., 0., 59., 59.)
box = GeoBox(Coordinate(1.2, 1.8), Coordinate(1.3, 1.7))
assert len(fc.filter_by_intersection(box)) == 0
kept = fc.filter_by_intersection(GeoBox(Coordinate(49., 60.), Coordinate(60., 49.)))
assert len(kept) == 1 and kept[0].outline[0] == Coordinate(50., 50.)
for each in (fc, fc.copy(), pickle.loads(pickle.dumps(fc)), pickle.loads(pickle.dumps(fc)).copy()):
    kind, out, (rings, polygons) = each.to_ragged_array()
    assert kind == 3 and kind.name == 'POLYGON'
    assert out.tolist() == coords.tolist()
    assert rings.tolist() == [0, 5, 9, 14] and polygons.tolist() == [0, 2, 3]
assert FeatureCollection.from_ragged_array(kind, out, (rings, polygons))[0] == fc[0]
try:
    fc.to_shapely()
except ImportError as exc:
    assert 'geostructures[shapely]' in str(exc)
else:
    raise AssertionError
'''
    subprocess.run([sys.executable, '-c', script], check=True)


def test_geometry_type(monkeypatch):
    fc = _read(*_ragged(3))
    kind = fc.to_ragged_array()[0]
    assert kind == POLYGON and kind.name == 'POLYGON'
    monkeypatch.setitem(sys.modules, 'shapely', None)
    assert fc.to_ragged_array()[0] is _GeometryType.POLYGON


@pytest.mark.parametrize('holes', HOLES.values(), ids=HOLES)
@pytest.mark.parametrize('layout', ['xy', 'xyz'])
def test_equal_to_before(layout, holes):
    coords, offsets = _ragged(400, layout, holes=holes)
    fc, before = _read(coords, offsets), _before(coords, offsets)
    assert fc.bounds == before.bounds
    for include_z in (None, True, False):
        _same_ragged(fc.to_ragged_array(include_z), before.to_ragged_array(include_z))
    assert _wkb(fc.to_shapely()) == _wkb(before.to_shapely())
    assert _created(fc) == 0
    for query in QUERIES[:4]:
        for name in ('filter_by_intersection', 'filter_contained_by', 'filter_contains'):
            kept, expected = getattr(fc, name)(query), getattr(before, name)(query)
            _same(kept, expected.geoshapes)
            if len(kept):
                _same_ragged(kept.to_ragged_array(), expected.to_ragged_array())
    assert [pickle.dumps(x) for x in _read(coords, offsets)] == [
        pickle.dumps(x) for x in _before(coords, offsets)
    ]
    assert fc.to_geojson() == before.to_geojson()


def test_rings_are_put_right_and_the_arrays_left_alone():
    # Out of range, open, clockwise, of three vertices, and closed with three
    rings = [
        [[190., 95.], [200., 0.], [170., 10.], [190., 95.]],
        [[0., 0.], [0., 5.], [5., 5.], [5., 0.]],
        [[1., 1.], [2., 1.], [2., 2.]],
        [[7., 7.], [8., 8.], [7., 7.]],
    ]
    coords, offsets = np.concatenate(rings), (np.cumsum([0, *map(len, rings)]), np.array([0, 1, 3, 4]))
    given = coords.copy(), offsets[0].copy(), offsets[1].copy()
    fc, before = _read(coords, offsets), _before(coords, offsets)
    for mine, theirs in zip((coords, *offsets), given):
        np.testing.assert_array_equal(mine, theirs)
        assert mine.flags.writeable
    assert _vertices(fc) == _vertices(before)
    _same_ragged(fc.to_ragged_array(), before.to_ragged_array())
    public = [GeoPolygon([Coordinate(*x) for x in rings[0]]), GeoPolygon(
        [Coordinate(*x) for x in rings[1]], holes=[GeoPolygon([Coordinate(*x) for x in rings[2]])]
    )]
    for mine, theirs in zip(fc, public):
        assert_same_polygon(mine, theirs)


def test_no_right_hand_rule_warning(caplog):
    coords, offsets = _ragged(20)
    list(_read(coords, offsets))  # pylint: disable=expression-not-assigned
    assert not caplog.records


@pytest.mark.parametrize('make', [
    lambda c, o: (c.tolist(), [x.tolist() for x in o]),
    lambda c, o: (np.asfortranarray(c), tuple(x.astype(np.int32) for x in o)),
    lambda c, o: (np.round(c).astype(np.int64), tuple(x.astype(np.uint64) for x in o)),
    lambda c, o: (c.astype(np.float32), o),
    # Vertices and rings left over at either end, as Shapely takes them
    lambda c, o: (np.concatenate([np.full((7, 2), np.nan), c, [[np.inf, 0.]] * 3]), (o[0] + 7, o[1])),
    lambda c, o: (np.concatenate([np.full((7, 2), np.nan), c]), ([0, 2, *(o[0] + 7)], o[1] + 2)),
    lambda c, o: (c, (o[0], o[1][5:11])),
])
def test_forms_of_the_arrays(make):
    coords, offsets = make(*_ragged(50))
    # (Shapely itself takes no other order)
    fc, before = _read(coords, offsets), _before(np.ascontiguousarray(coords), offsets)
    assert _vertices(fc) == _vertices(before)
    _same_ragged(fc.to_ragged_array(), before.to_ragged_array())


@pytest.mark.parametrize('layout', ['xy', 'xyz'])
def test_crs(layout):
    pytest.importorskip('pyproj')
    coords, offsets = _ragged(100, layout)
    coords[:, 1] *= .9
    out = _read(coords, offsets).to_ragged_array(crs='EPSG:3857')
    _same_ragged(out, _before(coords, offsets).to_ragged_array(crs='EPSG:3857'))
    fc, before = _read(out[1], out[2], 'EPSG:3857'), _before(out[1], out[2], 'EPSG:3857')
    assert _vertices(fc) == _vertices(before)
    assert _wkb(fc.to_shapely('EPSG:3857')) == _wkb(before.to_shapely('EPSG:3857'))


def test_nan_z_is_read_as_before():
    pytest.importorskip('shapely')
    coords = np.array([[0., 0., 1.], [1., 0., np.nan], [1., 1., 2.], [0., 0., 1.]])
    offsets = np.array([0, 4]), np.array([0, 1])
    assert polygons_from_ragged(coords, offsets) is None
    fc = FeatureCollection.from_ragged_array(POLYGON, coords, offsets)
    assert type(fc._shapes) is LazyShapes  # pylint: disable=unidiomatic-typecheck
    assert np.isnan(fc[0].outline[1].z)


def test_no_polygons():
    for coords, offsets in (
        (np.empty((0, 2)), ([0], [0])), (np.empty((0, 3)), ([0], [0])), (np.zeros((4, 2)), ([0, 4], [1])),
    ):
        fc = _read(coords, offsets)
        assert len(fc) == 0 and list(fc) == []
        assert len(fc.copy()) == len(pickle.loads(pickle.dumps(fc))) == 0


XY = np.arange(16.).reshape(8, 2)


@pytest.mark.parametrize('coords, offsets, match', [
    (XY, None, 'two arrays of offsets'),
    (XY, ([0, 8],), 'two arrays of offsets'),
    (XY, ([0., 8.], [0, 1]), 'arrays of integers'),
    (XY, ([0, 8], [[0, 1]]), 'arrays of integers'),
    (XY, ([0, 8], []), 'arrays of integers'),
    (XY, ([0, 8], [0, 2]), r'number of rings \(1\)'),
    (XY, ([0, 8], [-1, 1]), r'number of rings \(1\)'),
    (XY, ([0, 9], [0, 1]), r'number of coordinates \(8\)'),
    (XY, ([-1, 8], [0, 1]), r'number of coordinates \(8\)'),
    (XY, ([0, 5, 4, 8], [0, 3]), 'not decrease'),
    (XY, ([0, 4, 8], [0, 2, 1]), 'not decrease'),
    (XY, ([0, 4, 8], [0, 1, 1, 2]), 'Empty geometries'),
    (XY, ([0, 4, 4, 8], [0, 3]), 'Empty geometries'),
    (XY, ([0, 2, 8], [0, 2]), 'at least three vertices'),
    (np.zeros((8, 4)), ([0, 8], [0, 1]), 'Coordinates must be'),
    # The row is the caller's, where the offsets start later
    (np.where(XY == 13, np.nan, XY), ([0, 4, 8], [1, 2]), r'row 6 \(counting from 0\) .* latitude nan'),
])
def test_refuses(coords, offsets, match):
    with pytest.raises(ValueError, match=match):
        FeatureCollection.from_ragged_array(POLYGON, coords, offsets)


# --------------------------------------------------------- the caller's arrays

def _right(n=50, layout='xy', holes=(0, 2)):
    """Arrays of rings that need nothing changed"""
    store = LazyStored.from_polygons(*random_rings(n, layout, holes=holes), layout).geometry.stores[0]
    return store.coords.copy(), (store.ring_offsets.copy(), store.offsets.copy())


@pytest.mark.parametrize('make', [_right, _ragged])
def test_writable_arrays_are_copied(make):
    coords, offsets = make()
    expected = _vertices(_read(coords, offsets))
    views = [x.view() for x in (coords, *offsets)]
    for view in views:
        view.flags.writeable = False
    collections = [_read(coords, offsets), _read(views[0], views[1:])]
    coords[:] = np.nan
    for x in offsets:
        x[:] = 0
    for fc in collections:
        assert _vertices(fc) == expected
    assert all(x.flags.writeable for x in (coords, *offsets))


def test_read_only_arrays_are_shared():
    coords, offsets = _right()
    for x in (coords, *offsets):
        x.flags.writeable = False
    store = _read(coords, offsets)._shapes.geometry.stores[0]
    for mine, theirs in zip((store.coords, store.ring_offsets, store.offsets), (coords, *offsets)):
        assert np.shares_memory(mine, theirs)


@pytest.mark.parametrize('crs', [None, 'EPSG:3857'])
@pytest.mark.parametrize('holes', [(0,), (0, 1)])
def test_written_coordinates_cannot_be_made_writable(crs, holes):
    if crs is not None:
        pytest.importorskip('pyproj')
    fc = _read(*_ragged(50, 'xyz', holes=holes), crs)
    expected = _vertices(fc)
    for each in (
        fc, fc[5:20], fc.copy(), fc[5:20].copy(), pickle.loads(pickle.dumps(fc)), copy.deepcopy(fc),
        _stored(_mixed(20)),
    ):
        for include_z in (None, True, False):
            out = each.to_ragged_array(include_z, crs)[1]
            with pytest.raises(ValueError, match='WRITEABLE'):
                out.flags.writeable = True
    assert _vertices(fc) == expected
    if holes == (0,):
        assert np.shares_memory(fc.to_ragged_array()[1], fc._shapes.geometry.stores[0].coords)


# -------------------------------------------------- nothing extra leaves a subset

@pytest.mark.parametrize('share', [.01, .5])
@pytest.mark.parametrize('make', [_polygons, _mixed])
def test_a_subset_ships_its_own_rows(share, make):
    polygons = make(600)
    rows = np.sort(np.random.default_rng(1).permutation(600)[:int(600 * share)])
    subset, alone = _stored(polygons)._subset(rows), _stored([polygons[i] for i in rows])
    n = sum(len(x.coords) for x in alone._shapes.geometry.stores)
    shipped = subset._shapes.compacted().geometry
    assert len(pickle.dumps(shipped)) == len(pickle.dumps(alone._shapes.geometry))
    # (The times' time zones take up to a few hundred bytes more)
    assert abs(len(pickle.dumps(subset)) - len(pickle.dumps(alone))) < 300
    for new in (pickle.loads(pickle.dumps(subset)), copy.deepcopy(subset), subset.copy(), subset.copy().copy()):
        stores = new._shapes.geometry.stores
        assert sum(len(x.coords) for x in stores) == n
        assert sum(len(x) for x in stores) == len(rows)
        assert new.bounds == alone.bounds
        _same(new, alone.geoshapes)

    pytest.importorskip('shapely')
    listed = FeatureCollection([polygons[i] for i in rows])
    for include_z in (None, True, False):
        out = subset.to_ragged_array(include_z)
        assert len(out[1]) == n and len(out[2][1]) == len(rows) + 1
        _same_ragged(out, listed.to_ragged_array(include_z))
    assert _wkb(subset.to_shapely()) == _wkb(listed.to_shapely())


def test_a_whole_collection_is_copied_without_its_coordinates():
    for polygons in (_polygons(30), _mixed(30)):
        fc = _stored(polygons)
        for mine, theirs in zip(fc.copy()._shapes.geometry.stores, fc._shapes.geometry.stores):
            assert mine is theirs


def test_unpickled_collections_copy_and_export_without_shapely(monkeypatch):
    fc = _read(*_ragged(30))
    list(fc)  # pylint: disable=expression-not-assigned
    back = pickle.loads(pickle.dumps(fc))
    monkeypatch.setitem(sys.modules, 'shapely', None)
    for each, expected in ((back, fc), (back.copy(), fc), (back[5:20].copy(), fc[5:20])):
        assert each._shapes.changed() == []
        _same_ragged(each.to_ragged_array(), expected.to_ragged_array())


# ------------------------------------------- polygons changed in place (deprecated)

MOVED = GeoPolygon([Coordinate(100, 45), Coordinate(101, 45), Coordinate(101, 46), Coordinate(100, 45)])
CHANGES = {
    'outline': lambda x: setattr(x, 'outline', MOVED.outline),
    'holes': lambda x: setattr(x, 'holes', (MOVED,)),
    # Held as an array of its own
    'array holes': lambda x: setattr(x, 'holes', (_stored([MOVED])[0],)),
    'no holes': lambda x: setattr(x, 'holes', ()),
    "a hole's outline": lambda x: setattr(x.holes[0], 'outline', MOVED.outline),
}


@pytest.mark.parametrize('change', CHANGES.values(), ids=CHANGES)
@pytest.mark.parametrize('created_first', [False, True])
def test_answers_follow_a_polygon_changed_in_place(change, created_first):
    def near():
        return [
            GeoPolygon([Coordinate(x.longitude + i, x.latitude) for x in SQUARE],
                       holes=[GeoPolygon([Coordinate(x.longitude + i, x.latitude) for x in SMALL])],
                       properties={'id': i})
            for i in range(10)
        ]

    fc, listed = _stored(near()), FeatureCollection(near())
    if created_first:
        list(fc)  # pylint: disable=expression-not-assigned
    fc._shapes.geometry.envelopes()
    for each in (fc, listed):
        change(each[3])
    assert fc._shapes.changed() == [3]
    subset, listed_subset = fc._subset(np.arange(2, 9)), FeatureCollection(listed.geoshapes[2:9])
    queries = (
        GeoBox(Coordinate(100, 46), Coordinate(101, 45)),
        GeoBox(Coordinate(4.5, 1.6), Coordinate(4.9, 1.2)),
    )
    for mine, theirs in (
        (subset, listed_subset), (fc.copy(), listed), (pickle.loads(pickle.dumps(fc)), listed), (fc, listed),
    ):
        assert mine.bounds == theirs.bounds
        np.testing.assert_array_equal(mine._columns.envelopes, theirs._columns.envelopes)
        for query in queries:
            for name in ('filter_by_intersection', 'filter_contained_by', 'filter_contains'):
                _same(getattr(mine, name)(query), getattr(theirs, name)(query).geoshapes)
        assert _vertices(mine) == _vertices(theirs)
    pytest.importorskip('shapely')
    _same_ragged(fc.to_ragged_array(), listed.to_ragged_array())
    assert _wkb(fc.to_shapely()) == _wkb(listed.to_shapely())


def test_a_property_set_on_a_subsets_shape_stays_there():
    # As for lines (see test_ragged_io)
    fc = _read(*_ragged(10))
    subset = fc._subset(np.arange(5))
    subset[0].set_property('seen', True)
    assert 'seen' not in fc[0].properties
    fc[7].set_property('seen', True)
    later = fc._subset(np.arange(5, 10))
    assert later[2] is fc[7] and later[2].properties == {'seen': True}
    assert fc._shapes.changed() == []

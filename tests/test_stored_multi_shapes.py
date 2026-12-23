"""
Collections holding multi-shapes in stores (step 4, phase 4.3), against the
same shapes in a list; ragged arrays of them in and out without Shapely,
against the path through Shapely that from_ragged_array took before; and
multi-shapes changed in place (deprecated).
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
    Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoLineString, GeoPoint, GeoPolygon,
    MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon, Track
)
from geostructures._columnar import ShapeColumns, shape_envelope
from geostructures._ragged_io import _GeometryType
from geostructures._shapely_io import LazyShapes
from geostructures._stored_shapes import LazyStored
from geostructures.time import TimeInterval
from tests.test_line_store import LAYOUTS
from tests.test_multi_stores import KINDS, STORES, part_arrays, public_multis, random_multis
from tests.test_ragged_io import _wkb
from tests.test_stored_shapes import QUERIES, T0, _change, _created, _outputs, _same, _stored, _times

LAYOUT_OR_MIX = pytest.mark.parametrize('mix', [False, True], ids=['one layout', 'every layout'])


def _multis(kind, n, layout='xy', seed=0, timed=False, holes=(0, 1, 0, 3)):
    """n distinguishable multi-shapes, made by the public constructor"""
    dts = _times(n) if not timed else [
        TimeInterval(T0 + timedelta(hours=i), T0 + timedelta(hours=i + 1)) for i in range(n)
    ]
    shapes = public_multis(kind, *random_multis(kind, n, layout, seed, holes), layout=layout)
    return [
        type(x)(list(x.geoshapes), dt=dt, properties={'id': i, 'name': f'shape {i}'})
        for i, (x, dt) in enumerate(zip(shapes, dts))
    ]


def _make(kind, n, mix=False, seed=0):
    """n multi-shapes of one layout, or taking each in turn"""
    if not mix:
        return _multis(kind, n, seed=seed)
    every = [_multis(kind, n, layout, seed) for layout in LAYOUTS]
    return [every[i % 4][i] for i in range(n)]


def _ragged(kind, n=200, layout='xy', seed=0, holes=(0, 1, 0, 3)):
    coords, *offsets = random_multis(kind, n, layout, seed, holes)
    return coords, tuple(offsets)


def _read(kind, coords, offsets, crs=None):
    fc = FeatureCollection.from_ragged_array(kind, coords, offsets, crs=crs)
    assert isinstance(fc._shapes, LazyStored)
    assert type(fc._shapes.geometry.stores[0]) is STORES[kind]
    return fc


def _before(kind, coords, offsets, crs=None):
    """The collection from_ragged_array gave before this phase"""
    shapely = pytest.importorskip('shapely')
    return FeatureCollection.from_shapely(
        shapely.from_ragged_array(shapely.GeometryType(kind), coords, offsets), crs=crs
    )


def _same_ragged(mine, theirs):
    assert mine[0] == theirs[0]
    np.testing.assert_array_equal(mine[1], theirs[1])
    assert mine[1].dtype == theirs[1].dtype and mine[1].flags.c_contiguous
    assert len(mine[2]) == len(theirs[2]) == mine[0] - 3
    for a, b in zip(mine[2], theirs[2]):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype


def _vertices(fc):
    """Every coordinate of every part, in order: a multi-shape's == does not look at the order"""
    def rings(part):
        if isinstance(part, GeoPoint):
            return [part.coordinate]
        if isinstance(part, GeoPolygon):
            return [list(part.outline), *(list(x.outline) for x in part.holes)]
        return list(part.vertices)
    return [[rings(part) for part in shape.geoshapes] for shape in fc]


# --------------------------------------------------------------- the private builder

@KINDS
def test_from_shapes(kind):
    shapes = _make(kind, 40, mix=True)
    held = LazyStored.from_shapes(shapes)
    assert [x.layout for x in held.geometry.stores] == list(LAYOUTS)
    assert {type(x) for x in held.geometry.stores} == {STORES[kind]}
    fc = FeatureCollection._from_lazy(held)
    _same(fc, shapes)
    assert _vertices(fc) == _vertices(shapes)
    # From parts that hold arrays, too
    assert _vertices(_stored(list(_stored(shapes)))) == _vertices(shapes)
    geometry = LazyStored.from_shapes(_make(kind, 5)).geometry
    assert geometry._which is None and geometry._positions is None


SQUARE = GeoPolygon([Coordinate(0, 0), Coordinate(9, 0), Coordinate(9, 9), Coordinate(0, 9), Coordinate(0, 0)])
LINE = GeoLineString([Coordinate(0, 0), Coordinate(9, 0)])
ZLINE = GeoLineString([Coordinate(0, 0, 1.), Coordinate(9, 0, 1.)])
CIRCLE = GeoCircle(Coordinate(4, 4), 50)


@pytest.mark.parametrize('shapes, match', [
    ([MultiGeoPolygon([SQUARE, CIRCLE])], 'part that is not a GeoPolygon'),
    ([MultiGeoPolygon([GeoPolygon(SQUARE.outline, holes=[CIRCLE])])], 'a hole that is not a GeoPolygon'),
    ([MultiGeoPolygon([type('Mine', (GeoPolygon,), {})(SQUARE.outline)])], 'part that is not a GeoPolygon'),
    ([MultiGeoLineString([LINE, GeoLineString(LINE.vertices, dt=T0)])], 'a time or properties'),
    ([MultiGeoPoint([GeoPoint(Coordinate(0, 0), properties={'a': 1})])], 'a time or properties'),
    ([MultiGeoLineString([LINE, ZLINE])], 'on every part or none'),
    ([MultiGeoLineString([])], 'must have a part'),
    ([MultiGeoLineString([LINE]), LINE], 'both lines and multilinestrings'),
])
def test_from_shapes_refuses(shapes, match):
    with pytest.raises(ValueError, match=match):
        LazyStored.from_shapes(shapes)


# --------------------------------------------- bounds, envelopes, filters and rows

@KINDS
@LAYOUT_OR_MIX
def test_bounds_and_envelopes(geodesic_algorithm, kind, mix):
    shapes = _make(kind, 300, mix)
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    assert fc.bounds == listed.bounds and all(type(x) is float for x in fc.bounds)
    np.testing.assert_array_equal(fc._columns.envelopes, [shape_envelope(x) for x in shapes])
    for idx in ([5, 5, 299, 0], list(range(299, 0, -2))):
        part = [shapes[i] for i in idx]
        subset = _stored(shapes)._subset(np.array(idx))
        assert subset.bounds == FeatureCollection(part).bounds
        np.testing.assert_array_equal(subset._columns.envelopes, [shape_envelope(x) for x in part])
        assert _created(subset) == 0
    assert _created(fc) == 0


def _placed(kind):
    """Multi-shapes some of the queries hold, or are held by"""
    small = [Coordinate(1, 1), Coordinate(2, 1), Coordinate(2, 2), Coordinate(1, 1)]
    if kind == 4:
        return [MultiGeoPoint([GeoPoint(x) for x in points]) for points in (
            small[:3], [Coordinate(0, 0)], [Coordinate(0, 0), Coordinate(100, 80)])]
    if kind == 5:
        return [MultiGeoLineString(x) for x in (
            [GeoLineString(small)], [LINE, GeoLineString([Coordinate(100, 50), Coordinate(101, 50)])])]
    return [MultiGeoPolygon(x) for x in (
        [GeoPolygon(small)], [SQUARE],
        [GeoPolygon(SQUARE.outline, holes=[GeoPolygon(small)]), GeoPolygon([
            Coordinate(-179, -80), Coordinate(-1, -80), Coordinate(-1, 80), Coordinate(-179, 80), Coordinate(-179, -80)
        ])],
    )]


@KINDS
@pytest.mark.parametrize('query', [*QUERIES, GeoPoint(Coordinate(4.5, 4.5))], ids=lambda x: type(x).__name__)
@pytest.mark.parametrize('dt', [None, TimeInterval(T0 + timedelta(hours=5), T0 + timedelta(hours=30))])
def test_spatial_filters(kind, query, dt):
    shapes = _make(kind, 200, mix=True, seed=5)
    for i, shape in enumerate(_placed(kind)):
        shapes[i] = type(shape)(list(shape.geoshapes), dt=dt, properties={'id': i})
    if dt is not None:
        query = query.copy()
        query.set_dt(dt)
    listed = FeatureCollection(shapes)
    for name, rule in {
        'filter_by_intersection': ShapeColumns.time_intersects,
        'filter_contained_by': ShapeColumns.time_within,
        'filter_contains': ShapeColumns.time_contains,
    }.items():
        fc = _stored(shapes)
        kept = getattr(fc, name)(query)
        _same(kept, getattr(listed, name)(query).geoshapes)
        # Only shapes whose envelope and time leave the answer open were created
        candidates = listed._columns.envelope_overlaps(shape_envelope(query))
        if dt is not None:
            candidates &= ~listed._columns.has_dt | rule(listed._columns, dt)
        assert _created(fc) <= candidates.sum() < len(shapes)
        assert isinstance(kept._shapes, LazyStored)
    fc = _stored(shapes)
    assert fc.intersects(query) == listed.intersects(query)


@KINDS
def test_time_filters_create_no_shape(kind):
    shapes = _make(kind, 200)
    fc = _stored(shapes)
    dt = TimeInterval(T0 + timedelta(hours=3), T0 + timedelta(hours=9))
    kept = fc.filter_by_dt(dt)
    assert _created(fc) == _created(kept) == 0 < len(kept)
    _same(kept, FeatureCollection(shapes).filter_by_dt(dt).geoshapes)


@KINDS
@LAYOUT_OR_MIX
def test_rows_stay_matched(kind, mix):
    shapes = _make(kind, 200, mix)
    fc = _stored(shapes)
    first = fc[10]
    assert fc[10] is first
    store = fc._shapes.geometry._store(10)
    assert all(np.shares_memory(x, store.coords) for x in part_arrays(first))
    rng = np.random.default_rng(0)
    held, expected = fc._shapes, shapes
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
    _same(fc, shapes)


@KINDS
def test_track(kind):
    shapes = _multis(kind, 60, timed=True)
    shuffled = [shapes[i] for i in np.random.default_rng(2).permutation(60)]
    track, listed = _stored(shuffled, Track), Track(shuffled)
    _same(track, listed.geoshapes)
    window = slice(T0 + timedelta(hours=10), T0 + timedelta(hours=20))
    _same(track[window], listed[window].geoshapes)
    assert isinstance(track[window].copy(), Track)


@KINDS
@pytest.mark.parametrize('name', ['append', 'insert', 'pop', 'remove', 'set slice', 'delete', '+='])
def test_in_place_changes_leave_the_parent_and_siblings(kind, name):
    shapes, extra = _make(kind, 30, mix=True), GeoPoint(Coordinate(1, 2), properties={'id': -1})
    parent = _stored(shapes)
    subset, sibling = parent._subset(np.arange(5, 25)), parent._subset(np.arange(20))
    listed = FeatureCollection(shapes[5:25])
    _change(subset, name, extra)
    _change(listed, name, extra)
    _same(subset, listed.geoshapes)
    assert subset.bounds == listed.bounds
    _same(parent, shapes)
    _same(sibling, shapes[:20])


@KINDS
@LAYOUT_OR_MIX
def test_outputs_equal_the_list(kind, mix, tmp_path):
    for package in ('shapely', 'geopandas', 'polars', 'pandas', 'fastkml'):
        pytest.importorskip(package)
    shapes = _make(kind, 40, mix)
    stored = _outputs(_stored(shapes), tmp_path)
    listed = _outputs(FeatureCollection(shapes), tmp_path)
    for name, value in listed.items():
        assert stored[name] == value, name


@KINDS
def test_shapefile_and_m(kind, pyshp_round_trip):
    pytest.importorskip('shapefile')
    shapes = _multis(kind, 40, 'xyz')
    assert list(pyshp_round_trip(_stored(shapes))) == list(pyshp_round_trip(FeatureCollection(shapes)))
    mixed = _make(kind, 8, mix=True)
    assert _stored(mixed)._rows_with_m() == FeatureCollection(mixed)._rows_with_m() == [2, 3, 6, 7]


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
coords = np.concatenate([square, hole, square + 20, square + 50])
for kind, name, offsets in (
    (4, 'MULTIPOINT', ([0, 14, 19],)),
    (5, 'MULTILINESTRING', ([0, 5, 9, 14, 19], [0, 3, 4])),
    (6, 'MULTIPOLYGON', ([0, 5, 9, 14, 19], [0, 2, 3, 4], [0, 2, 3])),
):
    fc = FeatureCollection.from_ragged_array(kind, coords, [np.array(x) for x in offsets])
    assert fc.bounds == (0., 0., 59., 59.)
    kept = fc.filter_by_intersection(GeoBox(Coordinate(49., 60.), Coordinate(60., 49.)))
    assert len(kept) == 1 and kept[0].bounds == (50., 50., 59., 59.)
    for each in (fc, fc.copy(), pickle.loads(pickle.dumps(fc)), pickle.loads(pickle.dumps(fc)).copy()):
        out_kind, out, out_offsets = each.to_ragged_array()
        assert out_kind == kind and out_kind.name == name
        assert out.tolist() == coords.tolist()
        assert [x.tolist() for x in out_offsets] == list(offsets)
    assert FeatureCollection.from_ragged_array(out_kind, out, out_offsets)[0] == fc[0]
    try:
        fc.to_shapely()
    except ImportError as exc:
        assert 'geostructures[shapely]' in str(exc)
    else:
        raise AssertionError
'''
    subprocess.run([sys.executable, '-c', script], check=True)


@KINDS
def test_geometry_type(monkeypatch, kind):
    shapely = pytest.importorskip('shapely')
    fc = _read(kind, *_ragged(kind, 3))
    assert fc.to_ragged_array()[0] is shapely.GeometryType(kind)
    monkeypatch.setitem(sys.modules, 'shapely', None)
    stand_in = fc.to_ragged_array()[0]
    assert stand_in is _GeometryType(kind) and stand_in.name == shapely.GeometryType(kind).name


@KINDS
@pytest.mark.parametrize('layout', ['xy', 'xyz'])
def test_equal_to_before(kind, layout):
    coords, offsets = _ragged(kind, 150, layout)
    fc, before = _read(kind, coords, offsets), _before(kind, coords, offsets)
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
    assert [pickle.dumps(x) for x in _read(kind, coords, offsets)] == [
        pickle.dumps(x) for x in _before(kind, coords, offsets)
    ]
    assert fc.to_geojson() == before.to_geojson()


def test_values_are_put_right_and_the_arrays_left_alone():
    # Out of range, open, clockwise, of three vertices, and closed with three
    rings = [
        [[190., 95.], [200., 0.], [170., 10.], [190., 95.]],
        [[0., 0.], [0., 5.], [5., 5.], [5., 0.]],
        [[1., 1.], [2., 1.], [2., 2.]],
        [[7., 7.], [8., 8.], [7., 7.]],
    ]
    coords, starts = np.concatenate(rings), np.cumsum([0, *map(len, rings)])
    for kind, offsets in ((4, (starts,)), (5, (starts, np.array([0, 1, 4]))),
                          (6, (starts, np.array([0, 1, 3, 4]), np.array([0, 2, 3])))):
        given = [x.copy() for x in (coords, *offsets)]
        fc, before = _read(kind, coords, offsets), _before(kind, coords, offsets)
        for mine, theirs in zip((coords, *offsets), given):
            np.testing.assert_array_equal(mine, theirs)
            assert mine.flags.writeable
        assert _vertices(fc) == _vertices(before)
        _same_ragged(fc.to_ragged_array(), before.to_ragged_array())


def test_no_right_hand_rule_warning(caplog):
    list(_read(6, *_ragged(6, 20)))  # pylint: disable=expression-not-assigned
    assert not caplog.records


@KINDS
@pytest.mark.parametrize('make', [
    lambda c, o: (c.tolist(), [x.tolist() for x in o]),
    lambda c, o: (np.asfortranarray(c), tuple(x.astype(np.int32) for x in o)),
    lambda c, o: (np.round(c).astype(np.int64), tuple(x.astype(np.uint64) for x in o)),
    lambda c, o: (c.astype(np.float32), o),
    # Vertices left over before the first
    lambda c, o: (np.concatenate([np.full((7, 2), np.nan), c]), (o[0] + 7, *o[1:])),
])
def test_forms_of_the_arrays(kind, make):
    given = _ragged(kind, 50)
    coords, offsets = make(*given)
    fc = _read(kind, coords, offsets)
    # (Shapely itself takes fewer forms)
    before = _before(kind, np.ascontiguousarray(coords, dtype=float), [np.array(x, dtype=np.int64) for x in offsets])
    assert _vertices(fc) == _vertices(before)
    _same_ragged(fc.to_ragged_array(), before.to_ragged_array())


@pytest.mark.parametrize('kind', [5, 6])
def test_parts_left_over_at_either_end(kind):
    coords, offsets = _ragged(kind, 50)
    padded = np.concatenate([coords, [[np.inf, 0.]] * 3])
    given = padded, (*offsets[:-1], offsets[-1][5:11])
    fc, before = _read(kind, *given), _before(kind, *given)
    assert len(fc) == 5 and _vertices(fc) == _vertices(before)
    _same_ragged(fc.to_ragged_array(), before.to_ragged_array())


@KINDS
@pytest.mark.parametrize('layout', ['xy', 'xyz'])
def test_crs(kind, layout):
    pytest.importorskip('pyproj')
    coords, offsets = _ragged(kind, 100, layout)
    coords[:, 1] *= .9
    out = _read(kind, coords, offsets).to_ragged_array(crs='EPSG:3857')
    _same_ragged(out, _before(kind, coords, offsets).to_ragged_array(crs='EPSG:3857'))
    fc, before = _read(kind, out[1], out[2], 'EPSG:3857'), _before(kind, out[1], out[2], 'EPSG:3857')
    assert _vertices(fc) == _vertices(before)
    assert _wkb(fc.to_shapely('EPSG:3857')) == _wkb(before.to_shapely('EPSG:3857'))


@KINDS
def test_nan_z_is_read_as_before(kind):
    pytest.importorskip('shapely')
    coords = np.array([[0., 0., 1.], [1., 0., np.nan], [1., 1., 2.], [0., 0., 1.]])
    offsets = ([0, 4], [0, 1], [0, 1])[:kind - 3]
    fc = FeatureCollection.from_ragged_array(kind, coords, offsets)
    assert type(fc._shapes) is LazyShapes  # pylint: disable=unidiomatic-typecheck
    assert len(fc) == 1 and fc.bounds == (0., 0., 1., 1.)


@KINDS
def test_no_shapes(kind):
    for width in (2, 3):
        fc = _read(kind, np.empty((0, width)), ([0], [0], [0])[:kind - 3])
        assert len(fc) == 0 and list(fc) == []
        assert len(fc.copy()) == len(pickle.loads(pickle.dumps(fc))) == 0


XY = np.arange(16.).reshape(8, 2)


@pytest.mark.parametrize('kind, coords, offsets, match', [
    (4, XY, None, 'one array of offsets for multipoints'),
    (4, XY, ([0, 8], [0, 1]), 'one array of offsets for multipoints'),
    (4, XY, ([0., 8.],), 'one more than the multipoints'),
    (4, XY, ([0, 7],), r'number of coordinates \(8\)'),
    (4, XY, ([0, 4, 4, 8],), 'Empty geometries'),
    (4, XY, ([0, 5, 4, 8],), 'not decrease'),
    (4, np.where(XY == 13, np.inf, XY), ([0, 8],), r'row 6 \(counting from 0\) .* latitude inf'),
    (5, XY, ([0, 8],), "two arrays of offsets for multilinestrings: the lines', then the multilinestrings'"),
    (5, XY, ([0, 8], [0., 1.]), 'one more than the lines or multilinestrings'),
    (5, XY, ([0, 8], [0, 2]), r"multilinestrings' offsets .* number of lines \(1\)"),
    (5, XY, ([0, 9], [0, 1]), r"lines' offsets .* number of coordinates \(8\)"),
    (5, XY, ([0, 1, 8], [0, 2]), 'at least two vertices'),
    (5, XY, ([0, 4, 4, 8], [0, 3]), 'Empty geometries'),
    (5, XY, ([0, 4, 8], [0, 0, 2]), 'Empty geometries'),
    (6, XY, ([0, 8], [0, 1]), "three arrays of offsets for multipolygons: the rings', then the polygons', then"),
    (6, XY, ([0, 8], [0, 1], []), 'one more than the rings, polygons or multipolygons'),
    (6, XY, ([0, 8], [0, 1], [0, 2]), r"multipolygons' offsets .* number of polygons \(1\)"),
    (6, XY, ([0, 8], [0, 2], [0, 1]), r"polygons' offsets .* number of rings \(1\)"),
    (6, XY, ([0, 9], [0, 1], [0, 1]), r"rings' offsets .* number of coordinates \(8\)"),
    (6, XY, ([0, 4, 8], [0, 1, 1, 2], [0, 3]), 'Empty geometries'),
    (6, XY, ([0, 4, 8], [0, 1, 2], [0, 2, 1]), 'not decrease'),
    (6, XY, ([0, 2, 8], [0, 2], [0, 1]), 'at least three vertices'),
    # The row is the caller's, where the offsets start later
    (6, np.where(XY == 13, np.nan, XY), ([0, 4, 8], [0, 1, 2], [1, 2]), r'row 6 \(counting from 0\)'),
])
def test_refuses(kind, coords, offsets, match):
    with pytest.raises(ValueError, match=match):
        FeatureCollection.from_ragged_array(kind, coords, offsets)


# --------------------------------------------------------- the caller's arrays

def _right(kind, n=50, layout='xy'):
    """Arrays that need nothing changed"""
    store = STORES[kind].from_arrays(*random_multis(kind, n, layout, holes=(0, 2)), layout=layout)
    return store.coords.copy(), tuple(x.copy() for x in store.levels)


@KINDS
@pytest.mark.parametrize('make', [_right, _ragged])
def test_writable_arrays_are_copied(kind, make):
    coords, offsets = make(kind)
    expected = _vertices(_read(kind, coords, offsets))
    views = [x.view() for x in (coords, *offsets)]
    for view in views:
        view.flags.writeable = False
    collections = [_read(kind, coords, offsets), _read(kind, views[0], views[1:])]
    coords[:] = np.nan
    for x in offsets:
        x[:] = 0
    for fc in collections:
        assert _vertices(fc) == expected
    assert all(x.flags.writeable for x in (coords, *offsets))


@KINDS
def test_read_only_arrays_are_shared(kind):
    coords, offsets = _right(kind)
    for x in (coords, *offsets):
        x.flags.writeable = False
    store = _read(kind, coords, offsets)._shapes.geometry.stores[0]
    for mine, theirs in zip((store.coords, *store.levels), (coords, *offsets)):
        assert np.shares_memory(mine, theirs)


@KINDS
@pytest.mark.parametrize('crs', [None, 'EPSG:3857'])
def test_written_coordinates_cannot_be_made_writable(kind, crs):
    if crs is not None:
        pytest.importorskip('pyproj')
    fc = _read(kind, *_ragged(kind, 50, 'xyz', holes=(0,)), crs)
    expected = _vertices(fc)
    for each in (
        fc, fc[5:20], fc.copy(), fc[5:20].copy(), pickle.loads(pickle.dumps(fc)), copy.deepcopy(fc),
        _stored(_make(kind, 20, mix=True)),
    ):
        for include_z in (None, True, False):
            out = each.to_ragged_array(include_z, crs)[1]
            with pytest.raises(ValueError, match='WRITEABLE'):
                out.flags.writeable = True
    assert _vertices(fc) == expected
    assert np.shares_memory(fc.to_ragged_array()[1], fc._shapes.geometry.stores[0].coords)


# -------------------------------------------------- nothing extra leaves a subset

@KINDS
@pytest.mark.parametrize('share', [.01, .5])
@LAYOUT_OR_MIX
def test_a_subset_ships_its_own_rows(kind, share, mix):
    shapes = _make(kind, 400, mix)
    rows = np.sort(np.random.default_rng(1).permutation(400)[:int(400 * share)])
    subset, alone = _stored(shapes)._subset(rows), _stored([shapes[i] for i in rows])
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
    listed = FeatureCollection([shapes[i] for i in rows])
    for include_z in (None, True, False):
        out = subset.to_ragged_array(include_z)
        assert len(out[1]) == n and len(out[2][-1]) == len(rows) + 1
        _same_ragged(out, listed.to_ragged_array(include_z))
    assert _wkb(subset.to_shapely()) == _wkb(listed.to_shapely())


@KINDS
def test_a_whole_collection_is_copied_without_its_coordinates(kind):
    for mix in (False, True):
        fc = _stored(_make(kind, 30, mix))
        for mine, theirs in zip(fc.copy()._shapes.geometry.stores, fc._shapes.geometry.stores):
            assert mine is theirs


@KINDS
def test_unpickled_collections_copy_and_export_without_shapely(monkeypatch, kind):
    fc = _read(kind, *_ragged(kind, 30))
    list(fc)  # pylint: disable=expression-not-assigned
    back = pickle.loads(pickle.dumps(fc))
    monkeypatch.setitem(sys.modules, 'shapely', None)
    for each, expected in ((back, fc), (back.copy(), fc), (back[5:20].copy(), fc[5:20])):
        assert each._shapes.changed() == []
        _same_ragged(each.to_ragged_array(), expected.to_ragged_array())


# ------------------------------------------ multi-shapes changed in place (deprecated)

FAR = [Coordinate(100, 45), Coordinate(101, 45), Coordinate(101, 46), Coordinate(100, 45)]
MOVED = {
    4: MultiGeoPoint([GeoPoint(x) for x in FAR[:2]]),
    5: MultiGeoLineString([GeoLineString(FAR), LINE]),
    6: MultiGeoPolygon([GeoPolygon(FAR), SQUARE]),
}
PARTS = {
    # Of either kind the parts may be: with Coordinates, or with arrays of another store
    'geoshapes': lambda x, kind: setattr(x, 'geoshapes', MOVED[kind].geoshapes),
    'array geoshapes': lambda x, kind: setattr(x, 'geoshapes', _stored([MOVED[kind]])[0].geoshapes),
    'fewer geoshapes': lambda x, kind: setattr(x, 'geoshapes', x.geoshapes[1:]),
}
CHANGES = [
    *(pytest.param(kind, change, id=f'{kind} {name}') for kind in STORES for name, change in PARTS.items()),
    pytest.param(4, lambda x, _: setattr(x.geoshapes[1], 'coordinate', FAR[0]), id='a coordinate'),
    pytest.param(5, lambda x, _: setattr(x.geoshapes[1], 'vertices', tuple(FAR)), id='vertices'),
    pytest.param(6, lambda x, _: setattr(x.geoshapes[1], 'outline', tuple(FAR)), id='an outline'),
    pytest.param(6, lambda x, _: setattr(x.geoshapes[0], 'holes', ()), id='no holes'),
    pytest.param(6, lambda x, _: setattr(x.geoshapes[0].holes[0], 'outline', tuple(FAR)), id="a hole's outline"),
    pytest.param(6, lambda x, _: setattr(x, 'geoshapes', (GeoBox(FAR[2], FAR[1]),)), id='a box'),
]


def _near(kind):
    """Ten multi-shapes of two parts, made anew each time"""
    def moved(coords, i):
        return [Coordinate(x.longitude + i, x.latitude) for x in coords]
    small = [Coordinate(1, 1), Coordinate(2, 1), Coordinate(2, 2), Coordinate(1, 1)]
    out = []
    for i in range(10):
        if kind == 4:
            shape = MultiGeoPoint([GeoPoint(x) for x in moved(small[:3], i)], properties={'id': i})
        elif kind == 5:
            shape = MultiGeoLineString([GeoLineString(moved(x, i)) for x in (small, LINE.vertices)],
                                       properties={'id': i})
        else:
            shape = MultiGeoPolygon([
                GeoPolygon(moved(SQUARE.outline, i), holes=[GeoPolygon(moved(small, i))]),
                GeoPolygon(moved(small, i + 30)),
            ], properties={'id': i})
        out.append(shape)
    return out


@pytest.mark.parametrize('kind, change', CHANGES)
@pytest.mark.parametrize('created_first', [False, True])
def test_answers_follow_a_shape_changed_in_place(kind, change, created_first):
    fc, listed = _stored(_near(kind)), FeatureCollection(_near(kind))
    if created_first:
        list(fc)  # pylint: disable=expression-not-assigned
    fc._shapes.geometry.envelopes()
    for each in (fc, listed):
        change(each[3], kind)
    assert fc._shapes.changed() == [3]
    subset, listed_subset = fc._subset(np.arange(2, 9)), FeatureCollection(listed.geoshapes[2:9])
    queries = (GeoBox(Coordinate(99, 47), Coordinate(102, 44)), GeoBox(Coordinate(4.5, 1.6), Coordinate(4.9, 1.2)))
    for mine, theirs in (
        (subset, listed_subset), (fc.copy(), listed), (pickle.loads(pickle.dumps(fc)), listed), (fc, listed),
    ):
        assert mine.bounds == theirs.bounds
        np.testing.assert_array_equal(mine._columns.envelopes, theirs._columns.envelopes)
        for query in queries:
            for name in ('filter_by_intersection', 'filter_contained_by', 'filter_contains'):
                _same(getattr(mine, name)(query), getattr(theirs, name)(query).geoshapes)
    pytest.importorskip('shapely')
    _same_ragged(fc.to_ragged_array(), listed.to_ragged_array())
    assert _wkb(fc.to_shapely()) == _wkb(listed.to_shapely())


@KINDS
def test_only_shapes_given_other_coordinates_count_as_changed(kind):
    fc = _read(kind, *_ragged(kind, 10))
    back = pickle.loads(pickle.dumps(_created_all(fc)))
    # Read, unpickled, or changed in another way: the coordinates are as they were
    _vertices(fc[:5])
    fc[1].dt = TimeInterval(T0, T0)
    fc[2].geoshapes = tuple(fc[2].geoshapes)
    for each in (fc, back):
        assert each._shapes.changed() == []
    # Another row's parts are arrays of the same store
    fc[3].geoshapes = fc[4].geoshapes
    assert fc._shapes.changed() == [3]


def _created_all(fc):
    list(fc)  # pylint: disable=expression-not-assigned
    return fc


@KINDS
def test_a_property_set_on_a_subsets_shape_stays_there(kind):
    # As for lines (see test_ragged_io)
    fc = _read(kind, *_ragged(kind, 10))
    subset = fc._subset(np.arange(5))
    subset[0].set_property('seen', True)
    assert 'seen' not in fc[0].properties
    fc[7].set_property('seen', True)
    later = fc._subset(np.arange(5, 10))
    assert later[2] is fc[7] and later[2].properties == {'seen': True}
    assert fc._shapes.changed() == []

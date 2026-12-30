"""
Phase 4.2b: ragged arrays of lines into the line store and out of it, without
Shapely; what leaves a subset carries its own rows alone; and lines changed in
place (deprecated). Equality is with the path through Shapely that
from_ragged_array took before.
"""
# pylint: disable=protected-access
import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoBox, GeoLineString, GeoPoint, Track
from geostructures._object_store import ObjectStore
from geostructures._ragged_io import _GeometryType, _held
from geostructures._shapely_io import LazyPoints, LazyShapes
from geostructures._stored_shapes import LazyStored
from tests.functions import built_from_shapely
from tests.test_line_store import random_lines
from tests.test_stored_shapes import QUERIES, _created, _lines, _mixed_layouts, _same, _stored

LINESTRING = 1


def _ragged(n=300, layout='xy', seed=0):
    """n lines of two vertices or more, as (coords, offsets)"""
    return random_lines(n, layout, seed, 2)


def _before(coords, offsets, crs=None):
    """The collection from_ragged_array gave before this phase"""
    shapely = pytest.importorskip('shapely')
    return built_from_shapely(
        shapely.from_ragged_array(shapely.GeometryType.LINESTRING, coords, (offsets,)), crs=crs
    )


def _read(coords, offsets, crs=None):
    fc = FeatureCollection.from_ragged_array(LINESTRING, coords, (offsets,), crs=crs)
    assert isinstance(fc._shapes, LazyStored)
    return fc


def _same_ragged(mine, theirs):
    assert mine[0] == theirs[0]
    np.testing.assert_array_equal(mine[1], theirs[1])
    assert mine[1].dtype == theirs[1].dtype and mine[1].flags.c_contiguous
    assert len(mine[2]) == len(theirs[2]) == 1
    np.testing.assert_array_equal(mine[2][0], theirs[2][0])
    assert mine[2][0].dtype == theirs[2][0].dtype


def _wkb(geometries):
    import shapely
    return [shapely.to_wkb(x, include_srid=True) for x in geometries]


# --------------------------------------------------------------- without Shapely

def test_without_shapely():
    # In a fresh interpreter where importing Shapely fails, so nothing is left
    # over from another test
    script = '''
import sys
sys.modules['shapely'] = None
import numpy as np
from geostructures import Coordinate, FeatureCollection, GeoBox
coords = np.array([[0., 0.], [1., 1.], [50., 50.], [51., 51.], [52., 50.]])
fc = FeatureCollection.from_ragged_array(1, coords, (np.array([0, 2, 5]),))
assert fc.bounds == (0., 0., 52., 51.)
kept = fc.filter_by_intersection(GeoBox(Coordinate(49., 60.), Coordinate(60., 49.)))
assert len(kept) == 1 and kept[0].vertices[0] == Coordinate(50., 50.)
kind, out, (offsets,) = kept.to_ragged_array()
assert kind == 1 and kind.name == 'LINESTRING'
assert out.tolist() == coords[2:].tolist() and offsets.tolist() == [0, 3]
assert FeatureCollection.from_ragged_array(kind, out, (offsets,))[0] == fc[1]
try:
    fc.to_shapely()
except ImportError as exc:
    assert 'geostructures[shapely]' in str(exc)
else:
    raise AssertionError
'''
    subprocess.run([sys.executable, '-c', script], check=True)


def test_reading_does_not_import_shapely():
    script = '''
import sys
import numpy as np
from geostructures import FeatureCollection
fc = FeatureCollection.from_ragged_array(1, np.array([[0., 0.], [1., 1.]]), (np.array([0, 2]),))
fc.bounds, fc[0], fc.copy()
assert 'shapely' not in sys.modules
'''
    subprocess.run([sys.executable, '-c', script], check=True)


def test_geometry_type():
    fc = _read(*_ragged(3))
    try:
        from shapely import GeometryType
    except ImportError:
        GeometryType = _GeometryType
    assert fc.to_ragged_array()[0] is GeometryType.LINESTRING


def test_geometry_type_without_shapely(monkeypatch):
    monkeypatch.setitem(sys.modules, 'shapely', None)
    kind = _read(*_ragged(3)).to_ragged_array()[0]
    assert kind is _GeometryType.LINESTRING and kind == LINESTRING


# ----------------------------------------------------------- equal to before

@pytest.mark.parametrize('layout', ['xy', 'xyz'])
def test_equal_to_before(layout):
    coords, offsets = _ragged(2_000, layout)
    fc, before = _read(coords, offsets), _before(coords, offsets)
    assert fc.bounds == before.bounds
    for include_z in (None, True, False):
        _same_ragged(fc.to_ragged_array(include_z), before.to_ragged_array(include_z))
    assert _wkb(fc.to_shapely()) == _wkb(before.to_shapely())
    assert _created(fc) == 0
    for query in QUERIES:
        for name in ('filter_by_intersection', 'filter_contained_by', 'filter_contains'):
            kept, expected = getattr(fc, name)(query), getattr(before, name)(query)
            _same(kept, expected.geoshapes)
            if len(kept):
                _same_ragged(kept.to_ragged_array(), expected.to_ragged_array())
                assert _wkb(kept.to_shapely()) == _wkb(expected.to_shapely())
        assert fc.intersects(query) == before.intersects(query)
    _same(fc, before.geoshapes)
    assert [pickle.dumps(x) for x in _read(coords, offsets)] == [
        pickle.dumps(x) for x in _before(coords, offsets)
    ]
    pytest.importorskip('polars')
    assert fc.to_polars(geometry_as='wkt').equals(before.to_polars(geometry_as='wkt'))
    assert fc.to_geojson() == before.to_geojson()


def test_out_of_range_values_are_wrapped_and_the_arrays_left_alone():
    coords = np.array([
        [190., 95.], [-540., 0.], [180., 10.], [-180., -90.], [1000., 200.], [540., -100.],
    ])
    offsets = np.array([0, 2, 6])
    given = coords.copy(), offsets.copy()
    fc = _read(coords, offsets)
    assert [x.vertices for x in fc] == [
        tuple(Coordinate(*row) for row in part) for part in (coords[:2].tolist(), coords[2:].tolist())
    ]
    np.testing.assert_array_equal(coords, given[0])
    np.testing.assert_array_equal(offsets, given[1])
    assert coords.flags.writeable and offsets.flags.writeable
    before = _before(coords, offsets)
    _same(fc, before.geoshapes)
    _same_ragged(fc.to_ragged_array(), before.to_ragged_array())


@pytest.mark.parametrize('make', [
    lambda c, o: (c.tolist(), o.tolist()),
    lambda c, o: (np.asfortranarray(c), o.astype(np.int32)),
    lambda c, o: (np.repeat(c, 2, axis=0)[::2], np.repeat(o, 2)[::2]),
    lambda c, o: (np.round(c).astype(np.int64), o.astype(np.uint32)),
    lambda c, o: (c.astype(np.float32), o),
    # Offsets of a slice of a larger array
    lambda c, o: (np.concatenate([np.full((7, 2), np.nan), c]), o + 7),
])
def test_forms_of_the_arrays(make):
    coords, offsets = make(*_ragged(50))
    fc = _read(coords, offsets)
    _same(fc, _before(coords, np.asarray(offsets).astype(np.int64)).geoshapes)
    assert fc.to_ragged_array()[2][0][0] == 0


@pytest.mark.parametrize('layout', ['xy', 'xyz'])
def test_crs(layout):
    pytest.importorskip('pyproj')
    coords, offsets = _ragged(200, layout)
    coords[:, 1] *= .9
    out = _read(coords, offsets).to_ragged_array(crs='EPSG:3857')
    _same_ragged(out, _before(coords, offsets).to_ragged_array(crs='EPSG:3857'))
    _same_ragged(
        _read(coords, offsets).to_ragged_array(crs='EPSG:4326'), _before(coords, offsets).to_ragged_array()
    )
    fc, before = _read(out[1], out[2][0], 'EPSG:3857'), _before(out[1], out[2][0], 'EPSG:3857')
    _same(fc, before.geoshapes)
    assert fc.bounds == before.bounds
    assert _wkb(fc.to_shapely('EPSG:3857')) == _wkb(before.to_shapely('EPSG:3857'))


def _with_nan_z(kind):
    """
    A ragged array of the kind whose shapes have no NaN Z, or one on a vertex
    in the middle, at the ends of a ring, or everywhere, in the outline or a
    hole; its offsets, and which shapes have one
    """
    rng, nan = np.random.default_rng(3), np.nan
    square = np.array([[0, 0], [9, 0], [9, 9], [0, 9], [0, 0]], dtype=float)
    heights = [[1, 2, 3, 4, 1], [1, nan, 3, 4, 1], [nan, 2, 3, 4, nan], [nan] * 5, [1, 2, 3, 4, nan]]
    # Two lines (or rings) to a shape, or part, of which there are 25
    pairs = [(a, b) for a in range(5) for b in range(5)]
    rows, lengths = [], []
    for i, pair in enumerate(pairs):
        for k, number in enumerate(pair):
            ring = np.column_stack([square * (1 - k / 2) / 9 + [i, k / 9], heights[number]])
            # Some clockwise, some left open, some triangles
            ring = ring[::-1] if rng.random() < .3 else ring
            ring = ring[:rng.choice([3, 4, 5, 5])]
            rows.append(ring)
            lengths.append(len(ring))
    has = [any(np.isnan(rows[2 * i + k][:, 2]).any() for k in (0, 1)) for i in range(25)]
    vertices = np.cumsum([0, *lengths])
    twos, fives = np.arange(0, 51, 2), np.arange(0, 26, 5)
    if kind in (1, 4):
        offsets, has = (vertices,), [np.isnan(x[:, 2]).any() for x in rows]
    elif kind in (3, 5):
        offsets = vertices, twos
    else:
        offsets, has = (vertices, twos, fives), [any(has[i:i + 5]) for i in range(0, 25, 5)]
    return np.concatenate(rows), offsets, np.array(has)


def _values(shape):
    """What defines a shape, as text, since NaN equals nothing"""
    parts = getattr(shape, 'geoshapes', ())
    line = getattr(shape, 'outline', getattr(shape, 'vertices', ()))
    return repr((
        type(shape), [_values(x) for x in (*parts, *getattr(shape, 'holes', ()))],
        [x.to_float() for x in (*line, *([shape.coordinate] if isinstance(shape, GeoPoint) else ()))],
    ))


@pytest.mark.parametrize('kind', [1, 3, 4, 5, 6])
@pytest.mark.parametrize('crs', [None, 'EPSG:3857'])
def test_nan_z_is_read_as_before(kind, crs):
    shapely = pytest.importorskip('shapely')
    if crs:
        pytest.importorskip('pyproj')
    coords, offsets, has_nan = _with_nan_z(kind)
    given = coords.copy()
    fc = FeatureCollection.from_ragged_array(kind, coords, offsets, crs)
    before = built_from_shapely(
        shapely.from_ragged_array(shapely.GeometryType(kind), coords, offsets), crs=crs
    )
    np.testing.assert_array_equal(coords, given)
    assert type(before._shapes) is LazyShapes  # pylint: disable=unidiomatic-typecheck
    # Those with one are made at once, and only those
    assert fc._shapes.created().tolist() == has_nan.tolist()
    # (Every multipolygon has one)
    assert has_nan.any() and (kind == 6 or not has_nan.all())
    assert fc.bounds == before.bounds
    np.testing.assert_array_equal(fc._columns.envelopes, before._columns.envelopes)
    assert _wkb(fc.to_shapely()) == _wkb(before.to_shapely())
    mine, theirs = fc.to_ragged_array(), before.to_ragged_array()
    assert mine[0] == theirs[0] and all(map(np.array_equal, mine[2], theirs[2]))
    np.testing.assert_array_equal(mine[1], theirs[1])
    assert [_values(x) for x in fc] == [_values(x) for x in before]
    # A later change to the caller's array reaches no shape
    coords[:] = 0
    assert [_values(x) for x in fc] == [_values(x) for x in before]


@pytest.mark.parametrize('kind', [1, 3, 4, 5, 6])
def test_nan_z_on_every_shape_and_with_a_bad_longitude(kind):
    coords, offsets, _ = _with_nan_z(kind)
    coords[:, 2] = np.nan
    fc = FeatureCollection.from_ragged_array(kind, coords, offsets)
    assert [type(x) for x in fc._shapes.geometry.stores] == [ObjectStore]
    coords[4, 0] = np.inf
    with pytest.raises(ValueError, match=r'row 4 \(counting from 0\) of the coordinates has longitude inf'):
        FeatureCollection.from_ragged_array(kind, coords, offsets)


@pytest.mark.parametrize('coords', [
    np.array([[0., 1.], [200., 95.], [-180., -90.]]), np.array([[0., 1., 2.], [3., 4., np.nan]]),
], ids=['xy', 'NaN Z'])
@pytest.mark.parametrize('crs', [None, 'EPSG:4326'])
def test_points(coords, crs):
    shapely = pytest.importorskip('shapely')
    if crs:
        pytest.importorskip('pyproj')
    given = coords.copy()
    before = FeatureCollection.from_shapely(shapely.from_ragged_array(shapely.GeometryType.POINT, coords), crs=crs)
    for offsets in (None, ()):
        fc = FeatureCollection.from_ragged_array(0, given, offsets, crs)
        assert type(fc._shapes) is LazyPoints  # pylint: disable=unidiomatic-typecheck
        given_back, given = given, coords.copy()
        given_back[:] = 7
        assert [_values(x) for x in fc] == [_values(x) for x in before]
        assert fc.bounds == before.bounds
        assert _wkb(fc.to_shapely()) == _wkb(before.to_shapely())
        for mine, theirs in zip(fc.to_ragged_array()[1:], before.to_ragged_array()[1:]):
            np.testing.assert_array_equal(mine, theirs)


@pytest.mark.parametrize('coords', [np.empty((0, 2)), np.empty((0, 3))])
def test_no_points(coords):
    fc = FeatureCollection.from_ragged_array(0, coords)
    assert len(fc) == len(fc.copy()) == 0 and list(fc) == []


@pytest.mark.parametrize('kind, coords, offsets, match', [
    (0, np.zeros((2, 2)), (np.array([0, 2]),), "'offsets' should not be provided"),
    (0, np.zeros((2, 4)), None, 'Coordinates must be'),
    (0, np.array([[0., 1.], [0., np.nan]]), None, r'row 1 \(counting from 0\) of the coordinates has latitude nan'),
    (2, np.zeros((4, 2)), (np.array([0, 4]),), 'Geometry type 2 is not supported'),
    (7, np.zeros((4, 2)), (np.array([0, 4]),), 'Geometry type 7 is not supported'),
    ('POINT', np.zeros((4, 2)), None, 'Geometry type POINT is not supported'),
])
def test_points_and_types_refused(kind, coords, offsets, match):
    with pytest.raises(ValueError, match=match):
        FeatureCollection.from_ragged_array(kind, coords, offsets)


def test_no_type_needs_shapely():
    script = '''
import sys
sys.modules['shapely'] = None
import numpy as np
from geostructures import FeatureCollection
nan = float('nan')
ring = np.array([[0., 0., 1.], [1., 0., nan], [1., 1., 3.], [0., 0., 1.]])
offsets = np.array([0, 4]), np.array([0, 1]), np.array([0, 1])
for kind, count in ((0, 0), (1, 1), (3, 2), (4, 1), (5, 2), (6, 3)):
    for z in (nan, 2.):
        ring[1, 2] = z
        fc = FeatureCollection.from_ragged_array(kind, ring, offsets[:count])
        assert fc.bounds == (0., 0., 1., 1.) and len(fc) == len(list(fc)) == (1 if kind else 4)
'''
    subprocess.run([sys.executable, '-c', script], check=True)


def test_no_lines():
    for coords, offsets in ((np.empty((0, 2)), [0]), (np.empty((0, 3)), [0]), (np.zeros((5, 2)), [5])):
        fc = _read(coords, np.array(offsets))
        assert len(fc) == 0 and list(fc) == []
        assert len(fc.copy()) == len(pickle.loads(pickle.dumps(fc))) == 0
        pytest.importorskip('shapely')
        assert len(fc.to_shapely()) == 0
        with pytest.raises(ValueError, match='not supported'):
            fc.to_ragged_array()


XY = np.arange(10.).reshape(5, 2)


@pytest.mark.parametrize('coords, offsets, match', [
    (XY, None, 'one array of offsets'),
    (XY, (), 'one array of offsets'),
    (XY, ([0, 5], [0, 1]), 'one array of offsets'),
    (XY, ([0., 5.],), 'array of integers'),
    (XY, ([[0, 5]],), 'array of integers'),
    (XY, (np.array([], dtype=int),), 'array of integers'),
    (XY, ([0, 2, 4],), 'end at the number'),
    (XY, ([0, 2, 7],), 'end at the number'),
    (XY, ([-2, 2, 5],), 'end at the number'),
    (XY, ([0, 4, 2, 5],), 'not decrease'),
    (XY, ([0, 2, 2, 5],), 'Empty geometries'),
    (XY, ([0, 1, 5],), 'at least two vertices'),
    (XY.ravel(), ([0, 5],), 'Coordinates must be'),
    (np.zeros((5, 4)), ([0, 5],), 'Coordinates must be'),
    (np.where(XY == 3, np.nan, XY), ([0, 5],), r'row 1 \(counting from 0\) of the coordinates has latitude nan'),
    (np.where(XY == 4, -np.inf, XY), ([0, 5],), r'row 2 \(counting from 0\) of the coordinates has longitude -inf'),
    # The row is the caller's, where the offsets start later
    (np.where(XY == 6, np.inf, XY), ([1, 5],), r'row 3 \(counting from 0\) of the coordinates has longitude inf'),
])
def test_refuses(coords, offsets, match):
    with pytest.raises(ValueError, match=match):
        FeatureCollection.from_ragged_array(LINESTRING, coords, offsets)


def test_refuses_not_finite_with_a_crs():
    pytest.importorskip('pyproj')
    with pytest.raises(ValueError, match=r'row 1 \(counting from 0\) of the coordinates has latitude nan'):
        FeatureCollection.from_ragged_array(
            LINESTRING, np.where(XY == 3, np.nan, XY), ([0, 5],), crs='EPSG:3857'
        )


def test_track_needs_times():
    coords, offsets = _ragged(5)
    with pytest.raises(ValueError, match='associated time'):
        Track.from_ragged_array(LINESTRING, coords, (offsets,))


# --------------------------------------------------------- the caller's arrays

def test_writable_arrays_are_copied():
    coords, offsets = _ragged(100)
    expected = _read(coords.copy(), offsets.copy())
    # A read-only view of an array that can still be written to is no safer
    views = coords.view(), offsets.view()
    for view in views:
        view.flags.writeable = False
    for given in ((coords, offsets), views):
        fc = _read(*given)
        store = fc._shapes.geometry.stores[0]
        assert not np.shares_memory(store.coords, coords)
        assert not np.shares_memory(store.offsets, offsets)
        kept = coords.copy(), offsets.copy()
        coords[:], offsets[:] = np.nan, 0
        _same(fc, expected.geoshapes)
        assert fc.bounds == expected.bounds
        coords[:], offsets[:] = kept
    assert coords.flags.writeable and offsets.flags.writeable


def test_read_only_arrays_are_shared():
    coords, offsets = _ragged(100)
    coords.flags.writeable = offsets.flags.writeable = False
    store = _read(coords, offsets)._shapes.geometry.stores[0]
    assert np.shares_memory(store.coords, coords) and np.shares_memory(store.offsets, offsets)
    # Memory numpy does not own, as a memory map or an Arrow buffer
    buffer = np.frombuffer(coords.tobytes()).reshape(coords.shape)
    assert _held(buffer) is buffer


def test_written_coordinates_are_read_only_and_come_back_shared():
    fc = _read(*_ragged(100, 'xyz'))
    store = fc._shapes.geometry.stores[0]
    kind, coords, offsets = fc.to_ragged_array()
    assert np.shares_memory(coords, store.coords)
    again = FeatureCollection.from_ragged_array(kind, coords, offsets)
    assert np.shares_memory(again._shapes.geometry.stores[0].coords, store.coords)
    for out in (
        coords, fc.to_ragged_array(include_z=False)[1], fc[:3].to_ragged_array()[1],
    ):
        with pytest.raises(ValueError, match='read-only'):
            out[0] = 0


@pytest.mark.parametrize('crs', [None, 'EPSG:3857'])
@pytest.mark.parametrize('layout', ['xy', 'xyz'])
def test_written_coordinates_cannot_be_made_writable(crs, layout):
    if crs is not None:
        pytest.importorskip('pyproj')
    coords, offsets = _ragged(50, layout)
    if crs is None:
        coords[0] = 200.  # wrapped, in a copy
    fc = _read(coords, offsets, crs)
    for each in (
        fc, fc[5:20], fc.copy(), fc[5:20].copy(), pickle.loads(pickle.dumps(fc)), copy.deepcopy(fc),
        _stored(list(fc)), _stored(_mixed_layouts(20)),
    ):
        expected = [x.vertices for x in _stored(list(each))]
        for include_z in (None, True, False):
            for out_crs in {None, crs}:
                out = each.to_ragged_array(include_z, out_crs)[1]
                with pytest.raises(ValueError, match='WRITEABLE'):
                    out.flags.writeable = True
        assert [x.vertices for x in each] == expected


# -------------------------------------------------- nothing extra leaves a subset

def _alone(fc):
    """The same rows, in a collection built from them alone"""
    return _stored([x.copy() for x in fc])


@pytest.mark.parametrize('share', [.01, .5])
@pytest.mark.parametrize('make', [_lines, _mixed_layouts])
def test_a_subset_ships_its_own_rows(share, make):
    fc = _stored(make(2_000))
    rows = np.sort(np.random.default_rng(1).permutation(2_000)[:int(2_000 * share)])
    subset, alone = fc._subset(rows), _alone(fc._subset(rows))
    n = sum(len(x.coords) for x in alone._shapes.geometry.stores)

    fresh = _stored(make(2_000))._subset(rows)
    size, expected = len(pickle.dumps(fresh)), len(pickle.dumps(alone))
    assert abs(size - expected) < 100
    for new in (pickle.loads(pickle.dumps(fresh)), copy.deepcopy(fresh), fresh.copy(), fresh.copy().copy()):
        stores = new._shapes.geometry.stores
        assert sum(len(x.coords) for x in stores) == n
        assert sum(len(x) for x in stores) == len(rows)
        assert new.bounds == alone.bounds
        _same(new, alone.geoshapes)
    # The subset itself still shares its parent's
    assert subset._shapes.geometry.stores is fc._shapes.geometry.stores

    pytest.importorskip('shapely')
    listed = FeatureCollection(list(alone))
    for include_z in (None, True, False):
        out = subset.to_ragged_array(include_z)
        assert len(out[1]) == n and len(out[2][0]) == len(rows) + 1
        _same_ragged(out, listed.to_ragged_array(include_z))
    assert _wkb(subset.to_shapely()) == _wkb(listed.to_shapely())


def test_a_subset_of_one_layout_of_several():
    pytest.importorskip('shapely')
    lines = _mixed_layouts(40)
    for k in range(4):
        subset = _stored(lines)._subset(np.arange(k, 40, 4))
        listed = FeatureCollection(lines[k::4])
        _same_ragged(subset.to_ragged_array(), listed.to_ragged_array())
        assert _wkb(subset.to_shapely()) == _wkb(listed.to_shapely())
        copied = subset.copy()._shapes.geometry
        assert len(copied.stores) == 1 and copied._positions is None
        _same(subset.copy(), lines[k::4])


def test_rows_reordered_and_repeated():
    pytest.importorskip('shapely')
    for lines in (_lines(30), _mixed_layouts(30)):
        idx = np.array([7, 3, 3, 29, 0, 7])
        held = _stored(lines)._shapes.take(idx)
        fc, listed = FeatureCollection._from_lazy(held), FeatureCollection([lines[i] for i in idx])
        for each in (fc, fc.copy(), pickle.loads(pickle.dumps(fc))):
            _same(each, listed.geoshapes)
            _same_ragged(each.to_ragged_array(), listed.to_ragged_array())


def test_a_whole_collection_is_copied_without_its_coordinates():
    for lines in (_lines(30), _mixed_layouts(30)):
        fc = _stored(lines)
        fc.bounds  # pylint: disable=pointless-statement
        copied = fc.copy()
        for mine, theirs in zip(copied._shapes.geometry.stores, fc._shapes.geometry.stores):
            assert mine is theirs
        assert fc._shapes.compacted() is fc._shapes


def test_copies_keep_shapes_already_created():
    fc = _stored(_lines(30))._subset(np.arange(10, 20))
    line = fc[4]
    assert fc.copy()[4] is line
    assert fc._shapes.compacted()[4] is line
    assert pickle.loads(pickle.dumps(fc))[4] == line
    track = _stored(_lines(30, timed=True), Track)
    part = track[5:15].copy()
    assert isinstance(part, Track) and len(part._shapes.geometry.stores[0]) == 10


def test_unpickled_collections_copy_and_export_without_shapely(monkeypatch):
    fc = _read(*_ragged(30))
    list(fc)  # pylint: disable=expression-not-assigned
    back = pickle.loads(pickle.dumps(fc))
    monkeypatch.setitem(sys.modules, 'shapely', None)
    for each, expected in (
        (back, fc), (back.copy(), fc), (back.copy().copy(), fc), (copy.deepcopy(back.copy()), fc),
        (back[5:20].copy(), fc[5:20]), (pickle.loads(pickle.dumps(back[5:20].copy())), fc[5:20]),
    ):
        assert each._shapes.changed() == []
        out = each.to_ragged_array()
        _same_ragged(out, expected.to_ragged_array())
        assert not out[1].flags.writeable


# ----------------------------------------------- lines changed in place (deprecated)

MOVED = [Coordinate(100.5, 45.5), Coordinate(100.6, 45.6)]
AROUND_MOVED = GeoBox(Coordinate(100., 46.), Coordinate(101., 45.))


def _assign(line):
    line.vertices = tuple(MOVED)


def _near(n=20):
    """Lines within a few degrees of (0, 0)"""
    return [
        GeoLineString([Coordinate(i / 10, 0.), Coordinate(i / 10, 1.)], properties={'id': i}) for i in range(n)
    ]


@pytest.mark.parametrize('created_first', [False, True])
def test_bounds_and_filters_follow_a_line_changed_in_place(created_first):
    lines = _near()
    fc, listed = _stored(lines), FeatureCollection(_near())
    if created_first:
        list(fc)  # pylint: disable=expression-not-assigned
    # The store's own values are kept from before the change
    fc._shapes.geometry.envelopes()
    for each in (fc, listed):
        _assign(each[3])
    assert fc._shapes.changed() == [3]

    subset, listed_subset = fc._subset(np.arange(2, 9)), FeatureCollection(listed.geoshapes[2:9])
    for mine, theirs in (
        (subset, listed_subset),
        (fc.copy(), listed),
        (pickle.loads(pickle.dumps(fc)), listed),
        (pickle.loads(pickle.dumps(subset)), listed_subset),
        (fc, listed),
    ):
        assert mine.bounds == theirs.bounds
        assert mine.bounds[2] == 100.6
        np.testing.assert_array_equal(mine._columns.envelopes, theirs._columns.envelopes)
        for query in (AROUND_MOVED, GeoBox(Coordinate(.25, .6), Coordinate(.35, .4))):
            for name in ('filter_by_intersection', 'filter_contained_by', 'filter_contains'):
                _same(getattr(mine, name)(query), getattr(theirs, name)(query).geoshapes)
            assert mine.intersects(query) == theirs.intersects(query)
    # One without the line has nothing changed
    assert fc._subset(np.arange(5, 9))._shapes.changed() == []


def test_outputs_follow_a_line_changed_in_place():
    pytest.importorskip('shapely')
    fc, listed = _stored(_near()), FeatureCollection(_near())
    for each in (fc, listed):
        _assign(each[3])
    _same_ragged(fc.to_ragged_array(), listed.to_ragged_array())
    assert _wkb(fc.to_shapely()) == _wkb(listed.to_shapely())


def test_a_change_elsewhere_changes_nothing():
    fc = _stored(_near())
    line = fc[2]
    other = GeoPoint(Coordinate(0, 0))
    other.coordinate = Coordinate(1, 1)
    line.set_property('seen', True)
    assert fc._shapes.changed() == []
    assert fc.bounds == FeatureCollection(_near()).bounds
    assert fc[2].properties['seen']


def test_a_property_set_on_a_subsets_shape_stays_there():
    # As the point store does: a shape is shared by a collection and its
    # subset only if it was created before the subset was taken. (A list of
    # shapes, and the Shapely-held lines of before, always share them.)
    fc = _read(*_ragged(10))
    subset = fc._subset(np.arange(5))
    subset[0].set_property('seen', True)
    assert 'seen' not in fc[0].properties
    fc[1].set_property('seen', True)
    assert 'seen' not in subset[1].properties

    fc[7].set_property('seen', True)
    later = fc._subset(np.arange(5, 10))
    assert later[2] is fc[7] and later[2].properties == {'seen': True}
    later[2].set_property('seen', False)
    assert fc[7].properties == {'seen': False}

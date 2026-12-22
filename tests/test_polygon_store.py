"""
The polygon store (step 4, phase 4.2c): polygons and their holes as one
coordinate array and two arrays of offsets, the polygons it hands out, and the
bounds and envelopes worked out from the arrays, which must be exactly those
the polygons themselves give.
"""
# pylint: disable=protected-access
import pickle

import numpy as np
import pytest

from geostructures import Coordinate, GeoPolygon
from geostructures import _line_store, _polygon_store
from geostructures._columnar import shape_envelope
from geostructures._polygon_store import PolygonStore
from geostructures._vertex_storage import ring_is_counter_clockwise
from tests.test_line_store import LAYOUTS


def random_rings(n, layout='xy', seed=0, holes=(0, 1, 0, 3)):
    """
    n polygons, the i-th with holes[i % len(holes)] holes, as (coords, ring
    offsets, polygon offsets): star-shaped rings of 3 to 30 vertices and the
    closing one, half of them clockwise. Most are a few degrees across, a fifth
    up to 60, a fifth within a degree of a pole, a fifth across the
    antimeridian, and a few vertices are exactly at the edges of the range
    """
    rng = np.random.default_rng(seed)
    rows, ring_offsets, offsets = [], [0], [0]
    for i in range(n):
        lon, lat, radius = rng.uniform(-175, 175), rng.uniform(-80, 80), rng.uniform(.01, 3)
        if i % 5 == 1:
            radius = rng.uniform(3, 30)
        elif i % 5 == 2:
            lat = rng.choice([-1, 1]) * rng.uniform(89, 90)
        elif i % 5 == 3:
            lon = 180 + rng.uniform(-1, 1)
        for k in range(1 + holes[i % len(holes)]):
            m = int(rng.integers(3, 31))
            angles = np.sort(rng.uniform(0, 2 * np.pi, m))[::rng.choice([-1, 1])]
            reach = radius * rng.uniform(.5, 1, m) * (1 if k == 0 else .3)
            ring = np.column_stack([
                (lon + reach * np.cos(angles) + 180) % 360 - 180,
                np.clip(lat + reach * np.sin(angles), -90, 90),
                rng.uniform(-1e4, 1e4, (m, LAYOUTS[layout] - 2)),
            ])
            if rng.random() < .1:
                ring[0, :2] = rng.choice([-180., 0., np.nextafter(180, 0)]), rng.choice([-90., 0., 90.])
            rows += [ring, ring[:1]]
            ring_offsets.append(ring_offsets[-1] + m + 1)
        offsets.append(len(ring_offsets) - 1)
    width = LAYOUTS[layout]
    return np.concatenate(rows or [np.empty((0, width))]), np.array(ring_offsets), np.array(offsets)


def public_polygon(rings, layout='xy', **kwargs):
    """The polygon the public constructor makes from rows of an array for each ring, its outline first"""
    names = ['longitude', 'latitude', *layout[2:]]
    outline, *holes = [[Coordinate(**dict(zip(names, row))) for row in ring.tolist()] for ring in rings]
    return GeoPolygon(outline, holes=[GeoPolygon(x) for x in holes] or None, **kwargs)


def public_polygons(coords, ring_offsets, offsets, layout='xy'):
    rings = [coords[a:b] for a, b in zip(ring_offsets[:-1], ring_offsets[1:])]
    return [public_polygon(rings[a:b], layout) for a, b in zip(offsets[:-1], offsets[1:])]


def ring_arrays(polygon):
    return [polygon._stored_array()[0], *(x._stored_array()[0] for x in polygon.holes)]


def assert_same_polygon(mine, theirs):
    """
    The same polygon, vertex for vertex. (One the constructor closed holds one
    Coordinate twice, where an array has two equal rows, so pickles differ)
    """
    assert mine == theirs and hash(mine) == hash(theirs)
    assert mine.outline == theirs.outline
    assert [x.outline for x in mine.holes] == [x.outline for x in theirs.holes]


HOLES = {'none': (0,), 'one each': (1,), 'several': (3,), 'some': (0, 1, 0, 3)}


# ------------------------------------------------------------------ orientation

def test_orientation_equals_one_ring_at_a_time():
    """
    On every CI machine: rings of 3 to 300 vertices, a quarter nearly flat, a
    fifth over the antimeridian, some with no area at all, whose sum may round
    to either side of zero
    """
    rng = np.random.default_rng(3)
    rings = []
    for i in range(6_000):
        m = int(rng.integers(3, 301 if i % 10 == 0 else 40))
        ring = np.column_stack([rng.uniform(-3, 3, m), rng.uniform(-3, 3, m)]) + rng.uniform(-80, 80, 2)
        if i % 4 == 0:
            ring[:, 1] = ring[0, 1] + (ring[:, 0] - ring[0, 0]) * .3 + rng.normal(0, 1e-15, m)
        if i % 8 == 1:
            # There and back along the same vertices: exactly no area
            ring = np.concatenate([ring, ring[-2:0:-1]])
        if i % 5 == 0:
            ring[:, 0] = (ring[:, 0] - ring[:, 0].mean() + 360) % 360 - 180
        rings.append(np.concatenate([ring, ring[:1]]))
    coords, offsets = np.concatenate(rings), np.cumsum([0, *map(len, rings)])
    expected = [i for i, ring in enumerate(rings) if not ring_is_counter_clockwise(ring)]
    assert 1_000 < len(expected) < 5_000
    assert _polygon_store._clockwise(coords, offsets).tolist() == expected


@pytest.mark.parametrize('block', [1, 50, 1000])
def test_orientation_in_blocks(monkeypatch, block):
    coords, ring_offsets, _ = random_rings(200)
    expected = _polygon_store._clockwise(coords, ring_offsets)
    assert 0 < len(expected) < len(ring_offsets) - 1
    monkeypatch.setattr(_polygon_store, '_BLOCK', block)
    blocks = list(_polygon_store._blocks(ring_offsets))
    assert len(blocks) > 1 and blocks[0][0] == 0 and blocks[-1][1] == len(ring_offsets) - 1
    assert [x[1] for x in blocks[:-1]] == [x[0] for x in blocks[1:]]
    np.testing.assert_array_equal(_polygon_store._clockwise(coords, ring_offsets), expected)


# ----------------------------------------------------------------- the polygons

@pytest.mark.parametrize('holes', HOLES.values(), ids=HOLES)
@pytest.mark.parametrize('layout', LAYOUTS)
def test_polygons_equal_the_public_constructors(layout, holes):
    arrays = random_rings(60, layout, holes=holes)
    store, public = PolygonStore.from_arrays(*arrays, layout), public_polygons(*arrays, layout)
    assert len(store) == 60 and store.layout == layout
    assert store.has_m == ('m' in layout)
    for i, theirs in enumerate(public):
        mine = store.shape(i)
        for ring in ring_arrays(mine):
            assert np.shares_memory(ring, store.coords)
            assert ring.flags.c_contiguous and not ring.flags.writeable
        assert pickle.dumps(mine) == pickle.dumps(theirs)
        assert mine == theirs and theirs == mine and hash(mine) == hash(theirs)
        assert repr(mine) == repr(theirs)
        assert mine.bounds == theirs.bounds and mine.centroid == theirs.centroid
        assert mine.has_z == theirs.has_z and mine.has_m == theirs.has_m
        assert mine.to_wkt() == theirs.to_wkt() and mine.to_geojson() == theirs.to_geojson()
        assert mine.outline == theirs.outline
        assert [x.outline for x in mine.holes] == [x.outline for x in theirs.holes]
        # Once read, too
        assert pickle.dumps(mine) == pickle.dumps(theirs)
        assert pickle.loads(pickle.dumps(mine)) == theirs


def test_shape_with_a_time_and_properties():
    from datetime import datetime, timezone
    store = PolygonStore.from_arrays(*random_rings(4))
    dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
    shape = store.shape(3, dt, {'id': 3})
    assert shape.dt == store.shape(3, dt).dt and shape.properties['id'] == 3
    assert all(hole.dt is None and hole.properties == {} for hole in shape.holes)


@pytest.mark.parametrize('holes', HOLES.values(), ids=HOLES)
def test_exports_equal_the_public_polygons(holes):
    shapely = pytest.importorskip('shapely')
    for layout in LAYOUTS:
        arrays = random_rings(60, layout, holes=holes)
        store, public = PolygonStore.from_arrays(*arrays, layout), public_polygons(*arrays, layout)
        expected = [shapely.to_wkb(x.to_shapely()) for x in public]
        assert [shapely.to_wkb(x) for x in store.geometries()] == expected
        assert [shapely.to_wkb(store.shape(i).to_shapely()) for i in range(60)] == expected
        coords, offsets = store.ragged()
        _, theirs, their_offsets = shapely.to_ragged_array([x.to_shapely() for x in public])
        np.testing.assert_array_equal(coords, theirs)
        for a, b in zip(offsets, their_offsets):
            np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------- bounds and envelopes

@pytest.mark.parametrize('holes', HOLES.values(), ids=HOLES)
def test_bounds_and_envelopes_equal_the_polygons(geodesic_algorithm, holes):
    arrays = random_rings(2_500, holes=holes)
    store = PolygonStore.from_arrays(*arrays)
    shapes = [store.shape(i) for i in range(len(store))]
    bounds = np.array([x.bounds for x in shapes])
    envelopes = np.array([shape_envelope(x, pad=False) for x in shapes])
    assert np.isinf(envelopes).any() and not np.isinf(envelopes).all()
    np.testing.assert_array_equal(store.bounds(), bounds)
    np.testing.assert_array_equal(store.envelopes(), envelopes)
    # Few positions and many, before and after every polygon's are kept
    for idx in (np.array([7, 7, 2_499, 0]), np.arange(2_499, -1, -2)):
        for each in (PolygonStore.from_arrays(*arrays), store):
            np.testing.assert_array_equal(each.envelopes(idx), envelopes[idx])
            np.testing.assert_array_equal(each.bounds(idx), bounds[idx])


def test_hole_outside_its_outline_widens_the_envelope_only():
    square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [0., 0.]])
    over = np.array([[179., 0.], [-179., 0.], [-179., 1.], [179., 0.]])
    for hole, lons in ((square + 5, (0., 6.)), (over, (-np.inf, np.inf))):
        store = PolygonStore.from_arrays(
            np.concatenate([square, hole, square]), np.cumsum([0, 5, len(hole), 5]), [0, 2, 3]
        )
        assert store.bounds().tolist() == [[0., 0., 1., 1.]] * 2
        envelopes = store.envelopes()
        assert (envelopes[0, 0], envelopes[0, 2]) == lons
        assert envelopes[1].tolist() == [0., 0., 1., 1.]
        for i in range(2):
            assert tuple(envelopes[i]) == shape_envelope(store.shape(i), pad=False)


def test_bounds_on_floats_where_numpy_differs(monkeypatch):
    real = _line_store._bounds_by_array
    monkeypatch.setattr(_line_store, '_bounds_by_array', lambda *x: np.nextafter(real(*x), np.inf))
    _line_store._arrays_match_floats.cache_clear()
    try:
        store = PolygonStore.from_arrays(*random_rings(200))
        shapes = [store.shape(i) for i in range(200)]
        assert store.bounds().tolist() == [list(x.bounds) for x in shapes]
        assert store.envelopes().tolist() == [list(shape_envelope(x, pad=False)) for x in shapes]
    finally:
        _line_store._arrays_match_floats.cache_clear()


# ------------------------------------------------------------ taken, joined, kept

@pytest.mark.parametrize('holes', HOLES.values(), ids=HOLES)
def test_take_and_concat(holes):
    store = PolygonStore.from_arrays(*random_rings(50, 'xyz', holes=holes), 'xyz')
    for idx in (np.array([3, 3, 49, 0, -1]), np.arange(0, 50, 2), np.arange(50) % 7 == 1, np.array([], dtype=int)):
        taken = store.take(idx)
        rows = np.arange(50)[idx].tolist()
        assert [pickle.dumps(taken.shape(i)) for i in range(len(taken))] == [
            pickle.dumps(store.shape(i)) for i in rows
        ]
        assert not np.shares_memory(taken.coords, store.coords)
        assert len(taken.coords) == taken.ring_offsets[-1] == sum(
            len(x) for i in rows for x in ring_arrays(store.shape(i))
        )
    joined = store.take(np.arange(20)).concat(store.take(np.arange(20, 50)))
    for name in ('coords', 'ring_offsets', 'offsets'):
        np.testing.assert_array_equal(getattr(joined, name), getattr(store, name))
    with pytest.raises(ValueError, match='same layout'):
        store.concat(PolygonStore.from_arrays(*random_rings(2)))


def test_arrays_are_read_only():
    store = PolygonStore.from_arrays(*random_rings(20))
    store.envelopes()
    for each in (store, store.take(np.arange(5)), pickle.loads(pickle.dumps(store))):
        for array in (each.coords, each.ring_offsets, each.offsets, each.envelopes()):
            with pytest.raises(ValueError, match='read-only'):
                array[0] = 0
    back = pickle.loads(pickle.dumps(store))
    assert back._envelopes is None and back.layout == store.layout
    np.testing.assert_array_equal(back.envelopes(), store.envelopes())


# ------------------------------------------------------ rings put right on the way in

def test_rings_are_closed_and_reversed_as_the_constructor_does():
    arrays = random_rings(200, 'xyz')
    coords, ring_offsets, offsets = arrays
    # Every third ring without its closing vertex
    keep = np.ones(len(coords), dtype=bool)
    lengths = np.diff(ring_offsets)
    dropped = (np.arange(len(lengths)) % 3 == 0) & (lengths > 4)
    keep[ring_offsets[1:][dropped] - 1] = False
    opened = coords[keep], np.concatenate([[0], np.cumsum(lengths - dropped)]), offsets
    given = [x.copy() for x in opened]
    store = PolygonStore.from_arrays(*opened, 'xyz')
    for array, before in zip(opened, given):
        np.testing.assert_array_equal(array, before)
        assert array.flags.writeable
    expected = public_polygons(*opened, 'xyz')
    for i, theirs in enumerate(expected):
        assert_same_polygon(store.shape(i), theirs)
    np.testing.assert_array_equal(store.coords, PolygonStore.from_arrays(*arrays, 'xyz').coords)


def test_rings_already_right_are_kept_not_copied():
    given = PolygonStore.from_arrays(*random_rings(30))
    arrays = [x.copy() for x in (given.coords, given.ring_offsets, given.offsets)]
    store = PolygonStore.from_arrays(*arrays)
    for mine, theirs in zip((store.coords, store.ring_offsets, store.offsets), arrays):
        assert np.shares_memory(mine, theirs) and theirs.flags.writeable
    # Out as they are held, where there are no holes to reverse
    plain = PolygonStore.from_arrays(*random_rings(30, 'xyzm', holes=(0,)), 'xyzm')
    assert np.shares_memory(plain.ragged()[0], plain.coords) and plain.ragged()[0].shape[1] == 3


def test_closed_only_once_wrapped():
    # 180 is stored as -180, so this ring is closed
    rows = np.array([[180., 0.], [170., 0.], [170., 100.], [-180., 0.]])
    store = PolygonStore.from_arrays(rows, [0, 4], [0, 1])
    assert len(store.coords) == 4
    assert pickle.dumps(store.shape(0)) == pickle.dumps(public_polygon([rows]))
    # A closing vertex with another Z does not close it
    rows = np.array([[0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 0., 2.]])
    store = PolygonStore.from_arrays(rows, [0, 4], [0, 1], 'xyz')
    assert len(store.coords) == 5
    assert_same_polygon(store.shape(0), public_polygon([rows], 'xyz'))


def test_part_of_larger_arrays_and_none():
    coords, ring_offsets, offsets = random_rings(20)
    whole = PolygonStore.from_arrays(coords, ring_offsets, offsets)
    part = PolygonStore.from_arrays(coords, ring_offsets, offsets[5:11])
    assert len(part) == 5 and part.offsets[0] == part.ring_offsets[0] == 0
    np.testing.assert_array_equal(part.coords, whole.take(np.arange(5, 10)).coords)
    for empty in (offsets[3:4], np.array([0])):
        store = PolygonStore.from_arrays(coords, ring_offsets, empty)
        assert len(store) == len(store.coords) == len(store.bounds()) == len(store.envelopes()) == 0


@pytest.mark.parametrize('ring_offsets, offsets, match', [
    ([0, 4, 8], [0, 0, 2], 'every polygon a ring'),
    ([0, 4, 8], [0, 3], 'within the rings'),
    ([0, 4, 8], [-1, 2], 'within the rings'),
    ([0, 4, 8], [0., 2.], 'arrays of integers'),
    ([0, 4, 8], [], 'arrays of integers'),
    ([[0, 4, 8]], [0, 1], 'one-dimensional'),
    ([0, 4, 9], [0, 2], 'within the coordinates'),
    ([0, 4, 4, 8], [0, 3], 'every line a vertex'),
    ([0, 2, 8], [0, 2], 'at least three vertices'),
])
def test_from_arrays_refuses(ring_offsets, offsets, match):
    with pytest.raises(ValueError, match=match):
        PolygonStore.from_arrays(np.zeros((8, 2)), ring_offsets, offsets)

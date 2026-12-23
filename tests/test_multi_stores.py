"""
The multi-shape stores (step 4, phase 4.3): multipoints, multilinestrings and
multipolygons as one coordinate array and arrays of offsets, the shapes they
hand out, and the bounds and envelopes worked out from the arrays, which must
be exactly those the shapes themselves give.
"""
# pylint: disable=protected-access
import pickle
from datetime import datetime, timezone

import numpy as np
import pytest

from geostructures import GeoPoint, MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon
from geostructures import _line_store
from geostructures._columnar import shape_envelope
from geostructures._multi_stores import MultiLineStore, MultiPointStore, MultiPolygonStore
from tests.test_line_store import LAYOUTS, public_line, public_lines, random_lines
from tests.test_polygon_store import HOLES, public_polygons, random_rings, ring_arrays

STORES = {4: MultiPointStore, 5: MultiLineStore, 6: MultiPolygonStore}
KINDS = pytest.mark.parametrize('kind', STORES, ids=['points', 'lines', 'polygons'])


def random_multis(kind, n, layout='xy', seed=0, holes=(0, 1, 0, 3)):
    """
    n multi-shapes of 1 to 5 parts of the kind a ragged array numbers so, as
    (coords, *offsets), innermost first. The parts are random_lines' and
    random_rings', so are at the poles and across the antimeridian too
    """
    offsets = np.concatenate([[0], np.cumsum(np.random.default_rng(seed + 100).integers(1, 6, n))])
    if kind == 4:
        # Points of one line in turn, so near each other
        return random_lines(offsets[-1], layout, seed)[0][:offsets[-1]], offsets
    if kind == 5:
        return *random_lines(offsets[-1], layout, seed, 2), offsets
    return *random_rings(offsets[-1], layout, seed, holes), offsets


def public_multis(kind, coords, *offsets, layout='xy'):
    """The multi-shapes the public constructors make of them"""
    if kind == 4:
        cls, parts = MultiGeoPoint, [GeoPoint(x) for x in public_line(coords, layout).vertices]
    elif kind == 5:
        cls, parts = MultiGeoLineString, public_lines(coords, offsets[0], layout)
    else:
        cls, parts = MultiGeoPolygon, public_polygons(coords, *offsets[:2], layout)
    return [cls(parts[a:b]) for a, b in zip(offsets[-1][:-1], offsets[-1][1:])]


def part_arrays(shape):
    """The arrays the parts of a multi-shape hold"""
    return [
        array for part in shape.geoshapes if not isinstance(part, GeoPoint)
        for array in (ring_arrays(part) if hasattr(part, 'holes') else [part._stored_array()[0]])
    ]


def _store(kind, *args, layout='xy', **kwargs):
    return STORES[kind].from_arrays(*random_multis(kind, *args, layout=layout, **kwargs), layout=layout)


# ------------------------------------------------------------------- the shapes

@pytest.mark.parametrize('layout', LAYOUTS)
@pytest.mark.parametrize('kind, holes', [
    pytest.param(4, (0,), id='points'), pytest.param(5, (0,), id='lines'),
    *(pytest.param(6, holes, id=f'polygons, holes {name}') for name, holes in HOLES.items()),
])
def test_shapes_equal_the_public_constructors(kind, layout, holes):
    arrays = random_multis(kind, 40, layout, holes=holes)
    store = STORES[kind].from_arrays(*arrays, layout=layout)
    assert len(store) == 40 and store.layout == layout and store.has_m == ('m' in layout)
    for i, theirs in enumerate(public_multis(kind, *arrays, layout=layout)):
        mine = store.shape(i)
        held = part_arrays(mine)
        assert len(held) >= (0 if kind == 4 else len(theirs.geoshapes))
        for array in held:
            assert np.shares_memory(array, store.coords)
            assert array.flags.c_contiguous and not array.flags.writeable
        assert pickle.dumps(mine) == pickle.dumps(theirs)
        assert type(mine) is type(theirs) is store.shape_type
        assert mine == theirs and theirs == mine and hash(mine) == hash(theirs)
        assert repr(mine) == repr(theirs)
        assert mine.bounds == theirs.bounds and mine.centroid == theirs.centroid
        assert mine.has_z == theirs.has_z and mine.has_m == theirs.has_m
        assert mine.to_wkt() == theirs.to_wkt() and mine.to_geojson() == theirs.to_geojson()
        assert [repr(x) for x in mine.geoshapes] == [repr(x) for x in theirs.geoshapes]
        # Once read, too
        assert pickle.dumps(mine) == pickle.dumps(theirs)
        assert pickle.loads(pickle.dumps(mine)) == theirs


@KINDS
def test_shape_with_a_time_and_properties(kind):
    store = _store(kind, 4)
    dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
    shape = store.shape(3, dt, {'id': 3})
    assert shape.start == dt and shape.properties['id'] == 3
    assert all(x.dt is None and x.properties == {} for x in shape.geoshapes)


@KINDS
@pytest.mark.parametrize('layout', LAYOUTS)
def test_exports_equal_the_public_shapes(kind, layout):
    shapely = pytest.importorskip('shapely')
    arrays = random_multis(kind, 60, layout)
    store = STORES[kind].from_arrays(*arrays, layout=layout)
    public = [x.to_shapely() for x in public_multis(kind, *arrays, layout=layout)]
    expected = [shapely.to_wkb(x) for x in public]
    assert [shapely.to_wkb(x) for x in store.geometries()] == expected
    assert [shapely.to_wkb(store.shape(i).to_shapely()) for i in range(60)] == expected
    coords, offsets = store.ragged()
    theirs, their_coords, their_offsets = shapely.to_ragged_array(public)
    assert theirs == kind and len(offsets) == len(their_offsets) == kind - 3
    np.testing.assert_array_equal(coords, their_coords)
    for a, b in zip(offsets, their_offsets):
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------- bounds and envelopes

def _check_bounds(kind, arrays):
    store = STORES[kind].from_arrays(*arrays)
    n = len(store)
    shapes = [store.shape(i) for i in range(n)]
    bounds = np.array([x.bounds for x in shapes])
    envelopes = np.array([shape_envelope(x, pad=False) for x in shapes])
    np.testing.assert_array_equal(store.bounds(), bounds)
    np.testing.assert_array_equal(store.envelopes(), envelopes)
    # Few positions and many, before and after every shape's are kept
    for idx in (np.array([7, 7, n - 1, 0]), np.arange(n - 1, -1, -2)):
        for each in (STORES[kind].from_arrays(*arrays), store):
            np.testing.assert_array_equal(each.envelopes(idx), envelopes[idx])
            np.testing.assert_array_equal(each.bounds(idx), bounds[idx])
    return envelopes


@KINDS
@pytest.mark.parametrize('seed', range(4))
def test_bounds_and_envelopes_equal_the_shapes(geodesic_algorithm, kind, seed):
    # 10,000 of each kind over the seeds, under each algorithm
    envelopes = _check_bounds(kind, random_multis(kind, 2_500, seed=seed))
    assert np.isinf(envelopes).any() == (kind != 4) and not np.isinf(envelopes).all()


def test_parts_either_side_of_the_antimeridian():
    # No edge joins two parts, so only one that itself crosses spans every longitude
    lines = np.array([[179., 0.], [178., 1.], [-179., 0.], [-178., 1.], [179., 5.], [-179., 6.]])
    points = MultiPointStore.from_arrays(lines, [0, 4, 6])
    assert points.envelopes().tolist() == [[-179., 0., 179., 1.], [-179., 5., 179., 6.]]
    held = MultiLineStore.from_arrays(lines, [0, 2, 4, 6], [0, 2, 3])
    assert held.envelopes().tolist() == [[-179., 0., 179., 1.], [-np.inf, 5., np.inf, 6.]]
    for store in (points, held):
        for i in range(2):
            assert tuple(store.envelopes()[i]) == shape_envelope(store.shape(i), pad=False)


@KINDS
def test_bounds_on_floats_where_numpy_differs(monkeypatch, kind):
    real = _line_store._bounds_by_array
    monkeypatch.setattr(_line_store, '_bounds_by_array', lambda *x: np.nextafter(real(*x), np.inf))
    _line_store._arrays_match_floats.cache_clear()
    try:
        _check_bounds(kind, random_multis(kind, 100))
    finally:
        _line_store._arrays_match_floats.cache_clear()


# ------------------------------------------------------------ taken, joined, kept

@KINDS
def test_take_and_concat(kind):
    store = _store(kind, 50, layout='xyz')
    for idx in (np.array([3, 3, 49, 0, -1]), np.arange(0, 50, 2), np.arange(50) % 7 == 1, np.array([], dtype=int)):
        taken = store.take(idx)
        assert type(taken) is type(store)
        assert [pickle.dumps(taken.shape(i)) for i in range(len(taken))] == [
            pickle.dumps(store.shape(i)) for i in np.arange(50)[idx].tolist()
        ]
        assert not np.shares_memory(taken.coords, store.coords)
        assert len(taken.coords) == taken.levels[0][-1]
        for inner, outer in zip(taken.levels, taken.levels[1:]):
            assert outer[0] == 0 and outer[-1] == len(inner) - 1
    joined = store.take(np.arange(20)).concat(store.take(np.arange(20, 50)))
    assert type(joined) is type(store)
    for mine, theirs in zip((joined.coords, *joined.levels), (store.coords, *store.levels)):
        np.testing.assert_array_equal(mine, theirs)
    with pytest.raises(ValueError, match='same layout'):
        store.concat(_store(kind, 2))


@KINDS
def test_arrays_are_read_only(kind):
    store = _store(kind, 20)
    store.envelopes()
    back = pickle.loads(pickle.dumps(store))
    assert type(back) is type(store) and back._envelopes is None and back.layout == store.layout
    np.testing.assert_array_equal(back.envelopes(), store.envelopes())
    for each in (store, store.take(np.arange(5)), back):
        for array in (each.coords, *each.levels, each.offsets, each.envelopes()):
            with pytest.raises(ValueError, match='read-only'):
                array[0] = 0
        if each is not store:
            # Nor made writable, where the arrays are the store's alone
            for array in (each.coords, *each.levels):
                with pytest.raises(ValueError, match='WRITEABLE'):
                    array.flags.writeable = True


# ------------------------------------------------------ arrays not yet checked

@KINDS
def test_arrays_already_right_are_kept_not_copied(kind):
    given = _store(kind, 30)
    arrays = [x.copy() for x in (given.coords, *given.levels)]
    store = STORES[kind].from_arrays(*arrays)
    for mine, theirs in zip((store.coords, *store.levels), arrays):
        assert np.shares_memory(mine, theirs) and theirs.flags.writeable


@KINDS
def test_part_of_larger_arrays_and_none(kind):
    coords, *inner, outer = random_multis(kind, 20)
    cls = STORES[kind]
    part = cls.from_arrays(coords, *inner, outer[5:11])
    assert len(part) == 5 and all(x[0] == 0 for x in part.levels)
    np.testing.assert_array_equal(part.coords, cls.from_arrays(coords, *inner, outer).take(np.arange(5, 10)).coords)
    for empty in (outer[3:4], np.array([0])):
        store = cls.from_arrays(coords, *inner, empty)
        assert len(store) == len(store.coords) == len(store.bounds()) == len(store.envelopes()) == 0


@pytest.mark.parametrize('line_offsets, offsets, match', [
    ([0, 4, 8], [0, 0, 2], 'every multi-shape a part'),
    ([0, 4, 8], [0, 3], 'within the parts'),
    ([0, 4, 8], [-1, 2], 'within the parts'),
    ([0, 4, 8], [0., 2.], 'arrays of integers'),
    ([0, 4, 8], [], 'arrays of integers'),
    ([[0, 4, 8]], [0, 1], 'one-dimensional'),
    ([0, 4, 9], [0, 2], 'within the coordinates'),
])
def test_from_arrays_refuses(line_offsets, offsets, match):
    with pytest.raises(ValueError, match=match):
        MultiLineStore.from_arrays(np.zeros((8, 2)), line_offsets, offsets)

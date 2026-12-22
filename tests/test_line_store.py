"""
The line store (step 4, phase 4.2a): lines as one coordinate array and
offsets, the lines it hands out, and the bounds and envelopes worked out from
the arrays, which must be exactly those the lines themselves give.
"""
# pylint: disable=protected-access
import pickle

import numpy as np
import pytest

from geostructures import Coordinate, GeoLineString
from geostructures import _line_store
from geostructures._columnar import shape_envelope
from geostructures._line_store import LineStore

LAYOUTS = {'xy': 2, 'xyz': 3, 'xym': 3, 'xyzm': 4}


def random_lines(n, layout='xy', seed=0, shortest=1):
    """
    n lines of shortest to 40 vertices: most a few degrees across, a fifth over the
    globe, a fifth within a degree of a pole, a fifth stepping back and forth
    over the antimeridian, with some vertices exactly at the edges of the
    range
    """
    rng = np.random.default_rng(seed)
    lengths = rng.integers(shortest, 41, n)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    total, kind = offsets[-1], np.repeat(np.arange(n) % 5, lengths)
    lons = np.repeat(rng.uniform(-175, 175, n), lengths) + rng.uniform(-2, 2, total)
    lats = np.repeat(rng.uniform(-85, 85, n), lengths) + rng.uniform(-2, 2, total)
    lons = np.where(kind == 1, rng.uniform(-180, 180, total), lons)
    pole = rng.choice([-1, 1], n).repeat(lengths)
    lats = np.where(kind == 2, pole * rng.uniform(89, 90, total), lats)
    east = 180 + rng.uniform(-1, 1, total)
    lons = np.where(kind == 3, np.where(east >= 180, east - 360, east), lons)
    edge = rng.random(total) < 0.01
    lons[edge] = rng.choice([-180., 0., np.nextafter(180, 0)], edge.sum())
    lats[edge] = rng.choice([-90., 0., 90.], edge.sum())
    columns = [lons, lats, *(rng.uniform(-1e4, 1e4, total) for _ in range(LAYOUTS[layout] - 2))]
    return np.column_stack(columns), offsets


def public_line(rows, layout='xy', **kwargs):
    """The line the public constructor makes from the rows of an array"""
    names = ['longitude', 'latitude', *layout[2:]]
    return GeoLineString([Coordinate(**dict(zip(names, row))) for row in rows.tolist()], **kwargs)


def public_lines(coords, offsets, layout='xy'):
    return [public_line(coords[a:b], layout) for a, b in zip(offsets[:-1], offsets[1:])]


# ------------------------------------------------- numpy against Python floats

def test_arrays_match_floats_on_this_machine():
    """
    Every CI machine runs this: numpy's bounds and envelopes are the values
    Python's floats give there. If it fails, the stores have fallen back to
    floats (and are still right), and the array path needs a look
    """
    assert _line_store._arrays_match_floats()
    coords, offsets = random_lines(10_000, seed=7)
    np.testing.assert_array_equal(
        _line_store._bounds_by_array(coords, offsets), _line_store._bounds_by_floats(coords, offsets)
    )
    crossing = _line_store._crossing_by_array(coords, offsets)
    np.testing.assert_array_equal(crossing, _line_store._crossing_by_floats(coords, offsets))
    assert 0 < crossing.sum() < len(crossing)


def test_probe_lines_cover_both_answers():
    crossing = _line_store._crossing_by_floats(*_line_store._probe_lines())
    # The pairs at the end: a step of 180 degrees, just over, nearly 360, none, and just under
    assert crossing[-5:].tolist() == [False, True, True, False, False]
    assert crossing[:-5].any() and not crossing[:-5].all()


@pytest.mark.parametrize('broken', ['_bounds_by_array', '_crossing_by_array'])
def test_falls_back_to_floats_where_numpy_differs(monkeypatch, broken):
    real = getattr(_line_store, broken)

    def off(coords, offsets):
        out = real(coords, offsets)
        return ~out if out.dtype == bool else np.nextafter(out, np.inf)

    monkeypatch.setattr(_line_store, broken, off)
    _line_store._arrays_match_floats.cache_clear()
    try:
        assert not _line_store._arrays_match_floats()
        coords, offsets = random_lines(200)
        store, lines = LineStore(coords, offsets), public_lines(coords, offsets)
        assert store.bounds().tolist() == [list(x.bounds) for x in lines]
        assert store.envelopes().tolist() == [list(shape_envelope(x, pad=False)) for x in lines]
    finally:
        _line_store._arrays_match_floats.cache_clear()


# -------------------------------------------------------------------- LineStore

def test_init():
    coords, offsets = np.array([[0., 1.], [2., 3.], [4., 5.]]), np.array([0, 2, 3])
    store = LineStore(coords, offsets)
    assert len(store) == 2
    assert store.layout == 'xy' and not store.has_m
    assert np.shares_memory(store.coords, coords) and np.shares_memory(store.offsets, offsets)
    assert not store.coords.flags.writeable and not store.offsets.flags.writeable
    # The caller's arrays are left as they were
    assert coords.flags.writeable and offsets.flags.writeable
    assert LineStore(np.zeros((1, 3)), np.array([0, 1]), 'xym').has_m


def test_pickle_is_read_only_and_holds_no_worked_out_values():
    coords, offsets = random_lines(50, 'xyz')
    store = LineStore(coords, offsets, 'xyz')
    before = pickle.dumps(store)
    store.envelopes()
    assert pickle.dumps(store) == before
    new = pickle.loads(before)
    np.testing.assert_array_equal(new.coords, coords)
    np.testing.assert_array_equal(new.offsets, offsets)
    assert new.layout == 'xyz'
    assert not new.coords.flags.writeable and not new.offsets.flags.writeable


@pytest.mark.parametrize('layout', LAYOUTS)
def test_bounds_and_envelopes_equal_the_lines(geodesic_algorithm, layout):
    n = 10_000 if layout == 'xy' else 1_000
    coords, offsets = random_lines(n, layout, seed=3)
    store = LineStore(coords, offsets, layout)
    # Made by the public constructor, under this algorithm
    lines = public_lines(coords, offsets, layout)
    assert store.bounds().tolist() == [list(x.bounds) for x in lines]
    assert store.envelopes().tolist() == [list(shape_envelope(x, pad=False)) for x in lines]
    assert np.isinf(store.envelopes()[:, 0]).any()
    assert not store.bounds().flags.writeable and not store.envelopes().flags.writeable


def test_edge_of_exactly_180_degrees_does_not_cross():
    over = float(np.nextafter(180., 181.)) - 90.
    coords = np.array([[-90., 0.], [90., 1.], [-90., 0.], [over, 1.], [170., 0.], [-170., 0.], [170., 0.]])
    store = LineStore(coords, np.array([0, 2, 4, 5, 7]))
    # Lines 2 and 3 meet at a step of 340 degrees, which is no edge of line 2
    assert np.isinf(store.envelopes()[:, 0]).tolist() == [False, True, False, True]


def test_bounds_kept_for_the_algorithm_and_envelopes_always():
    from geostructures.geodesic import set_geodesic_algorithm

    store = LineStore(*random_lines(100))
    bounds, envelopes = store.bounds(), store.envelopes()
    assert store.bounds() is bounds and store.envelopes() is envelopes
    set_geodesic_algorithm('vincenty')
    try:
        assert store.bounds() is not bounds
        np.testing.assert_array_equal(store.bounds(), bounds)
        assert store.envelopes() is envelopes
    finally:
        set_geodesic_algorithm('haversine')


def test_bounds_and_envelopes_at_positions():
    coords, offsets = random_lines(400)
    whole = LineStore(coords, offsets)
    bounds, envelopes = whole.bounds(), whole.envelopes()
    few, many = np.array([399, 3, 3, 0]), np.arange(399, -1, -2)
    for positions in (few, many, np.array([], dtype=np.intp)):
        for name, expected in (('bounds', bounds), ('envelopes', envelopes)):
            for store in (LineStore(coords, offsets), whole):
                np.testing.assert_array_equal(getattr(store, name)(positions), expected[positions])
    # A few lines are read alone, without working every line out
    store = LineStore(coords, offsets)
    store.bounds(few)
    store.envelopes(few)
    assert store._bounds is None and store._envelopes is None
    store.envelopes(many)
    assert store._bounds is not None and store._envelopes is not None


def test_no_lines():
    store = LineStore.from_arrays(np.empty((0, 2)), np.array([0]))
    assert len(store) == 0
    assert store.bounds().shape == store.envelopes().shape == (0, 4)
    assert len(store.take(np.array([], dtype=np.intp))) == 0


def test_concat():
    a, b = random_lines(30, 'xyz', seed=1), random_lines(20, 'xyz', seed=2)
    joined = LineStore(*a, 'xyz').concat(LineStore(*b, 'xyz'))
    assert [joined.shape(i) for i in range(50)] == public_lines(*a, 'xyz') + public_lines(*b, 'xyz')
    with pytest.raises(ValueError, match='same layout'):
        joined.concat(LineStore(*random_lines(2)))


def test_take():
    coords, offsets = random_lines(50, 'xym')
    store, lines = LineStore(coords, offsets, 'xym'), public_lines(coords, offsets, 'xym')
    taken = store.take(np.array([4, 0, 0, -1]))
    assert [taken.shape(i) for i in range(4)] == [lines[4], lines[0], lines[0], lines[-1]]
    # Only those lines' vertices, in arrays of their own
    assert len(taken.coords) == sum(len(lines[i].vertices) for i in (4, 0, 0, -1))
    assert not np.shares_memory(taken.coords, coords)
    assert not taken.coords.flags.writeable
    with pytest.raises(IndexError):
        store.take(np.array([50]))


@pytest.mark.parametrize('layout', LAYOUTS)
def test_shape_equals_the_public_line(layout):
    coords, offsets = random_lines(200, layout)
    store = LineStore(coords, offsets, layout)
    kwargs = {'dt': None, 'properties': {'a': 1, 'b': [2]}}
    for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        def public():
            return public_line(coords[a:b], layout, **kwargs)

        line = store.shape(i, **kwargs)
        assert type(line) is GeoLineString
        assert np.shares_memory(line._stored_array()[0], store.coords)
        assert not line._stored_array()[0].flags.writeable
        assert pickle.dumps(line) == pickle.dumps(public())
        assert line == public() and public() == line
        assert hash(line) == hash(public()) and repr(line) == repr(public())
        assert line.bounds == public().bounds
        assert line.to_wkt() == public().to_wkt()
        assert line.to_geojson() == public().to_geojson()
        assert (line.has_z, line.has_m) == (public().has_z, public().has_m)
        assert pickle.loads(pickle.dumps(line)) == public()


# ------------------------------------------------------------------ from_arrays

def test_from_arrays_keeps_arrays_needing_no_change():
    coords, offsets = random_lines(100)
    store = LineStore.from_arrays(coords, offsets)
    assert np.shares_memory(store.coords, coords)
    assert coords.flags.writeable and offsets.flags.writeable


@pytest.mark.parametrize('layout', LAYOUTS)
def test_from_arrays_wraps_as_coordinate_does(layout):
    coords, offsets = random_lines(300, layout)
    rng = np.random.default_rng(1)
    coords[:, 0] += rng.choice([0, 180, 360, -360, 1080], len(coords))
    coords[:, 1] += rng.choice([0, 0, 90, -180], len(coords))
    coords[:4, 0] = 180., -180., 540., -540.
    before = coords.copy()
    store = LineStore.from_arrays(coords, offsets, layout)
    lines = public_lines(coords, offsets, layout)
    assert [store.shape(i) for i in range(300)] == lines
    assert store.bounds().tolist() == [list(x.bounds) for x in lines]
    np.testing.assert_array_equal(coords, before)
    assert coords.flags.writeable


def test_from_arrays_other_types_and_memory_orders():
    coords, offsets = random_lines(20)
    lines = public_lines(coords, offsets)
    store = LineStore.from_arrays(np.asfortranarray(coords), offsets.astype(np.uint32))
    assert [store.shape(i) for i in range(20)] == lines
    store = LineStore.from_arrays([[1, 2], [3, 4]], [0, 2])
    assert store.shape(0) == GeoLineString([Coordinate(1, 2), Coordinate(3, 4)])


def test_from_arrays_a_slice_of_larger_offsets_holds_its_lines_alone():
    coords, offsets = random_lines(20)
    store = LineStore.from_arrays(coords, offsets[5:11])
    assert [store.shape(i) for i in range(len(store))] == public_lines(coords, offsets)[5:10]
    assert store.offsets[0] == 0 and store.offsets[-1] == len(store.coords)


@pytest.mark.parametrize('offsets', [
    [0, 2, 2, 4], [0, 3, 2, 4], [0, 5], [-1, 4], [], [[0, 4]], [0., 4.],
])
def test_from_arrays_refuses_offsets(offsets):
    with pytest.raises(ValueError, match='Offsets must'):
        LineStore.from_arrays(np.zeros((4, 2)), offsets)


def test_from_arrays_refuses_what_a_line_cannot_hold():
    offsets = np.array([0, 2])
    with pytest.raises(ValueError, match='finite'):
        LineStore.from_arrays(np.array([[0., np.nan], [1., 1.]]), offsets)
    with pytest.raises(ValueError, match='NaN Z or M'):
        LineStore.from_arrays(np.array([[0., 0., np.nan], [1., 1., 1.]]), offsets, 'xyz')
    with pytest.raises(ValueError, match='must have shape'):
        LineStore.from_arrays(np.zeros((2, 3)), offsets, 'xy')
    with pytest.raises(ValueError, match='Unknown coordinate layout'):
        LineStore.from_arrays(np.zeros((2, 2)), offsets, 'yx')

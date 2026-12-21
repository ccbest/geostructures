"""
GeoPolygon outlines stored as an array (PR 10d): closing, orientation and
holes must happen exactly as the constructor does them, every reader must give
what a polygon created with Coordinates gives, and pickles must not change.
"""
import base64
import copy
import math
import pickle
from datetime import datetime, timezone

import numpy as np
import pytest
import shapely

from geostructures import (
    Coordinate, FeatureCollection, GeoCircle, GeoPolygon, MultiGeoPolygon
)
from geostructures import _vertex_storage
from geostructures._columnar import _vertex_envelope, shape_envelope
from geostructures._geometry import is_counter_clockwise
from geostructures._shapely_io import _coordinates, shape_from_shapely
from geostructures._vertex_storage import ring_is_counter_clockwise
from geostructures.time import TimeInterval
from geostructures.utils import logging as gs_logging
from tests.functions import pickle_opcodes

_HAS_M = hasattr(shapely, 'has_m')

_CLOSING = (
    'Polygon outlines must be self-closing; your final point will be '
    'connected to your starting point.'
)
_FLIP = 'Polygon violates the right hand rule. Inverting coordinate order; this warning will not repeat.'

_SQUARE = [[0., 0.], [1., 0.], [1., 1.], [0., 1.], [0., 0.]]
_HOLE = [[.2, .2], [.4, .2], [.4, .4], [.2, .2]]


def _coordinate(row, layout):
    """The Coordinate a row of the layout stands for, built the public way"""
    if layout == 'xy':
        return Coordinate(row[0], row[1])
    if layout == 'xyz':
        return Coordinate(row[0], row[1], row[2])
    if layout == 'xym':
        return Coordinate(row[0], row[1], m=row[2])
    return Coordinate(row[0], row[1], row[2], row[3])


def _coordinates_of(rows, layout='xy'):
    return [_coordinate(row, layout) for row in rows]


def _pair(rows, layout='xy', hole_rows=(), **kwargs):
    """The same polygon stored as an array and created with Coordinates"""
    array = GeoPolygon._from_array(
        np.array(rows, dtype=np.float64), layout,
        holes=[GeoPolygon._from_array(np.array(x, dtype=np.float64), layout) for x in hole_rows] or None,
        **kwargs
    )
    public = GeoPolygon(
        _coordinates_of(rows, layout),
        holes=[GeoPolygon(_coordinates_of(x, layout)) for x in hole_rows] or None,
        **kwargs
    )
    return array, public


def _values(coords):
    """Exact values, signed zeros included"""
    return repr([(c.longitude, c.latitude, c.z, c.m) for c in coords])


def _polygons():
    """(rows, layout, hole rows) for every case the readers are held to"""
    rng = np.random.default_rng(5)
    angles = np.sort(rng.uniform(0, 2 * np.pi, 40))
    star = np.column_stack([np.cos(angles), np.sin(angles)]) * (1 + rng.uniform(0, 1, (40, 1)))
    star = (star + [-75., 38.]).tolist()
    return [
        ([*star, star[0]], 'xy', ()),
        (_SQUARE, 'xy', (_HOLE,)),
        ([[179.5, 1.], [-179.5, 1.], [-179.5, 2.], [179.5, 2.], [179.5, 1.]], 'xy', ()),  # antimeridian
        ([[0., 89.], [120., 89.], [-120., 89.], [0., 89.]], 'xy', ()),                     # around a pole
        ([[181., 0.], [182., 0.], [182., 1.], [181., 0.]], 'xy', ()),                       # wrapped
        ([[0., 0.], [0., 1.], [1., 1.], [0., 0.]], 'xy', ()),                               # clockwise
        ([[0., 0.], [1., 0.], [1., 1.]], 'xy', ()),                                         # open
        ([[-0., 0.], [1., -0.], [1., 1.], [-0., 0.]], 'xy', ()),                            # signed zeros
        ([[0., 0., 5.], [1., 0., 6.], [1., 1., -0.], [0., 0., 5.]], 'xyz', ()),
        ([[0., 0., 1.], [1., 0., 2.], [1., 1., 3.], [0., 0., 1.]], 'xym', ()),
        ([[0., 0., 5., 1.], [1., 0., 6., 2.], [1., 1., 7., 3.], [0., 0., 5., 1.]], 'xyzm', ()),
        (
            [[0., 0., 1.], [3., 0., 1.], [3., 3., 1.], [0., 0., 1.]], 'xyz',
            ([[1., .5, 2.], [2., .5, 2.], [2., 1., 2.], [1., .5, 2.]],),
        ),
    ]


@pytest.fixture
def no_coordinates(monkeypatch):
    """Fails the test if a Coordinate is created while it runs"""
    def _fail(*_, **__):
        raise AssertionError('a Coordinate was created')

    monkeypatch.setattr(Coordinate, '__init__', _fail)


@pytest.fixture
def fresh_warnings(monkeypatch):
    """An empty warn_once record, put back afterwards"""
    record: set = set()
    monkeypatch.setattr(gs_logging, '_WARNINGS', record)
    return record


@pytest.fixture(params=['python', 'numpy'])
def orientation_path(request, monkeypatch):
    """Runs the test with every ring oriented on Python floats, then with numpy terms"""
    monkeypatch.setattr(
        _vertex_storage, '_NUMPY_ORIENTATION_ROWS', 10 ** 9 if request.param == 'python' else 0
    )
    return request.param


# --- _vertex_storage --------------------------------------------------------

def _fuzz_rings(count, seed=11):
    """(rows, layout, is_hole) for count rings of every awkward kind"""
    rng = np.random.default_rng(seed)
    kinds = ['random', 'star', 'antimeridian', 'polar', 'collinear', 'zero_area', 'repeated']
    layouts = ['xy', 'xyz', 'xym', 'xyzm']
    for i in range(count):
        kind = kinds[i % len(kinds)]
        n = int(rng.integers(3, 30))
        angles = np.sort(rng.uniform(0, 2 * np.pi, n))
        if kind == 'random':
            lons, lats = rng.uniform(-180, 180, n), rng.uniform(-90, 90, n)
        elif kind == 'star':
            radius = rng.uniform(.1, 5, n)
            lons = rng.uniform(-170, 170) + radius * np.cos(angles)
            lats = rng.uniform(-80, 80) + radius * np.sin(angles)
        elif kind == 'antimeridian':
            lons = 180 + rng.uniform(.5, 2) * np.cos(angles)
            if rng.random() < .5:
                lons = np.where(lons >= 180, lons - 360, lons)   # in range; else wrapped
            lats = rng.uniform(-60, 60) + np.sin(angles)
        elif kind == 'polar':
            lons = np.degrees(angles) - 180
            lats = rng.uniform(80, 90, n) * (1 if rng.random() < .5 else -1)
        elif kind == 'collinear':
            t = rng.uniform(0, 1, n)
            lons, lats = 10 + 5 * t, -20 + 3 * t
        elif kind == 'zero_area':
            lons, lats = np.full(n, rng.uniform(-180, 180)), np.full(n, rng.uniform(-90, 90))
        else:
            index = np.sort(rng.integers(0, n, n + 5))
            lons = (rng.uniform(-30, 30) + np.cos(angles))[index]
            lats = (rng.uniform(-30, 30) + np.sin(angles))[index]

        layout = layouts[(i // len(kinds)) % len(layouts)]
        extra = rng.uniform(-100, 100, (len(lons), len(layout) - 2))
        rows = np.column_stack([lons, lats, extra])
        if rng.random() < .5:
            rows = np.vstack([rows, rows[:1]])
        if rng.random() < .5:
            rows = rows[::-1]
        yield np.ascontiguousarray(rows), layout, rng.random() < .2


def test_ring_orientation_and_from_array_fuzz(orientation_path, fresh_warnings, caplog):
    for rows, layout, is_hole in _fuzz_rings(10_000):
        coords = _coordinates_of(rows.tolist(), layout)
        closed = coords if coords[0] == coords[-1] else [*coords, coords[0]]
        stored = _vertex_storage.checked_array(rows.copy(), layout)
        if stored[0].tolist() != stored[-1].tolist():
            stored = np.concatenate([stored, stored[:1]])
        assert ring_is_counter_clockwise(stored) == is_counter_clockwise(closed)

        caplog.clear()
        fresh_warnings.clear()
        array = GeoPolygon._from_array(rows.copy(), layout, _is_hole=is_hole)
        array_logs = [x.getMessage() for x in caplog.records]

        caplog.clear()
        fresh_warnings.clear()
        public = GeoPolygon(coords, _is_hole=is_hole)
        public_logs = [x.getMessage() for x in caplog.records]

        assert array_logs == public_logs
        assert _values(array.outline) == _values(public.outline)


def test_ring_is_counter_clockwise_paths_agree_on_large_rings(monkeypatch):
    angles = np.linspace(0, 2 * np.pi, 500, endpoint=False)
    ring = np.column_stack([179.5 + np.cos(angles), np.sin(angles)])
    ring = np.vstack([ring, ring[:1]])
    ring[:, 0] = np.where(ring[:, 0] >= 180, ring[:, 0] - 360, ring[:, 0])
    expected = is_counter_clockwise([Coordinate(x, y) for x, y in ring.tolist()])
    assert expected
    for cut in (10 ** 9, 0):
        monkeypatch.setattr(_vertex_storage, '_NUMPY_ORIENTATION_ROWS', cut)
        assert ring_is_counter_clockwise(ring) == expected
        assert ring_is_counter_clockwise(ring[::-1]) != expected


# --- GeoPolygon -------------------------------------------------------------

def test_descriptor_on_the_class():
    assert isinstance(GeoPolygon.outline, _vertex_storage.ArrayCoordinates)


def test_outline_is_the_same_objects_on_every_read():
    polygon, _ = _pair(_SQUARE)
    first = polygon.outline
    assert polygon.outline is first
    assert all(a is b for a, b in zip(polygon.outline, first))


@pytest.mark.parametrize('rows, layout, holes', _polygons())
def test_readers_match_coordinate_polygons(rows, layout, holes, fresh_warnings):
    array, public = _pair(rows, layout, holes)
    assert _values(array.outline) == _values(public.outline)
    assert repr(array) == repr(public)
    assert array.has_z == public.has_z
    assert array.has_m == public.has_m
    assert array._canonical() == public._canonical()
    assert hash(array) == hash(public)
    assert repr(array.bounds) == repr(public.bounds)
    assert [type(x) for x in array.bounds] == [type(x) for x in public.bounds]
    # Built fresh: reading outline above has not changed what the readers use
    fresh, _ = _pair(rows, layout, holes)
    assert repr(fresh.bounds) == repr(public.bounds)
    assert fresh.centroid == public.centroid
    assert repr(fresh.centroid.z) == repr(public.centroid.z)
    assert shape_envelope(fresh) == shape_envelope(public)


def test_envelope_matches_vertex_envelope():
    rows = [[179.5, 1.], [-179.5, 1.], [-179.5, 2.], [179.5, 2.], [179.5, 1.]]
    polygon, public = _pair(rows)
    assert shape_envelope(polygon, pad=False) == _vertex_envelope(public.outline)
    assert shape_envelope(polygon, pad=False) == (-math.inf, 1., math.inf, 2.)

    # Holes widen it, as they do for the public polygon
    polygon, public = _pair(rows, hole_rows=(_HOLE,))
    assert shape_envelope(polygon, pad=False) == shape_envelope(public, pad=False)
    assert shape_envelope(polygon, pad=False) == (-math.inf, .2, math.inf, 2.)


def test_equality_pairings():
    ring = [[0., 0.], [2., 0.], [2., 2.], [0., 2.], [0., 0.]]
    rotated = [[2., 0.], [2., 2.], [0., 2.], [0., 0.], [2., 0.]]
    reversed_ring = ring[::-1]
    other = [[0., 0.], [3., 0.], [3., 3.], [0., 3.], [0., 0.]]
    hole = [[.5, .5], [1., .5], [1., 1.], [.5, .5]]
    cases = [
        ((ring, ()), (ring, ()), True),
        ((ring, ()), (rotated, ()), True),
        ((ring, ()), (reversed_ring, ()), True),
        ((ring, ()), (other, ()), False),
        ((ring, ()), (ring[:-2] + [ring[0]], ()), False),     # a different length
        ((ring, (hole,)), (rotated, (hole,)), True),
        ((ring, (hole,)), (ring, ()), False),
        ((ring, (hole,)), (ring, (hole[::-1],)), True),
    ]
    for (rows_a, holes_a), (rows_b, holes_b), expected in cases:
        a = _pair(rows_a, hole_rows=holes_a)
        b = _pair(rows_b, hole_rows=holes_b)
        for x in a:
            for y in b:
                assert (x == y) is expected
                assert (y == x) is expected
                if expected:
                    assert hash(x) == hash(y)
    assert _pair(ring)[0] != 'not a polygon'
    dated = GeoPolygon._from_array(np.array(ring), 'xy', dt=datetime(2024, 1, 1))
    assert dated != _pair(ring)[0]


def test_from_array():
    polygon = GeoPolygon._from_array(
        np.array(_SQUARE), 'xy', dt=datetime(2024, 1, 1, tzinfo=timezone.utc), properties={'a': 1}
    )
    assert polygon.dt == TimeInterval(
        datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 1, tzinfo=timezone.utc)
    )
    assert polygon._properties == {'a': 1}
    assert polygon.__dict__['_coords'].flags.writeable is False
    assert polygon.holes == ()


@pytest.mark.parametrize('array, layout', [
    (np.array([[0, 0], [1, 1], [0, 0]]), 'xy'),                 # ints
    (np.zeros(4), 'xy'),                                         # rank 1
    (np.zeros((4, 3)), 'xy'),                                    # width
    (np.zeros((0, 2)), 'xy'),                                    # no rows
    (np.array([[0., 0., np.nan], [1., 1., 1.]]), 'xyz'),         # NaN Z
])
def test_from_array_rejects(array, layout):
    with pytest.raises(ValueError):
        GeoPolygon._from_array(array, layout)


def test_from_array_holes_within_holes_raise_before_any_warning(fresh_warnings, caplog):
    inner = GeoPolygon([Coordinate(.1, .1), Coordinate(.2, .1), Coordinate(.2, .2), Coordinate(.1, .1)])
    hole = GeoPolygon(_coordinates_of(_HOLE), holes=[inner])
    caplog.clear()
    with pytest.raises(ValueError, match='Holes cannot themselves contain holes'):
        GeoPolygon._from_array(np.array([[0., 0.], [0., 1.], [1., 1.]]), 'xy', holes=[hole])
    assert not caplog.records
    with pytest.raises(ValueError, match='Holes cannot themselves contain holes'):
        GeoPolygon(_coordinates_of([[0., 0.], [0., 1.], [1., 1.]]), holes=[hole])
    assert not caplog.records


def test_from_array_keeps_a_slice_it_can_store_as_given():
    larger = np.array(
        [[9., 9.], *_SQUARE, [8., 8.]], dtype=np.float64
    )
    polygon = GeoPolygon._from_array(larger[1:-1], 'xy')
    assert np.shares_memory(polygon.__dict__['_coords'], larger)
    assert polygon._ring_arrays()[0].base is not None


@pytest.mark.parametrize('rows', [
    [[0., 0.], [1., 0.], [1., 1.]],                       # open
    [[0., 0.], [0., 1.], [1., 1.], [0., 0.]],             # clockwise
    [[0., 0.], [0., 1.], [1., 1.]],                       # both
])
def test_from_array_never_changes_the_array_given(rows, fresh_warnings):
    larger = np.array([[9., 9.], *rows, [8., 8.]], dtype=np.float64)
    before = larger.copy()
    polygon = GeoPolygon._from_array(larger[1:-1], 'xy')
    assert np.array_equal(larger, before)
    assert not np.shares_memory(polygon.__dict__['_coords'], larger)
    assert _values(polygon.outline) == _values(GeoPolygon(_coordinates_of(rows)).outline)


def test_ring_arrays_share_memory_with_the_stored_arrays():
    polygon, public = _pair(_SQUARE, hole_rows=(_HOLE,))
    rings, expected = polygon._ring_arrays(), public._ring_arrays()
    assert len(rings) == len(expected) == 2
    for ring, want in zip(rings, expected):
        assert np.array_equal(ring, want)
        assert ring.flags.writeable is False
    assert np.shares_memory(rings[0], polygon.__dict__['_coords'])
    assert np.shares_memory(rings[1], polygon.holes[0].__dict__['_coords'])
    assert polygon._ring_arrays(k=8)[1].tolist() == expected[1].tolist()


@pytest.mark.parametrize('layout', ['xym', 'xyzm'])
def test_ring_arrays_leave_out_m(layout):
    rows = _polygons()[-3 if layout == 'xym' else -2][0]
    polygon, public = _pair(rows, layout)
    rings = polygon._ring_arrays()
    assert rings[0].shape[1] == len(layout) - 1
    assert np.array_equal(rings[0], public._ring_arrays()[0])


def test_ring_arrays_with_holes_of_other_kinds():
    circle = GeoCircle(Coordinate(.5, .5), 1_000)
    polygon = GeoPolygon._from_array(np.array(_SQUARE), 'xy', holes=[circle])
    public = GeoPolygon(_coordinates_of(_SQUARE), holes=[circle])
    for ring, want in zip(polygon._ring_arrays(), public._ring_arrays()):
        assert np.array_equal(ring, want)
    assert polygon.to_shapely().equals_exact(public.to_shapely(), 0)

    # A 2D hole in a 3D polygon: no arrays, as for the public polygon
    flat_hole = GeoPolygon(_coordinates_of(_HOLE))
    rows = [[0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 0., 1.]]
    polygon = GeoPolygon._from_array(np.array(rows), 'xyz', holes=[flat_hole])
    assert polygon._ring_arrays() is None
    assert GeoPolygon(_coordinates_of(rows, 'xyz'), holes=[flat_hole])._ring_arrays() is None


def test_to_shapely_matches_coordinate_polygons():
    for rows, layout, holes in _polygons():
        array, public = _pair(rows, layout, holes)
        assert array.to_shapely().equals_exact(public.to_shapely(), 0)
    shapes = [_pair(rows, layout, holes) for rows, layout, holes in _polygons()]
    bulk = FeatureCollection([x for x, _ in shapes]).to_shapely()
    expected = FeatureCollection([x for _, x in shapes]).to_shapely()
    assert all(a.equals_exact(b, 0) for a, b in zip(bulk, expected))


def test_copy_shares_the_array():
    polygon = GeoPolygon._from_array(
        np.array(_SQUARE), 'xy', holes=[GeoPolygon._from_array(np.array(_HOLE), 'xy')],
        dt=datetime(2024, 1, 1), properties={'a': [1]}
    )
    copied = polygon.copy()
    assert copied.__dict__['_coords'] is polygon.__dict__['_coords']
    assert copied == polygon
    assert copied.holes == polygon.holes
    assert copied.dt is not polygon.dt
    assert copied.properties == polygon.properties
    assert copied.properties['a'] is not polygon.properties['a']
    assert copy.copy(polygon) == polygon


def test_copy_of_a_hole_flips_as_on_main(fresh_warnings):
    rows = [[0., 0.], [0., 1.], [1., 1.], [0., 0.]]     # clockwise, as a hole is held
    hole = GeoPolygon._from_array(np.array(rows), 'xy', _is_hole=True)
    public = GeoPolygon(_coordinates_of(rows), _is_hole=True)
    assert _values(hole.outline) == _values(public.outline)
    assert _values(hole.outline) == _values(_coordinates_of(rows))
    assert _values(hole.copy().outline) == _values(public.copy().outline)
    assert _values(hole.copy().outline) == _values(_coordinates_of(rows[::-1]))


@pytest.mark.parametrize('reads', [(), ('outline',), ('bounds',), ('outline', 'bounds', 'centroid')])
@pytest.mark.parametrize('layout', ['xy', 'xyz', 'xym', 'xyzm'])
def test_pickles_match_coordinate_polygons(layout, reads):
    rows = {x[1]: x[0] for x in _polygons()[-4:]}[layout] if layout != 'xy' else _SQUARE
    holes = (_HOLE,) if layout == 'xy' else ()
    array, public = _pair(rows, layout, holes, dt=datetime(2024, 1, 1), properties={'k': 1})
    for name in reads:
        getattr(array, name)
        getattr(public, name)
    assert pickle.dumps(array) == pickle.dumps(public)
    for key in ('_coords', '_coords_layout'):
        assert key not in array.__getstate__()
    restored = pickle.loads(pickle.dumps(array))  # nosec - made by this test
    assert restored == public
    assert '_coords' not in restored.__dict__


# Made on origin/main at 861b3d4, before polygon array storage: [a, b, c, m] where
# a = GeoPolygon([C(0, 0), C(1, 0), C(1, 1), C(0, 1), C(0, 0)],
#                holes=[GeoPolygon([C(.2, .2), C(.4, .2), C(.4, .4), C(.2, .2)])],
#                dt=2024-01-01 UTC, properties={'k': 1}), with a.bounds read;
# b = GeoPolygon([C(0, 0, 5), C(1, 0, 6), C(1, 1, 7), C(0, 0, 5)]);
# c = GeoPolygon([C(0, 0, m=1), C(1, 0, m=2), C(1, 1, m=3), C(0, 0, m=1)]);
# m = MultiGeoPolygon([GeoPolygon([C(0, 0), C(1, 0), C(1, 1), C(0, 0)]),
#                      GeoPolygon([C(2, 2), C(3, 2), C(3, 3), C(2, 2)])])
_MAIN_PICKLE = (
    'gASVfgUAAAAAAABdlCiMCGJ1aWx0aW5zlIwHZ2V0YXR0cpSTlIwYZ2Vvc3RydWN0dXJlcy5zdHJ1Y3R1cmVzlIwK',
    'R2VvUG9seWdvbpSTlIwTX3JlYnVpbGRfZnJvbV9zdGF0ZZSGlFKUfZQojAJkdJSMEmdlb3N0cnVjdHVyZXMudGlt',
    'ZZSMDFRpbWVJbnRlcnZhbJSTlCmBlCiKBwAgIRDXDQaKBwAgIRDXDQaMCGRhdGV0aW1llIwIdGltZXpvbmWUk5Ro',
    'EIwJdGltZWRlbHRhlJOUSwBLAEsAh5RSlIWUUpRoGHSUYowLX3Byb3BlcnRpZXOUfZSMAWuUSwFzjAVob2xlc5Ro',
    'A2gGaAeGlFKUfZQoaAtOaBp9lGgdKYwHb3V0bGluZZQojBlnZW9zdHJ1Y3R1cmVzLmNvb3JkaW5hdGVzlIwKQ29v',
    'cmRpbmF0ZZSTlCmBlChHP8mZmZmZmZpHP8mZmZmZmZpOTnSUYmglKYGUKEc/2ZmZmZmZmkc/yZmZmZmZmk5OdJRi',
    'aCUpgZQoRz/ZmZmZmZmaRz/ZmZmZmZmaTk50lGJoJSmBlChHP8mZmZmZmZpHP8mZmZmZmZpOTnSUYnSUdYWUUpSF',
    'lGgiKGglKYGUKEcAAAAAAAAAAEcAAAAAAAAAAE5OdJRiaCUpgZQoRz/wAAAAAAAARwAAAAAAAAAATk50lGJoJSmB',
    'lChHP/AAAAAAAABHP/AAAAAAAABOTnSUYmglKYGUKEcAAAAAAAAAAEc/8AAAAAAAAE5OdJRiaCUpgZQoRwAAAAAA',
    'AAAARwAAAAAAAAAATk50lGJ0lIwGYm91bmRzlChHAAAAAAAAAABHAAAAAAAAAABHP/AAAAAAAABHP/AAAAAAAAB0',
    'lHWFlFKUaANoBmgHhpRSlH2UKGgLTmgafZRoHSloIihoJSmBlChHAAAAAAAAAABHAAAAAAAAAABHQBQAAAAAAABO',
    'dJRiaCUpgZQoRz/wAAAAAAAARwAAAAAAAAAAR0AYAAAAAAAATnSUYmglKYGUKEc/8AAAAAAAAEc/8AAAAAAAAEdA',
    'HAAAAAAAAE50lGJoJSmBlChHAAAAAAAAAABHAAAAAAAAAABHQBQAAAAAAABOdJRidJR1hZRSlGgDaAZoB4aUUpR9',
    'lChoC05oGn2UaB0paCIoaCUpgZQoRwAAAAAAAAAARwAAAAAAAAAATkc/8AAAAAAAAHSUYmglKYGUKEc/8AAAAAAA',
    'AEcAAAAAAAAAAE5HQAAAAAAAAAB0lGJoJSmBlChHP/AAAAAAAABHP/AAAAAAAABOR0AIAAAAAAAAdJRiaCUpgZQo',
    'RwAAAAAAAAAARwAAAAAAAAAATkc/8AAAAAAAAHSUYnSUdYWUUpRoA4wdZ2Vvc3RydWN0dXJlcy5tdWx0aXN0cnVj',
    'dHVyZXOUjA9NdWx0aUdlb1BvbHlnb26Uk5RoB4aUUpR9lChoC05oGn2UjAlnZW9zaGFwZXOUaANoBmgHhpRSlH2U',
    'KGgLTmgafZRoHSloIihoJSmBlChHAAAAAAAAAABHAAAAAAAAAABOTnSUYmglKYGUKEc/8AAAAAAAAEcAAAAAAAAA',
    'AE5OdJRiaCUpgZQoRz/wAAAAAAAARz/wAAAAAAAATk50lGJoJSmBlChHAAAAAAAAAABHAAAAAAAAAABOTnSUYnSU',
    'dYWUUpRoA2gGaAeGlFKUfZQoaAtOaBp9lGgdKWgiKGglKYGUKEdAAAAAAAAAAEdAAAAAAAAAAE5OdJRiaCUpgZQo',
    'R0AIAAAAAAAAR0AAAAAAAAAATk50lGJoJSmBlChHQAgAAAAAAABHQAgAAAAAAABOTnSUYmglKYGUKEdAAAAAAAAA',
    'AEdAAAAAAAAAAE5OdJRidJR1hZRSlIaUdYWUUpRlLg==',
)


def _main_polygons():
    """The polygons of _MAIN_PICKLE, created from arrays in the same read state"""
    a = GeoPolygon._from_array(
        np.array(_SQUARE), 'xy', holes=[GeoPolygon._from_array(np.array(_HOLE), 'xy')],
        dt=datetime(2024, 1, 1, tzinfo=timezone.utc), properties={'k': 1},
    )
    _ = a.bounds
    b = GeoPolygon._from_array(np.array([[0., 0., 5.], [1., 0., 6.], [1., 1., 7.], [0., 0., 5.]]), 'xyz')
    c = GeoPolygon._from_array(np.array([[0., 0., 1.], [1., 0., 2.], [1., 1., 3.], [0., 0., 1.]]), 'xym')
    m = MultiGeoPolygon([
        GeoPolygon._from_array(np.array([[0., 0.], [1., 0.], [1., 1.], [0., 0.]]), 'xy'),
        GeoPolygon._from_array(np.array([[2., 2.], [3., 2.], [3., 3.], [2., 2.]]), 'xy'),
    ])
    return [a, b, c, m]


def test_pickle_from_main():
    old = pickle.loads(base64.b64decode(''.join(_MAIN_PICKLE)))  # nosec - fixed test data
    new = _main_polygons()
    assert old == new
    assert [hash(x) for x in old] == [hash(x) for x in new]
    # A pickle made now is the one main made
    assert pickle_opcodes(pickle.dumps(new)) == pickle_opcodes(base64.b64decode(''.join(_MAIN_PICKLE)))


# --- assignment -------------------------------------------------------------

def test_assigning_outline_drops_the_array(fresh_warnings):
    polygon, _ = _pair(_SQUARE)
    _ = polygon.bounds
    replacement = _coordinates_of([[0., 0.], [2., 0.], [2., 2.], [0., 0.]])
    polygon.outline = tuple(replacement)
    assert '_coords' not in polygon.__dict__
    assert '_coords_layout' not in polygon.__dict__
    assert polygon.outline == tuple(replacement)
    assert polygon.bounds == (0., 0., 2., 2.)


def test_assigning_other_attributes_keeps_the_array(fresh_warnings):
    polygon, _ = _pair(_SQUARE)
    array = polygon.__dict__['_coords']
    polygon.dt = datetime(2024, 1, 1)
    assert polygon.__dict__['_coords'] is array
    assert polygon.dt == datetime(2024, 1, 1)
    assert _values(polygon.outline) == _values(_coordinates_of(_SQUARE))


def test_copy_with_outline():
    polygon, _ = _pair(_SQUARE, hole_rows=(_HOLE,))
    replacement = _coordinates_of([[0., 0.], [2., 0.], [2., 2.], [0., 0.]])
    changed = polygon._copy_with(outline=tuple(replacement))
    assert '_coords' not in changed.__dict__
    assert changed.outline == tuple(replacement)
    assert polygon.bounds == (0., 0., 1., 1.)


# --- reading from shapely ---------------------------------------------------

def _geometries():
    return [
        shapely.Polygon([(0, 0), (1, 0), (1, 1), (0, 1)], holes=[[(.2, .2), (.2, .4), (.4, .4)]]),
        shapely.Polygon([(0, 0), (0, 1), (181, 1)]),                       # clockwise, wrapped
        shapely.Polygon([(0, 0, 1), (1, 0, 2), (1, 1, 3)]),
        shapely.MultiPolygon([
            shapely.Polygon([(0, 0), (1, 0), (1, 1)]),
            shapely.Polygon([(2, 2), (3, 2), (3, 3), (2, 3)], holes=[[(2.2, 2.2), (2.4, 2.2), (2.4, 2.4)]]),
        ]),
        shapely.MultiPolygon([
            shapely.Polygon([(0, 0, 1), (1, 0, 1), (1, 1, 1)]),
            shapely.Polygon([(2, 2, 2), (3, 2, 2), (3, 3, 2)]),
        ]),
    ]


def _public(geometry):
    """The shape main creates from a geometry"""
    def polygon(part):
        has_z = part.has_z
        holes = [GeoPolygon(_coordinates(ring, has_z, False)) for ring in part.interiors]
        return GeoPolygon(_coordinates(part.exterior, has_z, False), holes=holes or None)

    if geometry.geom_type == 'Polygon':
        return polygon(geometry)
    return MultiGeoPolygon([polygon(part) for part in geometry.geoms])


def _parts(shape):
    parts = shape.geoshapes if isinstance(shape, MultiGeoPolygon) else [shape]
    return [*parts, *[hole for part in parts for hole in part.holes]]


def test_shape_from_shapely_stores_arrays(no_coordinates, fresh_warnings):
    for geometry in _geometries():
        shape = shape_from_shapely(geometry)
        assert all('_coords' in x.__dict__ for x in _parts(shape))
        _ = shape.bounds
        if isinstance(shape, GeoPolygon):
            # MultiGeoPolygon.to_shapely() still reads Coordinates; bulk
            # conversion (test_collections_store_arrays) reads its parts' arrays
            shape.to_shapely()


def test_shape_from_shapely_matches_coordinate_shapes(fresh_warnings, caplog):
    for geometry in _geometries():
        caplog.clear()
        fresh_warnings.clear()
        shape = shape_from_shapely(geometry)
        logs = [x.getMessage() for x in caplog.records]

        caplog.clear()
        fresh_warnings.clear()
        public = _public(geometry)
        assert logs == [x.getMessage() for x in caplog.records]

        assert shape == public
        assert hash(shape) == hash(public)
        assert all(
            _values(a.outline) == _values(b.outline)
            for a, b in zip(_parts(shape), _parts(public))
        )
        assert shape.to_shapely().equals_exact(public.to_shapely(), 0)


def test_shape_from_shapely_nan_z_falls_back():
    geometry = shapely.Polygon(
        [(0, 0, 1), (1, 0, 1), (1, 1, 1)], holes=[[(.2, .2, 1), (.4, .2, np.nan), (.4, .4, 1)]]
    )
    shape = shape_from_shapely(geometry)
    assert all('_coords' not in x.__dict__ for x in _parts(shape))
    assert shape.outline[0] == Coordinate(0, 0, 1)
    assert math.isnan(shape.holes[0].outline[1].z)


@pytest.mark.skipif(not _HAS_M, reason='M values need shapely 2.1')
def test_shape_from_shapely_m():
    shape = shape_from_shapely(shapely.from_wkt('POLYGON ZM ((0 0 5 1, 1 0 6 2, 1 1 7 3, 0 0 5 1))'))
    assert shape.__dict__['_coords_layout'] == 'xyzm'
    assert shape == GeoPolygon([
        Coordinate(0, 0, 5, 1), Coordinate(1, 0, 6, 2), Coordinate(1, 1, 7, 3), Coordinate(0, 0, 5, 1)
    ])


def test_collections_store_arrays(no_coordinates, fresh_warnings):
    collection = FeatureCollection.from_shapely(_geometries())
    shapes = list(collection)
    collection.to_shapely()
    FeatureCollection(shapes).to_shapely()
    _ = collection.bounds
    _ = FeatureCollection(shapes).bounds


def test_collections_match_coordinate_shapes(fresh_warnings):
    geometries = _geometries()
    expected = [_public(x) for x in geometries]
    shapes = list(FeatureCollection.from_shapely(geometries))
    assert shapes == expected
    bulk = FeatureCollection(shapes).to_shapely()
    assert all(
        a.equals_exact(b, 0) for a, b in zip(bulk, FeatureCollection(expected).to_shapely())
    )

    gpd = pytest.importorskip('geopandas')
    frame = gpd.GeoDataFrame(geometry=geometries, crs='EPSG:4326')
    from_frame = list(FeatureCollection.from_geopandas(frame))
    assert from_frame == expected
    assert all('_coords' in x.__dict__ for shape in from_frame for x in _parts(shape))

    geometry_type, coords, offsets = shapely.to_ragged_array(geometries[:1] * 3)
    ragged = list(FeatureCollection.from_ragged_array(geometry_type, coords, offsets))
    assert ragged == expected[:1] * 3
    assert all('_coords' in x.__dict__ for shape in ragged for x in _parts(shape))

"""
GeoLineString vertices stored as an array (PR 10c): every reader must give
what a line created with Coordinates gives, and pickles must not change.
"""
import base64
import copy
import itertools
import math
import pickle
import threading
from datetime import datetime, timezone

import numpy as np
import pytest
import shapely

from geostructures import Coordinate, FeatureCollection, GeoLineString, MultiGeoLineString
from geostructures import _vertex_storage
from geostructures._columnar import _vertex_envelope, shape_envelope
from geostructures._shapely_io import shape_from_shapely
from geostructures.time import TimeInterval
from geostructures._vertex_storage import (
    ArrayCoordinates, checked_array, coords_from_array, layout_of, lon_lat_lists,
    position_view, prepare_array, read_geometry, value_rows,
)
from tests.functions import pickle_opcodes

_HAS_M = hasattr(shapely, 'has_m')

# Longitudes and latitudes that need no wrapping, need one step, sit on a
# boundary, or cross a pole
_LONS = [-1000., -541., -540.5, -181., -180., -0., 0., 179.999, 181., 539., 541., 1000.]
_LATS = [-200., -95., -90., -0., 12.5, 90., 91., 200.]

_LAYOUT_ROWS = {
    'xy': [[0., 0.], [1.5, 1.], [-179.25, 2.]],
    'xyz': [[0., 0., 5.], [1., 1., 6.], [2., 2., -0.]],
    'xym': [[0., 0., 1.], [1., 1., 2.], [2., 2., 3.]],
    'xyzm': [[0., 0., 5., 1.], [1., 1., 6., 2.], [2., 2., 7., 3.]],
}


def _coordinate(row, layout):
    """The Coordinate a row of the layout stands for, built the public way"""
    if layout == 'xy':
        return Coordinate(row[0], row[1])
    if layout == 'xyz':
        return Coordinate(row[0], row[1], row[2])
    if layout == 'xym':
        return Coordinate(row[0], row[1], m=row[2])
    return Coordinate(row[0], row[1], row[2], row[3])


def _pair(rows, layout='xy', **kwargs):
    """The same line stored as an array and created with Coordinates"""
    array = GeoLineString._from_array(np.array(rows, dtype=np.float64), layout, **kwargs)
    public = GeoLineString([_coordinate(row, layout) for row in rows], **kwargs)
    return array, public


def _values(coords):
    return [(c.longitude, c.latitude, c.z, c.m) for c in coords]


def _lines():
    """(rows, layout) for every case the readers are held to"""
    rng = np.random.default_rng(3)
    walk = (np.array([[-75., 38.]]) + np.cumsum(rng.normal(0, .3, (40, 2)), axis=0)).tolist()
    return [
        (walk, 'xy'),
        ([[179.5, 1.], [-179.5, 2.], [179., 3.]], 'xy'),            # crosses the antimeridian
        ([[0., 89.], [90., 90.], [179.5, 89.]], 'xy'),              # through a pole
        ([[181., 0.], [541., 95.], [-200., -91.], [-180., 0.]], 'xy'),  # wrapped
        ([[1., 1.]], 'xy'),                                         # one vertex
        ([[-0., 0.], [0., -0.]], 'xy'),                             # signed zeros
        *[(rows, layout) for layout, rows in _LAYOUT_ROWS.items()],
    ]


@pytest.fixture
def no_coordinates(monkeypatch):
    """Fails the test if a Coordinate is created while it runs"""
    def _fail(*_, **__):
        raise AssertionError('a Coordinate was created')

    monkeypatch.setattr(Coordinate, '__init__', _fail)


# --- _vertex_storage --------------------------------------------------------

def test_layout_of():
    assert [layout_of(z, m) for z, m in itertools.product((False, True), repeat=2)] == [
        'xy', 'xym', 'xyz', 'xyzm'
    ]


@pytest.mark.parametrize('array, layout', [
    ([[0., 0.]], 'xy'),                                   # not an array
    (np.array([[0, 0]]), 'xy'),                           # not float64
    (np.array([[0, 0]], dtype=np.float32), 'xy'),
    (np.array([0., 0.]), 'xy'),                           # rank 1
    (np.zeros((2, 3)), 'xy'),                             # wrong width
    (np.zeros((2, 2)), 'xyz'),
    (np.zeros((2, 3)), 'xyzm'),
    (np.zeros((2, 2)), 'yx'),                             # unknown layout
])
def test_prepare_array_rejects(array, layout):
    with pytest.raises(ValueError):
        prepare_array(array, layout)


@pytest.mark.parametrize('rows, layout', [
    (np.zeros((0, 2)), 'xy'),
    ([[0., 0.], [np.nan, 0.]], 'xy'),
    ([[0., 0.], [0., np.nan]], 'xy'),
    ([[0., 0.], [np.inf, 0.]], 'xy'),
    ([[0., -np.inf], [0., 0.]], 'xy'),
    ([[0., 0., 1.], [1., 1., np.nan]], 'xyz'),
    ([[0., 0., np.nan], [1., 1., 1.]], 'xym'),
    ([[0., 0., 1., 1.], [1., 1., 1., np.nan]], 'xyzm'),
])
def test_prepare_array_unstorable(rows, layout):
    assert prepare_array(np.array(rows, dtype=np.float64), layout) is None
    with pytest.raises(ValueError):
        checked_array(np.array(rows, dtype=np.float64), layout)


@pytest.mark.parametrize('layout', ['xy', 'xyz', 'xym', 'xyzm'])
def test_prepare_array_wraps_as_coordinate(layout):
    pairs = list(itertools.product(_LONS, _LATS))
    width = len(_LAYOUT_ROWS[layout][0])
    array = np.zeros((len(pairs), width))
    array[:, :2] = pairs
    array[:, 2:] = np.arange(len(pairs) * (width - 2)).reshape(len(pairs), -1) + .5
    original = array.copy()

    stored = prepare_array(array, layout)
    assert stored is not None
    expected = [_coordinate(row, layout) for row in original.tolist()]
    assert _values(coords_from_array(stored, layout)) == _values(expected)
    # Signs of zero survive too
    assert [math.copysign(1, c.longitude) for c in expected] == \
        [math.copysign(1, x) for x in stored[:, 0].tolist()]
    # The caller's array is not changed when values need wrapping
    np.testing.assert_array_equal(array, original)


@pytest.mark.parametrize('lon, lat', [
    (180., 0.), (540., 12.5), (-180., 91.), (0., 91.), (180., -95.),
])
def test_prepare_array_stores_longitudes_wrapped_to_minus_180(lon, lat):
    # Coordinate gave some of them as the int -180, which a float array could
    # not hold, so those rows were left to Coordinate; it gives -180.0 now
    coordinate = Coordinate(lon, lat)
    stored = prepare_array(np.array([[lon, lat], [1., 1.]]), 'xy')
    assert stored[0].tolist() == [coordinate.longitude, coordinate.latitude]


def test_shape_from_shapely_stores_a_longitude_of_180():
    shape = shape_from_shapely(shapely.LineString([(180, 0), (1, 1)]))
    assert '_coords' in shape.__dict__
    assert shape.to_geo_interface() == GeoLineString(
        [Coordinate(180, 0), Coordinate(1, 1)]
    ).to_geo_interface()


def test_prepare_array_keeps_an_array_in_range():
    array = np.array([[0., 0.], [1., 1.]])
    stored = prepare_array(array, 'xy')
    assert stored is array
    assert not stored.flags.writeable

    strided = np.zeros((4, 4))[:, :2]
    stored = prepare_array(strided, 'xy')
    assert stored.flags.c_contiguous and not stored.flags.writeable
    assert strided.flags.writeable


@pytest.mark.parametrize('layout', ['xy', 'xyz', 'xym', 'xyzm'])
def test_prepare_array_python_check_agrees_with_numpy(layout, monkeypatch):
    # Small arrays are first checked on Python floats; forcing every array
    # down each path must give the same stored values, or None, every time
    specials = [np.nan, np.inf, -np.inf, 180., -180., 179.999, 90., -90., 90.5, -0., 541., 1e4]
    rng = np.random.default_rng(13)
    width = len(layout)
    for _ in range(2_000):
        rows = rng.uniform(-179, 179, (int(rng.integers(1, 40)), width))
        rows[:, 1] = rng.uniform(-89, 89, len(rows))
        for _ in range(int(rng.integers(0, 3))):
            rows[rng.integers(len(rows)), rng.integers(width)] = rng.choice(specials)
        results = []
        for cut in (0, 10 ** 9):
            monkeypatch.setattr(_vertex_storage, '_PYTHON_CHECK_ROWS', cut)
            stored = prepare_array(rows.copy(), layout)
            results.append(None if stored is None else stored.tolist())
        assert repr(results[0]) == repr(results[1])


def test_read_geometry():
    line = shapely.LineString([(0, 0), (181, 1)])
    array, layout = read_geometry(line, False, False)
    assert layout == 'xy'
    np.testing.assert_array_equal(array, [[0., 0.], [-179., 1.]])
    assert not array.flags.writeable

    array, layout = read_geometry(shapely.LineString([(0, 0, 1), (1, 1, 2)]), True, False)
    assert layout == 'xyz'
    np.testing.assert_array_equal(array, [[0., 0., 1.], [1., 1., 2.]])

    assert read_geometry(shapely.LineString([(0, 0, 1), (1, 1, np.nan)]), True, False) is None


@pytest.mark.skipif(not _HAS_M, reason='M values need shapely 2.1')
def test_read_geometry_m():
    array, layout = read_geometry(shapely.from_wkt('LINESTRING M (0 0 1, 1 1 2)'), False, True)
    assert layout == 'xym'
    np.testing.assert_array_equal(array, [[0., 0., 1.], [1., 1., 2.]])

    array, layout = read_geometry(shapely.from_wkt('LINESTRING ZM (0 0 5 1, 1 1 6 2)'), True, True)
    assert layout == 'xyzm'
    np.testing.assert_array_equal(array, [[0., 0., 5., 1.], [1., 1., 6., 2.]])


@pytest.mark.parametrize('layout', ['xy', 'xyz', 'xym', 'xyzm'])
def test_coords_from_array_and_value_rows(layout):
    rows = _LAYOUT_ROWS[layout]
    expected = [_coordinate(row, layout) for row in rows]
    array = np.array(rows)
    assert list(coords_from_array(array, layout)) == expected
    assert value_rows(array, layout) == _values(expected)
    assert [hash(x) for x in value_rows(array, layout)] == [hash(x) for x in expected]
    assert lon_lat_lists(array) == ([r[0] for r in rows], [r[1] for r in rows])


@pytest.mark.parametrize('function', [coords_from_array, value_rows, position_view])
def test_unknown_layout(function):
    with pytest.raises(ValueError):
        function(np.zeros((1, 4)), 'xyzw')


@pytest.mark.parametrize('layout', ['xy', 'xyz', 'xym', 'xyzm'])
def test_position_view(layout):
    rows = _LAYOUT_ROWS[layout]
    array = checked_array(np.array(rows), layout)
    view = position_view(array, layout)
    assert view.tolist() == [_coordinate(row, layout).to_position() for row in rows]
    assert not view.flags.writeable
    assert np.shares_memory(view, array)


# --- the vertices descriptor -----------------------------------------------

def test_descriptor_on_the_class():
    assert isinstance(GeoLineString.vertices, ArrayCoordinates)
    assert GeoLineString.vertices.name == 'vertices'


def test_vertices_are_the_same_objects_on_every_read():
    line, public = _pair(_LAYOUT_ROWS['xyz'], 'xyz')
    first = line.vertices
    assert isinstance(first, tuple)
    assert first == public.vertices
    second = line.vertices
    assert second is first
    assert all(a is b for a, b in zip(first, second))
    assert line.__dict__['vertices'] is first


def test_vertices_read_by_many_threads_are_one_tuple():
    line = GeoLineString._from_array(np.random.default_rng(0).uniform(0, 1, (5_000, 2)), 'xy')
    barrier = threading.Barrier(8)
    results = []

    def read():
        barrier.wait()
        results.append(line.vertices)

    threads = [threading.Thread(target=read) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert all(result is line.vertices for result in results)


def test_line_without_vertices():
    line = GeoLineString.__new__(GeoLineString)
    with pytest.raises(AttributeError, match="no attribute 'vertices'"):
        _ = line.vertices


# --- GeoLineString ----------------------------------------------------------

@pytest.mark.parametrize('rows, layout', _lines())
def test_readers_match_coordinate_lines(rows, layout):
    line, public = _pair(rows, layout)
    assert '_coords' in line.__dict__ and 'vertices' not in line.__dict__

    assert hash(line) == hash(public)
    assert repr(line) == repr(public)
    assert line.has_z == public.has_z
    assert line.has_m == public.has_m
    assert line.bounds == public.bounds
    assert [type(x) for x in line.bounds] == [type(x) for x in public.bounds]
    assert line.centroid == public.centroid
    assert line.circumscribing_rectangle() == public.circumscribing_rectangle()
    assert shape_envelope(line) == shape_envelope(public)
    assert line._vertex_array().tolist() == public._vertex_array().tolist()
    if len(rows) > 1:  # shapely needs two points for a line
        assert line.to_shapely().equals_exact(public.to_shapely(), 0)
    assert '_vertex_arrays' not in line.__dict__
    # None of that built the Coordinates
    assert 'vertices' not in line.__dict__

    # Comparing with a line holding Coordinates reads them
    assert line == public and public == line

    assert _values(line.vertices) == _values(public.vertices)
    assert line.to_wkt() == public.to_wkt()
    assert line.to_geo_interface() == public.to_geo_interface()


def test_envelope_matches_vertex_envelope():
    line, public = _pair([[179.5, 1.], [-179.5, 2.]])
    assert shape_envelope(line, pad=False) == _vertex_envelope(public.vertices)
    assert shape_envelope(line, pad=False)[0] == -math.inf


def test_equality_pairings():
    rows = _LAYOUT_ROWS['xy']
    a, a_public = _pair(rows)
    b, b_public = _pair(rows)
    other, other_public = _pair([*rows[:-1], [2., 2.]])

    for x, y in itertools.product((a, a_public), (b, b_public)):
        assert x == y
        assert hash(x) == hash(y)
    for x, y in itertools.product((a, a_public), (other, other_public)):
        assert x != y

    # Same values, different columns: a Coordinate with Z never equals one without
    flat = GeoLineString._from_array(np.array([[0., 0.], [1., 1.]]), 'xy')
    with_z = GeoLineString._from_array(np.array([[0., 0., 0.], [1., 1., 0.]]), 'xyz')
    with_m = GeoLineString._from_array(np.array([[0., 0., 0.], [1., 1., 0.]]), 'xym')
    assert flat != with_z and with_z != with_m

    # Different lengths
    assert a != GeoLineString._from_array(np.array(rows[:2]), 'xy')

    # Times count
    dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
    timed, timed_public = _pair(rows, dt=dt)
    assert timed != a and timed == timed_public and timed_public == timed
    assert hash(timed) == hash(timed_public)

    assert a != 'a line'


def test_from_array():
    dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
    line, public = _pair(_LAYOUT_ROWS['xy'], dt=dt, properties={'k': 1})
    assert line.dt == public.dt
    assert line.properties == public.properties
    assert GeoLineString._from_array(np.array([[0., 0.]]), 'xy')._properties == {}


@pytest.mark.parametrize('array, layout', [
    (np.array([[0, 0]]), 'xy'),
    (np.zeros((2, 3)), 'xy'),
    (np.zeros(2), 'xy'),
    (np.zeros((0, 2)), 'xy'),
    (np.array([[0., np.nan]]), 'xy'),
    (np.array([[0., 0., np.nan]]), 'xyz'),
])
def test_from_array_rejects(array, layout):
    with pytest.raises(ValueError):
        GeoLineString._from_array(array, layout)


def test_copy_shares_the_array():
    line, public = _pair(
        _LAYOUT_ROWS['xym'], 'xym',
        dt=datetime(2024, 1, 1, tzinfo=timezone.utc), properties={'k': [1]},
    )
    copied = line.copy()
    assert copied == line == public
    assert copied.__dict__['_coords'] is line.__dict__['_coords']
    assert 'vertices' not in copied.__dict__
    assert copied.dt is not line.dt
    assert copied._properties == line._properties
    assert copied._properties['k'] is not line._properties['k']


# --- pickles ----------------------------------------------------------------

@pytest.mark.parametrize('reads', [
    (), ('bounds',), ('vertices',), ('bounds', 'vertices'), ('vertices', 'bounds'),
    ('centroid', 'vertices', 'bounds'),
])
@pytest.mark.parametrize('layout', ['xy', 'xyz', 'xym', 'xyzm'])
def test_pickles_match_coordinate_lines(layout, reads):
    line, public = _pair(_LAYOUT_ROWS[layout], layout, properties={'k': 1})
    for name in reads:
        getattr(line, name)
        getattr(public, name)

    assert pickle.dumps(line) == pickle.dumps(public)
    assert list(line.__getstate__()) == list(public.__getstate__())
    assert '_coords' not in line.__getstate__()
    assert '_coords_layout' not in line.__getstate__()
    # Pickling does not keep the Coordinates it built
    assert ('vertices' in line.__dict__) == ('vertices' in reads)

    restored = pickle.loads(pickle.dumps(line))
    assert restored == public
    assert 'vertices' in restored.__dict__ and '_coords' not in restored.__dict__


def test_copy_module():
    line, public = _pair(_LAYOUT_ROWS['xy'])
    assert copy.deepcopy(line) == public
    assert copy.copy(line) == public


# Made on origin/main at 940156d, before vertex storage: [a, b, c, m] where
# a = GeoLineString([C(0, 0), C(1.5, 1), C(-179.25, 2)], dt=2024-01-01 UTC,
#                   properties={'k': 1}), with a.bounds read;
# b = GeoLineString([C(0, 0, 5), C(1, 1, 6)]);
# c = GeoLineString([C(0, 0, m=1), C(1, 1, m=2)]);
# m = MultiGeoLineString([GeoLineString([C(0, 0), C(1, 1)]), GeoLineString([C(2, 2), C(3, 3)])])
_MAIN_PICKLE = (
    'gASVkwMAAAAAAABdlCiMCGJ1aWx0aW5zlIwHZ2V0YXR0cpSTlIwYZ2Vvc3RydWN0dXJlcy5zdHJ1Y3R1cmVzlIwN',
    'R2VvTGluZVN0cmluZ5STlIwTX3JlYnVpbGRfZnJvbV9zdGF0ZZSGlFKUfZQojAJkdJSMEmdlb3N0cnVjdHVyZXMu',
    'dGltZZSMDFRpbWVJbnRlcnZhbJSTlCmBlCiKBwAgIRDXDQaKBwAgIRDXDQaMCGRhdGV0aW1llIwIdGltZXpvbmWU',
    'k5RoEIwJdGltZWRlbHRhlJOUSwBLAEsAh5RSlIWUUpRoGHSUYowLX3Byb3BlcnRpZXOUfZSMAWuUSwFzjAh2ZXJ0',
    'aWNlc5SMGWdlb3N0cnVjdHVyZXMuY29vcmRpbmF0ZXOUjApDb29yZGluYXRllJOUKYGUKEcAAAAAAAAAAEcAAAAA',
    'AAAAAE5OdJRiaCApgZQoRz/4AAAAAAAARz/wAAAAAAAATk50lGJoICmBlChHwGZoAAAAAABHQAAAAAAAAABOTnSU',
    'YoeUjAZib3VuZHOUKEfAZmgAAAAAAEcAAAAAAAAAAEc/+AAAAAAAAEdAAAAAAAAAAHSUdYWUUpRoA2gGaAeGlFKU',
    'fZQoaAtOaBp9lGgdaCApgZQoRwAAAAAAAAAARwAAAAAAAAAAR0AUAAAAAAAATnSUYmggKYGUKEc/8AAAAAAAAEc/',
    '8AAAAAAAAEdAGAAAAAAAAE50lGKGlHWFlFKUaANoBmgHhpRSlH2UKGgLTmgafZRoHWggKYGUKEcAAAAAAAAAAEcA',
    'AAAAAAAAAE5HP/AAAAAAAAB0lGJoICmBlChHP/AAAAAAAABHP/AAAAAAAABOR0AAAAAAAAAAdJRihpR1hZRSlGgD',
    'jB1nZW9zdHJ1Y3R1cmVzLm11bHRpc3RydWN0dXJlc5SMEk11bHRpR2VvTGluZVN0cmluZ5STlGgHhpRSlH2UKGgL',
    'TmgafZSMCWdlb3NoYXBlc5RoA2gGaAeGlFKUfZQoaAtOaBp9lGgdaCApgZQoRwAAAAAAAAAARwAAAAAAAAAATk50',
    'lGJoICmBlChHP/AAAAAAAABHP/AAAAAAAABOTnSUYoaUdYWUUpRoA2gGaAeGlFKUfZQoaAtOaBp9lGgdaCApgZQo',
    'R0AAAAAAAAAAR0AAAAAAAAAATk50lGJoICmBlChHQAgAAAAAAABHQAgAAAAAAABOTnSUYoaUdYWUUpSGlHWFlFKU',
    'ZS4=',
)


def _main_lines():
    """The lines of _MAIN_PICKLE, created from arrays in the same read state"""
    a = GeoLineString._from_array(
        np.array([[0., 0.], [1.5, 1.], [-179.25, 2.]]), 'xy',
        dt=datetime(2024, 1, 1, tzinfo=timezone.utc), properties={'k': 1},
    )
    _ = a.bounds
    b = GeoLineString._from_array(np.array([[0., 0., 5.], [1., 1., 6.]]), 'xyz')
    c = GeoLineString._from_array(np.array([[0., 0., 1.], [1., 1., 2.]]), 'xym')
    m = MultiGeoLineString([
        GeoLineString._from_array(np.array([[0., 0.], [1., 1.]]), 'xy'),
        GeoLineString._from_array(np.array([[2., 2.], [3., 3.]]), 'xy'),
    ])
    return [a, b, c, m]


def test_pickle_from_main():
    old = pickle.loads(base64.b64decode(''.join(_MAIN_PICKLE)))  # nosec - fixed test data
    new = _main_lines()
    assert old == new
    assert [hash(x) for x in old] == [hash(x) for x in new]
    # A pickle made now is the one main made
    assert pickle_opcodes(pickle.dumps(new)) == pickle_opcodes(base64.b64decode(''.join(_MAIN_PICKLE)))


# --- assignment -------------------------------------------------------------

def test_assigning_vertices_drops_the_array():
    line, _ = _pair(_LAYOUT_ROWS['xy'])
    replacement = (Coordinate(5., 5.), Coordinate(6., 6.))
    line.vertices = replacement
    assert '_coords' not in line.__dict__ and '_coords_layout' not in line.__dict__
    assert line.vertices is replacement
    assert line.bounds == (5., 5., 6., 6.)
    assert line == GeoLineString(replacement)
    assert hash(line) == hash(GeoLineString(replacement))


def test_assigning_other_attributes_keeps_the_array():
    line, public = _pair(_LAYOUT_ROWS['xy'])
    stored = line.__dict__['_coords']
    line.dt = TimeInterval(
        datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 2, tzinfo=timezone.utc)
    )
    assert line.__dict__['_coords'] is stored
    line._set_attrs(_properties={'k': 1})
    assert line.__dict__['_coords'] is stored
    assert line._properties == {'k': 1}
    assert _values(line.vertices) == _values(public.vertices)


def test_copy_with_vertices():
    line, _ = _pair(_LAYOUT_ROWS['xy'])
    replacement = [Coordinate(5., 5.), Coordinate(6., 6.)]
    new = line._copy_with(vertices=replacement)
    assert '_coords' not in new.__dict__
    assert new.vertices is replacement
    assert '_coords' in line.__dict__
    assert _values(line.vertices) == _values(_pair(_LAYOUT_ROWS['xy'])[1].vertices)


def test_set_attrs_vertices():
    line, _ = _pair(_LAYOUT_ROWS['xy'])
    line._set_attrs(vertices=(Coordinate(5., 5.),))
    assert '_coords' not in line.__dict__
    assert line.vertices == (Coordinate(5., 5.),)


# --- reading from shapely ---------------------------------------------------

def _geometries():
    return [
        shapely.LineString([(0, 0), (1, 1), (181, 2)]),
        shapely.LineString([(0, 0, 1), (1, 1, 2)]),
        shapely.MultiLineString([[(0, 0), (1, 1)], [(2, 2), (3, 3), (4, 4)]]),
        shapely.MultiLineString([[(0, 0, 1), (1, 1, 2)], [(2, 2, 3), (3, 3, 4)]]),
    ]


def _public(geometry):
    """The shape main creates from a geometry"""
    def line(part):
        return GeoLineString([
            Coordinate(*xyz) for xyz in shapely.get_coordinates(part, include_z=part.has_z).tolist()
        ])

    if geometry.geom_type == 'LineString':
        return line(geometry)
    return MultiGeoLineString([line(part) for part in geometry.geoms])


def test_shape_from_shapely_stores_arrays(no_coordinates):
    for geometry in _geometries():
        shape = shape_from_shapely(geometry)
        lines = shape.geoshapes if isinstance(shape, MultiGeoLineString) else [shape]
        assert all('_coords' in x.__dict__ for x in lines)
        shape.to_shapely()


def test_shape_from_shapely_matches_coordinate_shapes():
    for geometry in _geometries():
        shape = shape_from_shapely(geometry)
        public = _public(geometry)
        assert shape == public
        assert shape.to_shapely().equals_exact(public.to_shapely(), 0)


def test_shape_from_shapely_nan_z_falls_back():
    shape = shape_from_shapely(shapely.LineString([(0, 0, 1), (1, 1, np.nan)]))
    assert '_coords' not in shape.__dict__
    assert shape.vertices[0] == Coordinate(0, 0, 1)
    assert math.isnan(shape.vertices[1].z)


@pytest.mark.skipif(not _HAS_M, reason='M values need shapely 2.1')
def test_shape_from_shapely_m():
    shape = shape_from_shapely(shapely.from_wkt('LINESTRING ZM (0 0 5 1, 1 1 6 2)'))
    assert shape.__dict__['_coords_layout'] == 'xyzm'
    assert shape == GeoLineString([Coordinate(0, 0, 5, 1), Coordinate(1, 1, 6, 2)])


def test_collections_store_arrays(no_coordinates):
    geometries = _geometries()
    collection = FeatureCollection.from_shapely(geometries)
    shapes = list(collection)
    collection.to_shapely()
    FeatureCollection(shapes).to_shapely()
    _ = collection.bounds


def test_collections_match_coordinate_shapes():
    geometries = _geometries()
    expected = [_public(x) for x in geometries]
    assert list(FeatureCollection.from_shapely(geometries)) == expected

    gpd = pytest.importorskip('geopandas')
    frame = gpd.GeoDataFrame(geometry=geometries, crs='EPSG:4326')
    from_frame = list(FeatureCollection.from_geopandas(frame))
    assert from_frame == expected
    assert all('_coords' in x.__dict__ for x in from_frame[:2])

    geometry_type, coords, offsets = shapely.to_ragged_array(geometries[:1] * 3)
    ragged = list(FeatureCollection.from_ragged_array(geometry_type, coords, offsets))
    assert ragged == expected[:1] * 3
    assert all('_coords' in x.__dict__ for x in ragged)


# --- MultiGeoLineString -----------------------------------------------------

def _old_multi(shape):
    return shapely.geometry.MultiLineString([
        [x.to_position() for x in part.vertices] for part in shape.geoshapes
    ])


@pytest.mark.parametrize('geometry', _geometries()[2:])
def test_multi_to_shapely_reads_arrays(geometry):
    shape = shape_from_shapely(geometry)
    assert shape.to_shapely().equals_exact(_old_multi(_public(geometry)), 0)
    public = _public(geometry)
    assert public.to_shapely().equals_exact(_old_multi(public), 0)


def test_multi_to_shapely_mixed_widths_fall_back():
    shape = MultiGeoLineString([
        GeoLineString([Coordinate(0, 0), Coordinate(1, 1)]),
        GeoLineString([Coordinate(2, 2, 1), Coordinate(3, 3, 1)]),
    ])
    assert shape.to_shapely().equals_exact(_old_multi(shape), 0)


def test_module_exports():
    assert set(_vertex_storage.__all__) <= set(dir(_vertex_storage))

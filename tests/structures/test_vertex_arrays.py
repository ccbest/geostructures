"""
Polygons and lines hand their vertices to Shapely as numpy arrays
(PolygonBase._ring_arrays, GeoLineString._vertex_array). These tests hold the
arrays to the positions of linear_rings() and vertices, and the geometries
built from them to the ones built the old way, from lists of positions.
"""
import base64
import pickle

import numpy as np
import pytest
import shapely

from geostructures import (
    Coordinate, GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPolygon, GeoRing,
    MultiGeoLineString, MultiGeoPolygon,
)
from geostructures._shapely_io import shapes_to_shapely
from geostructures.geodesic import set_geodesic_algorithm
from geostructures.structures import _position_array, _read_only_rings
from tests.structures.test_outlines import _CENTERS, _KS, _RADII


def _positions(coords):
    return [coord.to_position() for coord in coords]


def _old_polygon(shape):
    """A polygon's geometry as PolygonBase._to_shapely built it before arrays"""
    rings = shape.linear_rings()
    return shapely.geometry.Polygon(
        _positions(rings[0]), holes=[_positions(ring) for ring in rings[1:]]
    )


def _assert_rings_match(arrays, rings):
    assert len(arrays) == len(rings)
    for array, ring in zip(arrays, rings):
        assert array.dtype == np.float64
        assert array.tolist() == _positions(ring)


def _polygons():
    hole = GeoBox(Coordinate(-0.5, 0.5), Coordinate(0.5, -0.5))
    center = Coordinate(-75.3, 38.2)
    return [
        GeoPolygon([Coordinate(0., 0.), Coordinate(1., 0.), Coordinate(1., 1.), Coordinate(0., 0.)]),
        GeoPolygon(
            [Coordinate(-2., -2.), Coordinate(2., -2.), Coordinate(2., 2.), Coordinate(-2., -2.)],
            holes=[hole],
        ),
        GeoPolygon([
            Coordinate(0., 0., 5.), Coordinate(1., 0., 5.), Coordinate(1., 1., 6.),
            Coordinate(0., 0., 5.)
        ]),
        GeoBox(Coordinate(0., 1.), Coordinate(1., 0.)),
        GeoBox(Coordinate(0., 1., 3.), Coordinate(1., 0., 3.)),
        GeoBox(Coordinate(-2., 2.), Coordinate(2., -2.), holes=[hole]),
        GeoCircle(center, 5_000),
        GeoCircle(Coordinate(-75.3, 38.2, 10.), 5_000),
        GeoCircle(center, 5_000, holes=[GeoCircle(center, 100)]),
        GeoEllipse(center, 9_000, 4_000, 37),
        GeoEllipse(center, 9_000, 4_000, 37, holes=[GeoCircle(center, 100)]),
        GeoRing(center, 2_000, 5_000),
        GeoRing(center, 2_000, 5_000, angle_min=20, angle_max=95),
        GeoRing(center, 2_000, 5_000, holes=[GeoCircle(center, 100)]),
        GeoRing(center, 200, 5_000, angle_min=20, angle_max=95, holes=[GeoCircle(center, 100)]),
    ]


@pytest.fixture
def no_coordinates(monkeypatch):
    """Fails the test if a Coordinate is created while it runs"""
    def _fail(*_, **__):
        raise AssertionError('a Coordinate was created')

    monkeypatch.setattr(Coordinate, '__init__', _fail)


def test_position_array():
    array = _position_array([Coordinate(1., 2.), Coordinate(3., 4.)])
    assert array.tolist() == [[1., 2.], [3., 4.]]
    assert _position_array([Coordinate(1., 2., 5.)]).tolist() == [[1., 2., 5.]]
    # M values are never included, as in to_position
    assert _position_array([Coordinate(1., 2., m=7.)]).tolist() == [[1., 2.]]

    assert _position_array([Coordinate(1., 2.), Coordinate(3., 4., 5.)]) is None
    assert _position_array([]) is None


def test_read_only_rings():
    two_d, three_d = np.zeros((4, 2)), np.zeros((4, 3))
    assert _read_only_rings([]) is None
    assert _read_only_rings([None, two_d]) is None
    assert _read_only_rings([two_d, None]) is None
    assert _read_only_rings([two_d, three_d]) is None

    rings = _read_only_rings([np.zeros((4, 2)), np.zeros((5, 2))])
    assert len(rings) == 2
    assert not any(ring.flags.writeable for ring in rings)


# Indexes, not shapes: a shape keeps the geometry from its first to_shapely(),
# whichever algorithm is active later, so each test builds its own
_POLYGON_IDS = [repr(x) for x in _polygons()]


@pytest.mark.parametrize('index', range(len(_POLYGON_IDS)), ids=_POLYGON_IDS)
def test_ring_arrays_match_linear_rings(geodesic_algorithm, index):
    shape = _polygons()[index]
    arrays = shape._ring_arrays()
    _assert_rings_match(arrays, shape.linear_rings())
    for array in arrays:
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[0, 0] = 1.

    # Cached, and handed back as the same arrays
    assert shape._ring_arrays() is arrays


@pytest.mark.parametrize('center', _CENTERS)
def test_curved_ring_arrays_match_outlines(geodesic_algorithm, center):
    for radius in _RADII:
        for k in _KS:
            shapes = [
                GeoCircle(center, radius),
                GeoEllipse(center, radius * 2, radius, 37),
                GeoRing(center, radius / 2, radius),
                GeoRing(center, radius / 2, radius, angle_min=20, angle_max=95),
                GeoRing(center, radius / 2, radius, angle_min=300, angle_max=360),
            ]
            for shape in shapes:
                arrays = shape._ring_arrays(k=k)
                assert arrays[0].tolist() == _positions(shape.bounding_coords(k=k))
                _assert_rings_match(arrays, shape.linear_rings(k=k))


@pytest.mark.parametrize('center', _CENTERS)
def test_curved_ring_arrays_create_no_coordinates(center, no_coordinates):
    for radius in _RADII:
        shapes = [
            GeoCircle(center, radius),
            GeoEllipse(center, radius * 2, radius, 37),
            GeoRing(center, radius / 2, radius),
            GeoRing(center, radius / 2, radius, angle_min=20, angle_max=95),
        ]
        for shape in shapes:
            assert shape._ring_arrays() is not None
            assert shape._ring_arrays(k=8) is not None


def test_ring_arrays_with_k_are_not_cached():
    circle = GeoCircle(Coordinate(-75.3, 38.2), 5_000)
    arrays = circle._ring_arrays(k=8)
    _assert_rings_match(arrays, circle.linear_rings(k=8))
    assert len(arrays[0]) == 9
    assert '_vertex_arrays' not in circle.__dict__

    default = circle._ring_arrays()
    assert circle._ring_arrays(k=100) is not default
    assert circle._ring_arrays() is default


def test_ring_arrays_mixed_dimensions_fall_back():
    # Some coordinates with Z and some without, within one ring
    mixed = GeoPolygon([
        Coordinate(0., 0., 1.), Coordinate(1., 0.), Coordinate(1., 1., 1.), Coordinate(0., 0., 1.)
    ])
    assert mixed._ring_arrays() is None
    with pytest.raises(ValueError):
        mixed.to_shapely()

    # A 2D shell with a 3D hole
    hole = GeoPolygon([
        Coordinate(1., .5, 3.), Coordinate(1.5, .5, 3.), Coordinate(1.5, 1., 3.),
        Coordinate(1., .5, 3.)
    ])
    shell = [Coordinate(0., 0.), Coordinate(2., 0.), Coordinate(2., 2.), Coordinate(0., 0.)]
    for shape in (GeoPolygon(shell, holes=[hole]), GeoCircle(Coordinate(1., 1.), 500_000, holes=[hole])):
        assert shape._ring_arrays() is None
        assert shape.to_shapely().equals_exact(_old_polygon(shape), 0)


@pytest.mark.parametrize('index', range(len(_POLYGON_IDS)), ids=_POLYGON_IDS)
def test_polygon_to_shapely_matches_lists(geodesic_algorithm, index):
    shape = _polygons()[index]
    assert shape.to_shapely().equals_exact(_old_polygon(shape), 0)


def test_subclass_outline_is_its_own():
    class _SquareCircle(GeoCircle):
        def bounding_coords(self, **kwargs):
            lon, lat = self.center.longitude, self.center.latitude
            return [
                Coordinate(lon - 1, lat - 1), Coordinate(lon + 1, lat - 1),
                Coordinate(lon + 1, lat + 1), Coordinate(lon - 1, lat - 1),
            ]

    class _SquareEllipse(GeoEllipse):
        bounding_coords = _SquareCircle.bounding_coords

    class _SquareRing(GeoRing):
        def linear_rings(self, **kwargs):
            return [_SquareCircle.bounding_coords(self)]

    center = Coordinate(10., 20.)
    shapes = [
        _SquareCircle(center, 5_000),
        _SquareEllipse(center, 9_000, 4_000, 37),
        _SquareRing(center, 2_000, 5_000),
    ]
    expected = shapely.geometry.Polygon([(9., 19.), (11., 19.), (11., 21.), (9., 19.)])
    for shape in shapes:
        _assert_rings_match(shape._ring_arrays(), shape.linear_rings())
        assert shape.to_shapely().equals_exact(expected, 0)
        shape._clear_caches()
        assert shapes_to_shapely([shape])[0].equals_exact(expected, 0)


def test_subclass_to_shapely_is_its_own():
    class _PointCircle(GeoCircle):
        def _to_shapely(self):
            return shapely.Point(0., 0.)

    class _PointLine(GeoLineString):
        def _to_shapely(self):
            return shapely.Point(0., 0.)

    shapes = [
        _PointCircle(Coordinate(10., 20.), 5_000),
        _PointLine([Coordinate(0., 0.), Coordinate(1., 1.)]),
    ]
    for shape in shapes:
        assert shape.to_shapely() == shapely.Point(0., 0.)
        shape._clear_caches()
        assert shapes_to_shapely([shape])[0] == shapely.Point(0., 0.)


def test_vertex_array():
    line = GeoLineString([Coordinate(0., 0.), Coordinate(1., 1., m=3.), Coordinate(2., 0.)])
    array = line._vertex_array()
    assert array.tolist() == _positions(line.vertices)
    assert not array.flags.writeable
    assert line._vertex_array() is array
    assert line.to_shapely().equals_exact(shapely.LineString(_positions(line.vertices)), 0)

    line_z = GeoLineString([Coordinate(0., 0., 1.), Coordinate(1., 1., 2.)])
    assert line_z._vertex_array().tolist() == [[0., 0., 1.], [1., 1., 2.]]
    assert line_z.to_shapely().equals_exact(shapely.LineString(_positions(line_z.vertices)), 0)


def test_vertex_array_falls_back():
    mixed = GeoLineString([Coordinate(0., 0.), Coordinate(1., 1., 2.)])
    assert mixed._vertex_array() is None
    with pytest.raises(ValueError):
        mixed.to_shapely()

    empty = GeoLineString([])
    assert empty._vertex_array() is None
    assert empty.to_shapely().is_empty


def test_vertex_arrays_redrawn_after_algorithm_change():
    circle = GeoCircle(Coordinate(-75.3, 38.2), 500_000)
    line = GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.)])
    circle.to_shapely()
    haversine = circle._ring_arrays()
    line_array = line._vertex_array()

    try:
        set_geodesic_algorithm('vincenty')
        vincenty = circle._ring_arrays()
        assert vincenty is not haversine
        assert vincenty[0].tolist() != haversine[0].tolist()
        _assert_rings_match(vincenty, circle.linear_rings())
        assert line._vertex_array().tolist() == line_array.tolist()
    finally:
        set_geodesic_algorithm('haversine')

    redrawn = circle._ring_arrays()
    assert redrawn is not vincenty
    assert redrawn[0].tolist() == haversine[0].tolist()


def test_vertex_arrays_left_out_of_pickles():
    circle = GeoCircle(Coordinate(10., 20.), 5_000)
    line = GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.)])
    circle.to_shapely()
    line.to_shapely()
    assert '_vertex_arrays' in circle.__dict__ and '_vertex_arrays' in line.__dict__

    for shape in (circle, line):
        assert '_vertex_arrays' not in shape.__getstate__()
        restored = pickle.loads(pickle.dumps(shape))
        assert '_vertex_arrays' not in restored.__dict__
        assert restored == shape
        assert restored.to_shapely().equals_exact(shape.to_shapely(), 0)


# Made on origin/main at ad961b5, before vertex arrays: a GeoCircle with a hole,
# a 3D GeoPolygon and a GeoLineString, each converted to shapely before pickling
_MAIN_PICKLE = (
    'gASViQIAAAAAAABdlCiMCGJ1aWx0aW5zlIwHZ2V0YXR0cpSTlIwYZ2Vvc3RydWN0dXJlcy5zdHJ1Y3R1cmVzlIwJ'
    'R2VvQ2lyY2xllJOUjBNfcmVidWlsZF9mcm9tX3N0YXRllIaUUpR9lCiMAmR0lE6MC19wcm9wZXJ0aWVzlH2UjAVo'
    'b2xlc5RoA2gGaAeGlFKUfZQoaAtOaAx9lGgOKYwGY2VudGVylIwZZ2Vvc3RydWN0dXJlcy5jb29yZGluYXRlc5SM'
    'CkNvb3JkaW5hdGWUk5QpgZQoR0AkAAAAAAAAR0A0AAAAAAAATk50lGKMBnJhZGl1c5RHQFkAAAAAAAB1hZRSlIWU'
    'aBNoFimBlChHQCQAAAAAAABHQDQAAAAAAABOTnSUYmgZR0CziAAAAAAAdYWUUpRoA2gEjApHZW9Qb2x5Z29ulJOU'
    'aAeGlFKUfZQoaAtOaAx9lGgOKYwHb3V0bGluZZQoaBYpgZQoRwAAAAAAAAAARwAAAAAAAAAARz/wAAAAAAAATnSU'
    'YmgWKYGUKEc/8AAAAAAAAEcAAAAAAAAAAEc/8AAAAAAAAE50lGJoFimBlChHP/AAAAAAAABHP/AAAAAAAABHQAAA'
    'AAAAAABOdJRiaBYpgZQoRwAAAAAAAAAARwAAAAAAAAAARz/wAAAAAAAATnSUYnSUdYWUUpRoA2gEjA1HZW9MaW5l'
    'U3RyaW5nlJOUaAeGlFKUfZQoaAtOaAx9lIwIdmVydGljZXOUaBYpgZQoRwAAAAAAAAAARwAAAAAAAAAATk50lGJo'
    'FimBlChHP/AAAAAAAABHP/AAAAAAAABOTnSUYmgWKYGUKEdAAAAAAAAAAEcAAAAAAAAAAE5OdJRih5R1hZRSlGUu'
)


def test_pickle_from_main_loads_and_converts():
    circle, polygon, line = pickle.loads(base64.b64decode(_MAIN_PICKLE))  # nosec - fixed test data
    assert circle == GeoCircle(
        Coordinate(10., 20.), 5_000, holes=[GeoCircle(Coordinate(10., 20.), 100.)]
    )
    assert circle.to_shapely().equals_exact(_old_polygon(circle), 0)
    assert polygon.to_shapely().equals_exact(_old_polygon(polygon), 0)
    assert polygon.to_shapely().has_z
    assert line.to_shapely().equals_exact(shapely.LineString(_positions(line.vertices)), 0)

    # And a pickle made now loads the same way
    restored = pickle.loads(pickle.dumps([circle, polygon, line]))
    assert restored == [circle, polygon, line]


def test_clear_caches_discards_vertex_arrays():
    circle = GeoCircle(Coordinate(10., 20.), 5_000)
    circle._ring_arrays()
    circle._clear_caches()
    assert '_vertex_arrays' not in circle.__dict__


def test_attribute_assignment_discards_vertex_arrays():
    circle = GeoCircle(Coordinate(10., 20.), 5_000)
    line = GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.)])
    before = circle._ring_arrays()
    line._vertex_array()

    circle.radius = 6_000.
    line.vertices = (Coordinate(0., 0.), Coordinate(2., 2.))
    assert '_vertex_arrays' not in circle.__dict__
    assert '_vertex_arrays' not in line.__dict__

    after = circle._ring_arrays()
    assert after[0].tolist() != before[0].tolist()
    _assert_rings_match(after, circle.linear_rings())
    assert line._vertex_array().tolist() == [[0., 0.], [2., 2.]]


def test_bulk_matches_lists(geodesic_algorithm):
    shapes = _polygons()
    bulk = shapes_to_shapely(shapes)
    for shape, geometry in zip(shapes, bulk):
        assert geometry.equals_exact(_old_polygon(shape), 0)


def test_bulk_multi_shapes():
    center = Coordinate(-75.3, 38.2)
    line = GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.), Coordinate(2., 0.)])
    line_z = GeoLineString([Coordinate(0., 0., 1.), Coordinate(1., 1., 1.)])
    shapes = [
        MultiGeoPolygon(_polygons()[:2] + [GeoCircle(center, 5_000, holes=[GeoCircle(center, 100)])]),
        MultiGeoLineString([line, GeoLineString([Coordinate(5., 5.), Coordinate(6., 6.)])]),
        # Parts of different dimensions are left to the shape's own conversion
        MultiGeoPolygon(_polygons()[:3]),
        MultiGeoLineString([line, line_z]),
    ]
    expected = [shape._to_shapely() for shape in shapes]
    for geometry, other in zip(shapes_to_shapely(shapes), expected):
        assert geometry.equals_exact(other, 0)


def test_bulk_unclosed_ring_falls_back():
    polygon = GeoPolygon([Coordinate(0., 0.), Coordinate(1., 0.), Coordinate(1., 1.), Coordinate(0., 0.)])
    # Only reachable by bypassing the constructor, which closes rings
    object.__setattr__(
        polygon, 'outline',
        (Coordinate(0., 0.), Coordinate(1., 0.), Coordinate(1., 1.), Coordinate(0., 1.))
    )
    expected = _old_polygon(polygon)
    assert shapes_to_shapely([polygon])[0].equals_exact(expected, 0)
    assert polygon.to_shapely().equals_exact(expected, 0)

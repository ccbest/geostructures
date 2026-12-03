"""
Curved-shape outlines are drawn by structures._outline_points, which places
every point in one numpy call under Haversine and falls back to one
destination_point call per point under Vincenty and Karney. These tests hold
it to the per-point result in the places where the two are most likely to
part: near the poles, across the antimeridian, with k overridden, for wedges
and with holes.
"""
import math

import pytest

from geostructures import (
    Coordinate, FeatureCollection, GeoCircle, GeoEllipse, GeoRing,
)
from geostructures.geodesic import destination_point
from geostructures.structures import _outline_points

# numpy and math may disagree in the last bit of a float on some CPUs
_TOLERANCE = 1e-12

_CENTERS = [
    pytest.param(Coordinate(-75.3, 38.2), id='mid-latitude'),
    pytest.param(Coordinate(10., 0.), id='equator'),
    pytest.param(Coordinate(30., 89.9), id='near-north-pole'),
    pytest.param(Coordinate(-120., -89.5), id='near-south-pole'),
    pytest.param(Coordinate(179.99, 10.), id='antimeridian-east'),
    pytest.param(Coordinate(-179.995, -45.), id='antimeridian-west'),
]
_RADII = (50., 5_000., 500_000.)
_KS = (None, 8, 100)


def _assert_same_outline(actual, expected, exact):
    """
    Two outlines hold the same points: exactly, or within _TOLERANCE degrees
    with longitudes compared around the antimeridian.
    """
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert -180 <= a.longitude < 180 and -90 <= a.latitude <= 90
        if exact:
            assert (a.longitude, a.latitude) == (b.longitude, b.latitude)
            continue
        lon_diff = abs(a.longitude - b.longitude)
        assert min(lon_diff, 360 - lon_diff) <= _TOLERANCE
        assert abs(a.latitude - b.latitude) <= _TOLERANCE


def _circle_per_point(circle, k=None):
    k = k or 36
    coords = [
        destination_point(circle.center, math.degrees(math.pi * 2 / k * i), circle.radius)
        for i in range(k, 0, -1)
    ]
    return [*coords, coords[0]]


def _ellipse_per_point(ellipse, k=None):
    k = k or math.ceil(36 * ellipse.semi_major / ellipse.semi_minor)
    rotation = math.radians(ellipse.rotation)
    coords = []
    for i in range(k, 0, -1):
        angle = (math.pi * 2 / k) * i
        coords.append(destination_point(
            ellipse.center, math.degrees(angle + rotation), ellipse._radius_at_angle(angle)
        ))
    return [*coords, coords[0]]


def _ring_per_point(ring, k=None):
    k = k or max(math.ceil((ring.angle_max - ring.angle_min) / 10), 10)
    outer, inner = [], []
    for i in range(k, -1, -1):
        angle = math.degrees(
            math.pi * (ring.angle_min + (ring.angle_max - ring.angle_min) / k * i) / 180
        )
        outer.append(destination_point(ring.center, angle, ring.outer_radius))
        inner.append(destination_point(ring.center, angle, ring.inner_radius))
    return outer, inner


@pytest.mark.parametrize('center', _CENTERS)
def test_outline_points_match_destination_point(geodesic_algorithm, center):
    bearings = [0., 45., 90., 135.5, 180., 270., 359.9, 360., 400., -30.]
    for distance in _RADII:
        distances = [distance * (1 + i / 10) for i in range(len(bearings))]
        _assert_same_outline(
            _outline_points(center, bearings, distances),
            [destination_point(center, b, d) for b, d in zip(bearings, distances)],
            exact=geodesic_algorithm != 'haversine',
        )

    assert _outline_points(center, [], []) == []


@pytest.mark.parametrize('center', _CENTERS)
def test_geocircle_outline_matches_per_point(geodesic_algorithm, center):
    for radius in _RADII:
        for k in _KS:
            circle = GeoCircle(center, radius)
            outline = circle.bounding_coords(k=k)
            _assert_same_outline(
                outline, _circle_per_point(circle, k), exact=geodesic_algorithm != 'haversine'
            )
            assert len(outline) == (k or 36) + 1
            # Closed with the first coordinate itself, not a recomputed one
            assert outline[-1] is outline[0]


@pytest.mark.parametrize('center', _CENTERS)
def test_geoellipse_outline_matches_per_point(geodesic_algorithm, center):
    for radius in _RADII:
        for k in _KS:
            ellipse = GeoEllipse(center, radius * 2, radius, 37)
            outline = ellipse.bounding_coords(k=k)
            _assert_same_outline(
                outline, _ellipse_per_point(ellipse, k), exact=geodesic_algorithm != 'haversine'
            )
            assert len(outline) == (k or 72) + 1
            assert outline[-1] is outline[0]


@pytest.mark.parametrize('center', _CENTERS)
@pytest.mark.parametrize('angle_min, angle_max', [(0, 360), (20, 95), (300, 360)])
def test_georing_outline_matches_per_point(geodesic_algorithm, center, angle_min, angle_max):
    exact = geodesic_algorithm != 'haversine'
    for radius in _RADII:
        for k in _KS:
            ring = GeoRing(center, radius / 2, radius, angle_min=angle_min, angle_max=angle_max)
            outer, inner = ring._draw_bounds(k=k)
            expected_outer, expected_inner = _ring_per_point(ring, k)
            # Both radii come from one call; each must get its own points
            _assert_same_outline(outer, expected_outer, exact)
            _assert_same_outline(inner, expected_inner, exact)

            outline = ring.bounding_coords(k=k)
            assert outline[-1] == outline[0]


def test_curved_outline_with_holes(geodesic_algorithm):
    center = Coordinate(-75.3, 38.2)
    hole = GeoCircle(center, 100)
    exact = geodesic_algorithm != 'haversine'

    circle = GeoCircle(center, 5_000, holes=[hole])
    _assert_same_outline(circle.bounding_coords(), _circle_per_point(circle), exact)

    ellipse = GeoEllipse(center, 9_000, 4_000, 37, holes=[hole])
    _assert_same_outline(ellipse.bounding_coords(), _ellipse_per_point(ellipse), exact)

    ring = GeoRing(center, 2_000, 5_000, angle_min=20, angle_max=95, holes=[hole])
    outer, inner = ring._draw_bounds()
    expected_outer, expected_inner = _ring_per_point(ring)
    _assert_same_outline(outer, expected_outer, exact)
    _assert_same_outline(inner, expected_inner, exact)

    for shape in (circle, ellipse, ring):
        rings = shape.linear_rings()
        assert len(rings) == 2
        _assert_same_outline(rings[1], _circle_per_point(hole)[::-1], exact)


def test_curved_shapes_convert_the_same_alone_and_in_bulk(geodesic_algorithm):
    """A shape's cached geometry must not depend on which conversion ran first"""
    pytest.importorskip('shapely')

    def _shapes():
        out = []
        for center in (Coordinate(-75.3, 38.2), Coordinate(179.99, 10.), Coordinate(30., 80.)):
            out += [
                GeoCircle(center, 5_000),
                GeoEllipse(center, 9_000, 4_000, 37),
                GeoRing(center, 2_000, 5_000, angle_min=20, angle_max=95),
                GeoRing(center, 2_000, 5_000),
            ]
        return out

    alone_first, bulk_first = _shapes(), _shapes()
    alone = [x.to_shapely() for x in alone_first]
    bulk = FeatureCollection(bulk_first).to_shapely()

    for a, b in zip(alone, bulk):
        assert a.equals_exact(b, 0)
    for a, b in zip(FeatureCollection(alone_first).to_shapely(), alone):
        assert a.equals_exact(b, 0)
    for a, b in zip([x.to_shapely() for x in bulk_first], bulk):
        assert a.equals_exact(b, 0)

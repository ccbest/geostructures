
from datetime import datetime

import pytest

from geostructures import (
    Coordinate, GeoCircle, GeoLineString, GeoPoint, GeoPolygon,
    MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon,
)
from geostructures.time import TimeInterval

from tests.functions import assert_contains_coordinates_agrees


def test_multishapebase_contains():
    mls = MultiGeoLineString(
        [
            GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5), Coordinate(1., 0.)]),
            GeoLineString([Coordinate(1., 1.), Coordinate(0.5, 0.5), Coordinate(0., 0.)]),
        ],
        dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2))
    )
    assert Coordinate(0.5, 0.5) in mls
    assert GeoPoint(Coordinate(0.5, 0.5)) in mls
    assert GeoPoint(Coordinate(0.5, 0.5), dt=datetime(2020, 1, 1, 1))


def test_multishapebase_hash():
    mls_1 = MultiGeoLineString(
        [
            GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5), Coordinate(1., 0.)]),
            GeoLineString([Coordinate(1., 1.), Coordinate(0.5, 0.5), Coordinate(0., 0.)]),
        ],
        dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2))
    )
    mls_2 = MultiGeoLineString(
        [
            GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5), Coordinate(1., 0.)]),
            GeoLineString([Coordinate(1., 1.), Coordinate(0.5, 0.5), Coordinate(0., 0.)]),
        ],
        dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2))
    )
    assert hash(mls_1) == hash(mls_2)

    mls_2 = MultiGeoLineString(
        [
            GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5), Coordinate(1., 0.)]),
            GeoLineString([Coordinate(1., 1.), Coordinate(0.5, 0.5), Coordinate(0., 0.)]),
        ],
        dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 3))
    )
    assert hash(mls_1) != hash(mls_2)


def test_multishapebase_bounds():
    mls = MultiGeoLineString(
        [
            GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5), Coordinate(1., 0.)]),
            GeoLineString([Coordinate(2., 1.), Coordinate(0.5, 0.5), Coordinate(0., 0.)]),
        ],
    )
    assert mls.bounds == (0., 0., 2., 1.)


def test_multishapebase_contains_coordinate():
    mls = MultiGeoLineString(
        [
            GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5), Coordinate(1., 0.)]),
            GeoLineString([Coordinate(1., 1.), Coordinate(0.5, 0.5), Coordinate(0., 0.)]),
        ],
    )
    assert mls.contains_coordinate(Coordinate(0.5, 0.5))
    assert not mls.contains_coordinate(Coordinate(2.0, 2.0))


def _box_polygon(min_lon, min_lat, max_lon, max_lat):
    return GeoPolygon([
        Coordinate(min_lon, min_lat), Coordinate(max_lon, min_lat), Coordinate(max_lon, max_lat),
        Coordinate(min_lon, max_lat), Coordinate(min_lon, min_lat),
    ])


def test_multishapebase_contains_coordinates(geodesic_algorithm):
    # Overlapping parts, one with a hole, and a part with no array kernel
    overlapping = MultiGeoPolygon([
        _box_polygon(0., 0., 2., 2.),
        _box_polygon(1., 1., 3., 3.),
        GeoCircle(Coordinate(1., 1.), 80_000, holes=[_box_polygon(0.9, 0.9, 1.1, 1.1)]),
    ])
    assert_contains_coordinates_agrees(overlapping, 1.5, 1.5)

    # A pair is contained if any part contains it
    assert overlapping.contains_coordinates(
        [0.5, 1.5, 2.5, 3.5, float('nan')], [0.5, 1.5, 2.5, 3.5, 0.]
    ).tolist() == [True, True, True, False, False]

    # Once every pair is found, later parts are not consulted
    assert overlapping.contains_coordinates([1.5], [1.5]).tolist() == [True]

    lines = MultiGeoLineString([
        GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.)]),
        GeoLineString([Coordinate(0., 1.), Coordinate(1., 0.)]),
    ])
    assert_contains_coordinates_agrees(lines, 0.5, 0.5)

    with pytest.raises(ValueError, match='same length'):
        overlapping.contains_coordinates([0.], [0., 1.])


class _EastOnly(MultiGeoPolygon):
    """Overrides contains_coordinate, which contains_coordinates must follow"""

    def contains_coordinate(self, coord: Coordinate) -> bool:
        return coord.longitude > 1.5 and super().contains_coordinate(coord)


def test_multishapebase_contains_coordinates_follows_override():
    shape = _EastOnly([_box_polygon(0., 0., 2., 2.), _box_polygon(1., 1., 3., 3.)])
    lons, lats = [0.5, 1.75, 2.5, float('nan')], [0.5, 1.75, 2.5, 0.]
    assert shape.contains_coordinates(lons, lats).tolist() == [False, True, True, False]


def test_multishapebase_contains_shape():
    mls = MultiGeoLineString(
        [
            GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5), Coordinate(1., 0.)]),
            GeoLineString([Coordinate(1., 1.), Coordinate(0.5, 0.5), Coordinate(0., 0.)]),
        ],
    )
    assert mls.contains_shape(
        MultiGeoLineString(
            [
                GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5)]),
                GeoLineString([Coordinate(1., 1.), Coordinate(0.5, 0.5)]),
            ],
        )
    )
    assert mls.contains_shape(
        MultiGeoPoint([GeoPoint(Coordinate(0., 1.)), GeoPoint(Coordinate(1., 1.))])
    )

    assert not mls.contains_shape(GeoCircle(Coordinate(0., 0.), 500))
    assert not mls.contains_shape(GeoPoint(Coordinate(2., 2.)))


def test_multishapebase_copy():
    mls_1 = MultiGeoLineString(
        [
            GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5), Coordinate(1., 0.)]),
            GeoLineString([Coordinate(1., 1.), Coordinate(0.5, 0.5), Coordinate(0., 0.)]),
        ],
    )
    mls_2 = mls_1.copy()
    assert mls_1 == mls_2
    assert mls_2 is not mls_1
    assert all(x is not y for x, y in zip(mls_1.geoshapes, mls_2.geoshapes))


def test_multishapebase_intersects_shape():
    mls = MultiGeoLineString(
        [
            GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5), Coordinate(1., 0.)]),
            GeoLineString([Coordinate(1., 1.), Coordinate(0.5, 0.5), Coordinate(0., 0.)]),
        ],
    )
    assert mls.intersects_shape(
        MultiGeoLineString(
            [
                GeoLineString([Coordinate(0., 0.5), Coordinate(1.0, 0.5)]),
            ],
        )
    )

    assert mls.intersects_shape(GeoLineString([Coordinate(0., 0.5), Coordinate(1.0, 0.5)]))


def test_multishapebase_split():
    mps = MultiGeoPoint(
        [
            GeoPoint(Coordinate(0., 0.)),
            GeoPoint(Coordinate(1., 1.)),
        ],
        dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2)),
        properties={
            'test': 'prop'
        }
    )
    actual = mps.split()
    assert actual == [
        GeoPoint(
            Coordinate(0., 0.),
            dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2)),
            properties={
                'test': 'prop'
            }
        ),
        GeoPoint(
            Coordinate(1., 1.),
            dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2)),
            properties={
                'test': 'prop'
            }
        ),
    ]
    actual[0].set_property('test', 'diff', inplace=True)
    assert actual[0].properties['test'] != mps.properties['test']


def test_multishapebase_eq_non_multishape():
    mp = MultiGeoPoint([GeoPoint(Coordinate(0., 0.))])
    assert mp != 'not a multishape'


def test_multishapebase_contains_shape_negative():
    mls = MultiGeoLineString(
        [
            GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5), Coordinate(1., 0.)]),
        ],
    )
    # Multishape argument where not every subshape is contained
    assert not mls.contains_shape(
        MultiGeoPoint([GeoPoint(Coordinate(0., 1.)), GeoPoint(Coordinate(5., 5.))])
    )


def test_multishapebase_intersects_shape_negative():
    mls = MultiGeoLineString(
        [
            GeoLineString([Coordinate(0., 1.), Coordinate(0.5, 0.5), Coordinate(1., 0.)]),
        ],
    )
    assert not mls.intersects_shape(
        MultiGeoLineString([GeoLineString([Coordinate(5., 5.), Coordinate(6., 6.)])])
    )
    assert not mls.intersects_shape(GeoLineString([Coordinate(5., 5.), Coordinate(6., 6.)]))

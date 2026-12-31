
import math
import random

import pytest

from geostructures import Coordinate
from geostructures._const import COORDINATE_TOLERANCE
from geostructures.utils.functions import round_half_up


def test_coordinate_init():
    c = Coordinate(0., 1.)
    assert c.longitude == 0.
    assert c.latitude == 1.

    c = Coordinate('0.0', '1.0')
    assert c.longitude == 0.
    assert c.latitude == 1.

    # Test longitude adjustment
    assert Coordinate(181., 0) == Coordinate(-179., 0)
    assert Coordinate(361., 0) == Coordinate(1., 0.)
    assert Coordinate(-181, 0) == Coordinate(179, 0)
    assert Coordinate(-361, 0) == Coordinate(-1, 0)

    # Test latitude adjustment
    assert Coordinate(1, 91) == Coordinate(-179, 89)
    assert Coordinate(1, 271) == Coordinate(1, -89)
    assert Coordinate(1, -91) == Coordinate(-179, -89)
    assert Coordinate(1, -271) == Coordinate(1, 89)

    # Test unbounded coordinates don't auto-adjust
    assert Coordinate(360, 180, _bounded=False).to_float() == (360, 180)


def _stepped(longitude, latitude):
    """The bounds as Coordinate stepped to them before huge values were reduced first"""
    while not -90 <= latitude <= 90:
        latitude = 90 - (latitude - 90) if latitude > 90 else -90 - (latitude + 90)
        longitude = longitude + 180 if longitude < 0 else longitude - 180
    while not -180 <= longitude <= 180:
        longitude = longitude - 360 if longitude > 180 else longitude + 360
    return -180. if longitude == 180 else longitude, latitude


@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf'), 'nan', 'inf'])
def test_coordinate_init_refuses_nan_and_infinity(value):
    # These stepped for ever before
    for args in ((value, 0.), (0., value), (value, value)):
        with pytest.raises(ValueError, match='Longitude and latitude must be finite numbers'):
            Coordinate(*args)

    # Unbounded coordinates are kept as given
    assert str(Coordinate(value, value, _bounded=False).longitude) in ('nan', 'inf', '-inf')


def test_coordinate_init_bounds_huge_values():
    # Too large to step by 360 (1e20 - 360 == 1e20), so they stepped for ever before
    assert Coordinate(1e20, 0.).to_float() == _stepped(math.fmod(1e20, 360.), 0.) == (-80., 0.)
    assert Coordinate(10., -1e300).to_float() == _stepped(10., math.fmod(-1e300, 360.))
    assert Coordinate(-0.1, 1e20).to_float() == _stepped(-0.1, math.fmod(1e20, 360.) + 720.)
    assert -180 <= Coordinate(1.7976931348623157e308, 1e308).longitude < 180


def test_coordinate_init_bounds_as_stepping_does():
    # Reducing by whole turns first gives exactly what stepping gives, the sign of zero too
    rng = random.Random(4)
    values = [0., -0., 90., -90., 180., -180., 270., -270., 360., -360., 450., 540., 720., -720.,
              179.99999999999997, -180.00000000000003, 89.99999999999999, 90.00000000000001, 1e5 + 0.1]
    values += [rng.uniform(-1e4, 1e4) for _ in range(150)]
    values += [rng.choice([-1, 1]) * rng.randint(0, 2000) * 90 + rng.choice([0., 1e-9, -1e-9]) for _ in range(150)]
    # Small longitudes, which a pole crossing's half turns round (QA M1)
    values += [-0.1, 0.1, -1e-20, 1e-20, -5e-324] + [rng.uniform(-1, 1) * 10 ** rng.uniform(-30, 2) for _ in range(100)]
    for longitude in values:
        for latitude in values[::5]:
            got = Coordinate(longitude, latitude).to_float()
            expected = _stepped(longitude, latitude)
            assert got == expected, (longitude, latitude)
            assert [math.copysign(1, x) for x in got] == [math.copysign(1, x) for x in expected]


def test_coordinate_init_longitude_180_is_a_float():
    # It was the int -180, written "-180" in to_geojson
    for longitude in (180, 180., 540., -180., -540.):
        c = Coordinate(longitude, 0.)
        assert c.longitude == -180. and isinstance(c.longitude, float)
        assert c.to_position() == [-180., 0.] and isinstance(c.to_position()[0], float)


def test_coordinate_hash():
    coords = [
        Coordinate(0., 0.),
        Coordinate(0., 0.),
        Coordinate(1., 1.)
    ]
    assert len(set(coords)) == 2
    assert Coordinate(0., 0.) in set(coords)
    assert Coordinate(1., 1.) in set(coords)


def test_coordinate_eq():
    assert Coordinate(0., 0.) == Coordinate(0., 0.)
    assert Coordinate(0., 0.) != Coordinate(1., 0.)
    assert Coordinate(0., 0.) != (0., 0.)


def test_coordinate_repr():
    assert repr(Coordinate(0., 1.)) == '<Coordinate(0.0, 1.0)>'


def test_coordinate_to_float():
    assert Coordinate(0., 1.).to_float() == (0.0, 1.0)


def test_coordinate_to_position():
    # Positions carry Z (altitude) but never M - position-based formats
    # (GeoJSON, KML, shapely) define no third slot for M
    assert Coordinate(0., 1.).to_position() == [0.0, 1.0]
    assert Coordinate(0., 1., z=5.).to_position() == [0.0, 1.0, 5.0]
    assert Coordinate(0., 1., m=9.).to_position() == [0.0, 1.0]
    assert Coordinate(0., 1., z=5., m=9.).to_position() == [0.0, 1.0, 5.0]


def test_coordinate_to_str():
    assert Coordinate(0., 1.).to_str() == ('0', '1')
    assert Coordinate(0.1, 1.1).to_str() == ('0.1', '1.1')


def test_coordinate_to_mgrs():
    assert Coordinate(0., 0.).to_mgrs() == '31NAA6602100000'


def test_coordinate_from_mgrs():
    assert [round(x, 5) for x in Coordinate.from_mgrs('31NAA6602100000').to_float()] == [0., 0.]

def test_coordinate_from_projection():
    # Reprojection is no longer quantized to six decimal places on the way out
    assert Coordinate.from_projection(2000, 3000, 'EPSG:3857') == \
        Coordinate(0.01796630568239043, 0.026949457529889528)

def test_coordinate_to_projection():
    assert Coordinate(0.017966, 0.026949).to_projection('EPSG:3857') == \
        Coordinate(1999.9659715919531, 2999.9490680000413, _bounded=False)

def test_coordinate_projection_round_trip_preserves_precision():
    # Rounding used to make round trips of six-decimal input compare equal, at the cost
    # of silently truncating anything finer - here, by about 1.2 centimeters
    original = Coordinate(1.23456789, 2.34567891)
    projected = original.to_projection('EPSG:3857')
    returned = Coordinate.from_projection(projected.longitude, projected.latitude, 'EPSG:3857')

    assert returned.is_close(original, abs_tol=1e-12)
    assert round_half_up(returned.longitude, 8) == original.longitude
    assert round_half_up(returned.latitude, 8) == original.latitude


def test_coordinate_projection_reuses_transformer(monkeypatch):
    import pyproj
    from geostructures.coordinates import _cached_transformer

    built = []
    from_crs = pyproj.Transformer.from_crs

    def _counting(*args, **kwargs):
        built.append(args)
        return from_crs(*args, **kwargs)

    _cached_transformer.cache_clear()
    monkeypatch.setattr(pyproj.Transformer, 'from_crs', _counting)

    for _ in range(3):
        Coordinate(1., 2.).to_projection('EPSG:3857')
        Coordinate.from_projection(2000, 3000, 'EPSG:3857')
    assert built == [('EPSG:4326', 'EPSG:3857'), ('EPSG:3857', 'EPSG:4326')]

    # A CRS that cannot be hashed is built on every call, as before
    crs = {'proj': 'utm', 'zone': 18, 'datum': 'WGS84'}
    for _ in range(2):
        Coordinate(-75., 40.).to_projection(crs)
    assert len(built) == 4
    _cached_transformer.cache_clear()


def test_coordinate_projection_matches_uncached_transformer():
    from pyproj import Transformer

    for crs in ('EPSG:3857', 'EPSG:32618', 'EPSG:27700'):
        forward = Transformer.from_crs('EPSG:4326', crs, always_xy=True)
        backward = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
        for lon, lat in ((-74., 40.7), (-1.5, 52.), (0.017966, 0.026949)):
            assert Coordinate(lon, lat).to_projection(crs) ==                 Coordinate(*forward.transform(lon, lat), _bounded=False)
            x, y = forward.transform(lon, lat)
            assert Coordinate.from_projection(x, y, crs) == Coordinate(*backward.transform(x, y))


def test_coordinate_is_close():
    base = Coordinate(1.0, 2.0)
    assert base.is_close(Coordinate(1.0, 2.0))
    assert base.is_close(Coordinate(1.0 + COORDINATE_TOLERANCE / 2, 2.0))
    assert base.is_close(Coordinate(1.0, 2.0 - COORDINATE_TOLERANCE / 2))
    assert not base.is_close(Coordinate(1.0 + COORDINATE_TOLERANCE * 2, 2.0))
    assert not base.is_close(Coordinate(1.0, 2.0 + COORDINATE_TOLERANCE * 2))

    # Tolerance is overridable in both directions
    assert base.is_close(Coordinate(1.001, 2.0), abs_tol=1e-2)
    assert not base.is_close(Coordinate(1.0 + 1e-9, 2.0), abs_tol=1e-12)

    assert not base.is_close('not a coordinate')


def test_coordinate_is_close_wraps_the_antimeridian():
    # Either side of the antimeridian is a fraction of a millimeter apart, not 360 degrees
    assert Coordinate(179.9999999, 0.).is_close(Coordinate(-180., 0.))
    assert Coordinate(-179.9999999, 0.).is_close(Coordinate(180., 0.))
    assert not Coordinate(179.9, 0.).is_close(Coordinate(-179.9, 0.))


def test_coordinate_is_close_compares_z_and_m_strictly():
    # A tolerance in degrees says nothing about a Z in meters or a caller-defined M
    assert Coordinate(1., 2., z=5.).is_close(Coordinate(1., 2., z=5.))
    assert not Coordinate(1., 2., z=5.).is_close(Coordinate(1., 2., z=5.000001))
    assert not Coordinate(1., 2., z=5.).is_close(Coordinate(1., 2.))
    assert not Coordinate(1., 2., m=1.).is_close(Coordinate(1., 2., m=2.))


def test_coordinate_is_close_is_not_transitive():
    # Documented behavior, and the reason this cannot be folded into __eq__: equality
    # backing __hash__ has to be an equivalence relation, and this is not one
    a = Coordinate(0., 0.)
    b = Coordinate(COORDINATE_TOLERANCE * 0.6, 0.)
    c = Coordinate(COORDINATE_TOLERANCE * 1.2, 0.)
    assert a.is_close(b) and b.is_close(c)
    assert not a.is_close(c)

    # Equality itself stays exact, so hashing is unaffected
    assert a != b
    assert len({a, b, c}) == 3


def test_coordinate_to_dms():
    assert Coordinate(-0.118092, 51.509865).to_dms() == ((0, 7, 5.1312, 'W'), (51, 30, 35.514, 'N'))


def test_coordinate_from_dms():
    assert Coordinate.from_dms((0, 0, 0.0, 'E'), (0, 0, 0.0, 'N')) == Coordinate(0., 0.)
    assert Coordinate.from_dms((0, 7, 5.1312, 'W'), (51, 30, 35.514, 'N')) == Coordinate(-0.118092, 51.509865)


def test_coordinate_to_qdms():
    assert Coordinate(-0.118092, 51.509865).to_qdms() == ('W000070513', 'N51303551')


def test_coordinate_to_qdms_preserves_seconds():
    coord = Coordinate(12.0125, -1.125)
    assert coord.to_qdms() == ('E012004500', 'S01073000')
    assert Coordinate.from_qdms(*coord.to_qdms()) == coord
    assert Coordinate(-0.00125, 0).to_qdms(reverse=True) == ('N00000000', 'W000000450')


def test_coordinate_to_qdms_carries_rounded_seconds():
    coord = Coordinate.from_dms((12, 59, 59.996, 'W'), (1, 7, 59.995, 'N'))
    assert coord.to_qdms() == ('W013000000', 'N01080000')


def test_coordinate_from_qdms():
    assert Coordinate.from_qdms('W000070513', 'N51303551') == Coordinate(-0.118092, 51.509864)


def test_coordinate_unbounded_preserves_180():
    # Bounded coordinates normalize longitude 180 to -180
    assert Coordinate(180., 10.).longitude == -180.

    # Unbounded coordinates (used for antimeridian-crossing edge math)
    # must not be normalized
    assert Coordinate(180., 10., _bounded=False).longitude == 180.
    assert Coordinate(185., 10., _bounded=False).longitude == 185.



def test_coordinate_to_qdms_reverse():
    lat_str, lon_str = Coordinate(-0.118092, 51.509865).to_qdms(reverse=True)
    assert (lon_str, lat_str) == ('W000070513', 'N51303551')


def test_coordinate_to_str_with_z_m():
    assert Coordinate(0.5, 1.5, z=2.).to_str() == ('0.5', '1.5', '2')
    assert Coordinate(0.5, 1.5, z=2., m=3.).to_str() == ('0.5', '1.5', '2', '3')
    assert Coordinate(0.5, 1.5).to_str(reverse=True) == ('1.5', '0.5')


def test_coordinate_immutable():
    import pickle

    coord = Coordinate(0., 1., z=2.)
    with pytest.raises(AttributeError):
        coord.longitude = 5.
    with pytest.raises(AttributeError):
        del coord.latitude
    with pytest.raises(AttributeError):
        coord.new_attribute = 'nope'

    # Hash remains stable and pickling works
    assert hash(coord) == hash(Coordinate(0., 1., z=2.))
    assert pickle.loads(pickle.dumps(coord)) == coord

    # The xyz cache does not affect equality or mutability
    _ = coord.xyz
    assert coord.xyz == Coordinate(0., 1., z=2.).xyz


def test_coordinate_type_coercion():
    # Strings, ints, and numpy scalars all coerce to float
    import numpy as np

    coord = Coordinate('0.5', 1, z='2', m=np.float64(3.))
    assert coord.longitude == 0.5
    assert coord.latitude == 1.
    assert coord.z == 2.
    assert coord.m == 3.
    assert all(isinstance(v, float) for v in (coord.longitude, coord.latitude, coord.z, coord.m))

    with pytest.raises(ValueError):
        Coordinate('not a number', 0.)

    with pytest.raises(TypeError):
        Coordinate(None, 0.)

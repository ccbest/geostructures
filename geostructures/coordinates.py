"""
Representation of a specific point on earth
"""

__all__ = ['Coordinate']

from functools import lru_cache
import math
from typing import List, Optional, Tuple, Union

from geostructures._const import COORDINATE_TOLERANCE
from geostructures.utils.functions import round_half_up
from geostructures.utils.conditional_imports import import_optional
from geostructures.utils.logging import warn_once


# Bound once at module level; Coordinate.__init__ is the library's hottest
# code path and the attribute-chain lookup is measurable there
_set_slot = object.__setattr__


@lru_cache(maxsize=64)
def _cached_transformer(from_crs, to_crs):
    """
    A pyproj Transformer (always_xy) for a pair of CRS, built once per pair.
    Transformers are thread-safe as of pyproj 3.1, so one is shared by all
    threads.
    """
    import_optional('pyproj')
    from pyproj import Transformer
    return Transformer.from_crs(from_crs, to_crs, always_xy=True)


def _transformer(from_crs, to_crs):
    """
    The cached Transformer for a pair of CRS. A CRS given in a form that
    cannot be hashed, such as a dict, is built afresh as it always was.
    """
    try:
        hash((from_crs, to_crs))
    except TypeError:
        return _cached_transformer.__wrapped__(from_crs, to_crs)
    return _cached_transformer(from_crs, to_crs)


def _cross_pole(longitude: float) -> float:
    """The longitude half way round the world, as a pole crossing gives it"""
    return longitude + 180 if longitude < 0 else longitude - 180


def _bound(longitude: float, latitude: float) -> Tuple[float, float]:
    """
    Brings a position into latitude [-90, 90] and longitude [-180, 180).

    A latitude past a pole comes back down the other side, half way round
    the world. Values beyond one turn are first reduced with math.fmod,
    which is exact, so the result is the one the stepping below gives on its
    own; without it a huge value would step for ever.

    Raises:
        ValueError: when either value is NaN or infinite
    """
    if not (math.isfinite(longitude) and math.isfinite(latitude)):
        raise ValueError(
            f'Longitude and latitude must be finite numbers; got {longitude}, {latitude}'
        )

    # Adding 0. turns -0.0 into 0.0, as the stepping does
    if abs(latitude) > 360:
        # Each whole turn crosses both poles. The longitude's two half turns
        # round it once (-0.1 becomes -0.09999999999999432), and no further
        # on later turns, so two crossings give what any number of them gives
        latitude = math.fmod(latitude, 360.) + 0.
        longitude = _cross_pole(_cross_pole(longitude))

    if abs(longitude) > 360:
        longitude = math.fmod(longitude, 360.) + 0.

    while not -90 <= latitude <= 90:
        # Crosses one of the poles
        latitude = 90 - (latitude - 90) if latitude > 90 else -90 - (latitude + 90)
        longitude = _cross_pole(longitude)

    while not -180 <= longitude <= 180:
        # Crosses the antimeridian
        longitude = longitude - 360 if longitude > 180 else longitude + 360

    # Longitudes are bounded to [-180, 180)
    if longitude == 180:
        longitude = -180.

    return longitude, latitude


class Coordinate:
    """
    Representation of a coordinate on the globe (i.e., a lon/lat pair).

    Coordinates are immutable; to alter one, create a new Coordinate. This
    keeps hashes stable, so coordinates (and the shapes containing them) are
    always safe to place in sets and dictionaries.

    Longitude and latitude (and Z/M values, if given) are coerced to floats,
    so strings, integers, and numpy scalars are all accepted.
    """

    __slots__ = ('longitude', 'latitude', 'z', 'm', '_xyz')

    longitude: float
    latitude: float
    z: Optional[float]
    m: Optional[float]
    _xyz: Optional[List[float]]

    def __init__(
        self,
        longitude: Union[float, str],
        latitude: Union[float, str],
        z: Optional[Union[float, str]] = None,
        m: Optional[Union[float, str]] = None,
        _bounded: bool = True,
    ):
        # Manual coercion; this is the library's hottest constructor, so
        # heavier validation machinery (e.g. pydantic) is avoided on purpose
        longitude = float(longitude)
        latitude = float(latitude)

        if _bounded and not (-90 <= latitude <= 90 and -180 <= longitude < 180):
            longitude, latitude = _bound(longitude, latitude)

        _set_slot(self, 'longitude', longitude)
        _set_slot(self, 'latitude', latitude)
        _set_slot(self, 'z', float(z) if z is not None else None)
        _set_slot(self, 'm', float(m) if m is not None else None)
        _set_slot(self, '_xyz', None)

    def __setattr__(self, name, value):
        raise AttributeError(
            'Coordinates are immutable; create a new Coordinate instead'
        )

    def __delattr__(self, name):
        raise AttributeError(
            'Coordinates are immutable; create a new Coordinate instead'
        )

    def __getstate__(self):
        return self.longitude, self.latitude, self.z, self.m

    def __setstate__(self, state):
        for slot, value in zip(('longitude', 'latitude', 'z', 'm'), state):
            _set_slot(self, slot, value)
        _set_slot(self, '_xyz', None)

    def __eq__(self, other):
        if not isinstance(other, Coordinate):
            return False
        return (self.latitude, self.longitude, self.z, self.m) == \
            (other.latitude, other.longitude, other.z, other.m)

    def __hash__(self):
        return hash((self.longitude, self.latitude, self.z, self.m))

    def __repr__(self):
        parts = filter(lambda x: x is not None, (self.longitude, self.latitude, self.z, self.m))
        return f'<Coordinate({", ".join(map(str, parts))})>'

    @property
    def xyz(self) -> List[float]:
        """Converts lat/lon to unit coordinates [x,y,z]"""
        xyz = self._xyz
        if xyz is None:
            r_lat = math.radians(self.latitude)
            r_lon = math.radians(self.longitude)
            xyz = [
                math.cos(r_lat) * math.cos(r_lon),
                math.cos(r_lat) * math.sin(r_lon),
                math.sin(r_lat)
            ]
            _set_slot(self, '_xyz', xyz)
        return xyz

    @classmethod
    def _from_xyz(cls, xyz: List[float]):
        assert len(xyz) == 3
        # Clamp to [-1, 1]; normalizing a vector can leave the z component a hair
        # outside asin's domain
        latitude = math.asin(max(-1.0, min(1.0, xyz[2])))
        longitude = math.atan2(xyz[1], xyz[0])
        return Coordinate(math.degrees(longitude), math.degrees(latitude))

    @classmethod
    def from_dms(cls, lon: Tuple[int, int, float, str], lat: Tuple[int, int, float, str]):
        """
        Creates a Coordinate from a Degree Minutes Seconds (lon, lat) pair.

        The quadrant value should consist of either 'E'/'W' (longitude) or 'N'/'S' (latitude)

        Args:
            lon:
                Longitude, as a 4-tuple of
                ( <degrees> (float),  <minutes> (float), <seconds> (float), <quadrant> (str))
            lat:
                Latitude, as a 4-tuple of
                ( <degrees> (float),  <minutes> (float), <seconds> (float), <quadrant> (str) )

        Returns:
            Coordinate
        """
        def convert(dms: Tuple[int, int, float, str]):
            mult = -1 if dms[3] in ('S', 'W') else 1
            return mult * (dms[0] + (dms[1] / 60) + (dms[2] / 3600))

        return Coordinate(convert(lon), convert(lat))

    @classmethod
    def from_mgrs(cls, mgrs_str: str):
        """Create a Coordinate object from a MGRS string"""
        import_optional('mgrs')
        import mgrs
        _MGRS = mgrs.MGRS()

        # Spaces in the mgrs string can produce inaccurate coordinates
        lat, lon = _MGRS.toLatLon(mgrs_str.replace(' ', ''))
        return Coordinate(lon, lat)

    @classmethod
    def from_projection(cls, lon: float, lat: float, crs: str):
        """
        Creates a Coordinate from a lon, lat pair
        in a different projection than WGS84
        Args:
            lon:
                The longitude

            lat:
                The latitude
            crs:
                A string representing the target EPSG code. e.g EPSG:3857

        """
        lon, lat = _transformer(crs, "EPSG:4326").transform(lon, lat)
        return Coordinate(lon, lat)

    @classmethod
    def from_qdms(cls, lon: str, lat: str):
        """
        Creates a Coordinate from a QDDMMSSHH (lon, lat) pair

        Args:
            lon:
                The longitude, ex. 'N001140442'

            lat:
                The latitude, ex. 'E01140442'
        """
        def convert(q: str, d: str, m: str, s: str):
            return (float(d) + float(m) / 60 + float(s[:2] + '.' + s[2:]) / 3600) * (
                -1 if q in ('W', 'S') else 1
            )
        lon_dms = lon[1:4], lon[4:6], lon[6:]
        lat_dms = lat[1:3], lat[3:5], lat[5:]

        return Coordinate(
            round_half_up(convert(lon[0], *lon_dms), 6),
            round_half_up(convert(lat[0], *lat_dms), 6)
        )

    @classmethod
    def from_wkt(cls, wkt_str: str, zm_order: str = 'ZM'):
        """
        Create a Coordinate from a WKT substring, eg. "1.0 2.0". Note that
        this is NOT the same as a WKT POINT, which should be instanced via
        GeoPoint.from_wkt()

        This method will also parse optional Z and M values, which
        will be stored in corresponding properties.

        Args:
            wkt_str:
                A WKT-represented coordinate.

            zm_order:
                The order of Z and M values in the coordinate, if present. Can
                accept both or only one value.

        Returns:
            Coordinate
        """
        parts = wkt_str.split()
        lon, lat = map(float, parts[:2])
        z = m = None
        if len(parts) > 2:
            warn_once('Z/M values are not supported for geometric operations and will be ignored.')
            zm_vals = list(map(float, parts[2:]))
            z_map = dict(zip(list(zm_order.lower()), zm_vals))
            z, m = z_map.get("z"), z_map.get("m")
        return Coordinate(lon, lat, z=z, m=m)

    def is_close(self, other: 'Coordinate', abs_tol: float = COORDINATE_TOLERANCE) -> bool:
        """
        Tests whether another coordinate is near enough to this one to be treated as
        the same point.

        Unlike equality, which is exact, this is a tolerance test - use it when
        comparing coordinates that have been through a calculation, a reprojection, or
        a serialization round trip, where the last few decimal places will not survive.

        Note that approximate closeness is not transitive: a may be close to b, and b
        close to c, while a and c are not. That is why this is a separate method rather
        than the behavior of ==, which has to stay exact to keep Coordinates hashable.

        Longitude and latitude are compared within abs_tol, wrapping across the
        antimeridian so that 179.9999999 and -180.0 read as the same point. Z and M are
        compared strictly, because a tolerance in degrees says nothing about a value in
        meters or in whatever unit the caller has put in M.

        Because the tolerance is an angle, the distance it corresponds to shrinks with
        latitude - this test is stricter nearer the poles, never looser. Coordinates
        sitting on a pole with differing longitudes describe the same point but are not
        reported as close.

        Args:
            other:
                The Coordinate to compare against

            abs_tol: (float)
                How far apart, in degrees, the two may be. Defaults to roughly 11
                centimeters at the equator - the same tolerance geometric predicates
                use to decide whether a point lies on a shape's edge.

        Returns:
            bool
        """
        if not isinstance(other, Coordinate):
            return False

        if self.z != other.z or self.m != other.m:
            return False

        # Shortest way around the globe, so coordinates either side of the antimeridian
        # are measured across it rather than the long way around
        lon_delta = abs((self.longitude - other.longitude + 180) % 360 - 180)
        return lon_delta <= abs_tol and abs(self.latitude - other.latitude) <= abs_tol

    def to_dms(self) -> Tuple[Tuple[int, int, float, str], Tuple[int, int, float, str]]:
        """
        Convert a value (latitude or longitude) in decimal degrees to a tuple of
        degrees, minutes, seconds, hemisphere

        Returns:
            converted value as (degrees, minutes, seconds, hemisphere)
        """
        def convert(dd: float) -> Tuple[int, int, float]:
            """Converts a Decimal Degree to Degrees Minutes Seconds"""
            minutes, seconds = divmod(abs(dd) * 3600, 60)
            degrees, minutes = divmod(minutes, 60)
            return int(degrees), int(minutes), round_half_up(seconds, 5)

        return (
            (*convert(self.longitude), 'E' if self.longitude >= 0 else 'W'),
            (*convert(self.latitude), 'N' if self.latitude >= 0 else 'S'),
        )

    def to_float(self, reverse: bool = False) -> Tuple:
        """
        Converts the coordinate to a tuple of strings (longitude, latitude).
        If the Coordinate contains Z and/or M datapoints, the tuple will be extended
        to include both (in that order)

        Args:
            reverse: (bool)
                (Default False) If True, reverses the coordinate order to (latitude, longitude)

        Returns:
            Tuple of up to length 4, consisting of (longitude, latitude, altitude, M)
        """
        out = [self.longitude, self.latitude]
        if reverse:
            out = out[::-1]

        if self.z is not None:
            out.append(self.z)
        if self.m is not None:
            out.append(self.m)
        return tuple(out)

    def to_position(self) -> List[float]:
        """
        Converts the coordinate to a GeoJSON-style position: longitude,
        latitude, and altitude (Z) when present.

        Unlike to_float(), M values are never included - position-based
        formats (GeoJSON, KML, shapely geometries) define the third element
        as altitude and have no representation for M.

        Returns:
            List of floats, length 2 or 3
        """
        if self.z is not None:
            return [self.longitude, self.latitude, self.z]
        return [self.longitude, self.latitude]

    def to_mgrs(self) -> str:
        """Convert this coordinate to a MGRS string"""
        import_optional('mgrs')
        import mgrs
        _MGRS = mgrs.MGRS()

        return _MGRS.toMGRS(self.latitude, self.longitude)

    def to_projection(self, crs: str):
        """
        Reproject a coordinate from the WGS84 projection to another.

        Args:
           crs:
           A string representing the target EPSG code e,g EPSG:3857.

        Return:
            A coordinate in the target projection system.
        """
        lon, lat = _transformer("EPSG:4326", crs).transform(
            self.longitude, self.latitude
        )
        return Coordinate(lon, lat, _bounded=False)

    def to_qdms(self, reverse: bool = False) -> Tuple[str, str]:
        """
        Converts this coordinate to QDDMMSSHH format

        Args:
            reverse: (bool)
                (Default False) If True, reverses the coordinate order to (latitude, longitude)

        Returns:
            Tuple[str, str] representing longitude, latitude
        """
        def zero_pad(num: Union[float, int], length: int) -> str:
            """Stringifies a number, removes decimal, and pads zeros to the prefix"""
            _ = str(num).replace('.', '')
            return '0'*(length-len(_))+_

        lon, lat = self.to_dms()
        _lon = [
            zero_pad(abs(lon[0]), 3),
            zero_pad(lon[1], 2),
            zero_pad(round_half_up(lon[2], 2), 4),
        ]
        _lat = [
            zero_pad(abs(lat[0]), 2),
            zero_pad(lat[1], 2),
            zero_pad(round_half_up(lat[2], 2), 4)
        ]
        if reverse:
            return f'{lat[3]}{"".join(_lat)}', f'{lon[3]}{"".join(_lon)}'

        return f'{lon[3]}{"".join(_lon)}', f'{lat[3]}{"".join(_lat)}'

    def to_str(self, reverse: bool = False, precision: Optional[int] = None) -> Tuple:
        """
        Converts the coordinate to a tuple of strings (longitude, latitude).
        If the Coordinate contains Z and/or M datapoints, the tuple will be extended
        to include both (in that order).

        Scientific notation (e.g., 1e-18) is strictly suppressed.

        Args:
            reverse: (bool)
                (Default False) If True, reverses the coordinate order to (latitude, longitude)

            precision: (int) (Optional)
                The number of decimal places to round to. If None, defaults to 12
                to ensure high precision while suppressing scientific notation.

        Returns:
            Tuple of up to length 4, consisting of (longitude, latitude, altitude, M)
        """

        def _fmt(val: float) -> str:
            # Force fixed-point notation. 16 is approx standard float precision.
            # Using str(val) is dangerous because it defaults to scientific notation
            # for very small numbers (e.g., 2.2e-18).
            _prec = precision if precision is not None else 12
            formatted = f"{val:.{_prec}f}"

            # If user didn't request a specific precision, we trim trailing zeros
            # to keep the string compact but accurate.
            if precision is None:
                formatted = formatted.rstrip('0').rstrip('.')
                # Edge case: if value was 0.0, rstrip leaves empty string or just "0"
                if formatted == '':
                    return '0.0'

            return formatted

        out = [_fmt(self.longitude), _fmt(self.latitude)]
        if reverse:
            out = out[::-1]

        if self.z is not None:
            out.append(_fmt(self.z))
        if self.m is not None:
            out.append(_fmt(self.m))
        return tuple(out)

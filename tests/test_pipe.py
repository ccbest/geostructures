"""
What pipe does with the frame its function returns: it is the new collection.
Its rows are points at the longitude, latitude and times they hold, whatever
the function did to them, and a frame that is not one of points raises.
"""
# pylint: disable=protected-access
from datetime import datetime, timedelta, timezone
import pickle
import warnings
import zipfile
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoBox, GeoLineString, GeoPoint, Track
from geostructures import _polars_io
from geostructures._polars_io import _FrameRows, _LazyFrameRows
from geostructures.time import TimeInterval

pl = pytest.importorskip('polars')
pd = pytest.importorskip('pandas')
from polars.testing import assert_frame_equal  # noqa: E402  pylint: disable=wrong-import-position

_T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
_FIELDS = {'lon_field': 'lon', 'lat_field': 'lat', 'time_start_field': 't', 'time_end_field': 't'}
_N = 6


def _data():
    return {
        'id': list(range(_N)),
        'speed': [3.0, 1.0, 5.0, 2.0, 6.0, 4.0],
        'lon': [10.25 + i for i in range(_N)],
        'lat': [50.25 + i for i in range(_N)],
        't': [_T0 + timedelta(minutes=17 * i) for i in range(_N)],
    }


def _polars(cls=FeatureCollection, lazy=False, fields=None, **changes):
    frame = pl.DataFrame({**_data(), **changes})
    return cls.from_polars(frame.lazy() if lazy else frame, **(fields or _FIELDS))


def _pandas(cls=FeatureCollection, fields=None, **changes):
    return cls.from_pandas(pd.DataFrame({**_data(), **changes}), **(fields or _FIELDS))


def _held(kind, cls=FeatureCollection, fields=None, **changes):
    """The six points in a collection holding the kind of frame named"""
    if kind == 'pandas':
        return _pandas(cls, fields, **changes)
    return _polars(cls, kind == 'lazy', fields, **changes)


def _matched(fc, ids=None):
    """Every row has the point and time it started with"""
    found = [x.properties['id'] for x in fc]
    assert found == (list(range(_N)) if ids is None else ids)
    for shape, i in zip(fc, found):
        assert shape.centroid == Coordinate(10.25 + i, 50.25 + i)
        assert shape.dt.start == _T0 + timedelta(minutes=17 * i)


KINDS = ('eager', 'lazy', 'pandas')


@pytest.fixture(params=['eager', 'lazy'])
def polars_fc(request):
    return _polars(lazy=request.param == 'lazy')


@pytest.fixture(params=KINDS)
def kind(request):
    return request.param


@pytest.fixture
def runs(monkeypatch):
    """The columns of every plan geostructures runs"""
    seen = []
    collect = _polars_io._collect

    def _counted(plan, **kwargs):
        seen.append(plan.collect_schema().names())
        return collect(plan, **kwargs)

    monkeypatch.setattr(_polars_io, '_collect', _counted)
    return seen


@pytest.fixture(params=['copy-on-write', 'no copy-on-write'])
def _pandas_mode(request):
    """pandas 3, or pandas 2 with copy-on-write on and off (off is its default)"""
    if pd.__version__ >= '3':
        if request.param == 'no copy-on-write':
            pytest.skip('pandas 3 always copies on write')
        yield
    else:
        with pd.option_context('mode.copy_on_write', request.param == 'copy-on-write'):
            yield


_LON, _T = pl.col('lon'), pl.col('t')


def _with(**values):
    """A function that gives a frame these columns, in its own tool: each a value, or a function of the frame's column"""
    def _function(d):
        if isinstance(d, pd.DataFrame):
            return d.assign(**{k: v(d[k]) if callable(v) else v for k, v in values.items()})
        return d.with_columns(**{k: v(pl.col(k)) if callable(v) else pl.lit(v) for k, v in values.items()})
    return _function


def _keep(*names):
    return lambda d: d[list(names)] if isinstance(d, pd.DataFrame) else d.select(names)


# ---------------------------------------------------------------- 1. identity


def _identical(out, fc):
    """Everything about two collections is the same, bit for bit and type for type"""
    assert type(out) is type(fc) and len(out) == len(fc)
    a, b = out._shapes._source, fc._shapes._source
    for name in ('longitudes', 'latitudes', 'z', 'm'):
        x, y = getattr(a.geometries, name), getattr(b.geometries, name)
        assert (x is None) is (y is None), name
        assert x is None or x.tobytes() == y.tobytes(), name
    timed = [np.ones(len(fc), bool) if x.times._has is None else x.times._has for x in (a, b)]
    assert np.array_equal(*timed)
    assert np.array_equal(a.times.starts, b.times.starts) and np.array_equal(a.times.ends, b.times.ends)
    names = {x: x for x in ('longitude', 'latitude', 'datetime_start', 'datetime_end')}
    assert ({**names, **(a.columns or {})}, a.crs) == ({**names, **(b.columns or {})}, b.crs)
    if isinstance(b.properties, _LazyFrameRows):
        assert isinstance(a.properties, _LazyFrameRows)
        assert_frame_equal(a.properties.collect(), b.properties.collect())
    elif isinstance(b.properties, _FrameRows):
        assert_frame_equal(a.properties.frame, b.properties.frame)
    else:
        pd.testing.assert_frame_equal(a.properties.frame, b.properties.frame)
    for x, y in zip(out, fc):
        assert (x.coordinate, x.dt) == (y.coordinate, y.dt)
        # (as text, in which a missing value equals itself)
        assert [(k, type(v), repr(v)) for k, v in x.properties.items()] == [(k, type(v), repr(v)) for k, v in y.properties.items()]
        assert (x.dt is None) is (y.dt is None)
        if x.dt is not None:
            assert (x.dt.start.tzinfo, x.dt.end.tzinfo) == (y.dt.start.tzinfo, y.dt.end.tzinfo)
    assert_frame_equal(out.to_polars(), fc.to_polars())
    pd.testing.assert_frame_equal(out.to_pandas(), fc.to_pandas())


_ENDS = [_T0 + timedelta(minutes=17 * i, seconds=30, microseconds=i) for i in range(_N)]
_PARIS, _PLUS_3 = ZoneInfo('Europe/Paris'), timezone(timedelta(hours=3))
_TWO = {**_FIELDS, 'time_end_field': 'e'}
_GAPS = [None, *_data()['t'][1:4], None, _data()['t'][5]]

# What a source of points can hold: its changes to the six points, and the fields it is read with
_SOURCES = {
    'one time': ({}, _FIELDS),
    'a start and an end': ({'e': _ENDS}, _TWO),
    'zones by name': ({
        't': [x.astimezone(_PARIS) for x in _data()['t']], 'e': [x.astimezone(ZoneInfo('Asia/Tokyo')) for x in _ENDS],
    }, _TWO),
    'times without a zone': ({'t': [x.replace(tzinfo=None) for x in _data()['t']]}, _FIELDS),
    'missing times': ({'t': _GAPS}, _FIELDS),
    'a missing end': ({'e': [None, *_ENDS[1:]]}, _TWO),
    'no time in any row': ({'t': pl.Series([None] * _N, dtype=pl.Datetime('us', 'UTC'))}, _FIELDS),
    'no time column': ({}, {'lon_field': 'lon', 'lat_field': 'lat'}),
    'only a start': ({}, {**_FIELDS, 'time_end_field': 'datetime_end'}),
    'every digit': ({'lon': [0.1 + 0.2, 1 / 3, -1e-17, 179.99999999999997, -180.0, 2 ** -40]}, _FIELDS),
    'the poles and the antimeridian': ({
        'lon': [180.0, -180.0, 190.0, 360.0, 0.0, -0.0], 'lat': [90.0, -90.0, 0.0, -0.0, 89.99999999999999, 1.0],
    }, _FIELDS),
    'data of each type': ({
        'flag': [True, False, None, True, None, False], 'text': ['a', None, 'c', 'd', 'e', 'f'],
        'count': [1, None, 3, 4, 5, 6], 'when': _GAPS, 'list': [[1], [2, 3], [], [4], None, [5]],
    }, _FIELDS),
    'names geostructures writes, as data': ({
        'geometry': ['a'] * _N, 'z': [1.0] * _N, 'm': [2] * _N, 'datetime_start': ['x'] * _N, 'gs_lon': [7] * _N,
    }, _FIELDS),
}


def _source(kind, name, cls=FeatureCollection):
    changes, fields = _SOURCES[name]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if kind == 'pandas':
            frame = pl.DataFrame({**_data(), **changes})
            return cls.from_pandas(pd.DataFrame({x: frame[x].to_list() for x in frame.columns}), **fields)
        frame = pl.DataFrame({**_data(), **changes}, strict=False)
        return cls.from_polars(frame.lazy() if kind == 'lazy' else frame, **fields)


@pytest.mark.filterwarnings('ignore::geostructures.errors.ColumnRenamedWarning')
@pytest.mark.parametrize('name', list(_SOURCES))
def test_identity(kind, name):
    fc = _source(kind, name)
    _identical(fc.pipe(lambda d: d), fc)
    # A chain of them, and one in the middle of other work
    _identical(fc.pipe(lambda d: d).pipe(lambda d: d).pipe(lambda d: d), fc)
    _identical(fc[1:5].pipe(lambda d: d), fc[1:5])
    if kind == 'lazy':
        _identical(fc.pipe(lambda d: d).collect(), fc.collect())
        assert_frame_equal(fc.pipe(lambda d: d).to_polars(lazy=True).collect(), fc.to_polars())


@pytest.mark.parametrize('name', ['one time', 'a start and an end', 'zones by name', 'times without a zone'])
def test_identity_of_a_track(kind, name):
    track = _source(kind, name, Track)
    out = track.pipe(lambda d: d)
    assert type(out) is Track
    _identical(out, track)


@pytest.mark.parametrize('name', list(_SOURCES))
def test_identity_on_pandas_2_and_3(_pandas_mode, name):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fc = _source('pandas', name)
        _identical(fc.pipe(lambda d: d), fc)
        _identical(fc.pipe(lambda d: d.copy()), fc)


def _coordinates(dims):
    """Points with the coordinates dims names: XY, XYZ, XYM or XYZM"""
    return [
        GeoPoint(Coordinate(10.25 + i, 50.25 + i, z=i * 1.5 if 'Z' in dims else None, m=i / 3 if 'M' in dims else None),
                 dt=_T0 + timedelta(hours=i), properties={'id': i, 'name': f'p{i}'})
        for i in range(_N)
    ]


@pytest.mark.parametrize('dims', ['XY', 'XYZ', 'XYM', 'XYZM'])
def test_identity_with_z_and_m(kind, dims):
    fc = FeatureCollection(_coordinates(dims)).as_frame('pandas' if kind == 'pandas' else 'polars')
    if kind == 'lazy':
        fc = fc.lazy()
    out = fc.pipe(lambda d: d)
    _identical(out, fc)
    assert [x.coordinate for x in out] == [x.coordinate for x in _coordinates(dims)]
    # Read again from its own table
    if kind != 'pandas':
        again = FeatureCollection.from_polars(fc.to_polars())
        _identical(again.pipe(lambda d: d), again)


def _by_reader(folder):
    """The points each reader gives, and a collection built from shapes"""
    fc = FeatureCollection(_coordinates('XYZ'))
    out = {
        'shapes': fc,
        'light table': FeatureCollection.from_geojson(fc.to_geojson()),
        'missing times': FeatureCollection([*_coordinates('XY'), GeoPoint(Coordinate(1.0, 2.0), properties={'id': 9})]),
        'a fixed offset': FeatureCollection([
            GeoPoint(Coordinate(1.0, 2.0), dt=TimeInterval(_T0.astimezone(_PLUS_3), _ENDS[0].astimezone(_PARIS))),
        ] * 3),
        'several zones': FeatureCollection([
            GeoPoint(Coordinate(1.0 + i, 2.0), dt=_T0.astimezone(zone))
            for i, zone in enumerate((timezone.utc, _PARIS, _PLUS_3))
        ]),
        'ragged array': FeatureCollection.from_ragged_array(0, np.array([[1.0, 2.0], [3.0, 4.0]])),
        'no points': FeatureCollection([]),
        'an offset for each row': FeatureCollection([
            GeoPoint(Coordinate(1.0 + i, 2.0), dt=_T0.astimezone(timezone(timedelta(hours=2)))) for i in range(3)
        ]),
        'a zone, and a missing time': FeatureCollection([
            GeoPoint(Coordinate(1.0 + i, 2.0), dt=x) for i, x in enumerate((None, _T0.astimezone(_PARIS), _ENDS[1].astimezone(_PARIS)))
        ]),
    }
    try:
        import geopandas  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
        import shapefile  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
        import fastkml  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
        return out
    flat = FeatureCollection(_coordinates('XY'))
    path = folder / 'points.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        flat.to_shapefile(archive)
    out.update({
        'shapely': FeatureCollection.from_shapely(fc.to_shapely()),
        'geopandas': FeatureCollection.from_geopandas(fc.to_geopandas()),
        'shapefile': FeatureCollection.from_shapefile(path),
        'fastkml': FeatureCollection.from_fastkml_folder(fc.to_fastkml_folder('points')),
    })
    return out


@pytest.mark.parametrize('tool', ['polars', 'pandas'])
def test_identity_of_each_readers_points(tool, tmp_path):
    for name, fc in _by_reader(tmp_path).items():
        held = fc.as_frame(tool)
        out = held.pipe(lambda d: d)
        _identical(out, held)
        assert out == fc, name
        # (Rows in several zones are the limit below. Whether an empty plan's rows have times is not known)
        if tool == 'polars' and name not in ('several zones', 'no points'):
            _identical(held.lazy().pipe(lambda d: d), held.lazy())


def test_identity_in_another_crs(kind):
    pytest.importorskip('pyproj')
    fields = {**_FIELDS, 'lon_field': 'x', 'lat_field': 'y', 'crs': 'EPSG:32631'}
    fc = _held(kind, fields=fields, x=[500000.1 + 1000 * i for i in range(_N)], y=[5500000.3] * _N)
    out = fc.pipe(lambda d: d)
    _identical(out, fc)
    # The columns are WGS84 degrees, and a change to them is one in degrees
    moved = fc.pipe(_with(longitude=5.0))
    assert [x.coordinate.longitude for x in moved] == [5.0] * _N
    assert [x.coordinate.latitude for x in moved] == [x.coordinate.latitude for x in fc]


def _zoned():
    """Points whose times are all in one zone, in each way a source can say so"""
    def _of(times):
        return FeatureCollection([
            GeoPoint(Coordinate(1.0 + i, 2.0), dt=x, properties={'id': i}) for i, x in enumerate(times)
        ])

    hours = [_T0 + timedelta(days=90 * i) for i in range(4)]
    offset = _of([x.astimezone(timezone(timedelta(hours=2))) for x in hours])
    paris = _of([None, *[x.astimezone(_PARIS) for x in hours[1:]]])
    out = {
        'an offset for each row': offset,
        'GeoJSON with an offset': FeatureCollection.from_geojson(offset.to_geojson()),
        'a zone, and a missing time': paris,
        'a zone object for each row': _of([x.astimezone(ZoneInfo.no_cache('Europe/Paris')) for x in hours]),
        'an offset, and a missing time': _of([None, *[x.dt.start for x in offset][1:]]),
        'an interval in two zones': _of([
            TimeInterval(x.astimezone(_PARIS), (x + timedelta(hours=1)).astimezone(_PLUS_3)) for x in hours
        ]),
    }
    try:
        import pytz  # pylint: disable=import-outside-toplevel
    except ImportError:
        return out
    out['a pytz zone, winter and summer'] = _of([x.astimezone(pytz.timezone('Europe/Paris')) for x in hours])
    return out


@pytest.mark.parametrize('name', list(_zoned()))
def test_a_zone_every_row_shares_is_kept(kind, name):
    """The zone itself, not only the instant, which is equal in any zone"""
    fc = _zoned()[name]
    held = fc.as_frame('pandas' if kind == 'pandas' else 'polars')
    held = held.lazy() if kind == 'lazy' else held

    def _written(collection):
        return {x.properties['id']: x.dt and (x.dt.start.isoformat(), x.dt.end.isoformat()) for x in collection}

    expected = _written(fc)
    assert len({x and x[0][-6:] for x in expected.values()} - {None}) >= 1
    first = lambda d: d[d['id'] < 3] if kind == 'pandas' else d.filter(pl.col('id') < 3)  # noqa: E731
    back = lambda d: d.iloc[::-1] if kind == 'pandas' else d.reverse()  # noqa: E731
    for steps in ([lambda d: d], [first], [back], [_with(speed=1.0)], [first, back], [first, back, lambda d: d]):
        out = held
        for step in steps:
            out = out.pipe(step)
        ids = 3 if first in steps else 4
        assert _written(out) == {k: v for k, v in expected.items() if k < ids}
        if kind == 'lazy':
            # And where each pipe's points are read before the next
            out = held
            for step in steps:
                out = out.pipe(step)
                len(out)
            assert _written(out) == {k: v for k, v in expected.items() if k < ids}

    # A moved time is in the zone too
    name = 'datetime_start'
    moved = held.pipe(_with(**{name: lambda x: x - timedelta(minutes=5)}))
    for x in moved:
        if x.dt is not None:
            before = fc[x.properties['id']].dt.start
            assert x.dt.start == before - timedelta(minutes=5)
            assert x.dt.start.utcoffset() == before.utcoffset()


def test_the_zone_a_table_is_written_in():
    """A zone with a name is the column's, a row without a time or not; a fixed offset has none, so it is UTC"""
    zoned = _zoned()
    for name, zone in (
        ('a zone, and a missing time', 'Europe/Paris'), ('a zone object for each row', 'Europe/Paris'),
        ('an offset for each row', 'UTC'),
    ):
        assert zoned[name].to_polars().schema['datetime_start'] == pl.Datetime('us', zone)
        assert zoned[name].as_frame('polars').to_polars().schema['datetime_start'] == pl.Datetime('us', zone)
        assert str(zoned[name].to_pandas()['datetime_start'].dt.tz) == zone


def test_the_limit_of_rows_in_several_zones():
    """
    A frame's column has one zone, so such rows are handed as UTC. The zones
    are known again only where no row changed: the instants are always right
    """
    shapes = [GeoPoint(Coordinate(1.0 + i, 2.0), dt=_T0.astimezone(x)) for i, x in enumerate((timezone.utc, _PARIS))]
    held = FeatureCollection(shapes).as_frame('polars')
    for out in (held.pipe(lambda d: d.reverse()), held.lazy().pipe(lambda d: d.reverse())):
        assert [x.dt.start for x in out] == [_T0, _T0]
        assert [x.dt.start.tzinfo.utcoffset(None) for x in out] == [timedelta(0)] * 2


# ---------------------------------------------------------------- 2. column order, Z and M


@pytest.mark.parametrize('dims', ['XY', 'XYZ', 'XYM', 'XYZM'])
def test_the_order_of_the_columns_means_nothing(kind, dims):
    fc = FeatureCollection(_coordinates(dims)).as_frame('pandas' if kind == 'pandas' else 'polars')
    fc = fc.lazy() if kind == 'lazy' else fc

    def _reordered(names):
        return lambda d: d[names(list(d.columns))] if kind == 'pandas' else d.select(names(d.collect_schema().names()))

    for names in (lambda x: x[::-1], sorted, lambda x: [*x[-3:], *x[:-3]], lambda x: [*x[2:], *x[:2]]):
        out = fc.pipe(_reordered(names))
        assert out == fc and [x.coordinate for x in out] == [x.coordinate for x in fc]
        assert [x.properties for x in out] == [x.properties for x in fc]
        assert out.pipe(lambda d: d) == fc


def test_z_and_m_are_read_from_the_columns_they_were_handed_in(kind):
    def _fc(dims, **more):
        shapes = _coordinates(dims)
        fc = FeatureCollection([GeoPoint(x.coordinate, dt=x.dt, properties={**x.properties, **more}) for x in shapes])
        fc = fc.as_frame('pandas' if kind == 'pandas' else 'polars')
        return fc.lazy() if kind == 'lazy' else fc

    out = _fc('XYZM').pipe(_with(z=lambda z: z + 100))
    assert [x.coordinate.z for x in out] == [100 + i * 1.5 for i in range(_N)]
    assert [x.coordinate.m for x in out] == [i / 3 for i in range(_N)]

    # Dropped: points without it
    out = _fc('XYZM').pipe(lambda d: d.drop(columns='z') if kind == 'pandas' else d.drop('z'))
    assert [(x.coordinate.z, x.coordinate.m) for x in out] == [(None, i / 3) for i in range(_N)]

    # New: a property, as it is in a frame read by from_polars before geometry_type
    out = _fc('XY').pipe(_with(z=5.0)).pipe(lambda d: d)
    assert {x.coordinate.z for x in out} == {None} and {x.properties['z'] for x in out} == {5.0}

    # Missing in one row: a store holds Z in every row or none
    with pytest.raises(ValueError, match="row 0 has no 'z', and a point has Z in every row or none"):
        len(_fc('XYZ').pipe(
            (lambda d: d.assign(z=d['z'].where(d['id'] > 0))) if kind == 'pandas'
            else (lambda d: d.with_columns(pl.when(pl.col('id') > 0).then(pl.col('z'))))
        ))


def test_a_z_that_is_nan_is_a_value(kind):
    frame = pl.DataFrame({**_data(), 'geometry_type': ['GeoPoint'] * _N, 'z': [1.0, float('nan'), 3.0, 4.0, 5.0, 6.0]})
    fc = FeatureCollection.from_polars(frame.lazy() if kind == 'lazy' else frame, **_FIELDS)
    fc = fc.as_frame('pandas') if kind == 'pandas' else fc
    # (NaN is not equal to itself, so the shapes are not either)
    assert fc.pipe(lambda d: d)._shapes._source.geometries.z.tobytes() == fc._shapes._source.geometries.z.tobytes()
    worked_out = fc.pipe(_with(z=lambda z: z * 1.0))._shapes._source.geometries.z
    assert np.array_equal(worked_out, fc._shapes._source.geometries.z, equal_nan=True)
    out = fc.pipe(lambda d: d.head(3)).pipe(_with(id=lambda x: x + 1))
    assert np.array_equal([x.coordinate.z for x in out], [1.0, np.nan, 3.0], equal_nan=True)


# ---------------------------------------------------------------- 3. times


def test_a_changed_time_is_the_rows_time(kind):
    day = timedelta(days=1)
    assert [x.dt.start for x in _held(kind).pipe(_with(t=lambda t: t + day))] == [x + day for x in _data()['t']]
    two = _held(kind, fields=_TWO, e=_ENDS)
    out = two.pipe(_with(e=lambda e: e + day))
    assert [(x.dt.start, x.dt.end) for x in out] == [(a, b + day) for a, b in zip(_data()['t'], _ENDS)]
    truncated = _held(kind).pipe(_with(t=lambda t: t.dt.floor('h') if kind == 'pandas' else t.dt.truncate('1h')))
    assert [x.dt.start for x in truncated] == [x.replace(minute=0) for x in _data()['t']]
    # In another zone: the same instants, in it
    out = _held(kind).pipe(_with(t=lambda t: t.dt.tz_convert('Asia/Tokyo') if kind == 'pandas'
                                 else t.dt.convert_time_zone('Asia/Tokyo')))
    for later in (out, out.pipe(lambda d: d), out.pipe(lambda d: d).pipe(lambda d: d)):
        assert [x.dt.start for x in later] == _data()['t'] and str(later[0].dt.start.tzinfo) == 'Asia/Tokyo'


def test_rows_may_have_no_time(kind):
    fc = _held(kind, t=_GAPS)
    assert [x.dt is None for x in fc.pipe(lambda d: d)] == [True, False, False, False, True, False]
    gap = (lambda d: d.assign(t=d['t'].where(d['id'] > 2))) if kind == 'pandas' else (
        lambda d: d.with_columns(pl.when(pl.col('id') > 2).then(_T))
    )
    assert [x.dt is None for x in _held(kind).pipe(gap)] == [True] * 3 + [False] * 3
    # Every row's time missing, the column still there; it is one with no times from then on
    none = _held(kind).pipe(_with(t=lambda t: t.where(t.isna()) if kind == 'pandas' else pl.lit(None, dtype=pl.Datetime('us', 'UTC'))))
    assert {x.dt for x in none} == {None}
    assert len(none.pipe(_keep('id', 'lon', 'lat'))) == _N


def test_a_collection_without_times(kind):
    fields = {'lon_field': 'lon', 'lat_field': 'lat', 'time_start_field': 'when', 'time_end_field': 'when'}
    fc = _held(kind, fields=fields)
    out = fc.pipe(_keep('id', 'lon', 'lat'))
    assert {x.dt for x in out} == {None} and len(out) == _N
    # A column of the name its reader takes the times from is one, as to that reader
    out = fc.pipe(_with(when=_T0))
    assert {x.dt.start for x in out} == {_T0}
    assert {x.dt.end for x in out.pipe(lambda d: d)} == {_T0}
    # Only a start, or only an end, is both
    fields = {'lon_field': 'lon', 'lat_field': 'lat', 'time_start_field': 'a', 'time_end_field': 'b'}
    for name in 'ab':
        out = _held(kind, fields=fields).pipe(_with(**{name: _T0})).pipe(lambda d: d.head(2))
        assert [(x.dt.start, x.dt.end) for x in out] == [(_T0, _T0)] * 2
    with pytest.raises(ValueError, match="whose 'when' column holds .*, not datetimes"):
        fc.pipe(_with(when='noon'))


@pytest.mark.parametrize('cls', [FeatureCollection, Track])
def test_a_dropped_time_column_raises(kind, cls):
    with pytest.raises(ValueError, match=r"without 't'\..*must keep the columns.*to_(polars|pandas)\(\)"):
        _held(kind, cls).pipe(_keep('id', 'lon', 'lat'))
    two = _held(kind, cls, fields=_TWO, e=_ENDS)
    with pytest.raises(ValueError, match="without 'e'"):
        two.pipe(_keep('id', 'lon', 'lat', 't'))


def test_an_end_before_its_start_raises(kind):
    fc = _held(kind, fields=_TWO, e=_ENDS)
    with pytest.raises(ValueError, match="end date .* must not be less than start date .*the times are in 't' and 'e'"):
        len(fc.pipe(_with(t=lambda t: t + timedelta(hours=1))))
    if kind == 'lazy':
        with pytest.raises(ValueError, match="a row has its end time before its start .the times are in 't' and 'e'"):
            fc.pipe(_with(t=lambda t: t + timedelta(hours=1))).to_polars(lazy=True).collect()


_OTHER_TYPES = {
    'milliseconds': lambda x: x.dt.cast_time_unit('ms'), 'nanoseconds': lambda x: x.dt.cast_time_unit('ns'),
    'another zone': lambda x: x.dt.convert_time_zone('America/New_York'),
    'no zone': lambda x: x.dt.replace_time_zone(None),
    'all three': lambda x: x.dt.convert_time_zone('Asia/Tokyo').dt.cast_time_unit('ns'),
    'the same type': lambda x: x,
}


@pytest.mark.parametrize('other', list(_OTHER_TYPES))
@pytest.mark.parametrize('typed,gone', [('t', 'e'), ('t', 't'), ('e', 'e'), ('e', 't')])
@pytest.mark.parametrize('cls', [FeatureCollection, Track])
def test_a_missing_endpoint_is_the_other_one_whatever_their_types(cls, typed, gone, other):
    """Filled in before the next pipe sees it, on a plan as on a DataFrame, to the microsecond"""
    # A time in July, where the zones differ from UTC, with digits below a millisecond where it is not retyped
    def _change(d):
        d = d.with_columns(pl.col('t', 'e') + pl.duration(days=181) + pl.duration(milliseconds=1))
        d = d.with_columns(pl.col('e' if typed == 't' else 't') + pl.duration(microseconds=7 if typed == 't' else -7))
        return d.with_columns(
            pl.when(pl.col('id') % 3 != 1).then(pl.col(gone)).alias(gone)
        ).with_columns(_OTHER_TYPES[other](pl.col(typed)))

    def _instants(fc):
        return {x.properties['id']: (x.dt._start, x.dt._end) for x in fc}

    ends = [x.replace(microsecond=0) for x in _ENDS]
    eager, lazy = (_polars(cls, x, _TWO, e=ends).pipe(_change) for x in (False, True))
    expected = _instants(eager)
    assert expected[1][0] == expected[1][1] and expected[0][0] < expected[0][1]
    for step in (
        lambda d: d, lambda d: d.filter(pl.col('t').is_not_null() & pl.col('e').is_not_null()),
        lambda d: d.filter(pl.col('t').dt.epoch('us') == pl.col('e').dt.epoch('us')),
        lambda d: d.sort(gone, nulls_last=True),
    ):
        assert _instants(lazy.pipe(step)) == _instants(eager.pipe(step))
        assert len(lazy.pipe(step).collect()) == len(eager.pipe(step))
    tables = eager.to_polars(), lazy.to_polars(lazy=True).collect()
    for name in ('t', 'e'):
        assert not tables[1][name].null_count()
        assert tables[0][name].to_physical().to_list() == tables[1][name].to_physical().to_list()
    assert _instants(lazy) == expected


@pytest.mark.parametrize('cls', [FeatureCollection, Track])
@pytest.mark.parametrize('gone', ['t', 'e'])
def test_an_endpoint_no_row_has_is_the_other_one(cls, gone):
    paris = [x.astimezone(_PARIS) for x in _data()['t']]
    tables = []
    for lazy in (False, True):
        out = _polars(cls, lazy, _TWO, t=paris, e=paris).pipe(_with(**{gone: None})).pipe(lambda d: d)
        tables.append(out.to_polars())
        assert [(x.dt.start, x.dt.end) for x in out] == [(x, x) for x in paris]
    assert_frame_equal(*tables)


def test_a_column_that_is_not_of_times_raises_at_the_call(kind):
    for value in ('noon', 5):
        with pytest.raises(ValueError, match="'t' column holds .*, not datetimes. It holds the points' times"):
            _held(kind).pipe(_with(t=value))


def test_a_pandas_time_column_of_objects():
    fc = _pandas()
    assert [x.dt for x in fc.pipe(lambda d: d.assign(t=d['t'].astype(object)))] == [x.dt for x in fc]
    assert {x.dt for x in fc.pipe(lambda d: d.assign(t=None))} == {None}
    with pytest.raises(ValueError, match="'t' column holds str, not datetimes"):
        fc.pipe(lambda d: d.assign(t=pd.Series([_T0] * 5 + ['noon'], dtype=object)))


_START_ONLY = {'lon_field': 'lon', 'lat_field': 'lat', 'time_start_field': 't'}
_END_ONLY = {'lon_field': 'lon', 'lat_field': 'lat', 'time_end_field': 't'}


@pytest.mark.parametrize('fields,other', [(_START_ONLY, 'datetime_end'), (_END_ONLY, 'datetime_start')])
@pytest.mark.parametrize('cls', [FeatureCollection, Track])
def test_a_source_with_one_time_column_is_handed_one(kind, cls, fields, other):
    fc = _held(kind, cls, fields)
    seen = []

    def _seen(d):
        seen.append(d.collect_schema().names() if kind == 'lazy' else list(d.columns))
        return d

    # On every pipe, whichever were called before and whether or not the points were read
    out = fc.pipe(_seen).pipe(_with(speed=1.0)).pipe(_seen)
    _matched(out)
    out.pipe(_seen)
    fc[1:4].pipe(_seen)
    assert len(seen) == 4 and all('t' in x and other not in x for x in seen)

    # It may be moved either way, and its rows are instants still
    for step in (timedelta(hours=1), timedelta(hours=-1)):
        moved = fc.pipe(_with(t=lambda t, s=step: t + s))
        assert [(x.dt.start, x.dt.end) for x in moved] == [(x + step, x + step) for x in _data()['t']]
    _matched(fc.pipe(_keep('id', 'lon', 'lat', 't')))
    with pytest.raises(ValueError, match="without 't'"):
        fc.pipe(_keep('id', 'lon', 'lat'))

    # The table has both, as before
    assert other in fc.to_polars().columns and other in out.to_polars().columns
    if kind == 'lazy':
        assert other in fc.pipe(lambda d: d).to_polars(lazy=True).collect_schema()
        assert_frame_equal(fc.pipe(lambda d: d).to_polars(lazy=True).collect(), fc.to_polars())


def test_the_other_endpoint_can_be_added(kind):
    """A new column of the name its reader takes it from is the end, and one a pipe must keep from then on"""
    fc = _held(kind, fields=_START_ONLY)
    if kind == 'pandas':
        out = fc.pipe(lambda d: d.assign(datetime_end=d['t'] + timedelta(hours=1)))
    else:
        out = fc.pipe(lambda d: d.with_columns(datetime_end=_T + timedelta(hours=1)))
    for held in (out, out.pipe(lambda d: d)):
        assert [x.dt.end - x.dt.start for x in held] == [timedelta(hours=1)] * _N
    with pytest.raises(ValueError, match="without 'datetime_end'"):
        out.pipe(_keep('id', 'lon', 'lat', 't'))


@pytest.mark.parametrize('kind', ['eager', 'pandas'])
def test_an_end_added_in_place_is_handed(kind):
    fc = _held(kind, fields=_START_ONLY)
    fc.append(GeoPoint(Coordinate(1.0, 2.0), dt=TimeInterval(_T0, _ENDS[3]), properties={'id': 6, 'speed': 1.0}))
    out = fc.pipe(lambda d: d)
    assert (out[6].dt.start, out[6].dt.end) == (_T0, _ENDS[3])
    assert out == fc


def test_a_lazy_track_with_no_time_in_any_row():
    track = _polars(Track, lazy=True).pipe(_with(t=None))
    for need in (len, lambda x: len(x.pipe(lambda d: d)), lambda x: x.collect()):
        with pytest.raises(ValueError, match="row 0 has no 't', and every row of a Track needs a time"):
            need(track)
    # One a later pipe gives them is theirs
    _matched(track.pipe(lambda d: d.with_columns(t=pl.lit(_T0) + pl.duration(minutes=17) * pl.col('id'))))


# ---------------------------------------------------------------- 4. the points are checked


def _one(column, value):
    """A function that puts value in the column of the row whose id is 3"""
    def _function(d):
        if isinstance(d, pd.DataFrame):
            return d.assign(**{column: d[column].where(d['id'] != 3, value)})
        return d.with_columns(pl.when(pl.col('id') == 3).then(pl.lit(value, dtype=pl.Float64)).otherwise(pl.col(column))
                              .alias(column))
    return _function


_NEEDS = {
    'len': len,
    'a shape': lambda fc: fc[0],
    'bounds': lambda fc: fc.bounds,
    'a filter': lambda fc: fc.filter_by_dt(TimeInterval(_T0, _T0)),
    'an intersection': lambda fc: fc.filter_by_intersection(GeoBox(Coordinate(0.0, 60.0), Coordinate(60.0, 0.0))),
    'collect': lambda fc: fc.collect() if hasattr(fc, 'collect') else fc,
    'to_polars': lambda fc: fc.to_polars(),
    'to_geojson': lambda fc: fc.to_geojson(),
    'a later pipe': lambda fc: len(fc.pipe(lambda d: d.head(5))),
}

_BAD = [
    ('lat', 90.0000001, r"row 3's 'lat' is 90\.0000001, and a latitude is from -90 to 90"),
    ('lat', -91.0, r"row 3's 'lat' is -91\.0, and a latitude is from -90 to 90"),
    ('lat', float('inf'), r"row 3's 'lat' is inf, and a coordinate may not be NaN or infinite"),
    ('lon', float('-inf'), r"row 3's 'lon' is -inf, and a coordinate may not be NaN or infinite"),
    ('lon', None, r"row 3 has no 'lon', and every row needs a point"),
    ('lat', None, r"row 3 has no 'lat', and every row needs a point"),
]


@pytest.mark.parametrize('column,value,message', _BAD)
def test_a_row_that_is_not_a_point_raises(kind, column, value, message):
    message = f'The frame returned to pipe cannot be read as points: {message}. For a summary'
    if kind != 'lazy':
        with pytest.raises(ValueError, match=message):
            _held(kind).pipe(_one(column, value))
        return
    out = _held(kind).pipe(_one(column, value))
    for need in _NEEDS.values():
        with pytest.raises(ValueError, match=message):
            need(out)


def test_nan_is_not_a_coordinate(polars_fc):
    with pytest.raises(ValueError, match="row 3's 'lon' is nan, and a coordinate may not be NaN or infinite"):
        len(polars_fc.pipe(_one('lon', float('nan'))))


def test_a_lazy_error_names_the_rule_and_nothing_of_ours():
    fc = _polars(lazy=True)
    for change, need, text in (
        (_one('lat', 95.0), len, "row 3's 'lat' is 95.0, and a latitude is from -90 to 90"),
        (_one('lat', 95.0), lambda x: x.to_polars(lazy=True).collect(), "'lat' holds a value that is not a finite latitude"),
        (_one('lon', None), lambda x: x.to_polars(lazy=True).collect(), "'lon' holds a value that is not a finite longitude"),
        (lambda d: d.shift(1), lambda x: x.collect(), "row 0 has no 'lon'"),
    ):
        with pytest.raises(ValueError) as caught:
            need(fc.pipe(change))
        shown = str(caught.value)
        assert text in shown and 'returned to pipe' in shown
        assert not any(x in shown for x in ('__', 'gs_', 'guard', 'store', 'struct', 'geostructures'))


def test_a_column_that_is_not_of_numbers_raises_at_the_call(kind):
    for name, what in (('lon', 'longitudes'), ('lat', 'latitudes')):
        for value in ('10.5', True):
            with pytest.raises(ValueError, match=f"'{name}' column holds .*, not numbers. It holds the points' {what}"):
                _held(kind).pipe(_with(**{name: value}))
    # Whole numbers are
    assert {x.coordinate.longitude for x in _held(kind).pipe(_with(lon=7))} == {7.0}


def test_a_pandas_column_of_objects():
    fc = _pandas()
    out = fc.pipe(lambda d: d.assign(lon=d['lon'].astype(object)))
    assert out == fc
    with pytest.raises(ValueError, match="'lon' column holds complex128, not numbers"):
        fc.pipe(lambda d: d.assign(lon=d['lon'] * 1j))
    for value, name in (('x', 'str'), (True, 'bool'), (1j, 'complex')):
        with pytest.raises(ValueError, match=f"'lon' column holds {name}, not numbers"):
            fc.pipe(lambda d, v=value: d.assign(lon=pd.Series([1.0] * 5 + [v], dtype=object)))
    with pytest.raises(ValueError, match="row 5 has no 'lon'"):
        fc.pipe(lambda d: d.assign(lon=pd.Series([1.0] * 5 + [None], dtype=object)))


def test_moved_points_are_where_the_function_put_them(kind):
    out = _held(kind).pipe(_with(lon=lambda x: x + 1, lat=lambda x: x.round(0)))
    assert [x.coordinate for x in out] == [Coordinate(11.25 + i, round(50.25 + i)) for i in range(_N)]
    # Past 180 it wraps, as from_polars wraps it
    out = _held(kind).pipe(_with(lon=lambda x: x + 180))
    assert np.allclose([x.coordinate.longitude for x in out], [-169.75 + i for i in range(_N)])
    assert out.to_polars()['lon'].to_list() == [x.coordinate.longitude for x in out]
    swapped = _held(kind).pipe(
        lambda d: d.rename(columns={'lon': 'lat', 'lat': 'lon'}) if kind == 'pandas' else d.rename({'lon': 'lat', 'lat': 'lon'})
    )
    assert swapped[0].coordinate == Coordinate(50.25, 10.25)


@pytest.mark.parametrize('reader', ['eager', 'lazy', 'pandas'])
def test_where_a_reader_and_pipe_differ(reader):
    """A reader puts a latitude past 90 over the pole; pipe raises. They agree on everything else"""
    assert _held(reader, lat=[95.0] * _N)[0].coordinate.latitude == 85.0
    assert _held(reader, lon=[190.0] * _N)[0].coordinate.longitude == -170.0
    with pytest.raises(ValueError):
        len(_held(reader, lat=[float('nan')] * _N))


def test_a_geometry_type_that_is_not_a_point_raises(polars_fc):
    kinds = pl.Enum(['GeoPoint', 'GeoBox'])
    with pytest.raises(ValueError, match="row 3's 'geometry_type' is 'GeoBox', and only 'GeoPoint' is read"):
        len(polars_fc.pipe(lambda d: d.with_columns(
            geometry_type=pl.when(pl.col('id') == 3).then(pl.lit('GeoBox')).otherwise(pl.lit('GeoPoint')).cast(kinds)
        )))
    # Dropped, or as text, it is a table of points
    _matched(polars_fc.pipe(lambda d: d.drop('geometry_type')))
    _matched(polars_fc.pipe(lambda d: d.with_columns(pl.col('geometry_type').cast(pl.String))))


def test_the_lazy_table_checks_what_collect_does():
    fc = FeatureCollection(_coordinates('XYZM')).as_frame('polars').lazy()
    for change, message in (
        (lambda d: d.with_columns(z=pl.when(pl.col('id') != 1).then(pl.col('z'))), "'z' has no value in a row"),
        (lambda d: d.with_columns(m=pl.lit(None)), "'m' has no value in a row"),
        (lambda d: d.with_columns(geometry_type=pl.lit('GeoPolygon')), "'geometry_type' has a row that is not 'GeoPoint'"),
        (lambda d: d.with_columns(geometry_type=pl.lit('Point')), "'geometry_type' has a row that is not 'GeoPoint'"),
        (lambda d: d.with_columns(geometry_type=pl.lit(None)), "'geometry_type' has a row that is not 'GeoPoint'"),
    ):
        out = fc.pipe(change)
        with pytest.raises(ValueError, match=message):
            out.to_polars(lazy=True).collect()
        with pytest.raises(ValueError, match='cannot be read as points'):
            out.collect()
        with pytest.raises(ValueError, match='cannot be read as points'):
            out.pipe(lambda d: d).collect()
    text = fc.pipe(lambda d: d.with_columns(pl.col('geometry_type').cast(pl.String)))
    assert_frame_equal(text.to_polars(lazy=True).collect(), fc.to_polars())


# ---------------------------------------------------------------- 5. lazy chains


@pytest.mark.parametrize('by', [20, 175, 190, -190, 360, 530, -545, 1000.5, -72000, 1e9])
@pytest.mark.parametrize('read', [False, True])
def test_a_lazy_chain_wraps_a_longitude_as_an_eager_one_does(by, read):
    steps = {
        'a filter': lambda d: d.filter(_LON < 0), 'a sort': lambda d: d.sort('lon'),
        'data from it': lambda d: d.with_columns(east=_LON, half=_LON.cast(pl.Int64)), 'none': lambda d: d,
    }
    for name, step in steps.items():
        found = []
        for fc in (_polars(), _polars(lazy=True)):
            fc = fc.pipe(lambda d: d.with_columns(_LON + by))
            if read:
                len(fc)
            fc = fc.pipe(step)
            found.append((fc.to_polars(), [x.coordinate for x in fc]))
        assert_frame_equal(found[0][0], found[1][0], check_exact=True)
        assert found[0][1] == found[1][1], name


def test_the_wrap_in_a_plan_is_the_one_a_coordinate_makes():
    edges = [k * 180.0 + x for k in range(-8, 9) for x in (0.0, 0.1, -0.1)]
    values = [y for x in edges for y in (np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf))]
    values += [-0.0, 5e-324, -1e-17, 123456789.123, -9.87e13, *np.random.default_rng(0).uniform(-2000, 2000, 5000)]
    out = pl.DataFrame({'x': values}).select(_polars_io._wrapped(pl, 'x')).to_series().to_numpy()
    assert out.tobytes() == np.array([Coordinate(float(x), 0.0).longitude for x in values]).tobytes()


def _five(fc, n=5):
    steps = [
        lambda d: d.with_columns(knots=pl.col('speed') * 1.944), lambda d: d.filter(pl.col('speed') > 1),
        lambda d: d.sort('speed'), lambda d: d.with_columns(_LON + 1), lambda d: d.head(4),
    ]
    for step in steps[:n]:
        fc = fc.pipe(step)
    return fc


@pytest.mark.parametrize('n', [1, 3, 5])
def test_adjacent_pipes_are_one_plan(runs, n):
    fc = _polars(lazy=True)
    runs.clear()
    out = _five(fc, n)
    assert not runs and '_pending' in out.__dict__ and '_shapes' not in out.__dict__
    # The points and times are read in one run of their columns alone, and the data in one more
    expected = _five(_polars(), n)
    assert len(out) == len(expected)
    assert [set(x) for x in runs] == [{'lon', 'lat', 't', 'geometry_type'}]
    assert out == expected
    assert len(runs) == 2

    # collect() runs the whole plan, once
    out = _five(fc, n)
    runs.clear()
    assert out.collect() == expected and len(runs) == 1
    out.to_polars()
    assert len(runs) == 2 and '_pending' in out.__dict__
    # And the lazy output is a plan still
    assert_frame_equal(out.to_polars(lazy=True).collect(), expected.to_polars())
    assert len(runs) == 2


@pytest.mark.parametrize('name', [x for x in _NEEDS if x not in ('collect', 'to_polars', 'a later pipe')])
def test_what_needs_the_points_builds_them_once(runs, name):
    fc = _five(_polars(lazy=True), 3)
    runs.clear()
    _NEEDS[name](fc)
    assert '_pending' not in fc.__dict__
    points = [x for x in runs if 'lon' in x]
    len(fc)
    assert len(points) == 1 and [x for x in runs if 'lon' in x] == points


def test_a_pipe_after_the_points_are_read(runs):
    fc = _polars(lazy=True).pipe(lambda d: d.filter(pl.col('speed') > 2))
    assert len(fc) == 4
    out = fc.pipe(lambda d: d.with_columns(_LON + 1))
    assert '_pending' in out.__dict__
    assert out == _polars().pipe(lambda d: d.filter(pl.col('speed') > 2)).pipe(lambda d: d.with_columns(_LON + 1))
    _matched(fc, [0, 2, 4, 5])


def test_a_lazy_pipe_runs_nothing_and_pickles():
    ran = []

    def _seen(values):
        ran.append(len(values))
        return values

    _polars(lazy=True).pipe(
        lambda d: d.with_columns(pl.col('speed').map_batches(_seen, return_dtype=pl.Float64))
    )
    assert not ran
    out = _polars(lazy=True).pipe(lambda d: d.filter(pl.col('speed') > 2))
    _matched(pickle.loads(pickle.dumps(out)), [0, 2, 4, 5])


# ---------------------------------------------------------------- what is not a frame of points


def test_no_return_raises(kind):
    fc = _held(kind)
    with pytest.raises(TypeError, match='returned None.*missing its return statement'):
        fc.pipe(lambda d: None)
    _matched(fc)


_OTHER_KINDS = {
    'lazy to eager': ('lazy', lambda d: d.collect(), 'returned a Polars DataFrame.*given a Polars LazyFrame.*Return a LazyFrame'),
    'eager to lazy': ('eager', lambda d: d.lazy(), r'returned a Polars LazyFrame.*given a Polars DataFrame.*lazy\(\)'),
    'Polars to pandas': (
        'eager', lambda d: pd.DataFrame(d.to_dict(as_series=False)), 'returned a pandas DataFrame.*Return the kind',
    ),
    'pandas to Polars': (
        'pandas', lambda d: pl.DataFrame({'a': [1]}), 'returned a Polars DataFrame.*given a pandas DataFrame',
    ),
    'a Polars Series': ('eager', lambda d: d['speed'], r'returned a Polars Series.*For a summary.*to_polars\(\)'),
    'a pandas Series': ('pandas', lambda d: d['speed'], r'returned a pandas Series.*For a summary.*to_pandas\(\)'),
    'a number': ('eager', lambda d: d.height, 'returned an int.*given a Polars DataFrame'),
    'a group': ('eager', lambda d: d.group_by('id'), 'returned a Polars GroupBy'),
    'a dict': ('pandas', lambda d: {}, 'returned a dict'),
    'a tuple': ('lazy', lambda d: (d, 1), 'returned a tuple'),
}


@pytest.mark.parametrize('name', list(_OTHER_KINDS))
def test_what_is_not_the_kind_of_frame_given_raises(name):
    held, function, message = _OTHER_KINDS[name]
    fc = _held(held)
    with pytest.raises(TypeError, match=message):
        fc.pipe(function)
    _matched(fc)


def test_the_kind_is_changed_on_the_collection_instead():
    def _fast(d):
        return d.filter(pl.col('speed') > 2)

    for out in (_polars(lazy=True).pipe(_fast).collect(), _polars(lazy=True).collect().pipe(_fast),
                _polars().lazy().pipe(_fast), _polars().pipe(_fast).lazy()):
        _matched(out, [0, 2, 4, 5])


def test_columns_that_must_stay(kind):
    fc = _held(kind)
    output = 'to_pandas' if kind == 'pandas' else 'to_polars'
    with pytest.raises(ValueError, match=(
        rf"returned a frame without 'lon', 'lat', 't'\. .* it must keep the columns they are in\. "
        rf'For a summary or a reshape, use {output}\(\) and work on the frame it gives\.'
    )):
        fc.pipe(_keep('id', 'speed'))
    with pytest.raises(ValueError, match="without 'lat'"):
        fc.pipe(_keep('id', 'lon', 't'))
    # Every other may go
    out = fc.pipe(_keep('t', 'lat', 'lon'))
    assert out[0].properties == {'datetime_start': _T0, 'datetime_end': _T0} and len(out) == _N


def test_repeated_columns_raise():
    with pytest.raises(ValueError, match=r"repeated column names \('lon'\); they must be unique"):
        _pandas().pipe(lambda d: pd.concat([d, d[['lon']]], axis=1))


def test_the_functions_arguments():
    assert len(_polars().pipe(lambda d, n, tail: d.tail(n) if tail else d, 3, tail=True)) == 3
    # pandas' own form: the keyword the frame goes to
    assert len(_pandas().pipe((lambda n, d: d.head(n), 'd'), 2)) == 2


def test_a_collection_of_other_shapes_says_so():
    """A stored one (lines) and a list"""
    line = GeoLineString([Coordinate(1.0, 2.0), Coordinate(3.0, 4.0)])
    stored = FeatureCollection.from_ragged_array(1, np.array([[1.0, 2.0], [3.0, 4.0]]), [np.array([0, 2])])
    for fc in (stored, FeatureCollection([line]), FeatureCollection([line, GeoPoint(Coordinate(1.0, 2.0))])):
        with pytest.raises(AttributeError, match=(
            r'^pipe\(\) needs a frame, and this FeatureCollection holds none; pipe takes points only in this version, '
            r'and it holds other shapes \(lines, polygons and the rest are to follow\); use '
            r"to_polars\(geometry_as='wkt'\) or to_pandas\(\) for a table of it$"
        )):
            fc.pipe(lambda d: d)
    with pytest.raises(AttributeError, match=r"use fc\.as_frame\('polars'\) or fc\.as_frame\('pandas'\) first$"):
        FeatureCollection([GeoPoint(Coordinate(1.0, 2.0))]).pipe(lambda d: d)


def test_a_changed_collection_hands_its_own_points():
    for fc in (_polars(), _pandas()):
        fc[0] = GeoPoint(Coordinate(-5.0, 6.0), dt=fc[0].dt, properties=fc[0].properties)
        out = fc.pipe(lambda d: d.head(2))
        assert out[0].centroid == Coordinate(-5.0, 6.0)


@pytest.mark.skipif(pd.__version__ >= '3', reason='pandas 3 always copies on write')
@pytest.mark.parametrize('copy_on_write', [False, True])
def test_a_function_changing_its_frame_in_place_leaves_the_callers_alone(copy_on_write):
    def _written(d):
        d.loc[0, 'speed'] = 99.0
        d.loc[0, 't'] = datetime(2024, 1, 1)
        d.loc[0, 'lon'] = 7.0
        d.sort_values('speed', inplace=True)
        return d

    naive = [x.replace(tzinfo=None) for x in _data()['t']]
    with pd.option_context('mode.copy_on_write', copy_on_write):
        frame = pd.DataFrame({**_data(), 't': naive})
        frame['t'] = frame['t'].astype('datetime64[us]')
        before = frame.copy()
        fc = FeatureCollection.from_pandas(frame, **_FIELDS)
        out = fc.pipe(_written)
        assert [x.properties['id'] for x in out] == [1, 3, 5, 2, 4, 0]
        assert (out[-1].coordinate.longitude, out[-1].dt.start) == (7.0, datetime(2024, 1, 1, tzinfo=timezone.utc))
        _matched(fc)
        pd.testing.assert_frame_equal(frame, before)


# ---------------------------------------------------------------- summaries and reshapes (QA of phase 4.5r)


def _groups(n, kind):
    """n points in 100 groups, held in the kind of frame named, and the frame a function is given"""
    ids = np.arange(n)
    data = {'g': ids % 100, 'speed': (ids * 37 % n) * 1.0, 'lon': ids % 360 - 180.0, 'lat': ids % 181 - 90.0}
    if kind == 'pandas':
        fc = FeatureCollection.from_pandas(pd.DataFrame(data), lon_field='lon', lat_field='lat')
        return fc, pd.DataFrame(data)
    frame = pl.DataFrame(data)
    fc = FeatureCollection.from_polars(frame.lazy() if kind == 'lazy' else frame, lon_field='lon', lat_field='lat')
    return fc, fc.to_polars()


@pytest.mark.parametrize('n', [999, 1000, 1001, 5000])
@pytest.mark.parametrize('how', ['max', 'min', 'first', 'mean'])
def test_a_group_summary_is_the_bare_frames(kind, n, how):
    """
    Each group's greatest longitude and greatest latitude are a point, which
    may be one no row had: what pipe's documentation warns of
    """
    def _summary(d):
        if kind == 'pandas':
            return getattr(d.groupby('g', as_index=False), how)()
        if how == 'mean':
            return d.group_by('g').agg(pl.col('speed', 'lon', 'lat').mean()).sort('g')
        return getattr(d.group_by('g'), how)().sort('g')

    fc, bare = _groups(n, kind)
    out = fc.pipe(_summary)
    assert type(out) is FeatureCollection and len(out) == 100
    expected = _summary(bare)
    assert [x.coordinate.longitude for x in out] == expected['lon'].to_list()
    assert [x.coordinate.latitude for x in out] == expected['lat'].to_list()
    assert [x.properties['speed'] for x in out] == expected['speed'].to_list()
    if how == 'max':
        observed = {(x.coordinate.longitude, x.coordinate.latitude) for x in fc}
        assert any((x.coordinate.longitude, x.coordinate.latitude) not in observed for x in out)


@pytest.mark.parametrize('name', [
    'a named summary', 'unpivot', 'a frame of counts', 'a spread', 'one row of greatest values', 'a column pick',
    'a filter, then a column pick', 'columns of one type', 'the points in one column', 'no rows, then a summary',
])
def test_a_summary_without_the_points_raises_and_is_the_tools_on_its_output(kind, name):
    polars = {
        'a named summary': lambda d: d.group_by('g').agg(pl.col('speed').max()),
        'unpivot': lambda d: d.select('g', 'speed', 'lon', 'lat').unpivot(index='g'),
        'a frame of counts': lambda d: d.group_by('g').len(),
        'a spread': lambda d: d.group_by('g').agg(pl.col('speed').std()),
        'one row of greatest values': lambda d: d.select(pl.col('speed').max()),
        'a column pick': lambda d: d.select('g', 'speed'),
        'a filter, then a column pick': lambda d: d.filter(pl.col('speed') > 3).select('g', 'speed'),
        'columns of one type': lambda d: d.select(pl.col(pl.Int64)),
        'the points in one column': lambda d: d.select(pl.concat_list('lon', 'lat').alias('at')),
        'no rows, then a summary': lambda d: d.head(0).group_by('g').agg(pl.col('speed').max()),
    }
    pandas = {
        'a named summary': lambda d: d.groupby('g', as_index=False)['speed'].max(),
        'unpivot': lambda d: d.melt(id_vars='g'),
        'a frame of counts': lambda d: d['g'].value_counts().reset_index(),
        'a spread': lambda d: d[['g', 'speed']].describe(),
        'one row of greatest values': lambda d: d[['speed']].max().to_frame(),
        'a column pick': lambda d: d[['g', 'speed']],
        'a filter, then a column pick': lambda d: d[d['speed'] > 3][['g', 'speed']],
        'columns of one type': lambda d: d.select_dtypes('int'),
        'the points in one column': lambda d: pd.DataFrame({'at': list(zip(d['lon'], d['lat']))}),
        'no rows, then a summary': lambda d: d.head(0).groupby('g', as_index=False)['speed'].max(),
    }
    fc, bare = _groups(1000, kind)
    function = (pandas if kind == 'pandas' else polars)[name]
    output = 'to_pandas' if kind == 'pandas' else 'to_polars'
    with pytest.raises(ValueError, match=rf"returned a frame without 'lon'.*use {output}\(\)"):
        fc.pipe(function)
    # What the message says to use instead gives the bare frame's answer
    if kind == 'pandas':
        table = fc.to_pandas().drop(columns='geometry').assign(lon=bare['lon'], lat=bare['lat'])
        pd.testing.assert_frame_equal(function(table), function(bare))
    else:
        assert_frame_equal(function(fc.to_polars()), function(bare), check_row_order=False)


def test_polars_own_error_comes_through():
    # A sum of an enum: the tool's error, about the tool's column
    fc = _groups(1000, 'eager')[0]
    with pytest.raises(pl.exceptions.InvalidOperationError, match='enum'):
        fc.pipe(lambda d: d.group_by('g').sum())
    out = fc.pipe(lambda d: d.filter(pl.col('g') == 0).select(pl.exclude('geometry_type').mean()))
    assert len(out) == 1


def test_a_pandas_column_pick_after_a_filter_or_a_sort_keeps_the_named_points():
    for change in (lambda d: d[d['speed'] > 3], lambda d: d.sort_values('speed'), lambda d: d):
        out = _pandas().pipe(lambda d, f=change: f(d)[['id', 'speed', 'lon', 'lat', 't']])
        _matched(out, change(pd.DataFrame(_data()))['id'].tolist())


# ---------------------------------------------------------------- each step on the bare frame


# STEP-2.md section 10's list: each step in Polars' syntax and in pandas', and
# the ids of the rows it gives (None for every row in order)
_JOINED = {'speed': [1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 'port': list('abcdefg')}
_STEPS = {
    'a new column': (
        lambda d, _: d.with_columns(knots=pl.col('speed') * 1.944),
        lambda d, _: d.assign(knots=d['speed'] * 1.944),
        None,
    ),
    'a filter': (
        lambda d, _: d.filter((pl.col('speed') > 2) & (_LON > 11)),
        lambda d, _: d.query('speed > 2 and lon > 11'),
        [2, 4, 5],
    ),
    'a sort': (
        lambda d, _: d.sort('speed'),
        lambda d, _: d.sort_values('speed'),
        [1, 3, 0, 5, 2, 4],
    ),
    'a left join that repeats a row': (
        lambda d, other: d.join(other, on='speed', how='left', maintain_order='left_right'),
        lambda d, other: d.merge(other, on='speed', how='left'),
        [0, 1, 1, 2, 3, 4, 5],
    ),
    'a slice': (
        lambda d, _: d.slice(1, 3),
        lambda d, _: d.iloc[1:4],
        [1, 2, 3],
    ),
    'a mask': (
        lambda d, _: d.filter(pl.Series([True, False, True, True, False, True])),
        lambda d, _: d[np.array([True, False, True, True, False, True])],
        [0, 2, 3, 5],
    ),
}
_STEPS['a chain of them all'] = (
    lambda d, other: _STEPS['a mask'][0](_STEPS['a new column'][0](d, other), other)
    .filter(pl.col('speed') > 1.5).sort('speed', descending=True)
    .join(other, on='speed', how='left', maintain_order='left_right').slice(0, 3),
    lambda d, other: _STEPS['a mask'][1](_STEPS['a new column'][1](d, other), other)
    .query('speed > 1.5').sort_values('speed', ascending=False)
    .merge(other, on='speed', how='left').iloc[0:3],
    [2, 5, 0],
)


@pytest.mark.parametrize('name', list(_STEPS))
def test_each_step_matches_the_bare_polars_frame(polars_fc, name):
    step, _, ids = _STEPS[name]
    lazy = polars_fc._shapes._source.properties.frame_calls.lazy
    other = pl.LazyFrame(_JOINED) if lazy else pl.DataFrame(_JOINED)
    out = polars_fc.pipe(step, other)
    assert type(out) is FeatureCollection
    _matched(out, ids)
    bare = step(pl.DataFrame(_data()), pl.DataFrame(_JOINED))
    held = out.collect() if lazy else out
    for column in bare.columns:
        assert held[column].equals(bare[column])
    _matched(polars_fc)


@pytest.mark.parametrize('name', list(_STEPS))
def test_each_step_matches_the_bare_pandas_frame_and_polars(_pandas_mode, name):
    polars_step, step, ids = _STEPS[name]
    frame = pd.DataFrame(_data())
    before = frame.copy()
    fc = FeatureCollection.from_pandas(frame, **_FIELDS)
    out = fc.pipe(step, pd.DataFrame(_JOINED))
    assert type(out) is FeatureCollection
    _matched(out, ids)
    bare = step(pd.DataFrame(_data()), pd.DataFrame(_JOINED))
    for column in bare.columns:
        assert out[column].tolist() == bare[column].tolist()
        assert out[column].index.equals(bare.index)
    assert _polars().pipe(polars_step, pl.DataFrame(_JOINED)).to_geojson() == out.to_geojson()
    _matched(fc)
    pd.testing.assert_frame_equal(frame, before)

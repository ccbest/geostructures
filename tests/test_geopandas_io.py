"""
Phase 3.6: geopandas, Shapely and ragged arrays onto the held form.
from_geopandas holds a frame of points as a pandas-held collection (the
attribute columns as a pandas frame, the points and times in their stores),
to_geopandas takes its data columns from the held data in bulk, in a fixed
order, and from_shapely and from_ragged_array hold points in the point store.
"""
# pylint: disable=protected-access
from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoBox, GeoPoint, Track
from geostructures import _geopandas_io
from geostructures._light_table import LightTable
from geostructures._pandas_io import _PandasRows
from geostructures._shapely_io import LazyPoints, LazyShapes, as_geometry_array

pd = pytest.importorskip('pandas')
gpd = pytest.importorskip('geopandas')
shapely = pytest.importorskip('shapely')
pl = pytest.importorskip('polars')

UTC = timezone.utc
T0 = pd.Timestamp('2024-01-01', tz='UTC')
HAS_M = hasattr(shapely, 'has_m')


def _kinds(n=60, z=False, seed=31):
    """
    A GeoDataFrame of n points with a column of every common kind (phase
    3.1's fourteen, and one of only None), and a start and an end time
    """
    rng = np.random.default_rng(seed)
    lons, lats = rng.uniform(-179, 179, n), rng.uniform(-89, 89, n)
    text = 'str' if int(pd.__version__.split('.', maxsplit=1)[0]) >= 3 else 'string'
    data = {
        'name': pd.Series([f'n{i % 7}' for i in range(n)], dtype=object),
        'name_str': pd.Series([f'n{i % 7}' if i % 5 else None for i in range(n)], dtype=text),
        'speed': rng.uniform(0, 25, n),
        'speed_nan': np.where(rng.random(n) < 0.2, np.nan, rng.uniform(0, 25, n)),
        'count': rng.integers(0, 1000, n),
        'count_na': pd.array(np.where(rng.random(n) < 0.2, None, rng.integers(0, 9, n)), dtype='Int64'),
        'flag': rng.random(n) < 0.5,
        'kind': pd.Categorical(np.array(['a', 'b', 'c'])[rng.integers(0, 3, n)]),
        'naive': pd.Timestamp('2024-01-01') + pd.to_timedelta(rng.integers(0, 1000, n), unit='h'),
        'zoned_paris': (T0 + pd.to_timedelta(rng.integers(0, 1000, n), unit='h')).tz_convert('Europe/Paris'),
        'gap': pd.to_timedelta(rng.integers(0, 100, n), unit='s'),
        'mixed': pd.Series([1 if i % 2 else 'x' for i in range(n)], dtype=object),
        'nones': pd.Series([None if i % 3 else 2.5 for i in range(n)], dtype=object),
        'all_none': pd.Series([None] * n, dtype=object),
        'datetime_start': T0 + pd.to_timedelta(rng.integers(0, 1000, n), unit='min'),
    }
    data['datetime_end'] = data['datetime_start'] + pd.Timedelta(minutes=5)
    geometry = shapely.points(lons, lats, rng.uniform(0, 100, n)) if z else shapely.points(lons, lats)
    return gpd.GeoDataFrame(data, geometry=geometry, crs='EPSG:4326')


def _with_a_line(df):
    """The same frame with its last geometry a line: read as before 3.6, a dict per row"""
    out = df.copy()
    out.loc[out.index[-1], out.geometry.name] = shapely.LineString([(0, 0), (1, 1)])
    return out


def _same(a, b):
    """Equal values of the same type (NaN equal to NaN)"""
    return type(a) is type(b) and (a == b or (a != a and b != b))  # pylint: disable=comparison-with-itself


def _assert_same_shapes(actual, expected, n):
    """The first n shapes equal, with their dt and properties equal in value and type"""
    for i in range(n):
        a, b = actual[i], expected[i]
        assert a == b
        assert a.dt == b.dt
        if a.dt is not None:
            assert a.dt.start.tzinfo == b.dt.start.tzinfo
        props_a, props_b = a.properties, b.properties
        assert list(props_a) == list(props_b)
        for key in props_a:
            assert _same(props_a[key], props_b[key]), (i, key, props_a[key], props_b[key])


def _old_data(fc, include_properties=None):
    """to_geopandas' data columns as built before 3.6: one dict per row, every key of any row"""
    rows = fc._row_properties()
    keys = include_properties or {k for row in rows for k in row}
    return pd.DataFrame([{key: row.get(key) for key in keys} for row in rows])


def _assert_as_before(fc, include_properties=None, crs=None):
    """to_geopandas equals what it gave before 3.6: columns as a set, values, types and CRS"""
    out = fc.to_geopandas(include_properties=include_properties, crs=crs)
    old = gpd.GeoDataFrame(
        data=_old_data(fc, include_properties), geometry=gpd.GeoSeries(out.geometry.values),
        crs='EPSG:4326' if crs is None else crs,
    )
    assert set(out.columns) == set(old.columns)
    pd.testing.assert_frame_equal(out, old[list(out.columns)])
    assert out.columns[-1] == 'geometry'
    assert out.crs == old.crs
    assert not [x for x in out.columns if str(x).startswith(('__row', '__gs_', 'gs_'))]
    return out


# ---------------------------------------------------------------- from_geopandas


@pytest.mark.parametrize('z', [False, True])
def test_from_geopandas_holds_points_as_pandas(z):
    df = _kinds(z=z)
    fc = FeatureCollection.from_geopandas(df)
    points = fc._shapes
    assert isinstance(points, LazyPoints)
    assert isinstance(points._source.properties, _PandasRows)
    assert points._source.properties.columns == [
        x for x in df.columns if x not in ('geometry', 'datetime_start', 'datetime_end')
    ]
    assert points.points.has_z is z
    assert not points.created().any()


@pytest.mark.parametrize('z', [False, True])
def test_from_geopandas_shapes_as_before(z):
    df = _kinds(z=z)
    expected = FeatureCollection.from_geopandas(_with_a_line(df))
    assert isinstance(expected._shapes, LazyShapes)
    actual = FeatureCollection.from_geopandas(df)
    _assert_same_shapes(actual, expected, len(df) - 1)
    # Read in bulk (iterating) as well as one row at a time
    _assert_same_shapes(list(FeatureCollection.from_geopandas(df)), list(expected), len(df) - 1)


def test_from_geopandas_times_as_before():
    n = 12
    rng = np.random.default_rng(3)
    base = {'geometry': shapely.points(rng.uniform(0, 10, (n, 2)))}
    zoned = [datetime(2024, 1, 1, tzinfo=ZoneInfo('Europe/Paris')) + timedelta(hours=i) for i in range(n)]
    frames = {
        'naive': {'t': pd.date_range('2024-01-01', periods=n, freq='h')},
        'zoned, missing': {'t': pd.Series(pd.date_range('2024-01-01', periods=n, freq='h', tz='Asia/Tokyo')).where(
            np.arange(n) % 4 > 0)},
        'nanoseconds': {'t': pd.Series(pd.to_datetime(['1969-12-31T23:59:59.9999995'] * n)).dt.tz_localize('UTC')},
        'objects, several zones': {'t': pd.Series(
            [x if i % 2 else x.astimezone(UTC) for i, x in enumerate(zoned)], dtype=object)},
        'strings': {'t': [f'2024-01-0{1 + i % 9}' for i in range(n)]},
    }
    for label, columns in frames.items():
        df = gpd.GeoDataFrame({**columns, 'u': columns['t'], 'k': np.arange(n)}, geometry=base['geometry'])
        for fields in (('t', 't'), ('t', 'u'), ('t', 'missing'), ('missing', 'u')):
            expected = FeatureCollection.from_geopandas(_with_a_line(df), *fields)
            actual = FeatureCollection.from_geopandas(df, *fields)
            _assert_same_shapes(actual, expected, n - 1)
            _assert_same_shapes(list(actual), list(expected), n - 1)
            assert isinstance(actual._shapes, LazyPoints), label


def test_from_geopandas_one_time_column_is_stored_once():
    df = _kinds()
    fc = FeatureCollection.from_geopandas(df, 'datetime_start', 'datetime_start')
    times = fc._shapes._source.times
    assert times.ends is times.starts
    assert 'datetime_end' in fc._shapes._source.properties.columns


def test_from_geopandas_track_in_time_order():
    df = _kinds()
    track = Track.from_geopandas(df.iloc[:-1])
    assert isinstance(track._shapes, LazyPoints)
    expected = sorted(list(FeatureCollection.from_geopandas(_with_a_line(df)))[:-1], key=lambda x: x.dt.start)
    _assert_same_shapes(track, expected, len(df) - 1)


@pytest.mark.skipif(not HAS_M, reason='M values need shapely 2.1')
def test_from_geopandas_points_with_m():
    for wkt in ('POINT M (1 2 3)', 'POINT ZM (1 2 3 4)'):
        geometry = shapely.from_wkt([wkt, wkt.replace('1 2', '5 6')])
        df = gpd.GeoDataFrame({'k': [1, 2]}, geometry=geometry)
        fc = FeatureCollection.from_geopandas(df)
        assert isinstance(fc._shapes, LazyPoints)
        assert fc._shapes.points.has_m
        expected = FeatureCollection._from_lazy(
            LazyShapes(as_geometry_array(geometry), properties=[{'k': 1}, {'k': 2}])
        )
        _assert_same_shapes(fc, expected, 2)


@pytest.mark.parametrize('label, df', [
    ('a line', _with_a_line(_kinds(5))),
    ('mixed Z', gpd.GeoDataFrame({'k': [1, 2]}, geometry=[shapely.Point(0, 1), shapely.Point(1, 2, 3)])),
    ('no rows', gpd.GeoDataFrame({'k': []}, geometry=gpd.GeoSeries([]))),
    ('repeated column names', gpd.GeoDataFrame(
        pd.DataFrame([[1, 2], [3, 4]], columns=['a', 'a']), geometry=[shapely.Point(0, 1), shapely.Point(1, 2)])),
])
def test_from_geopandas_reads_other_frames_as_before(label, df):
    fc = FeatureCollection.from_geopandas(df)
    assert type(fc._shapes) is LazyShapes, label  # pylint: disable=unidiomatic-typecheck


def test_from_geopandas_projects_and_frame_crs_wins():
    df = _kinds(10)
    projected = df.to_crs('EPSG:3857')
    expected = FeatureCollection.from_geopandas(df)
    for fc in (
        FeatureCollection.from_geopandas(projected),
        FeatureCollection.from_geopandas(projected, crs='EPSG:27700'),
        FeatureCollection.from_geopandas(projected.set_crs(None, allow_override=True), crs='EPSG:3857'),
    ):
        assert isinstance(fc._shapes, LazyPoints)
        for a, b in zip(fc, expected):
            assert a.coordinate.longitude == pytest.approx(b.coordinate.longitude, abs=1e-9)
            assert a.coordinate.latitude == pytest.approx(b.coordinate.latitude, abs=1e-9)
            assert all(_same(a.properties[k], b.properties[k]) for k in b.properties)


def test_from_geopandas_holds_frame():
    df = _kinds()
    fc = FeatureCollection.from_geopandas(df)
    half = fc.pipe(lambda d: d.query('speed < 12.5'))
    assert isinstance(half, FeatureCollection)
    assert len(half) == int((df.speed < 12.5).sum())
    assert [x.properties['count'] for x in half] == df.loc[df.speed < 12.5, 'count'].tolist()
    ordered = fc.pipe(lambda d: d.sort_values('count'))
    assert [x.properties['count'] for x in ordered] == sorted(df['count'].tolist())
    assert list(fc['count']) == df['count'].tolist()
    # The points are lent as longitude and latitude, the times under their own names
    lent = fc.pipe(lambda d: d.assign(x=lambda f: f.longitude + f.latitude * 0))
    assert [x.properties['x'] for x in lent] == pytest.approx([x.coordinate.longitude for x in fc])
    assert fc['datetime_start'].tolist() == df.datetime_start.tolist()


def test_from_geopandas_track_holds_frame():
    track = Track.from_geopandas(_kinds())
    assert isinstance(track.pipe(lambda d: d.query('speed < 12.5')), Track)


def _no_rows_read(monkeypatch):
    """Fail on any way of reading a pandas frame one row (one dict) at a time"""
    def _refuse(*args, **kwargs):
        raise AssertionError('a dict per row')
    monkeypatch.setattr(pd.DataFrame, 'to_dict', _refuse)
    monkeypatch.setattr(pd.DataFrame, 'iterrows', _refuse)
    monkeypatch.setattr(pd.DataFrame, 'itertuples', _refuse)
    monkeypatch.setattr(_PandasRows, '__getitem__', _refuse)
    monkeypatch.setattr(_PandasRows, 'rows', _refuse)
    monkeypatch.setattr(LightTable, '__getitem__', _refuse)
    monkeypatch.setattr(LightTable, 'rows', _refuse)


def test_no_dict_per_row_in_or_out(monkeypatch):
    df = _kinds()
    with monkeypatch.context() as patched:
        _no_rows_read(patched)
        fc = FeatureCollection.from_geopandas(df)
        out = fc.to_geopandas()
        half = fc.pipe(lambda d: d.query('speed < 12.5')).to_geopandas()
    assert not fc._shapes.created().any()
    pd.testing.assert_frame_equal(pd.DataFrame(out.drop(columns='geometry')), _old_data(fc)[list(out.columns[:-1])])
    assert len(half) == int((df.speed < 12.5).sum())


def test_from_geopandas_leaves_the_frame_alone():
    df = _kinds(10)
    before = df.copy(deep=True)
    fc = FeatureCollection.from_geopandas(df)

    def _written(d):
        d['speed'] = 0.0
        d.fillna({'speed_nan': -1.0}, inplace=True)
        d.loc[df.index[0], 'name'] = 'changed'
        return d

    fc = fc.pipe(_written)
    assert fc[0].properties['name'] == 'changed'
    fc.append(GeoPoint(Coordinate(1., 2.), dt=datetime(2024, 1, 1, tzinfo=UTC), properties={'count': 5}))
    pd.testing.assert_frame_equal(df, before)
    # Nor does a change to the frame reach the collection
    held = fc._shapes._source.properties.frame.copy(deep=True)
    df.loc[df.index[1], 'count'] = -99
    df.loc[df.index[1], 'datetime_start'] = T0
    pd.testing.assert_frame_equal(fc._shapes._source.properties.frame, held)


def test_from_geopandas_leaves_the_frame_alone_without_copy_on_write(monkeypatch):
    monkeypatch.setattr(_geopandas_io, '_copy_on_write', lambda pd: False)
    df = _kinds(10)
    before = df.copy(deep=True)
    fc = FeatureCollection.from_geopandas(df)
    assert not fc._shapes._source.series

    def _written(d):
        d.loc[df.index[0], 'count'] = -1
        return d

    assert fc.pipe(_written)[0].properties['count'] == -1
    pd.testing.assert_frame_equal(df, before)
    starts = [x.dt.start for x in fc]
    df.loc[df.index[0], 'datetime_start'] = T0 - pd.Timedelta(days=1000)
    assert [x.dt.start for x in fc] == starts
    _assert_as_before(fc)


@pytest.mark.skipif(int(pd.__version__.split('.', maxsplit=1)[0]) >= 3, reason='pandas 2 only')
@pytest.mark.parametrize('copy_on_write', [False, True])
def test_from_geopandas_on_pandas_2(copy_on_write):
    with pd.option_context('mode.copy_on_write', copy_on_write):
        df = _kinds(10)
        before = df.copy(deep=True)
        fc = FeatureCollection.from_geopandas(df)

        def _written(d):
            d['speed'] *= 2
            d.loc[df.index[0], 'count'] = -1
            return d

        fc = fc.pipe(_written)
        out = fc.to_geopandas()
        out.loc[0, 'flag'] = not out.loc[0, 'flag']
        pd.testing.assert_frame_equal(df, before)
        assert fc[0].properties['flag'] == bool(df.flag.iloc[0])
        assert fc[0].properties['count'] == -1


# ---------------------------------------------------------------- to_geopandas


def _readers():
    """A collection of points from every reader, and after as_frame and pipe"""
    df = _kinds(30)
    data = pd.DataFrame(df.drop(columns='geometry')).assign(
        longitude=df.geometry.x, latitude=df.geometry.y)
    polars = pl.DataFrame({
        'k': np.arange(30), 'speed': np.linspace(0, 1, 30), 'name': [f'n{i}' for i in range(30)],
        'day': [datetime(2024, 1, 1).date()] * 30, 'longitude': np.linspace(0, 10, 30),
        'latitude': np.linspace(0, 5, 30),
        'datetime_start': [datetime(2024, 1, 1, i % 24, tzinfo=UTC) for i in range(30)],
    })
    shapes = [
        GeoPoint(Coordinate(float(i), 1.), dt=datetime(2024, 1, 1, tzinfo=UTC) if i % 2 else None,
                 properties={'a': i} if i % 3 else {'b': 'x'})
        for i in range(10)
    ]
    geopandas = FeatureCollection.from_geopandas(df)
    rows = [{'a': 1, 'b': 'x'}, {'a': 2}, {'c': None}, {'b': 'y', 'a': None}]
    return {
        'geopandas': geopandas,
        'geopandas, a pipe': geopandas.pipe(lambda d: d.query('speed < 12.5')),
        'geopandas, Z': FeatureCollection.from_geopandas(_kinds(5, z=True)),
        'geopandas, untimed': FeatureCollection.from_geopandas(df.drop(columns=['datetime_start', 'datetime_end'])),
        'geopandas, as polars': geopandas.as_frame('polars'),
        'geopandas, as light': geopandas.as_frame('light'),
        'pandas': FeatureCollection.from_pandas(data),
        'polars': FeatureCollection.from_polars(polars),
        'polars, lazy': FeatureCollection.from_polars(polars.lazy()),
        'polars, lazy, a pipe': FeatureCollection.from_polars(polars.lazy()).pipe(lambda d: d.filter(pl.col('k') > 3)),
        'polars, as pandas': FeatureCollection.from_polars(polars).as_frame('pandas'),
        'shapely': FeatureCollection.from_shapely(df.geometry),
        'shapely, as polars': FeatureCollection.from_shapely(df.geometry).as_frame('polars'),
        'ragged': FeatureCollection.from_ragged_array(*shapely.to_ragged_array(df.geometry.values)),
        'a list': FeatureCollection(shapes),
        'a list, as pandas': FeatureCollection(shapes).as_frame('pandas'),
        'a light table with absent keys': FeatureCollection._from_lazy(LazyPoints(
            np.arange(4.), np.arange(4.), properties=LightTable.from_rows(rows))),
        'a light table, taken': FeatureCollection._from_lazy(LazyPoints(
            np.arange(4.), np.arange(4.), properties=LightTable.from_rows(rows)))._subset(np.array([1, 2])),
        'points with plain properties': FeatureCollection._from_lazy(LazyPoints(
            np.arange(3.), np.arange(3.), properties=[{'a': 1}, None, {'b': 2}])),
        'mixed shapes': FeatureCollection.from_geopandas(_with_a_line(df)),
        'geojson': FeatureCollection.from_geojson(FeatureCollection(shapes).to_geojson()),
        'empty after a pipe': geopandas.pipe(lambda d: d.query('speed < -1')),
    }


@pytest.mark.parametrize('label', list(_readers()))
def test_to_geopandas_as_before(label):
    fc = _readers()[label]
    _assert_as_before(fc)
    _assert_as_before(fc, crs='EPSG:3857')


@pytest.mark.parametrize('include', [['count', 'datetime_end', 'nope', 'count'], ['nope'], ['datetime_start']])
def test_to_geopandas_include_properties_as_before(include):
    for fc in (FeatureCollection.from_geopandas(_kinds(8)),
               FeatureCollection.from_geopandas(_kinds(8).drop(columns=['datetime_start', 'datetime_end']))):
        out = _assert_as_before(fc, include)
        assert list(out.columns) == [*dict.fromkeys(include), 'geometry']


def test_to_geopandas_column_order():
    df = _kinds(8)
    out = FeatureCollection.from_geopandas(df).to_geopandas()
    assert list(out.columns) == [
        *[x for x in df.columns if x not in ('geometry', 'datetime_start', 'datetime_end')],
        'datetime_start', 'datetime_end', 'geometry',
    ]
    shapes = [
        GeoPoint(Coordinate(0., 1.), dt=datetime(2024, 1, 1, tzinfo=UTC), properties={'b': 1}),
        GeoPoint(Coordinate(0., 1.), properties={'a': 2, 'b': 3}),
    ]
    assert list(FeatureCollection(shapes).to_geopandas().columns) == \
        ['b', 'a', 'datetime_start', 'datetime_end', 'geometry']


_ORDER_SCRIPT = '''
import json, warnings
warnings.simplefilter('ignore')
import geopandas as gpd, shapely
from geostructures import Coordinate, FeatureCollection, GeoPoint
df = gpd.GeoDataFrame({n: [1, 2] for n in ('zeta', 'alpha', 'mid', 'beta')},
                      geometry=[shapely.Point(0, 1), shapely.Point(1, 2)])
shapes = [GeoPoint(Coordinate(0., 1.), properties={n: 1 for n in ('zeta', 'alpha', 'mid', 'beta')})]
print(json.dumps([list(FeatureCollection.from_geopandas(df).to_geopandas().columns),
                  list(FeatureCollection(shapes).to_geopandas().columns)]))
'''


def test_to_geopandas_column_order_fixed_across_sessions():
    outputs = set()
    for seed in ('0', '1', '2', '3'):
        env = {**os.environ, 'PYTHONHASHSEED': seed}
        result = subprocess.run(
            [sys.executable, '-c', _ORDER_SCRIPT], env=env, capture_output=True, text=True, check=True
        )
        outputs.add(result.stdout.strip())
    assert len(outputs) == 1
    assert json.loads(outputs.pop()) == [['zeta', 'alpha', 'mid', 'beta', 'geometry']] * 2


def test_to_geopandas_times_in_several_zones_as_before():
    zones = [ZoneInfo('Europe/Paris'), ZoneInfo('Asia/Tokyo')]
    times = pd.Series([datetime(2024, 1, 1, tzinfo=zones[i % 2]) + timedelta(hours=i) for i in range(6)], dtype=object)
    df = gpd.GeoDataFrame({'datetime_start': times, 'k': range(6)}, geometry=shapely.points(np.ones((6, 2))))
    fc = FeatureCollection.from_geopandas(df)
    assert not fc._shapes._source.times._start_zones.shared
    _assert_as_before(fc)
    # Rows without a time, and the timed ones in one zone
    one_zone = df.assign(datetime_start=pd.Series([x if i % 3 else None for i, x in enumerate(times)], dtype=object)
                         .map(lambda x: x if x is None else x.astimezone(zones[0])))
    _assert_as_before(FeatureCollection.from_geopandas(one_zone))


def test_to_geopandas_data_named_as_a_time_or_geometry():
    df = _kinds(6).rename(columns={'speed': 'datetime_end', 'count': 'geometry_'})
    fc = FeatureCollection.from_geopandas(df, time_end_field='datetime_end_')
    _assert_as_before(fc)
    named_geometry = FeatureCollection.from_pandas(
        pd.DataFrame({'longitude': [1., 2.], 'latitude': [1., 2.], 'geometry_type': ['GeoPoint'] * 2,
                      'geometry': ['a', 'b']}))
    _assert_as_before(named_geometry)


def test_to_geopandas_leaves_the_held_frame_alone():
    fc = FeatureCollection.from_geopandas(_kinds(6))
    held = fc._shapes._source.properties.frame.copy(deep=True)
    out = fc.to_geopandas()
    out.loc[0, 'speed'] = -1.0
    out.loc[0, 'name'] = 'changed'
    pd.testing.assert_frame_equal(fc._shapes._source.properties.frame, held)


def test_to_geopandas_without_copy_on_write(monkeypatch):
    monkeypatch.setattr(_geopandas_io, '_copy_on_write', lambda pd: False)
    fc = FeatureCollection.from_geopandas(_kinds(6))
    _assert_as_before(fc)


def test_never_visible():
    fc = FeatureCollection.from_geopandas(_kinds(6))
    called = fc.pipe(lambda d: d.query('speed >= 0').sort_values('count').assign(extra=lambda x: x['count'] * 2))
    for out in (fc.to_geopandas(), called.to_geopandas(), called.to_geopandas(['speed', 'extra'])):
        shown = repr(out) + repr(list(out.columns)) + out.to_string()
        assert '__row' not in shown
        assert '__gs_' not in shown
        assert 'longitude' not in shown


# ---------------------------------------------------------------- shapely, ragged arrays


@pytest.mark.parametrize('z', [False, True])
def test_from_shapely_holds_points(z):
    xyz = np.random.default_rng(5).uniform(-10, 10, (20, 3))
    xyz[0, 0] = 190.  # stored wrapped, as Coordinate stores it
    geometries = shapely.points(xyz if z else xyz[:, :2])
    fc = FeatureCollection.from_shapely(geometries)
    assert isinstance(fc._shapes, LazyPoints)
    assert isinstance(fc._shapes._source.properties, LightTable)
    expected = FeatureCollection._from_lazy(LazyShapes(as_geometry_array(geometries)))
    _assert_same_shapes(fc, expected, 20)
    assert [x.properties for x in fc] == [{}] * 20
    assert shapely.equals_exact(fc.to_shapely(), expected.to_shapely(), tolerance=0).all()


@pytest.mark.parametrize('tool', ['polars', 'pandas'])
def test_as_frame_then_a_frame_call(tool):
    geometries = shapely.points(np.random.default_rng(2).uniform(0, 10, (12, 2)))
    for fc in (
        FeatureCollection.from_shapely(geometries),
        FeatureCollection.from_ragged_array(*shapely.to_ragged_array(geometries)),
        FeatureCollection.from_geopandas(_kinds(12)),
    ):
        framed = fc.as_frame(tool)
        if tool == 'polars':
            out = framed.pipe(lambda d: d.filter(pl.col('longitude') > 5))
        else:
            out = framed.pipe(lambda d: d.query('longitude > 5'))
        assert [x.coordinate for x in out] == [x.coordinate for x in fc if x.coordinate.longitude > 5]
        table = framed.to_polars()
        assert not [x for x in table.columns if x.startswith(('__row', '__gs_'))]


def test_from_shapely_to_polars():
    geometries = shapely.points([(1., 2.), (3., 4.)])
    for fc in (FeatureCollection.from_shapely(geometries),
               FeatureCollection.from_ragged_array(*shapely.to_ragged_array(geometries))):
        assert fc.to_polars().columns == ['geometry_type', 'longitude', 'latitude']
        assert fc.to_polars()['longitude'].to_list() == [1., 3.]


def test_ragged_array_crs_against_pyproj():
    pyproj = pytest.importorskip('pyproj')
    transformer = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True)
    lons, lats = np.array([-76., 2., 150.]), np.array([37., -10., 60.])
    x, y = transformer.transform(lons, lats)
    coords = np.column_stack([x, y])

    fc = FeatureCollection.from_ragged_array(shapely.GeometryType.POINT, coords, crs='EPSG:3857')
    assert [x.coordinate.longitude for x in fc] == pytest.approx(lons.tolist(), abs=1e-9)
    assert [x.coordinate.latitude for x in fc] == pytest.approx(lats.tolist(), abs=1e-9)

    kind, out, _ = fc.to_ragged_array(crs='EPSG:3857')
    assert kind == shapely.GeometryType.POINT
    np.testing.assert_allclose(out, coords, rtol=0, atol=1e-6)

    line = FeatureCollection([GeoBox(Coordinate(0., 1.), Coordinate(1., 0.))])
    kind, out, offsets = line.to_ragged_array(crs='EPSG:3857')
    expected = shapely.to_ragged_array(line.to_shapely(crs='EPSG:3857'))
    assert kind == expected[0]
    np.testing.assert_array_equal(out, expected[1])
    back = FeatureCollection.from_ragged_array(kind, out, offsets, crs='EPSG:3857')
    assert back[0].bounds == pytest.approx(line[0].bounds, abs=1e-9)


def test_ragged_array_without_crs_needs_no_pyproj(monkeypatch):
    real_import = __import__

    def _no_pyproj(name, *args, **kwargs):
        if name.startswith('pyproj'):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    coords = np.array([[1., 2.], [3., 4.]])
    monkeypatch.setattr('builtins.__import__', _no_pyproj)
    fc = FeatureCollection.from_ragged_array(shapely.GeometryType.POINT, coords)
    kind, out, _ = fc.to_ragged_array()
    np.testing.assert_array_equal(out, coords)
    _, out, _ = fc.to_ragged_array(crs='EPSG:4326')
    np.testing.assert_array_equal(out, coords)
    assert kind == shapely.GeometryType.POINT


def test_ragged_array_crs_default_unchanged():
    coords = np.array([[1., 2., 3.], [3., 4., 5.]])
    fc = FeatureCollection.from_ragged_array(shapely.GeometryType.POINT, coords)
    assert fc._shapes.points.has_z
    kind, out, offsets = fc.to_ragged_array()
    expected = shapely.to_ragged_array(shapely.from_ragged_array(shapely.GeometryType.POINT, coords))
    assert kind == expected[0]
    np.testing.assert_array_equal(out, expected[1])
    assert len(offsets) == len(expected[2]) == 0
    kind, out, _ = fc.to_ragged_array(include_z=False)
    np.testing.assert_array_equal(out, coords[:, :2])


def test_from_shapely_points_with_and_without_z():
    fc = FeatureCollection.from_shapely([shapely.Point(0, 1), shapely.Point(1, 2, 3)])
    held = fc.as_frame('pandas')
    assert list(held) == list(fc) and [x.has_z for x in held] == [False, True]


def test_points_with_and_without_z_to_polars():
    """The same table from geometries kept as they are (from_geopandas) and from arrays"""
    geometries = [shapely.Point(0, 1), shapely.Point(190, 2, 3), shapely.from_wkt('POINT ZM (4 5 6 7)')]
    tables = [fc.to_polars() for fc in (
        FeatureCollection.from_geopandas(gpd.GeoDataFrame(geometry=geometries)),
        FeatureCollection.from_shapely(geometries),
        FeatureCollection(list(FeatureCollection.from_shapely(geometries))),
    )]
    assert tables[0]['longitude'].to_list() == [0., -170., 4.] and tables[0]['z'].to_list() == [None, 3., 6.]
    assert tables[0].equals(tables[1]) and tables[0].equals(tables[2])


def test_finer_unit():
    finer = _geopandas_io._finer_unit
    assert finer(np.dtype('datetime64[us]'), np.dtype('datetime64[ns]'))
    assert finer(pd.DatetimeTZDtype('us', 'UTC'), pd.DatetimeTZDtype('ns', 'UTC'))
    assert finer(np.dtype('timedelta64[s]'), np.dtype('timedelta64[us]'))
    assert not finer(np.dtype('datetime64[ns]'), np.dtype('datetime64[us]'))
    assert not finer(pd.DatetimeTZDtype('us', 'UTC'), pd.DatetimeTZDtype('ns', 'Europe/Paris'))
    assert not finer(np.dtype('datetime64[us]'), np.dtype('timedelta64[ns]'))
    assert not finer(np.dtype('float64'), np.dtype('datetime64[ns]'))
    assert not finer(np.dtype('datetime64[D]'), np.dtype('datetime64[ns]'))


def test_a_typed_column_in_a_finer_unit():
    """Where pandas infers a finer unit (pandas 2: nanoseconds), the column is converted, or rebuilt if out of range"""
    def _values(times):
        stamps = [pd.Timestamp(x).as_unit('ns') if x < np.datetime64('2262-01-01') else x.item() for x in times]
        return lambda idx: stamps if idx is None else [stamps[i] for i in idx.tolist()]

    times = np.array(['2024-01-01', '2024-06-01'], dtype='datetime64[us]')
    column = pd.Series(times)
    out = _geopandas_io._as_rows_give(pd, 't', column, _values(times))
    assert out.dtype == _geopandas_io._inferred(pd, 't', _values(times)(None)).dtype
    assert out.tolist() == column.tolist()

    far = np.array(['2024-01-01', '2300-01-01'], dtype='datetime64[us]')
    out = _geopandas_io._as_rows_give(pd, 't', pd.Series(far), _values(far))
    pd.testing.assert_series_equal(out, _geopandas_io._inferred(pd, 't', _values(far)(None)))

"""
Tables out: to_polars and to_pandas from the held form, both geometry forms,
reading them back, and geostructures.errors (STEP-3.md sections 4.6 and 7a)
"""

from datetime import datetime, timedelta, timezone
import sys
import warnings
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoLineString, GeoPoint, Track
from geostructures import _frame_calls, _frame_in_place, errors
from geostructures._tables_out import (
    GEOMETRY_TYPES, check_geometry_as, number_text, point_wkt, wkt_points,
)
from geostructures.utils.logging import _WARNINGS

pl = pytest.importorskip('polars')
pd = pytest.importorskip('pandas')
from polars.testing import assert_frame_equal  # noqa: E402

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
N = 40
FIELDS = dict(lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t')


def _frame(n=N, seed=0):
    """A Polars frame of points: data columns around the coordinates, and one time column"""
    rng = np.random.default_rng(seed)
    return pl.DataFrame({
        'id': np.arange(n),
        'lon': rng.uniform(-180, 180, n),
        'name': [f'p{i}' for i in range(n)],
        'lat': rng.uniform(-90, 90, n),
        'speed': rng.uniform(0, 25, n),
        't': pl.Series([T0 + timedelta(hours=i) for i in range(n)]).dt.cast_time_unit('us'),
    })


def _read(frame, cls=FeatureCollection, **kwargs):
    return cls.from_polars(frame, **{**FIELDS, **kwargs})


def _pandas(frame):
    """The Polars frame as pandas, without pyarrow"""
    out = pd.DataFrame({x: frame[x].to_list() for x in frame.columns})
    out['t'] = pd.to_datetime(out['t'], utc=True).dt.as_unit('us')
    return out


def _forget_warnings():
    for message in [x for x in _WARNINGS if 'geostructures writes' in x]:
        _WARNINGS.discard(message)


def _coords(fc):
    return np.array([[x.coordinate.longitude, x.coordinate.latitude] for x in fc])


# ---------------------------------------------------------------- the helpers


def test_number_text_is_to_str():
    rng = np.random.default_rng(3)
    values = [
        0.0, -0.0, 1.0, -1.0, 180.0, 1e-13, -1e-13, 1e-7, 123456.000001, 1e15, 0.1 + 0.2,
        *rng.uniform(-180, 180, 200).tolist(), *rng.normal(0, 1e-6, 50).tolist(),
    ]
    for value in values:
        assert number_text(value) == Coordinate(value, 0.0, _bounded=False).to_str()[0]


def test_point_wkt_is_to_wkt():
    rng = np.random.default_rng(4)
    lons, lats = rng.uniform(-180, 180, 100), rng.uniform(-90, 90, 100)
    z, m = rng.uniform(-50, 50, 100), rng.uniform(0, 10, 100)
    for args in ((), (z, None), (None, m), (z, m)):
        texts = point_wkt(lons, lats, *args)
        for i, text in enumerate(texts):
            zm = [None if x is None else float(x[i]) for x in (args or (None, None))]
            assert text == GeoPoint(Coordinate(lons[i], lats[i], *zm)).to_wkt()


def test_check_geometry_as():
    check_geometry_as('wkt', ('geostructures', 'wkt'), 'to_polars')
    with pytest.raises(ValueError, match="geometry_as must be 'geostructures' or 'wkt', not 'shape'"):
        check_geometry_as('shape', ('geostructures', 'wkt'), 'to_polars')
    with pytest.raises(ValueError, match="to_pandas gets geometry_as='wkt' only"):
        check_geometry_as('geostructures', ('wkt',), 'to_pandas')


def test_wkt_points():
    def _read_wkt(*texts):
        tags = np.array([x[0] for x in texts], dtype=object)
        numbers = [np.array([x[i] for x in texts], dtype=float) for i in range(1, 5)]
        return wkt_points(tags, *numbers, lambda row: texts[row])

    nan = np.nan
    lons, lats, z, m = _read_wkt(('', 1, 2, nan, nan), ('', 3, 4, nan, nan))
    assert lons.tolist() == [1, 3] and lats.tolist() == [2, 4] and z is None and m is None
    _, _, z, m = _read_wkt(('Z', 1, 2, 5, nan), ('', 1, 2, 6, nan))
    assert z.tolist() == [5, 6] and m is None
    _, _, z, m = _read_wkt(('M', 1, 2, 7, nan),)
    assert z is None and m.tolist() == [7]
    _, _, z, m = _read_wkt(('ZM', 1, 2, 5, 7), ('', 1, 2, 6, 8))
    assert z.tolist() == [5, 6] and m.tolist() == [7, 8]

    with pytest.raises(ValueError, match="row 1's geometry is"):
        _read_wkt(('', 1, 2, nan, nan), ('', nan, 2, nan, nan))
    with pytest.raises(ValueError, match='every point to have Z, or none to: row 1'):
        _read_wkt(('Z', 1, 2, 5, nan), ('', 1, 2, nan, nan))
    with pytest.raises(ValueError, match='every point to have Z, or none to: row 0'):
        _read_wkt(('Z', 1, 2, nan, nan),)
    with pytest.raises(ValueError, match='every point to have M, or none to: row 1'):
        _read_wkt(('M', 1, 2, 5, nan), ('M', 1, 2, nan, nan))


# ---------------------------------------------------------------- to_polars: columns


def test_columns_in_order_under_the_sources_names():
    frame = _frame()
    out = _read(frame).to_polars()
    assert out.columns == ['id', 'name', 'speed', 't', 'geometry_type', 'lon', 'lat']
    assert out.schema['geometry_type'] == pl.Enum(list(GEOMETRY_TYPES))
    assert out['geometry_type'].to_list() == ['GeoPoint'] * N
    assert out.select(frame.columns).equals(frame)


def test_columns_without_names_of_the_sources_own():
    shapes = [
        GeoPoint(Coordinate(1.0, 2.0), dt=T0, properties={'a': 1}),
        GeoPoint(Coordinate(3.0, 4.0), properties={'b': 'x'}),
    ]
    out = FeatureCollection(shapes).to_polars()
    assert out.columns == ['a', 'b', 'datetime_start', 'datetime_end', 'geometry_type', 'longitude', 'latitude']
    assert out['datetime_start'].to_list() == [T0, None]
    assert out['a'].to_list() == [1, None]
    assert out['longitude'].to_list() == [1.0, 3.0]

    # Two time columns where the source had two; none where no row has a time
    frame = _frame().with_columns(end=pl.col('t') + timedelta(minutes=5))
    out = _read(frame, time_end_field='end').to_polars()
    assert out.columns == ['id', 'name', 'speed', 't', 'end', 'geometry_type', 'lon', 'lat']
    assert out.select(frame.columns).equals(frame)
    out = FeatureCollection([GeoPoint(Coordinate(1.0, 2.0))]).to_polars()
    assert out.columns == ['geometry_type', 'longitude', 'latitude']


def test_time_zones_kept():
    frame = _frame().with_columns(pl.col('t').dt.convert_time_zone('Europe/Paris'))
    assert _read(frame).to_polars().select(frame.columns).equals(frame)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        naive = _frame().with_columns(pl.col('t').dt.replace_time_zone(None))
        out = _read(naive).to_polars()
    assert out.schema['t'] == pl.Datetime('us')
    assert out.select(naive.columns).equals(naive)

    shapes = [GeoPoint(Coordinate(1.0, 2.0), dt=datetime(2024, 1, 1, tzinfo=ZoneInfo('Asia/Tokyo')))]
    assert FeatureCollection(shapes).to_polars().schema['datetime_start'] == pl.Datetime('us', 'Asia/Tokyo')


def test_z_and_m_only_where_the_points_have_them():
    frame = _read(_frame()).to_polars().with_columns(z=pl.col('speed') * 2, m=pl.col('id') + 0.5)
    fc = _read(frame)
    assert fc[0].coordinate.z == frame['z'][0] and fc[0].coordinate.m == frame['m'][0]
    out = fc.to_polars()
    assert out.columns == ['id', 'name', 'speed', 't', 'geometry_type', 'lon', 'lat', 'z', 'm']
    assert out.equals(frame.select(out.columns))
    wkt = fc.to_polars(geometry_as='wkt')['geometry'].to_list()
    assert wkt == [x.to_wkt() for x in fc]
    assert wkt[0].startswith('POINT ZM(')

    # Points from shapes: a z column, missing where a point has none
    shapes = [GeoPoint(Coordinate(1.0, 2.0, 3.0)), GeoPoint(Coordinate(1.0, 2.0)), GeoPoint(Coordinate(1.0, 2.0, m=4.0))]
    out = FeatureCollection(shapes).to_polars()
    assert out['z'].to_list() == [3.0, None, None]
    assert out['m'].to_list() == [None, None, 4.0]
    assert FeatureCollection(shapes).to_polars(geometry_as='wkt')['geometry'].to_list() == [x.to_wkt() for x in shapes]


def test_points_held_without_a_frame():
    from geostructures._shapely_io import LazyPoints
    from geostructures.time import _TimeColumns

    times = _TimeColumns.from_intervals([None, None])
    points = LazyPoints(np.array([1.0, 2.0]), np.array([3.0, 4.0]), times, [{'a': 1}, None], z=np.array([5.0, 6.0]))
    fc = FeatureCollection._from_lazy(points)
    out = fc.to_polars()
    assert out.columns == ['a', 'geometry_type', 'longitude', 'latitude', 'z']
    assert out['a'].to_list() == [1, None] and out['z'].to_list() == [5.0, 6.0]
    assert fc.to_pandas()['geometry'].tolist() == ['POINT Z(1 3 5)', 'POINT Z(2 4 6)']


def test_geostructures_form_is_points_only():
    shapes = [GeoPoint(Coordinate(1.0, 2.0)), GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0))]
    with pytest.raises(ValueError, match="points only in this version.*geometry_as='wkt'"):
        FeatureCollection(shapes).to_polars()
    # Without geometry, or as WKT, any collection goes out
    # (a Polars frame without columns has no rows)
    assert FeatureCollection(shapes).to_polars(return_geometry=False).shape == (0, 0)
    assert FeatureCollection(shapes).to_polars(geometry_as='wkt')['geometry'].to_list() == [x.to_wkt() for x in shapes]


def test_wkt_is_to_wkt():
    fc = _read(_frame())
    out = fc.to_polars(geometry_as='wkt')
    assert out.columns == ['id', 'name', 'speed', 't', 'geometry']
    assert out['geometry'].to_list() == [x.to_wkt() for x in fc]

    shapes = [
        GeoPoint(Coordinate(1.5, -2.25)),
        GeoLineString([Coordinate(0.0, 0.0), Coordinate(1.0, 1.0)]),
        GeoCircle(Coordinate(0.0, 0.0), 1000),
    ]
    assert FeatureCollection(shapes).to_polars(geometry_as='wkt')['geometry'].to_list() == [x.to_wkt() for x in shapes]


def test_return_geometry_false():
    frame = _frame()
    out = _read(frame).to_polars(return_geometry=False, geometry_as='wkt')
    assert out.columns == ['id', 'name', 'speed', 't']
    assert _read(frame).to_pandas(return_geometry=False).columns.tolist() == ['id', 'name', 'speed', 't']


def test_geometry_as_values():
    fc = _read(_frame())
    for value in ('shape', 'label', 'WKT'):
        with pytest.raises(ValueError, match="geometry_as must be 'geostructures' or 'wkt'"):
            fc.to_polars(geometry_as=value)
    with pytest.raises(TypeError):
        fc.to_polars(geometry='shape')  # pylint: disable=unexpected-keyword-arg


def test_include_properties():
    frame = _frame()
    out = _read(frame).to_polars(include_properties=['speed', 'missing', 'id', 't', 'lon'])
    # A name geostructures writes itself is written in its own place
    assert out.columns == ['speed', 'missing', 'id', 't', 'geometry_type', 'lon', 'lat']
    assert out['missing'].to_list() == [None] * N
    assert out['speed'].equals(frame['speed'])
    assert _read(frame).to_polars(include_properties=[]).columns == ['t', 'geometry_type', 'lon', 'lat']

    shapes = [GeoPoint(Coordinate(1.0, 2.0), properties={'a': 1, 'b': 2})]
    out = FeatureCollection(shapes).to_polars(include_properties=['b', 'c'])
    assert out.columns == ['b', 'c', 'geometry_type', 'longitude', 'latitude']


def test_mixed_property_types():
    shapes = [GeoPoint(Coordinate(1.0, 2.0), properties={'a': 1}), GeoPoint(Coordinate(1.0, 2.0), properties={'a': 'x'})]
    out = FeatureCollection(shapes).to_polars()
    assert out.schema['a'] == pl.Object
    assert out['a'].to_list() == [1, 'x']


def test_name_clashes_take_a_prefix():
    _forget_warnings()
    frame = _frame().with_columns(geometry_type=pl.lit(1), longitude=pl.lit(0.0))
    fc = _read(frame)
    with pytest.warns(errors.ColumnRenamedWarning, match="'geometry_type' have the name"):
        out = fc.to_polars()
    assert out.columns[-3:] == ['gs_geometry_type', 'lon', 'lat']
    assert out['geometry_type'].to_list() == [1] * N
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fc.to_polars()  # once a session

    # Given from the line making the call, through either tool
    own = FeatureCollection([GeoPoint(Coordinate(1.0, 2.0), properties={'geometry': 1})])
    for call in (fc.to_polars, lambda: own.to_polars(geometry_as='wkt'), own.to_pandas):
        _forget_warnings()
        with pytest.warns(errors.ColumnRenamedWarning) as record:
            call()
        assert record[0].filename == __file__

    # A source read with a crs writes longitude and latitude, which its data may have
    _forget_warnings()
    fc = _read(frame.drop('geometry_type'), crs='EPSG:3857', lon_field='lon', lat_field='lat')
    with pytest.warns(errors.ColumnRenamedWarning):
        out = fc.to_polars()
    assert out.columns[-3:] == ['geometry_type', 'gs_longitude', 'latitude']
    assert out['longitude'].to_list() == [0.0] * N

    # A data column named gs_longitude too
    _forget_warnings()
    shapes = [GeoPoint(Coordinate(1.0, 2.0), properties={'longitude': 1, 'gs_longitude': 2})]
    with pytest.warns(errors.ColumnRenamedWarning):
        assert FeatureCollection(shapes).to_polars().columns[-2:] == ['gs_longitude_1', 'latitude']
    _forget_warnings()


def test_a_track_in_time_order():
    shapes = [
        GeoPoint(Coordinate(0.0, 0.0), dt=T0 + timedelta(hours=1), properties={'i': 1}),
        GeoPoint(Coordinate(1.0, 1.0), dt=T0, properties={'i': 0}),
    ]
    out = Track(shapes).to_polars()
    assert out['i'].to_list() == [0, 1]
    assert out['longitude'].to_list() == [1.0, 0.0]
    frame = _frame()[::-1]
    track = _read(frame, Track)
    assert track.to_polars().select(frame.columns).equals(frame[::-1])


# ---------------------------------------------------------------- crs


def test_crs_projects_the_coordinates_or_the_wkt():
    pyproj = pytest.importorskip('pyproj')
    frame = _frame()
    fc = _read(frame)
    x, y = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True).transform(
        frame['lon'].to_numpy(), frame['lat'].clip(-85, 85).to_numpy()
    )
    fc = _read(frame.with_columns(pl.col('lat').clip(-85, 85)))
    out = fc.to_polars(crs='EPSG:3857')
    np.testing.assert_allclose(out['lon'].to_numpy(), x, rtol=0, atol=1e-6)
    np.testing.assert_allclose(out['lat'].to_numpy(), y, rtol=0, atol=1e-6)
    assert_frame_equal(out.drop('lon', 'lat'), fc.to_polars().drop('lon', 'lat'))

    wkt = fc.to_polars(geometry_as='wkt', crs='EPSG:3857')['geometry'].to_list()
    assert wkt == point_wkt(x, y)
    assert fc.to_pandas(crs='EPSG:3857')['geometry'].tolist() == wkt

    # WGS84 by name changes nothing
    assert_frame_equal(fc.to_polars(crs='epsg:4326'), fc.to_polars())

    # Other shapes: their own text, with each coordinate's x and y projected
    box = GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0))
    shapes = [box, GeoPoint(Coordinate(1.0, 1.0, 5.0))]
    texts = FeatureCollection(shapes).to_polars(geometry_as='wkt', crs='EPSG:3857')['geometry'].to_list()
    px, py = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True).transform(1.0, 1.0)
    assert texts[1] == f'POINT Z({number_text(px)} {number_text(py)} 5)'
    assert texts[0].startswith('POLYGON((0 ') and f'{number_text(px)} {number_text(py)}' in texts[0]
    assert FeatureCollection([]).to_polars(geometry_as='wkt', crs='EPSG:3857').height == 0


def test_crs_source_reads_back():
    pytest.importorskip('pyproj')
    frame = _read(_frame()).to_polars(crs='EPSG:3857')
    fc = _read(frame, crs='EPSG:3857')
    np.testing.assert_allclose(_coords(fc), _coords(_read(_frame())), rtol=0, atol=1e-9)
    # Held in degrees, written as longitude and latitude
    assert fc.to_polars().columns[-2:] == ['longitude', 'latitude']


# ---------------------------------------------------------------- frame-held: shared, chunked


def test_data_columns_are_the_frames_own():
    frame = _frame().rechunk()
    out = _read(frame).to_polars()
    for name in ('id', 'speed', 'lon', 'lat'):
        assert np.shares_memory(out[name].to_numpy(), frame[name].to_numpy()), name


def test_a_frame_of_90_chunks():
    n = 9000
    frame = pl.concat([x for x in _frame(n).iter_slices(100)], rechunk=False)
    assert frame['speed'].n_chunks() == 90
    fc = _read(frame)
    for out in (fc.to_polars(), fc.to_polars(geometry_as='wkt')):
        assert {x.n_chunks() for x in out.get_columns()} == {90}
    out = fc.to_polars()
    assert out.select(frame.columns).equals(frame)
    assert_frame_equal(out.filter(pl.col('speed') < 10), out.rechunk().filter(pl.col('speed') < 10))
    # Lazily held, and after a pipe
    lazy = _read(frame.lazy())
    assert lazy.to_polars(lazy=True).collect().select(frame.columns).equals(frame)
    kept = fc.pipe(lambda d: d.filter(pl.col('speed') < 10))
    assert kept.to_polars().select(frame.columns).equals(frame.filter(pl.col('speed') < 10))


# ---------------------------------------------------------------- lazy


def _plan_text(plan):
    return str(plan) + plan.explain() + plan._repr_html_()


def test_lazy_as_given(tmp_path):
    frame = _frame()
    frame.write_parquet(tmp_path / 'points.parquet')
    fc = _read(pl.scan_parquet(tmp_path / 'points.parquet'))
    plan = fc.to_polars(lazy=True)
    assert isinstance(plan, pl.LazyFrame)
    # The source's plan, renamed: no stores added, nothing to hide
    assert 'Series' not in plan.explain() and '__' not in _plan_text(plan)
    assert plan.collect().select(frame.columns).equals(frame)
    assert_frame_equal(plan.collect(), _read(frame).to_polars())
    assert_frame_equal(fc.to_polars(), _read(frame).to_polars())
    # Filters push down to the source
    assert 'SELECTION' in plan.filter(pl.col('speed') < 5).explain()

    # A subset gathers the same rows from it
    box = GeoBox(Coordinate(-90.0, 45.0), Coordinate(90.0, -45.0))
    subset = fc.filter_by_intersection(box)
    assert_frame_equal(subset.to_polars(lazy=True).collect(), _read(frame).filter_by_intersection(box).to_polars())

    # A DataFrame-held collection's output, made lazy
    assert_frame_equal(_read(frame).to_polars(lazy=True).collect(), _read(frame).to_polars())


def test_lazy_with_stores_added():
    frame = _frame()
    expected = _read(frame).to_polars()

    # Coordinates wrapped on the way in, a time read from text: the stores
    # are not the source's columns
    wrapped = frame.with_columns(pl.col('lon') + 360)
    plan = _read(wrapped.lazy()).to_polars(lazy=True)
    assert_frame_equal(plan.collect(), expected)
    texts = frame.with_columns(pl.col('t').cast(pl.String))
    assert 't' not in _read(texts.lazy()).to_polars().columns

    # crs projects; WKT is written from the stores
    pytest.importorskip('pyproj')
    fc = _read(frame.lazy())
    assert_frame_equal(fc.to_polars(lazy=True, crs='EPSG:3857').collect(), _read(frame).to_polars(crs='EPSG:3857'))
    assert_frame_equal(fc.to_polars(lazy=True, geometry_as='wkt').collect(), _read(frame).to_polars(geometry_as='wkt'))

    # A collection made lazy from a DataFrame (its plan holds the data alone)
    lazied = _read(frame).lazy()
    assert_frame_equal(lazied.to_polars(lazy=True).collect(), expected)
    assert_frame_equal(lazied.to_polars(include_properties=['name', 'other']), expected.select(
        'name', pl.lit(None).alias('other'), 't', 'geometry_type', 'lon', 'lat',
    ))


def test_lazy_after_frame_calls():
    frame = _frame()
    fc = _read(frame.lazy())
    chain = fc.pipe(lambda d: d.filter(pl.col('speed') > 5).sort('speed').with_columns(knots=pl.col('speed') * 2))
    assert '_pending' in chain.__dict__
    expected = _read(frame).pipe(lambda d: d.filter(pl.col('speed') > 5).sort('speed').with_columns(knots=pl.col('speed') * 2))

    for geometry_as in ('geostructures', 'wkt'):
        plan = chain.to_polars(lazy=True, geometry_as=geometry_as)
        assert '_pending' in chain.__dict__  # nothing was run
        out = plan.collect()
        assert '__row' not in out.columns and not any(x.startswith('__gs') for x in out.columns)
        assert_frame_equal(out, expected.to_polars(geometry_as=geometry_as))
        # Eager: the plan run once
        assert_frame_equal(chain.to_polars(geometry_as=geometry_as), out)
        assert '_pending' in chain.__dict__

    assert_frame_equal(chain.to_polars(include_properties=['knots', 'x']), expected.to_polars(include_properties=['knots', 'x']))

    # Once its rows are known, the stores are added beside the plan
    assert len(chain) == len(expected)
    assert_frame_equal(chain.to_polars(lazy=True).collect(), expected.to_polars())
    assert_frame_equal(chain.to_polars(), expected.to_polars())


# ---------------------------------------------------------------- round trips


def test_round_trip_polars():
    frame = _frame()
    for source in (frame, frame.lazy()):
        fc = _read(source)
        assert fc.to_polars().select(frame.columns).equals(frame)
        assert fc.to_polars(lazy=True).collect().select(frame.columns).equals(frame)

        # And back: geostructures' own form
        out = fc.to_polars()
        back = _read(out)
        assert back == _read(frame)
        assert back.to_polars().equals(out)
        assert _read(out.lazy()).to_polars().equals(out)

    # Every collection: from_polars(fc.to_polars()) gives fc back
    shapes = [
        GeoPoint(Coordinate(*np.random.default_rng(i).uniform(-90, 90, 2).tolist()), dt=T0 + timedelta(hours=i), properties={'i': i})
        for i in range(10)
    ]
    for cls in (FeatureCollection, Track):
        assert cls.from_polars(cls(shapes).to_polars()) == cls(shapes)


def test_round_trip_wkt():
    rng = np.random.default_rng(7)
    n = 2000
    frame = _frame(n).with_columns(lon=pl.Series(rng.uniform(-180, 180, n)), lat=pl.Series(rng.uniform(-90, 90, n)))
    fc = _read(frame)
    out = fc.to_polars(geometry_as='wkt')
    for source in (out, out.lazy()):
        back = FeatureCollection.from_polars(source, time_start_field='t', time_end_field='t')
        np.testing.assert_allclose(_coords(back), _coords(fc), rtol=0, atol=1e-12)
        assert [x.properties for x in back] == [x.properties for x in fc]
        assert back.to_polars(geometry_as='wkt').equals(out)
        # Its coordinates are written as longitude and latitude
        assert back.to_polars().columns[-3:] == ['geometry_type', 'longitude', 'latitude']

    # pandas: the frame's own columns and index back, the points through WKT
    df = _pandas(frame)
    df.index = pd.RangeIndex(10, 10 + n)
    pfc = FeatureCollection.from_pandas(df, **FIELDS)
    out = pfc.to_pandas()
    assert out.columns.tolist() == ['id', 'name', 'speed', 't', 'geometry']
    pd.testing.assert_frame_equal(out[['id', 'name', 'speed', 't']], df[['id', 'name', 'speed', 't']])
    back = FeatureCollection.from_pandas(out, time_start_field='t', time_end_field='t')
    np.testing.assert_allclose(_coords(back), _coords(pfc), rtol=0, atol=1e-12)
    assert [x.properties for x in back] == [x.properties for x in pfc]


def test_reading_back_geometry_type():
    out = _read(_frame()).to_polars()
    for dtype in (pl.Categorical, pl.String):
        back = _read(out.with_columns(pl.col('geometry_type').cast(dtype)))
        assert 'geometry_type' not in back[0].properties
        assert back == _read(_frame())
    with pytest.raises(ValueError, match="row 2's geometry_type is 'GeoCircle'"):
        _read(out.with_columns(geometry_type=pl.Series(['GeoPoint', 'GeoPoint', 'GeoCircle'] + ['GeoPoint'] * (N - 3))))
    with pytest.raises(ValueError, match="row 0's geometry_type is None"):
        _read(out.with_columns(geometry_type=pl.lit(None, dtype=pl.String)))
    # A geometry_type column of another type is data
    assert _read(out.with_columns(geometry_type=pl.lit(1)))[0].properties['geometry_type'] == 1

    with pytest.raises(ValueError, match="'z' column has missing values"):
        _read(out.with_columns(z=pl.lit(None, dtype=pl.Float64)))

    # pandas the same
    df = _pandas(_frame()).assign(geometry_type='GeoPoint')
    back = FeatureCollection.from_pandas(df, **FIELDS)
    assert 'geometry_type' not in back[0].properties
    df['geometry_type'] = df['geometry_type'].astype('category')
    assert FeatureCollection.from_pandas(df.assign(z=2.0), **FIELDS)[0].coordinate.z == 2.0
    with pytest.raises(ValueError, match="row 0's geometry_type is 'GeoBox'"):
        FeatureCollection.from_pandas(df.assign(geometry_type='GeoBox'), **FIELDS)
    with pytest.raises(ValueError, match="row 0's geometry_type is None"):
        FeatureCollection.from_pandas(df.assign(geometry_type=[None] + ['GeoPoint'] * (N - 1)), **FIELDS)
    with pytest.raises(ValueError, match="'m' column has missing values"):
        FeatureCollection.from_pandas(df.assign(m=np.nan), **FIELDS)


def test_reading_back_wkt():
    texts = ['POINT (1 2)', 'point z(3 4 5)', ' POINT  ( -1.5   2.5 )']
    with pytest.raises(ValueError, match='every point to have Z, or none'):
        FeatureCollection.from_polars(pl.DataFrame({'geometry': texts}))
    fc = FeatureCollection.from_polars(pl.DataFrame({'geometry': [texts[0], texts[2]], 'a': [1, 2]}))
    assert _coords(fc).tolist() == [[1.0, 2.0], [-1.5, 2.5]]
    assert fc[1].properties == {'a': 2}
    fc = FeatureCollection.from_pandas(pd.DataFrame({'geometry': ['POINT M(1 2 3)'], 'a': [1]}))
    assert fc[0].coordinate.m == 3.0 and fc[0].coordinate.z is None

    with pytest.raises(ValueError, match="row 1's geometry is 'LINESTRING"):
        FeatureCollection.from_polars(pl.DataFrame({'geometry': ['POINT(1 2)', 'LINESTRING(0 0, 1 1)']}))
    with pytest.raises(ValueError, match="row 0's geometry is 'POINT"):
        FeatureCollection.from_pandas(pd.DataFrame({'geometry': ['POINT(x 2)']}))
    with pytest.raises(ValueError, match="row 0's geometry is None"):
        FeatureCollection.from_polars(pl.DataFrame({'geometry': [None]}, schema={'geometry': pl.String}))

    # With coordinate columns beside it, text is not read (as before)
    frame = pl.DataFrame({'geometry': ['nonsense'], 'longitude': [1.0], 'latitude': [2.0]})
    assert _coords(FeatureCollection.from_polars(frame)).tolist() == [[1.0, 2.0]]
    assert _coords(FeatureCollection.from_pandas(pd.DataFrame(frame.to_dict(as_series=False)))).tolist() == [[1.0, 2.0]]

    # A crs projects the text's points
    pyproj = pytest.importorskip('pyproj')
    x, y = pyproj.Transformer.from_crs('EPSG:3857', 'EPSG:4326', always_xy=True).transform(100000.0, 200000.0)
    fc = FeatureCollection.from_polars(pl.DataFrame({'geometry': ['POINT(100000 200000)']}), crs='EPSG:3857')
    np.testing.assert_allclose(_coords(fc), [[x, y]], rtol=0, atol=1e-12)


def test_reading_back_wkt_lazily_checks_the_rows():
    frame = _read(_frame()).to_polars(geometry_as='wkt')
    lazy = FeatureCollection.from_polars(frame.lazy(), time_start_field='t', time_end_field='t')
    assert lazy[3].properties['name'] == 'p3'
    # A plan that gives its rows back in another order on each run is caught
    shuffled = FeatureCollection.from_polars(
        frame.lazy().select(pl.all().shuffle()), time_start_field='t', time_end_field='t'
    )
    with pytest.raises(ValueError, match='different points'):
        _ = shuffled[3].properties


# ---------------------------------------------------------------- to_pandas


def test_to_pandas_pandas_held():
    df = _pandas(_frame())
    fc = FeatureCollection.from_pandas(df, **FIELDS)
    out = fc.to_pandas()
    assert out.columns.tolist() == ['id', 'name', 'speed', 't', 'geometry']
    assert out['geometry'].tolist() == [x.to_wkt() for x in fc]
    # Shared where pandas copies on write; copied on pandas 2 without it
    from geostructures._pandas_io import _copy_on_write
    assert np.shares_memory(out['speed'].to_numpy(), df['speed'].to_numpy()) == _copy_on_write(pd)
    out.loc[0, 'speed'] = -1
    assert df.loc[0, 'speed'] != -1 and fc[0].properties['speed'] != -1

    with pytest.raises(ValueError, match="geometry_as='wkt' only"):
        fc.to_pandas(geometry_as='geostructures')
    with pytest.raises(ValueError, match="geometry_as must be 'wkt', not 'x'"):
        fc.to_pandas(geometry_as='x')

    out = fc.to_pandas(include_properties=['speed', 'gone'])
    assert out.columns.tolist() == ['speed', 'gone', 't', 'geometry']
    assert out['gone'].isna().all()

    # A naive source stays naive; rows without a time are missing
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        naive = df.assign(t=df['t'].dt.tz_localize(None))
        out = FeatureCollection.from_pandas(naive, **FIELDS).to_pandas()
    pd.testing.assert_series_equal(out['t'], naive['t'])
    shapes = [GeoPoint(Coordinate(1.0, 2.0), dt=T0), GeoPoint(Coordinate(1.0, 2.0))]
    out = FeatureCollection(shapes).to_pandas()
    assert out['datetime_start'].isna().tolist() == [False, True]
    zoned = [GeoPoint(Coordinate(1.0, 2.0), dt=datetime(2024, 1, 1, tzinfo=ZoneInfo('Asia/Tokyo')))]
    assert str(FeatureCollection(zoned).to_pandas()['datetime_end'].dt.tz) == 'Asia/Tokyo'


def test_to_pandas_after_frame_calls():
    df = _pandas(_frame())
    fc = FeatureCollection.from_pandas(df, **FIELDS)
    out = fc.pipe(lambda d: d.query('speed > 5').sort_values('speed').assign(knots=lambda x: x['speed'] * 2))
    expected = df.query('speed > 5').sort_values('speed').assign(knots=lambda x: x['speed'] * 2)
    got = out.to_pandas()
    pd.testing.assert_frame_equal(got.drop(columns='geometry'), expected.drop(columns=['lon', 'lat'])[got.columns[:-1]])
    assert got.index.tolist() == expected.index.tolist()


def test_to_pandas_other_holders():
    frame = _frame()
    expected = _read(frame).to_polars(geometry_as='wkt')
    for fc in (_read(frame), _read(frame.lazy()), _read(frame.lazy()).pipe(lambda d: d.filter(pl.col('speed') > 0))):
        out = fc.to_pandas()
        assert out.columns.tolist() == expected.columns
        assert out['geometry'].tolist() == expected['geometry'].to_list()
        assert out['t'].tolist() == expected['t'].to_list()
        assert str(out['t'].dt.tz) == 'UTC'
        assert out['name'].tolist() == expected['name'].to_list()

    shapes = [GeoPoint(Coordinate(1.0, 2.0), properties={'a': 1}), GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0), properties={'b': 'x'})]
    out = FeatureCollection(shapes).to_pandas()
    assert out.columns.tolist() == ['a', 'b', 'geometry']
    assert out['geometry'].tolist() == [x.to_wkt() for x in shapes]
    assert FeatureCollection([]).to_pandas().shape == (0, 1)
    assert FeatureCollection([]).to_pandas(return_geometry=False).shape == (0, 0)


def test_polars_to_pandas_column_by_column():
    from geostructures import _pandas_io

    frame = pl.DataFrame({
        'f': [1.0, None], 'i': [1, None], 's': ['a', None], 'b': [True, False],
        'tz': [T0, None], 'naive': [datetime(2024, 1, 1), datetime(2024, 1, 2)],
    }).with_columns(pl.col('tz').dt.convert_time_zone('Europe/Paris'), pl.col('naive').dt.cast_time_unit('ns'))
    out = _pandas_io._from_polars(pd, frame)
    assert out.columns.tolist() == frame.columns
    assert out['f'].isna().tolist() == [False, True]
    assert out['s'].tolist()[0] == 'a'
    assert str(out['tz'].dt.tz) == 'Europe/Paris' and out['tz'].isna().tolist() == [False, True]
    assert out['tz'][0] == pd.Timestamp(T0)
    assert out['naive'].dt.tz is None and out['naive'][1] == pd.Timestamp(2024, 1, 2)
    assert _pandas_io._from_polars(pd, pl.DataFrame()).shape == (0, 0)


def test_pandas_to_polars_column_by_column(monkeypatch):
    from geostructures import _polars_io

    monkeypatch.setattr(_polars_io, '_pyarrow', lambda: False)
    df = pd.DataFrame({
        'f': [1.0, np.nan], 'i': [1, 2], 'n': pd.array([1, None], dtype='Int64'), 's': ['a', None],
        'tz': pd.to_datetime([T0, None], utc=True).tz_convert('Europe/Paris'), 'ns': pd.to_datetime(['2024-01-01', '2024-01-02']).as_unit('ns'),
        'mixed': [1, 'x'], 'us': pd.to_datetime(['2024-01-01', '2024-01-02']).as_unit('us'),
    })
    out = _polars_io._from_pandas(pl, df, list(df.columns))
    assert out['f'].to_list()[0] == 1.0 and out['i'].to_list() == [1, 2]
    assert out['n'].to_list() == [1, None] and out['s'].to_list() == ['a', None]
    assert out['tz'].dtype == pl.Datetime(df['tz'].dt.unit, 'Europe/Paris') and out['tz'].to_list()[1] is None
    # In its own unit, as pyarrow keeps it
    assert out['ns'].dtype == pl.Datetime('ns') and out['mixed'].dtype == pl.Object
    assert out['us'].to_list() == out['ns'].to_list()

    fc = FeatureCollection.from_pandas(_pandas(_frame()), **FIELDS)
    assert_frame_equal(fc.to_polars(), _read(_frame()).to_polars())


def test_the_tools_own_conversions_with_pyarrow(monkeypatch):
    from geostructures import _pandas_io, _polars_io

    calls = []

    class _Frame:
        def __init__(self, frame):
            self.frame = frame

    monkeypatch.setattr(_polars_io, '_pyarrow', lambda: True)
    monkeypatch.setattr(pl, 'from_pandas', lambda df: calls.append('from_pandas') or pl.DataFrame({x: df[x].tolist() for x in df.columns}))
    fc = FeatureCollection.from_pandas(_pandas(_frame()), **FIELDS)
    assert fc.to_polars()['name'].to_list() == _frame()['name'].to_list()
    assert fc.to_polars(include_properties=[]).columns == ['t', 'geometry_type', 'lon', 'lat']
    assert calls == ['from_pandas']

    # A column the tool's own conversion refuses goes through numpy, the rest as before
    def _refusing(df):
        calls.append('from_pandas')
        if any(df[x].map(type).nunique() > 1 for x in df.columns):
            raise ValueError('Could not convert (as pyarrow does for mixed types)')
        return pl.DataFrame({x: df[x].tolist() for x in df.columns})

    monkeypatch.setattr(pl, 'from_pandas', _refusing)
    mixed = _pandas(_frame()).assign(mixed=[1, 'x'] * (N // 2))
    out = FeatureCollection.from_pandas(mixed, **FIELDS).to_polars()
    assert out['mixed'].dtype == pl.Object and out['mixed'].to_list()[:2] == [1, 'x']
    assert out['name'].to_list() == _frame()['name'].to_list()

    monkeypatch.setattr(_polars_io, '_pyarrow', lambda: True)
    monkeypatch.setattr(pl.DataFrame, 'to_pandas', lambda self: calls.append('to_pandas') or pd.DataFrame({'x': [1]}))
    assert _read(_frame()).to_pandas().columns.tolist() == ['x']
    assert calls[-1] == 'to_pandas'


# ---------------------------------------------------------------- pandas 2, and one tool installed


def test_to_pandas_on_pandas_2_without_copy_on_write(monkeypatch):
    """The copy is made where pandas would write through; real pandas 2.2 is checked outside the suite"""
    from geostructures import _pandas_io

    df = _pandas(_frame())
    fc = FeatureCollection.from_pandas(df, **FIELDS)
    monkeypatch.setattr(_pandas_io, '_copy_on_write', lambda pd: False)
    monkeypatch.setattr(_pandas_io, '_major', lambda pd: 2)
    concat = pd.concat
    seen = []
    monkeypatch.setattr(pd, 'concat', lambda *a, **k: seen.append(k) or concat(*a, axis=1))
    out = fc.to_pandas()
    assert not np.shares_memory(out['speed'].to_numpy(), df['speed'].to_numpy())
    assert seen[-1] == {'axis': 1, 'copy': False}


def test_with_polars_only(monkeypatch):
    for name in ('pandas', 'geopandas', 'pyarrow'):
        monkeypatch.setitem(sys.modules, name, None)
    frame = _frame()
    fc = _read(frame)
    assert fc.to_polars().select(frame.columns).equals(frame)
    assert _read(fc.to_polars(geometry_as='wkt'), lon_field='x', lat_field='y') == FeatureCollection.from_polars(
        fc.to_polars(geometry_as='wkt'), time_start_field='t', time_end_field='t'
    )
    with pytest.raises(ImportError, match='pandas'):
        fc.to_pandas()


def test_with_pandas_only(monkeypatch):
    for name in ('polars', 'geopandas', 'pyarrow'):
        monkeypatch.setitem(sys.modules, name, None)
    df = _pandas(_frame())
    fc = FeatureCollection.from_pandas(df, **FIELDS)
    out = fc.to_pandas()
    assert out.columns.tolist() == ['id', 'name', 'speed', 't', 'geometry']
    back = FeatureCollection.from_pandas(out, time_start_field='t', time_end_field='t')
    assert len(back) == N
    assert FeatureCollection([GeoPoint(Coordinate(1.0, 2.0))]).to_pandas()['geometry'].tolist() == ['POINT(1 2)']
    with pytest.raises(ImportError, match='polars'):
        fc.to_polars()


# ---------------------------------------------------------------- never visible


def _states():
    """Collections in each holder state the 3.1 probe checks"""
    frame = _frame()
    with_row = frame.with_columns(__row=pl.lit(7))
    lazy = _read(frame.lazy())
    resolved = lazy.pipe(lambda d: d.filter(pl.col('speed') > 5).sort('speed'))
    len(resolved)
    df = _pandas(frame)
    pandas_fc = FeatureCollection.from_pandas(df, **FIELDS)
    changed = pandas_fc.pipe(lambda d: d.query('speed > 3').assign(knots=lambda x: x['speed'] * 2))
    return {
        'eager': _read(frame),
        'eager after calls': _read(frame).pipe(lambda d: d.filter(pl.col('speed') > 3).with_columns(k=pl.lit(1)).sort('speed')),
        'eager track': _read(frame, Track).pipe(lambda d: d.filter(pl.col('speed') > 3)),
        'lazy': lazy,
        'lazy pending': lazy.pipe(lambda d: d.filter(pl.col('speed') > 5).sort('speed')),
        'lazy resolved': resolved,
        'pandas': pandas_fc,
        'pandas after calls': changed,
        'data column named __row': _read(with_row),
    }


def _shown(value):
    """Every text a user can see of an output"""
    if isinstance(value, pl.LazyFrame):
        value = value.collect()
    texts = [str(list(value.columns)), str(value), repr(value), value._repr_html_()]
    return ' '.join(texts)


@pytest.mark.parametrize('state', [
    'eager', 'eager after calls', 'eager track', 'lazy', 'lazy pending', 'lazy resolved',
    'pandas', 'pandas after calls', 'data column named __row',
])
def test_row_never_visible(state):
    fc = _states()[state]
    outputs = [
        fc.to_polars(), fc.to_polars(geometry_as='wkt'), fc.to_pandas(), fc.to_polars(lazy=True),
        fc.to_polars(lazy=True, geometry_as='wkt'), fc.to_polars(return_geometry=False),
    ]
    for out in outputs:
        shown = _shown(out)
        if state == 'data column named __row':
            # The data's own column, and nothing of geostructures'
            assert shown.count('__row') >= 1 and 'gs_row' not in shown and '__gs' not in shown
            continue
        assert '__row' not in shown and '__gs' not in shown, state
    if state != 'lazy pending':
        # Plan text is the documented exception only for a chain's plan
        plan = fc.to_polars(lazy=True)
        assert '__gs' not in str(plan) or state.startswith('lazy')


# ---------------------------------------------------------------- geostructures.errors


def test_errors_module():
    assert _frame_calls.NotACollectionWarning is errors.NotACollectionWarning
    assert _frame_calls.RowsRefusedWarning is errors.RowsRefusedWarning
    assert _frame_calls.TrackOrderWarning is errors.TrackOrderWarning
    assert _frame_in_place.FrameDroppedWarning is errors.FrameDroppedWarning
    for name in errors.__all__:
        assert issubclass(getattr(errors, name), UserWarning)

    track = _read(_frame(), Track)
    with warnings.catch_warnings():
        warnings.simplefilter('error', errors.TrackOrderWarning)
        with pytest.raises(errors.TrackOrderWarning):
            track.pipe(lambda d: d.sort('speed'))


def test_frame_dropped_warning_says_what_the_points_hold():
    frame = _read(_frame()).to_polars().with_columns(z=pl.lit(1.0))
    for points, shape, text in (
        (frame, GeoPoint(Coordinate(1.0, 2.0)), 'GeoPoints with Z and without M only'),
        (frame.with_columns(m=pl.lit(2.0)), GeoPoint(Coordinate(1.0, 2.0, 1.0)), 'with Z and M only'),
        (frame.drop('z').with_columns(m=pl.lit(2.0)), GeoPoint(Coordinate(1.0, 2.0)), 'with M and without Z only'),
        (frame.drop('z'), GeoPoint(Coordinate(1.0, 2.0, 3.0)), 'without Z or M only'),
    ):
        fc = _read(points)
        with pytest.warns(errors.FrameDroppedWarning, match=text):
            fc.append(shape)


# ---------------------------------------------------------------- lazy outputs check their rows


def _from(source, **kwargs):
    return FeatureCollection.from_polars(source, **{'lon_field': 'lon', 'lat_field': 'lat', **kwargs})


def _shuffled(plan):
    """A plan that gives its rows back in another order on every run"""
    return plan.with_columns(_k=pl.int_range(pl.len()).shuffle()).sort('_k').drop('_k')


def _ordered_base(n=2000):
    return pl.DataFrame({'id': np.arange(n), 'lon': np.arange(n) * 0.01, 'lat': np.arange(n) * 0.005})


def _never_mismatched(plan, lon='lon'):
    """Collected, the plan either raises the row-order error or pairs each row with its own point"""
    try:
        out = plan.collect()
    except ValueError as error:
        assert 'different points' in str(error)
        return None
    assert out[lon].to_numpy() == pytest.approx(out['id'].to_numpy() * 0.01, abs=1e-9)
    return out


def _times(n=2000):
    """A second apart from T0, one missing"""
    return pl.Series('t', [T0 + timedelta(seconds=i) for i in range(n)]).dt.cast_time_unit('us').scatter([5], None)


def _reordering_holders():
    """The holders (QA's table, 3.2c) whose lazy output adds the stores beside a plan that runs again"""
    base = _ordered_base()
    timed = base.with_columns(t=_times())
    resolved = _from(base.lazy()).pipe(lambda d: d.unique())
    len(resolved)
    shuffle = _from(base.lazy())
    shuffle = shuffle.pipe(lambda d: d.with_columns(_k=pl.int_range(pl.len()).shuffle()).sort('_k').drop('_k'))
    len(shuffle)
    return {
        'unique, wkt': (_from(base.lazy().unique()), {'geometry_as': 'wkt'}),
        'unique, a time with a null': (_from(timed.lazy().unique(), time_start_field='t', time_end_field='t'), {}),
        'unique, wrapped': (_from(base.lazy().unique().with_columns(pl.col('lon') + 360)), {}),
        'shuffled': (_from(_shuffled(base.lazy().with_columns(pl.col('lon') + 360))), {}),
        'resolved unique': (resolved, {}),
        'resolved shuffle': (shuffle, {}),
        'subset of the given plan': (_from(base.lazy().unique())[:5], {}),
        'subset, shuffled': (_from(_shuffled(base.lazy()))[10:20], {}),
    }


@pytest.mark.parametrize('name', list(_reordering_holders()))
def test_lazy_output_never_pairs_rows_with_other_points(name):
    fc, kwargs = _reordering_holders()[name]
    plan = fc.to_polars(lazy=True, **kwargs)
    for _ in range(3):
        out = _never_mismatched(plan if 'geometry_as' not in kwargs else plan.with_columns(
            lon=pl.col('geometry').str.extract(r'POINT\(([^ ]+) ', 1).cast(pl.Float64)
        ))
        if out is not None and 't' in out.columns:
            assert out['t'].equals(_times().gather(out['id']).alias('t'))
        if out is not None and name.startswith('subset'):
            # The collection's own rows, not other rows from another run
            assert out['lon'].to_list() == pytest.approx([x.coordinate.longitude for x in fc])


def test_lazy_output_raises_on_a_plan_that_reorders():
    base = _ordered_base()
    for fc, kwargs in (
        (_from(_shuffled(base.lazy()).with_columns(pl.col('lon') + 360)), {}),
        (_from(_shuffled(base.lazy()))[:50], {}),
        (_from(_shuffled(base.lazy())), {'geometry_as': 'wkt'}),
    ):
        plan = fc.to_polars(lazy=True, **kwargs)
        with pytest.raises(ValueError, match='different points'):
            plan.collect()
        # The check sees the whole plan: a filter or a head after it does not hide it
        with pytest.raises(ValueError, match='different points'):
            plan.filter(pl.col('id') < 3).collect()
        with pytest.raises(ValueError, match='different points'):
            plan.head(3).collect()


def test_lazy_output_crs_source_checked():
    pytest.importorskip('pyproj')
    base = _ordered_base().with_columns(x=pl.col('lon') * 1000 + 500000, y=pl.col('lat') * 1000)
    eager = _from(base, lon_field='x', lat_field='y', crs='EPSG:32631').to_polars()
    fc = _from(_shuffled(base.lazy()), lon_field='x', lat_field='y', crs='EPSG:32631')
    with pytest.raises(ValueError, match='different points'):
        fc.to_polars(lazy=True).collect()
    # In order, it is the eager output
    fc = _from(base.lazy(), lon_field='x', lat_field='y', crs='EPSG:32631')
    assert_frame_equal(fc.to_polars(lazy=True).collect(), eager)
    assert '__gs' not in _plan_text(fc.to_polars(lazy=True))


def test_lazy_output_controls_run():
    base = _ordered_base()
    expected = _from(base)
    for chain in (
        lambda fc: fc.pipe(lambda d: d.filter(pl.col('id') % 3 == 0)),
        lambda fc: fc.pipe(lambda d: d.unique(maintain_order=True)),
    ):
        fc = chain(_from(base.lazy()))
        len(fc)
        assert_frame_equal(fc.to_polars(lazy=True).collect(), chain(expected).to_polars())
    # Filters after the output give the same rows as on the eager output
    fc = _from(base.lazy().with_columns(pl.col('lon') + 360))
    out = fc.to_polars(lazy=True)
    assert_frame_equal(out.filter(pl.col('id') < 7).collect(), expected.to_polars().filter(pl.col('id') < 7))
    assert_frame_equal(out.head(3).collect(), expected.to_polars().head(3))
    assert_frame_equal(fc[:0].to_polars(lazy=True).collect(), expected[:0].to_polars())


def test_lazy_output_plan_text_without_hidden_names():
    base = _ordered_base(50)
    sources = [
        (base.lazy().with_columns(pl.col('lon') + 360), {}),
        (base.lazy(), {'geometry_as': 'wkt'}),
        (_from(base).to_polars(geometry_as='wkt').lazy(), None),
    ]
    for source, kwargs in sources:
        if kwargs is None:
            fc, kwargs = FeatureCollection.from_polars(source), {}
        else:
            fc = _from(source)
        for held in (fc, fc[3:9]):
            plan = held.to_polars(lazy=True, **kwargs)
            assert '__gs' not in _plan_text(plan) and '__row' not in _plan_text(plan)
            assert not any(x.startswith('__') for x in plan.collect().columns)


# ---------------------------------------------------------------- reading back (QA lows, 3.2c)


def test_a_text_geometry_type_not_ours_says_so():
    for read in (
        _from,
        lambda f: FeatureCollection.from_pandas(
            pd.DataFrame(f.to_dict(as_series=False)), lon_field='lon', lat_field='lat'
        ),
    ):
        frame = pl.DataFrame({'lon': [1.0, 2.0], 'lat': [3.0, 4.0], 'geometry_type': ['Point', 'Point']})
        with pytest.raises(ValueError, match="column named 'geometry_type'.*row 0's is 'Point'.*Rename or drop"):
            read(frame)
        # Renamed, it is data
        assert read(frame.rename({'geometry_type': 'kind'}))[0].properties == {'kind': 'Point'}


def test_no_gs_growth_on_round_trips():
    _forget_warnings()
    frame = pl.DataFrame({'lon': [1.0, 2.0], 'lat': [3.0, 4.0], 'geometry_type': [1, 2]})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = _from(frame).to_polars()
        assert out.columns == ['geometry_type', 'gs_geometry_type', 'lon', 'lat']
        for _ in range(3):
            fc = _from(out)
            assert fc[1].properties == {'geometry_type': 2}
            assert_frame_equal(fc.to_polars(), out)
            back = FeatureCollection.from_pandas(fc.to_pandas())
            assert back[1].properties == {'geometry_type': 2}
            assert list(back.to_pandas().columns) == list(fc.to_pandas().columns) == ['geometry_type', 'geometry']
            out = fc.to_polars()

        # A clashing z of the points' own: gs_z reads back as the points' z
        points = FeatureCollection([
            GeoPoint(Coordinate(1.0, 2.0, z=5.0), properties={'z': 'data', 'longitude': 'mine'}),
            GeoPoint(Coordinate(3.0, 4.0, z=6.0), properties={'z': 'data2', 'longitude': 'mine2'}),
        ])
        out = points.to_polars()
        assert {'gs_z', 'gs_longitude'} <= set(out.columns)
        as_pandas = pd.DataFrame(out.to_dict(as_series=False))
        for back in (FeatureCollection.from_polars(out), FeatureCollection.from_pandas(as_pandas)):
            assert [x.coordinate.z for x in back] == [5.0, 6.0]
            assert [x.coordinate.longitude for x in back] == [1.0, 3.0]
            assert back[0].properties == {'z': 'data', 'longitude': 'mine'}
            assert back.to_polars().columns == out.columns
    _forget_warnings()


def test_a_list_built_geometry_property_round_trips():
    _forget_warnings()
    fc = FeatureCollection([
        GeoPoint(Coordinate(1.0, 2.0), properties={'geometry': 'mine'}),
        GeoPoint(Coordinate(3.0, 4.0), properties={'geometry': 'mine2'}),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for geometry_as in ('geostructures', 'wkt'):
            out = fc.to_polars(geometry_as=geometry_as)
            for back in (
                FeatureCollection.from_polars(out),
                FeatureCollection.from_polars(out.lazy()),
                FeatureCollection.from_pandas(pd.DataFrame(out.to_dict(as_series=False))),
            ):
                assert [x.properties for x in back] == [{'geometry': 'mine'}, {'geometry': 'mine2'}]
                assert _coords(back).tolist() == [[1.0, 2.0], [3.0, 4.0]]
                assert_frame_equal(back.to_polars(geometry_as=geometry_as), out)
    # Outside geostructures' own form, a text geometry beside coordinates is still not read
    frame = pl.DataFrame({'geometry': ['nonsense'], 'longitude': [1.0], 'latitude': [2.0]})
    assert FeatureCollection.from_polars(frame)[0].properties == {}
    _forget_warnings()


def test_polars_to_pandas_categories_and_dates_without_pyarrow():
    from geostructures import _pandas_io

    frame = pl.DataFrame({
        'cat': pl.Series(['y', None, 'x', 'y'], dtype=pl.Categorical),
        'enum': pl.Series(['b', None, 'a', 'b'], dtype=pl.Enum(['a', 'b', 'c'])),
        'date': [datetime(2024, 1, 1).date(), None, datetime(2024, 3, 1).date(), None],
    })
    out = _pandas_io._from_polars(pd, frame)
    assert isinstance(out['cat'].dtype, pd.CategoricalDtype)
    assert out['cat'].cat.categories.tolist() == ['y', 'x']
    assert out['cat'].tolist()[0] == 'y' and out['cat'].isna().tolist() == [False, True, False, False]
    assert out['enum'].cat.categories.tolist() == ['a', 'b', 'c']
    assert out['enum'].isna().tolist() == [False, True, False, False]
    assert str(out['date'].dtype) == 'datetime64[ms]'
    assert out['date'][2] == pd.Timestamp(2024, 3, 1) and out['date'].isna().tolist() == [False, True, False, True]


def test_the_check_inside_the_plan():
    # (Polars runs it on its own threads, which coverage does not trace)
    from geostructures._polars_io import _checked

    stored = pl.Series('s', [1, 2])
    lon, lat = pl.Series([1.0, 362.0]), pl.Series([3.0, 4.0])
    degrees = np.array([1.0, 2.0]), np.array([3.0, 4.0])
    assert _checked([lon, lat], degrees, True, stored) is stored
    raw = np.array([1.0, 362.0]), np.array([3.0, 4.0])
    assert _checked([lon, lat], raw, False, stored, return_dtype=pl.Int64) is stored
    for parts, expected, wrap in (
        ([lon.reverse(), lat], degrees, True),
        ([lon.reverse(), lat], raw, False),
        ([lon[:1], lat[:1]], raw, False),
        ([pl.Series([np.nan, 2.0]), lat], degrees, True),
    ):
        with pytest.raises(ValueError, match='different points'):
            _checked(parts, expected, wrap, stored)


def test_the_check_inside_the_plan_runs_once_on_numpy_alone(monkeypatch):
    # Polars runs it on its own threads, where pyproj is not safe on every
    # version (a segfault on Python 3.10 with pyproj 3.7.1): the crs is read,
    # and the source's own x and y kept, on the calling thread
    import threading

    from geostructures import _crs, _polars_io

    pytest.importorskip('pyproj')
    main = threading.main_thread()
    for name in ('is_wgs84', 'project_xy'):
        for module in (_crs, _polars_io):
            original = getattr(module, name)

            def _guarded(*args, _original=original, **kwargs):
                assert threading.current_thread() is main, 'pyproj called off the main thread'
                return _original(*args, **kwargs)

            monkeypatch.setattr(module, name, _guarded)
    runs = []
    original_checked = _polars_io._checked

    def _counted(parts, **kwargs):
        runs.append(len(parts[0]))
        return original_checked(parts, **kwargs)

    monkeypatch.setattr(_polars_io, '_checked', _counted)

    base = _ordered_base(5000).with_columns(x=pl.col('lon') * 1000 + 500000, y=pl.col('lat') * 1000)
    eager = _from(base, lon_field='x', lat_field='y', crs='EPSG:32631')
    fc = _from(base.lazy(), lon_field='x', lat_field='y', crs='EPSG:32631')
    chain = fc.pipe(lambda d: d.filter(pl.col('id') % 2 == 0))
    len(chain)
    for _ in range(5):
        assert_frame_equal(fc.to_polars(lazy=True).collect(), eager.to_polars())
        assert_frame_equal(fc[::2].to_polars(lazy=True, geometry_as='wkt').collect(), eager[::2].to_polars(geometry_as='wkt'))
        assert_frame_equal(chain.to_polars(lazy=True).collect(), eager[::2].to_polars())
    assert runs == [5000, 2500, 2500] * 5
    # A crs plan that reorders is still caught, on the raw x and y
    with pytest.raises(ValueError, match='different points'):
        _from(_shuffled(base.lazy()), lon_field='x', lat_field='y', crs='EPSG:32631').to_polars(lazy=True).collect()


def test_a_data_z_column_stays_data_on_round_trips():
    frame = pl.DataFrame({'z': [7.0, 8.0], 'lon': [1.0, 2.0], 'lat': [3.0, 4.0], 'm': [1.0, 2.0]})
    fc = _from(frame)
    for _ in range(2):
        out = fc.to_polars()
        assert out.columns == ['z', 'm', 'geometry_type', 'lon', 'lat']
        for back in (_from(out), _from(out.lazy()), FeatureCollection.from_pandas(
            pd.DataFrame(out.to_dict(as_series=False)), lon_field='lon', lat_field='lat'
        )):
            assert back[1].properties == {'z': 8.0, 'm': 2.0}
            assert back[1].coordinate.z is None and back[1].coordinate.m is None
        fc = _from(out)
    # The points' own z and m, after geometry_type, are still read as theirs
    points = FeatureCollection([GeoPoint(Coordinate(1.0, 2.0, z=5.0, m=6.0), properties={'z': 'data'})])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        back = FeatureCollection.from_polars(points.to_polars())
    assert back[0].coordinate.z == 5.0 and back[0].coordinate.m == 6.0 and back[0].properties == {'z': 'data'}



def test_pandas_mixed_column_with_pyarrow_installed():
    pytest.importorskip('pyarrow')
    df = _pandas(_frame()).assign(mixed=[1, 'x'] * (N // 2))
    out = FeatureCollection.from_pandas(df, **FIELDS).to_polars()
    assert out['mixed'].dtype == pl.Object and out['mixed'].to_list()[:2] == [1, 'x']
    assert out['speed'].to_list() == df['speed'].tolist()


# ---------------------------------------------------------------- a pending chain over a source that reorders


def _pending_holders(base):
    """Chains whose rows are not yet known, over a source as given"""
    return {
        'filter': lambda fc: fc.pipe(lambda d: d.filter(pl.col('id') > 5)),
        'filter then sort': lambda fc: fc.pipe(lambda d: d.filter(pl.col('id') % 2 == 0).sort('id', descending=True)),
        'with_columns then filter': lambda fc: fc.pipe(lambda d: d.with_columns(k=pl.col('id') * 2).filter(pl.col('k') > 9)),
    }


@pytest.mark.parametrize('kwargs', [{}, {'geometry_as': 'wkt'}, {'return_geometry': False}])
def test_pending_chain_over_a_reordering_source_raises(kwargs):
    base = _ordered_base(3000)
    for source in (_shuffled(base.lazy()), base.lazy().unique()):
        for chain in _pending_holders(base).values():
            fc = chain(_from(source))
            assert '_pending' in fc.__dict__
            plan = fc.to_polars(lazy=True, **kwargs)
            if kwargs.get('return_geometry') is False:
                continue
            for engine in ('auto', 'streaming'):
                with pytest.raises(ValueError, match='different points'):
                    plan.collect(engine=engine)
            with pytest.raises(ValueError, match='different points'):
                fc.to_polars(**kwargs)
            assert '_pending' in fc.__dict__


def test_pending_chain_over_a_reordering_crs_source_raises():
    pytest.importorskip('pyproj')
    base = _ordered_base(3000).with_columns(x=pl.col('lon') * 1000 + 500000, y=pl.col('lat') * 1000)
    eager = _from(base, lon_field='x', lat_field='y', crs='EPSG:32631')
    for chain in _pending_holders(base).values():
        fc = chain(_from(_shuffled(base.lazy()), lon_field='x', lat_field='y', crs='EPSG:32631'))
        with pytest.raises(ValueError, match='different points'):
            fc.to_polars(lazy=True).collect()
        # In order, it is the eager output (raw x and y checked by '__row')
        fc = chain(_from(base.lazy(), lon_field='x', lat_field='y', crs='EPSG:32631'))
        assert_frame_equal(fc.to_polars(lazy=True).collect(), chain(eager).to_polars())
        assert_frame_equal(fc.to_polars(), chain(eager).to_polars())


def test_pending_chain_over_a_rewritten_csv_raises(tmp_path):
    base = _ordered_base(3000)
    path = tmp_path / 'points.csv'
    base.write_csv(path)
    fc = _from(pl.scan_csv(path)).pipe(lambda d: d.filter(pl.col('id') > 5))
    plan = fc.to_polars(lazy=True)
    base.sample(fraction=1.0, shuffle=True, seed=3).write_csv(path)
    for engine in ('auto', 'streaming'):
        with pytest.raises(ValueError, match='different points'):
            plan.collect(engine=engine)
    with pytest.raises(ValueError, match='different points'):
        fc.to_polars()


def _labels(fc):
    """A frame to join, of the collection's own kind"""
    labels = pl.DataFrame({'g': [1, 1, 2], 'label': ['a', 'b', 'c']})
    return labels.lazy() if _is_lazy(fc) else labels


def _is_lazy(fc):
    from geostructures._polars_io import _LazyFrameRows, _PendingRows

    held = fc.__dict__.get('_pending') or fc.__dict__.get('_shapes')
    return isinstance(getattr(getattr(held, '_source', held), 'properties', None), (_LazyFrameRows, _PendingRows))


def test_pending_chain_over_a_source_in_order_equals_eager():
    base = _ordered_base(3000).with_columns(t=_times(3000), g=pl.col('id') % 7)
    eager = _from(base, time_start_field='t', time_end_field='t')
    chains = {
        **_pending_holders(base),
        'left join with repeated keys': lambda fc: fc.pipe(lambda d: d.join(
            _labels(fc), on='g', how='left', maintain_order='left_right',
        )),
        'unique call (its own order, row by row)': lambda fc: fc.pipe(lambda d: d.unique(maintain_order=True)),
    }
    for name, chain in chains.items():
        lazy = chain(_from(base.lazy(), time_start_field='t', time_end_field='t'))
        expected = chain(eager)
        for kwargs in ({}, {'geometry_as': 'wkt'}):
            plan = lazy.to_polars(lazy=True, **kwargs)
            for engine in ('auto', 'streaming'):
                assert_frame_equal(plan.collect(engine=engine), expected.to_polars(**kwargs)), name
            assert_frame_equal(lazy.to_polars(**kwargs), expected.to_polars(**kwargs)), name


def test_the_row_check_inside_the_plan():
    # (Polars runs it on its own threads, which coverage does not trace)
    from geostructures._polars_io import _FIELD, _row_checked

    rows = pl.Series('__row', [{_FIELD: 1}, {_FIELD: 0}])
    batch = pl.DataFrame({'__row': rows, 'x': [362.0, 1.0], 'y': [4.0, 3.0]}).to_struct('b')
    degrees = np.array([1.0, 2.0]), np.array([3.0, 4.0])
    assert _row_checked(batch, '__row', degrees, True).equals(rows)
    raw = np.array([1.0, 362.0]), np.array([3.0, 4.0])
    assert _row_checked(batch, '__row', raw, False, return_dtype=None).equals(rows)
    empty = batch.head(0)
    assert _row_checked(empty, '__row', raw, False).len() == 0
    wrong = ((raw[::-1], False), ((degrees[0][::-1], degrees[1]), True), ((raw[0][:1], raw[1][:1]), False))
    for expected, wrap in wrong:
        with pytest.raises(ValueError, match='different points'):
            _row_checked(batch, '__row', expected, wrap)
    # The same points, but another row's time
    timed = pl.DataFrame({'__row': rows, 'x': [1.0, 1.0], 'y': [3.0, 3.0], 't': [5, 6]}).to_struct('b')
    same = np.array([1.0, 1.0]), np.array([3.0, 3.0])
    assert _row_checked(timed, '__row', (*same, np.array([6, 5])), False).equals(rows)
    with pytest.raises(ValueError, match='different points or times'):
        _row_checked(timed, '__row', (*same, np.array([5, 6])), False)


# ---------------------------------------------------------------- every lend is checked (QA follow-up, from step 2)


_CALLS = {
    'group_by then agg': lambda fc: fc.pipe(lambda d: d.group_by('g', maintain_order=True).agg(pl.col('lon').mean())),
    'pipe': lambda fc: fc.pipe(lambda lf: lf.select('id', 'lon')),
    'select over lent columns': lambda fc: fc.pipe(lambda d: d.select('id', x=pl.col('lon') * 2)),
    'filter on a lent column, then to_polars': lambda fc: fc.pipe(lambda d: d.filter(pl.col('lon') > 10)).to_polars(),
    'with_columns diff, filter, then to_polars': lambda fc: fc.pipe(lambda d: d.with_columns(d=pl.col('lon').diff()).filter(
        pl.col('d') > 0
    )).to_polars(),
    'max': lambda fc: fc.pipe(lambda d: d.select(pl.col('lon').max())),
}


def _collected(value):
    value = value.to_polars() if hasattr(value, 'to_polars') else value
    return value.collect() if isinstance(value, pl.LazyFrame) else value


def _grouped_base(n=3000):
    return _ordered_base(n).with_columns(g=pl.col('id') % 10)


@pytest.mark.filterwarnings('ignore::geostructures.errors.NotACollectionWarning')
@pytest.mark.parametrize('name', list(_CALLS))
def test_every_frame_call_over_a_reordering_source_raises(name):
    base = _grouped_base()
    for source in (_shuffled(base.lazy()), base.lazy().unique()):
        with pytest.raises(ValueError, match='different points'):
            _collected(_CALLS[name](_from(source)))


@pytest.mark.filterwarnings('ignore::geostructures.errors.NotACollectionWarning')
@pytest.mark.parametrize('name', list(_CALLS))
def test_every_frame_call_over_a_source_in_order_equals_eager(name):
    base = _grouped_base()
    assert_frame_equal(_collected(_CALLS[name](_from(base.lazy()))), _collected(_CALLS[name](_from(base))))


@pytest.mark.filterwarnings('ignore::geostructures.errors.NotACollectionWarning')
def test_summaries_after_resolving_check_the_plan_again(tmp_path):
    # A summary call (group_by, describe...) resolves the rows, then takes the
    # lent columns beside the plan in order: a source that changes order after
    # that raises there too
    base = _grouped_base()
    path = tmp_path / 'points.csv'
    base.write_csv(path)
    fc = _from(pl.scan_csv(path)).pipe(lambda d: d.filter(pl.col('id') > 5))
    assert len(fc) == 2994
    expected = _from(base).pipe(lambda d: d.filter(pl.col('id') > 5))
    assert_frame_equal(_collected(fc.pipe(lambda d: d.group_by('g', maintain_order=True).agg(pl.col('lon').mean()))),
                       _collected(expected.pipe(lambda d: d.group_by('g', maintain_order=True).agg(pl.col('lon').mean()))))
    base.sample(fraction=1.0, shuffle=True, seed=3).write_csv(path)
    with pytest.raises(ValueError, match='different points'):
        _collected(fc.pipe(lambda d: d.group_by('g', maintain_order=True).agg(pl.col('lon').mean())))
    with pytest.raises(ValueError, match='different points'):
        _collected(fc.pipe(lambda lf: lf.select('id', 'lon')))


@pytest.mark.parametrize('crs', [False, True])
def test_chains_over_sources_in_three_orders(crs):
    """QA's pg.py: 2 sources x 3 orders x 8 chains x 4 outputs"""
    if crs:
        pytest.importorskip('pyproj')
    base = _grouped_base()
    projected = base.with_columns(x=pl.col('lon') * 1000 + 500000, y=pl.col('lat') * 1000).drop('lon', 'lat')
    fields = {'lon_field': 'x', 'lat_field': 'y', 'crs': 'EPSG:32631'} if crs else {}
    frame = projected if crs else base
    truth = _from(frame, **fields).to_polars()
    chains = {
        'filter': lambda c: c.pipe(lambda d: d.filter(pl.col('id') > 5)),
        'filter, sort, filter': lambda c: c.pipe(lambda d: d.filter(pl.col('id') > 5).sort('id', descending=True)
                                                 .filter(pl.col('g') != 3)),
        'select id only': lambda c: c.pipe(lambda d: d.select('id', '__row')),
        'select id, g': lambda c: c.pipe(lambda d: d.select('id', 'g', '__row')),
        'with_columns then select': lambda c: c.pipe(lambda d: d.with_columns(k=pl.col('id') * 2).select('id', 'k', '__row')),
        'subset then filter': lambda c: c[100:2000].pipe(lambda d: d.filter(pl.col('id') > 500)),
        'rename round trip': lambda c: c.pipe(lambda d: d.rename({'id': 'ident'}).rename({'ident': 'id'})),
        'join with repeated keys': lambda c: c.pipe(lambda d: d.join(
            _labels(c).rename({'label': 'l'}), on='g', how='left', maintain_order='left'
        )),
    }
    outputs = {
        'lazy': lambda c: c.to_polars(lazy=True).collect(),
        'streaming': lambda c: c.to_polars(lazy=True).collect(engine='streaming'),
        'eager': lambda c: c.to_polars(),
        'wkt': lambda c: c.to_polars(geometry_as='wkt'),
    }
    for order, source in (
        ('in order', lambda: frame.lazy()),
        ('shuffled', lambda: _shuffled(frame.lazy())),
        ('unique', lambda: frame.lazy().unique()),
    ):
        for chain_name, chain in chains.items():
            for out_name, output in outputs.items():
                case = f'{order} {chain_name} {out_name}'
                if order != 'in order':
                    with pytest.raises(ValueError, match='different points'):
                        output(chain(_from(source(), **fields)))
                    continue
                out = output(chain(_from(source(), **fields)))
                if out_name == 'wkt':
                    continue
                joined = out.join(truth.select('id', truth_lon=pl.col(truth.columns[-2])), on='id')
                lon = 'longitude' if crs else 'lon'
                assert (joined[lon] - joined['truth_lon']).abs().max() < 1e-9, case

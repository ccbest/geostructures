"""
The point store (step 3, phase 3.2b): longitudes, latitudes and optional Z
and M arrays matched by position, and the collections holding one, whose
points carry Z and M wherever they are built or taken.
"""
# pylint: disable=protected-access
import pickle
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoBox, GeoPoint, Track
from geostructures._frame_in_place import FrameDroppedWarning
from geostructures._point_store import PointStore
from geostructures._shapely_io import LazyPoints

UTC = timezone.utc
T0 = datetime(2024, 1, 1, tzinfo=UTC)
N = 6


def _store(z=True, m=True):
    ids = np.arange(N, dtype=np.float64)
    return PointStore(ids - 70.0, ids / 10 + 30.0, ids * 100 if z else None, ids * -1 if m else None)


# ---------------------------------------------------------------- PointStore

def test_init():
    lons, lats = np.array([1.0, 2.0]), np.array([3.0, 4.0])
    store = PointStore(lons, lats)
    assert len(store) == 2
    assert not store.has_z and not store.has_m
    assert store.z is None and store.m is None
    # Views of the arrays given: the same memory, no copy
    assert store.longitudes.base is lons and store.latitudes.base is lats
    assert np.shares_memory(store.longitudes, lons) and np.shares_memory(store.latitudes, lats)

    z, m = np.array([5.0, 6.0]), np.array([7.0, 8.0])
    store = PointStore(lons, lats, z, m)
    assert store.has_z and store.has_m
    assert store.z.base is z and store.m.base is m

    for bad in (
        (lons, np.array([3.0])),
        (lons, lats, np.array([5.0])),
        (lons, lats, None, np.array([1.0, 2.0, 3.0])),
    ):
        with pytest.raises(ValueError, match='one value per point'):
            PointStore(*bad)


def test_init_read_only():
    lons, lats, z, m = (np.array([1.0, 2.0]) for _ in range(4))
    store = PointStore(lons, lats, z, m)
    for array in (store.longitudes, store.latitudes, store.z, store.m):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match='read-only'):
            array[0] = 9.0
    # The caller's arrays are left as they were
    assert all(x.flags.writeable for x in (lons, lats, z, m))
    # Nothing but the four arrays is held, and they cannot be replaced
    with pytest.raises(AttributeError):
        store.longitudes = lons  # type: ignore[misc]
    with pytest.raises(AttributeError):
        store.extra = 1  # type: ignore[attr-defined]


def test_init_no_bytes_per_row_without_z_or_m():
    lons, lats = np.arange(1000, dtype=np.float64), np.arange(1000, dtype=np.float64)
    store = PointStore(lons, lats)
    assert store.z is None and store.m is None
    held = [store.longitudes, store.latitudes]
    assert all(np.shares_memory(a, b) for a, b in zip(held, (lons, lats)))
    assert not hasattr(store, '__dict__')


def test_len():
    assert len(_store()) == N
    assert len(PointStore(np.array([]), np.array([]))) == 0


def test_has_m():
    assert _store().has_m and not _store(m=False).has_m


def test_has_z():
    assert _store().has_z and not _store(z=False).has_z


def test_latitudes():
    assert _store().latitudes.tolist() == [30.0, 30.1, 30.2, 30.3, 30.4, 30.5]


def test_longitudes():
    assert _store().longitudes.tolist() == [-70.0, -69.0, -68.0, -67.0, -66.0, -65.0]


def test_m():
    assert _store().m.tolist() == [-0.0, -1.0, -2.0, -3.0, -4.0, -5.0]
    assert _store(m=False).m is None


def test_z():
    assert _store().z.tolist() == [0.0, 100.0, 200.0, 300.0, 400.0, 500.0]
    assert _store(z=False).z is None


def test_concat():
    joined = _store().concat(_store().take(np.array([5])))
    assert len(joined) == N + 1
    assert joined.longitudes.tolist()[-1] == -65.0 and joined.z.tolist()[-1] == 500.0
    assert joined.m.tolist()[-1] == -5.0

    flat = _store(z=False, m=False).concat(_store(z=False, m=False))
    assert len(flat) == 2 * N and flat.z is None and flat.m is None

    for a, b in ((_store(), _store(m=False)), (_store(z=False), _store()), (_store(), _store(z=False, m=False))):
        with pytest.raises(ValueError, match='same Z and M'):
            a.concat(b)


def test_coordinate():
    store = _store()
    assert store.coordinate(2) == Coordinate(-68.0, 30.2, 200.0, -2.0)
    assert store.coordinate(-1) == Coordinate(-65.0, 30.5, 500.0, -5.0)
    assert store.coordinate(2).z == 200.0 and store.coordinate(2).m == -2.0

    coord = _store(z=False, m=False).coordinate(1)
    assert coord == Coordinate(-69.0, 30.1) and coord.z is None and coord.m is None
    assert type(coord.longitude) is float  # pylint: disable=unidiomatic-typecheck

    assert _store(z=False).coordinate(1).z is None and _store(z=False).coordinate(1).m == -1.0
    assert _store(m=False).coordinate(1).m is None and _store(m=False).coordinate(1).z == 100.0


def test_take():
    store = _store()
    for idx in ([3, 1], [2, 2, 2], [-1, 0], []):
        taken = store.take(np.array(idx, dtype=np.intp))
        assert len(taken) == len(idx)
        for name in ('longitudes', 'latitudes', 'z', 'm'):
            assert getattr(taken, name).tolist() == getattr(store, name)[idx].tolist()
            assert not getattr(taken, name).flags.writeable

    flat = _store(z=False, m=False).take(np.array([1, 0]))
    assert flat.z is None and flat.m is None and flat.longitudes.tolist() == [-69.0, -70.0]

    z_only = _store(m=False).take(np.array([4]))
    assert z_only.z.tolist() == [400.0] and z_only.m is None


# ------------------------------------------------- Collections with Z and M

def _points(**kwargs):
    store = _store(**kwargs)
    return LazyPoints(
        store.longitudes, store.latitudes,
        properties=[{'id': i} for i in range(N)],
        z=store.z, m=store.m,
    )


def _expected(i, z=True, m=True):
    return Coordinate(i - 70.0, i / 10 + 30.0, i * 100.0 if z else None, -float(i) if m else None)


def _check(points, ids, z=True, m=True):
    """Each point is the row of its id, with that row's Z and M"""
    points = list(points)
    assert [x.properties['id'] for x in points] == ids
    for point, i in zip(points, ids):
        assert point.coordinate == _expected(i, z, m)
        assert point.has_z is z and point.has_m is m


def test_lazy_points_z_and_m():
    points = _points()
    assert points.points.has_z and points.points.has_m
    _check([points[2]], [2])
    _check(points, list(range(N)))
    _check(points.take(np.array([4, 1, 1])), [4, 1, 1])
    _check(points[::-2], [5, 3, 1])

    # Only one of them
    _check(_points(m=False), list(range(N)), m=False)
    _check(_points(z=False), list(range(N)), z=False)

    # Without either, as every collection read today
    flat = LazyPoints(np.array([1.0]), np.array([2.0]))
    assert flat.points.z is None and flat.points.m is None
    assert flat[0].coordinate == Coordinate(1.0, 2.0) and not flat[0].has_z and not flat[0].has_m


def test_lazy_points_z_m_as_lists_are_float64():
    points = LazyPoints(np.array([1.0]), np.array([2.0]), z=[3], m=[4])
    assert points.points.z.dtype == np.float64 and points.points.m.dtype == np.float64
    assert points[0].coordinate == Coordinate(1.0, 2.0, 3.0, 4.0)


def test_collection_z_and_m():
    fc = FeatureCollection._from_lazy(_points())
    _check([fc[3]], [3])
    _check(fc, list(range(N)))
    _check(fc[1:3], [1, 2])
    _check(fc.filter_by_intersection(GeoBox(Coordinate(-68.5, 30.45), Coordinate(-66.5, 30.15))), [2, 3])
    _check(fc.filter_by_predicate(lambda x: x.properties['id'] % 2 == 0), [0, 2, 4])
    assert fc.bounds == (-70.0, 30.0, -65.0, 30.5)


def test_collection_z_and_m_to_shapely():
    shapely = pytest.importorskip('shapely')
    fc = FeatureCollection._from_lazy(_points())
    out = fc.to_shapely()
    assert shapely.has_z(out).all()
    for i, geometry in enumerate(out):
        assert geometry.equals_exact(fc[i].to_shapely(), 0)
        assert list(geometry.coords[0]) == [i - 70.0, i / 10 + 30.0, i * 100.0]

    flat = FeatureCollection._from_lazy(_points(z=False))
    assert not shapely.has_z(flat.to_shapely()).any()

    _, coords, _ = fc.to_ragged_array()
    assert coords[:, 2].tolist() == [i * 100.0 for i in range(N)]


def test_collection_z_and_m_to_geopandas():
    pytest.importorskip('geopandas')
    shapely = pytest.importorskip('shapely')
    if not hasattr(shapely, 'has_m'):  # pragma: no cover
        pytest.skip('M values need shapely 2.1')

    fc = FeatureCollection._from_lazy(_points())
    assert fc._rows_with_m() == list(range(N))
    gdf = fc.to_geopandas()
    assert shapely.has_m(gdf.geometry.values).all()

    assert FeatureCollection._from_lazy(_points(m=False))._rows_with_m() == []


def _held(frame_read):
    """A frame-held collection whose store is given Z and M, before any shape is built"""
    source = frame_read._shapes._source
    flat = source.geometries
    source.geometries = PointStore(
        flat.longitudes, flat.latitudes,
        np.arange(N, dtype=np.float64) * 100, -np.arange(N, dtype=np.float64),
    )
    return frame_read


def _frame():
    pl = pytest.importorskip('polars')
    ids = np.arange(N)
    return pl.DataFrame({
        'id': ids,
        'longitude': ids - 70.0,
        'latitude': ids / 10 + 30.0,
        'datetime_start': pl.Series([T0 + timedelta(hours=int(i)) for i in ids]).dt.replace_time_zone('UTC'),
        'speed': (ids * 5 % N) * 1.0,
    })


def _check_ids(points, ids, z=True, m=True):
    points = list(points)
    assert [x.properties['id'] for x in points] == ids
    for point, i in zip(points, ids):
        assert point.coordinate == _expected(i, z, m)


def test_polars_held_z_and_m():
    pl = pytest.importorskip('polars')
    fc = _held(FeatureCollection.from_polars(_frame()))
    _check_ids([fc[2]], [2])
    _check_ids(fc, list(range(N)))
    _check_ids(fc.filter_by_dt(T0 + timedelta(hours=3)), [3])

    # Frame calls take the store with the rows
    _check_ids(fc.pipe(lambda d: d.sort('speed', descending=True)), [1, 2, 3, 4, 5, 0])
    _check_ids(fc.pipe(lambda d: d.filter(pl.col('speed') > 2)), [1, 2, 3])
    _check_ids(fc.pipe(lambda d: d.head(2)), [0, 1])
    _check_ids(fc.lazy().pipe(lambda d: d.filter(pl.col('id') > 3)), [4, 5])


def test_lazy_polars_held_z_and_m():
    pl = pytest.importorskip('polars')
    fc = _held(FeatureCollection.from_polars(_frame().lazy()))
    _check_ids(fc, list(range(N)))
    out = fc.pipe(lambda d: d.filter(pl.col('speed') > 2).sort('id', descending=True))
    _check_ids(out, [3, 2, 1])
    _check_ids(fc.pipe(lambda d: d.sort('speed')).collect(), [0, 5, 4, 3, 2, 1])


def test_pandas_held_z_and_m():
    pd = pytest.importorskip('pandas')
    pytest.importorskip('polars')
    frame = pd.DataFrame({
        name: column.to_numpy() if name != 'datetime_start' else column.to_list()
        for name, column in _frame().to_dict().items()
    })
    fc = _held(FeatureCollection.from_pandas(frame))
    _check_ids(fc, list(range(N)))
    _check_ids(fc.pipe(lambda d: d.sort_values('speed', ascending=False)), [1, 2, 3, 4, 5, 0])
    _check_ids(fc.filter_by_dt(T0 + timedelta(hours=1)), [1])


def test_in_place_z_and_m():
    pytest.importorskip('polars')
    fc = _held(FeatureCollection.from_polars(_frame()))
    fc.append(GeoPoint(Coordinate(1.0, 2.0, 3.0, 4.0), properties={'id': 99}))
    assert fc._shapes.points.z.tolist()[-1] == 3.0 and fc._shapes.points.m.tolist()[-1] == 4.0
    assert fc[-1].coordinate == Coordinate(1.0, 2.0, 3.0, 4.0)
    del fc[0]
    _check_ids(fc[:5], [1, 2, 3, 4, 5])

    # Another collection with the same Z and M brings its own store
    other = _held(FeatureCollection.from_polars(_frame()))
    fc.extend(other[:1])
    assert fc[-1].coordinate == _expected(0)

    # A point without Z or M cannot be held beside them
    with pytest.warns(FrameDroppedWarning):
        fc.append(GeoPoint(Coordinate(1.0, 2.0)))
    assert fc[-1].coordinate == Coordinate(1.0, 2.0)
    assert fc[0].coordinate == _expected(1)

    # Nor a collection without them
    fc = _held(FeatureCollection.from_polars(_frame()))
    with pytest.warns(FrameDroppedWarning):
        fc.extend(FeatureCollection.from_polars(_frame())[:1])
    assert fc[-1].coordinate == Coordinate(-70.0, 30.0)

    # A flat store still refuses a point with Z
    flat = FeatureCollection.from_polars(_frame())
    with pytest.warns(FrameDroppedWarning):
        flat.append(GeoPoint(Coordinate(1.0, 2.0, 3.0)))


def test_track_z_and_m():
    pytest.importorskip('polars')
    track = _held(Track.from_polars(_frame()))
    _check_ids(track, list(range(N)))
    _check_ids(track[T0 + timedelta(hours=1):T0 + timedelta(hours=3)], [1, 2])


# ----------------------------------- a point store beside other stores (phase 4.5a)

@pytest.mark.parametrize('layout', ['xy', 'xyz', 'xym', 'xyzm'])
def test_from_arrays(layout):
    rng = np.random.default_rng(0)
    rows = np.column_stack([rng.uniform(-500, 500, 50), rng.uniform(-200, 200, 50), *rng.random((2, 50))])
    rows = rows[:, [0, 1, *(['x', 'y', 'z', 'm'].index(x) for x in layout[2:])]]
    given, names = rows.copy(), ['longitude', 'latitude', *layout[2:]]
    store = PointStore.from_arrays(rows, layout)
    points = [GeoPoint(Coordinate(**dict(zip(names, row)))) for row in rows.tolist()]
    assert store.layout == layout and store.shape_type is GeoPoint
    assert [store.shape(i) for i in range(50)] == points
    assert [repr(store.shape(i)) for i in range(50)] == [repr(x) for x in points]
    some = np.array([7, 7, -1])
    for work_out in (store.bounds, store.envelopes):
        np.testing.assert_array_equal(work_out(), [x.bounds for x in points])
        np.testing.assert_array_equal(work_out(some), [points[i].bounds for i in some])
    # The array given is left as it was, and nothing of it kept
    np.testing.assert_array_equal(rows, given)
    assert rows.flags.writeable and not np.shares_memory(store.longitudes, rows)

    shapely = pytest.importorskip('shapely')
    assert shapely.to_wkb(store.geometries()).tolist() == [shapely.to_wkb(x.to_shapely()) for x in points]
    kind, coords, offsets = shapely.to_ragged_array([x.to_shapely() for x in points])
    assert kind == 0 and store.ragged()[1] == tuple(offsets) == ()
    np.testing.assert_array_equal(store.ragged()[0], coords)


def test_from_arrays_refuses():
    for row, layout in (((np.nan, 1.), 'xy'), ((1., np.inf), 'xy'), ((1., 1., np.nan), 'xyz')):
        with pytest.raises(ValueError, match='Vertex arrays must have'):
            PointStore.from_arrays([row], layout)
    assert len(PointStore.from_arrays(np.empty((0, 3)), 'xym')) == 0


def test_taken_and_unpickled_stores_are_read_only():
    for store in (_store().take(np.array([1, 2])), pickle.loads(pickle.dumps(_store(m=False)))):
        for array in (store.longitudes, store.latitudes, store.z, store.m):
            assert array is None or not array.flags.writeable
            assert array is None or array.base is None or not array.base.flags.writeable
    assert pickle.loads(pickle.dumps(_store())).coordinate(3) == _store().coordinate(3)

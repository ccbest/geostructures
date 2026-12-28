"""
The held form of points (step 1, phase 1.2): the time store, the point store,
and a collection read from an eager Polars frame holding views of its columns.
"""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoPoint, GeoPolygon, Track
from geostructures._columnar import ShapeColumns
from geostructures._shapely_io import LazyPoints
from geostructures.time import TimeInterval, _TimeColumns, _to_micros, _Zones

pl = pytest.importorskip('polars')

UTC = timezone.utc
PLUS_ONE = timezone(timedelta(hours=1))
T0 = datetime(2024, 1, 1, tzinfo=UTC)


def _micros(*hours):
    return np.array([_to_micros(T0 + timedelta(hours=h)) for h in hours], dtype=np.int64)


def _frame(n=6, **extra):
    """n points, each row distinguishable by every column"""
    return pl.DataFrame({
        'longitude': np.arange(n, dtype=np.float64) - 70.0,
        'latitude': np.arange(n, dtype=np.float64) / 10 + 30.0,
        'datetime_start': pl.Series([T0 + timedelta(hours=i) for i in range(n)]).dt.replace_time_zone('UTC'),
        'name': [f'p{i}' for i in range(n)],
        'speed': np.arange(n, dtype=np.float64) * 2,
        **extra,
    })


def _source(fcol):
    return fcol._shapes._source  # pylint: disable=protected-access


# ---------------------------------------------------------------- _Zones

def test_zones_from_rows_shared_and_empty():
    zones = _Zones.from_rows(np.full(4, PLUS_ONE, dtype=object))
    assert zones.shared and zones.zone is PLUS_ONE and zones.at(3) is PLUS_ONE
    assert _Zones.from_rows(np.full(0, None, dtype=object)).zone is None
    assert _Zones.from_rows(np.full(0, None, dtype=object)).take(np.array([], dtype=int)).shared


def test_zones_from_rows_mixed_keeps_identity():
    # Equal fixed offsets with different names are different zones
    named = timezone(timedelta(0), 'NAMED')
    paris = ZoneInfo('Europe/Paris')
    rows = np.array([UTC, named, paris, UTC, None], dtype=object)
    zones = _Zones.from_rows(rows)
    assert not zones.shared and zones.codes.dtype == np.uint8
    assert [zones.at(i) for i in range(5)] == [UTC, named, paris, UTC, None]
    assert zones.at(1) is named and zones.at(1).tzname(None) == 'NAMED'

    taken = zones.take(np.array([2, 0]))
    assert [taken.at(0), taken.at(1)] == [paris, UTC]


def test_zones_from_rows_many_zones():
    many = [timezone(timedelta(minutes=i)) for i in range(300)]
    zones = _Zones.from_rows(np.array(many, dtype=object))
    assert zones.codes.dtype == np.uint32
    assert all(zones.at(i) is many[i] for i in range(300))


def test_zones_pick():
    shared_a, shared_b = _Zones(UTC), _Zones(PLUS_ONE)
    assert shared_a.pick(np.array([True, False]), _Zones(UTC)) is shared_a

    picked = shared_a.pick(np.array([True, False, True]), shared_b)
    assert [picked.at(i) for i in range(3)] == [UTC, PLUS_ONE, UTC]

    mixed = _Zones.from_rows(np.array([PLUS_ONE, UTC, PLUS_ONE], dtype=object))
    paris = ZoneInfo('Europe/Paris')
    picked = mixed.pick(np.array([False, True, True]), _Zones(paris))
    assert [picked.at(i) for i in range(3)] == [paris, UTC, PLUS_ONE]


# ---------------------------------------------------------------- _TimeColumns

def test_time_store_keeps_arrays_as_given():
    starts, ends = _micros(0, 1, 2), _micros(1, 2, 3)
    store = _TimeColumns.from_endpoints(starts, None, UTC, ends, None, PLUS_ONE)
    assert store.starts is starts and store.ends is ends
    assert store._has is None and store.has_dt.tolist() == [True] * 3  # pylint: disable=protected-access
    assert store.interval(2) == TimeInterval(T0 + timedelta(hours=2), T0 + timedelta(hours=3))
    assert store.interval(2).end.tzinfo is PLUS_ONE

    # Full presence masks count as no mask
    store = _TimeColumns.from_endpoints(starts, np.ones(3, bool), UTC, ends, np.ones(3, bool), UTC)
    assert store.starts is starts and store._has is None  # pylint: disable=protected-access


def test_time_store_one_column_for_both_endpoints():
    starts = _micros(0, 1, 2)
    store = _TimeColumns.from_endpoints(starts, None, UTC, starts, None, UTC)
    assert store.starts is starts and store.ends is starts

    taken = store.take(np.array([2, 0]))
    assert taken.ends is taken.starts
    assert taken.interval(0) == TimeInterval(T0 + timedelta(hours=2), T0 + timedelta(hours=2))

    # The same with missing values, given the same mask for both
    has = np.array([True, False, True])
    store = _TimeColumns.from_endpoints(starts, has, UTC, starts, has, UTC)
    assert store.ends is store.starts and store.interval(1) is None


def test_time_store_missing_endpoint_shares_the_other():
    starts, absent = _micros(0, 1), np.zeros(2, dtype=np.int64)
    none = np.zeros(2, dtype=bool)
    store = _TimeColumns.from_endpoints(starts, None, PLUS_ONE, absent, none, None)
    assert store.starts is starts and store.ends is starts
    assert store.interval(1).end.tzinfo is PLUS_ONE

    store = _TimeColumns.from_endpoints(absent, none, None, starts, None, PLUS_ONE)
    assert store.starts is starts and store.ends is starts
    assert store.interval(0).start.tzinfo is PLUS_ONE


def test_time_store_partly_missing_endpoints():
    starts, ends = _micros(0, 1, 0, 0), _micros(5, 0, 2, 0)
    has_start, has_end = np.array([True, True, False, False]), np.array([True, False, True, False])
    store = _TimeColumns.from_endpoints(starts, has_start, UTC, ends, has_end, PLUS_ONE)
    assert store.has_dt.tolist() == [True, True, True, False]
    assert store.interval(1).is_instant and store.interval(1).end.tzinfo is UTC
    assert store.interval(2).is_instant and store.interval(2).start.tzinfo is PLUS_ONE

    with pytest.raises(ValueError, match='must not be less than start date'):
        _TimeColumns.from_endpoints(ends, None, UTC, starts, None, UTC)


def test_time_store_from_intervals_and_untimed():
    paris = ZoneInfo('Europe/Paris')
    intervals = [
        TimeInterval(datetime(2020, 1, 1, tzinfo=paris), datetime(2020, 1, 2, tzinfo=UTC)),
        TimeInterval(datetime(2020, 1, 3, tzinfo=UTC), datetime(2020, 1, 4, tzinfo=UTC)),
    ]
    store = _TimeColumns.from_intervals(intervals)
    assert store._has is None  # pylint: disable=protected-access
    assert store.interval(0).start.tzinfo is paris and store.interval(1).start.tzinfo is UTC
    assert store.interval(0).end.tzinfo is UTC

    untimed = _TimeColumns.untimed(3)
    assert len(untimed) == 3 and not untimed.has_dt.any() and untimed.interval(1) is None


# ---------------------------------------------------------------- LazyPoints

def test_lazy_points_keep_arrays_and_wrap_by_copy():
    lons, lats = np.array([1.0, 2.0]), np.array([3.0, 4.0])
    points = LazyPoints(lons, lats)
    stored = points._source.geometries.longitudes  # pylint: disable=protected-access
    assert stored.base is lons and not stored.flags.writeable and lons.flags.writeable
    assert points._rows is None and points._source.shapes == {}  # pylint: disable=protected-access

    lons = np.array([1.0, 190.0])
    lons.flags.writeable = False
    points = LazyPoints(lons, lats, columns={'longitude': 'x', 'latitude': 'y', 'datetime_start': 't'},
                        series={'x': 'X', 't': 'T'})
    stored = points._source.geometries.longitudes  # pylint: disable=protected-access
    assert stored is not lons and lons.tolist() == [1.0, 190.0]
    assert stored.tolist() == [1.0, Coordinate(190.0, 4.0).longitude]
    assert points._source.series == {'t': 'T'}  # pylint: disable=protected-access

    with pytest.raises(ValueError, match='one longitude and one latitude'):
        LazyPoints(np.array([1.0, 2.0]), np.array([3.0]))


def test_lazy_points_rows_and_created():
    points = LazyPoints(np.arange(5.0), np.arange(5.0))
    assert points[-1].coordinate.longitude == 4.0
    with pytest.raises(IndexError):
        _ = points[5]
    assert points.created().tolist() == [False, False, False, False, True]

    subset = points.take(np.array([4, 4, 1]))
    assert subset.created().tolist() == [True, True, False]
    assert subset[0] is points[4] and subset[-1].coordinate.longitude == 1.0
    assert points.take(np.array([True, False, True, False, False])).point_columns()[1].tolist() == [0.0, 2.0]


def test_shape_columns_two_coordinate_arrays():
    points = LazyPoints(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    columns = ShapeColumns(points)
    assert columns.point_lons is points._source.geometries.longitudes  # pylint: disable=protected-access
    assert columns.point_lats.tolist() == [3.0, 4.0]
    assert columns.point_coords.tolist() == [[1.0, 3.0], [2.0, 4.0]]

    eager = ShapeColumns([GeoPoint(Coordinate(1.0, 3.0)), GeoPolygon.from_wkt('POLYGON((0 0, 1 0, 1 1, 0 0))')])
    assert eager.point_lons[0] == 1.0 and np.isnan(eager.point_lats[1])


# ---------------------------------------------------------------- from_polars

def test_from_polars_stores_are_views_of_the_frame():
    frame = _frame()
    before = frame.clone()
    fcol = FeatureCollection.from_polars(frame)
    source = _source(fcol)
    lons, lats = source.geometries.longitudes, source.geometries.latitudes
    times = source.times

    assert np.shares_memory(lons, frame.get_column('longitude').to_numpy())
    assert np.shares_memory(lats, frame.get_column('latitude').to_numpy())
    assert np.shares_memory(times.starts, frame.get_column('datetime_start').to_physical().to_numpy())
    # No end column: the end is the start, held once
    assert times.ends is times.starts and times._has is None  # pylint: disable=protected-access
    # No per-row timezones, row index or shape slots
    assert times._start_zones.shared and times._end_zones.shared  # pylint: disable=protected-access
    assert fcol._shapes._rows is None and source.shapes == {}  # pylint: disable=protected-access
    assert source.columns == {
        'longitude': 'longitude', 'latitude': 'latitude',
        'datetime_start': 'datetime_start', 'datetime_end': 'datetime_end',
        # The frame had no column for it
        'datetime_end:absent': 'datetime_end',
    }
    assert set(source.series) == {'longitude', 'latitude', 'datetime_start'}
    assert source.series['longitude'].equals(frame.get_column('longitude'))
    assert frame.equals(before)


def test_from_polars_one_time_column_for_both_endpoints():
    frame = _frame().rename({'datetime_start': 't'})
    fcol = FeatureCollection.from_polars(frame, time_start_field='t', time_end_field='t')
    times = _source(fcol).times
    assert times.ends is times.starts
    assert fcol[2].dt == TimeInterval(T0 + timedelta(hours=2), T0 + timedelta(hours=2))
    assert fcol[2].properties == {
        'name': 'p2', 'speed': 4.0,
        'datetime_start': T0 + timedelta(hours=2), 'datetime_end': T0 + timedelta(hours=2),
    }


def test_from_polars_copies_where_it_must():
    # Several chunks: one copy into one chunk, then a view of that
    frame = pl.concat([_frame(3), _frame(3)], rechunk=False)
    assert frame.get_column('longitude').n_chunks() == 2
    fcol = FeatureCollection.from_polars(frame)
    lons = _source(fcol).geometries.longitudes
    assert lons.tolist() == frame.get_column('longitude').to_list()
    assert np.shares_memory(lons, _source(fcol).series['longitude'].to_numpy())

    # A null in a time column: a copy, a mask, and no Series recorded
    frame = _frame(3)
    frame = frame.with_columns(frame.get_column('datetime_start').clone().scatter(1, None))
    fcol = FeatureCollection.from_polars(frame)
    times = _source(fcol).times
    assert times.has_dt.tolist() == [True, False, True] and 'datetime_start' not in _source(fcol).series
    assert fcol[1].dt is None

    # A projected CRS: the coordinates are new arrays
    pytest.importorskip('pyproj')
    projected = _frame(3).with_columns(longitude=pl.lit(1000.0), latitude=pl.lit(2000.0))
    fcol = FeatureCollection.from_polars(projected, crs='EPSG:3857')
    assert set(_source(fcol).series) == {'datetime_start'}


def test_from_polars_zoned_and_naive_time():
    frame = _frame(3).with_columns(
        datetime_start=pl.col('datetime_start').dt.convert_time_zone('Europe/Paris'),
        datetime_end=pl.col('datetime_start').dt.replace_time_zone(None) + pl.duration(hours=1),
    )
    fcol = FeatureCollection.from_polars(frame)
    times = _source(fcol).times
    assert times._start_zones.zone == ZoneInfo('Europe/Paris')  # pylint: disable=protected-access
    assert times._end_zones.zone is UTC  # pylint: disable=protected-access
    assert fcol[1].dt.start.tzinfo == ZoneInfo('Europe/Paris') and fcol[1].dt.end.tzinfo is UTC
    assert fcol[1].dt == TimeInterval(T0 + timedelta(hours=1), T0 + timedelta(hours=2))


def test_from_polars_parts_stay_matched():
    n = 40
    frame = _frame(n)
    fcol = FeatureCollection.from_polars(frame)
    box = GeoPolygon.from_wkt('POLYGON((-80 20, -40 20, -40 40, -80 40, -80 20))')
    window = TimeInterval(T0 + timedelta(hours=3), T0 + timedelta(hours=35))

    out = fcol.filter_by_dt(window)[2:].filter_by_intersection(box)
    assert len(out) > 10
    for point in out:
        i = int(point.properties['name'][1:])
        assert point.coordinate.longitude == i - 70.0 and point.coordinate.latitude == i / 10 + 30.0
        assert point.dt.start == T0 + timedelta(hours=i) and point.properties['speed'] == i * 2
    # A subset holds its own rows (phase 1.3), so the parent created none
    assert out._shapes.created().sum() == len(out)  # pylint: disable=protected-access
    assert fcol._shapes.created().sum() == 0  # pylint: disable=protected-access


def test_track_already_in_order_is_not_reordered():
    track = Track.from_polars(_frame())
    assert track._shapes._rows is None  # pylint: disable=protected-access

    reversed_frame = _frame().reverse()
    track = Track.from_polars(reversed_frame)
    # Reordered by taking every part in time order (phase 1.3), not by an index
    assert track._shapes._rows is None  # pylint: disable=protected-access
    assert track._shapes._source.properties.frame['name'].to_list() == [f'p{i}' for i in range(6)]  # pylint: disable=protected-access
    assert [x.properties['name'] for x in track] == [f'p{i}' for i in range(6)]

    single = Track.from_polars(_frame(1))
    assert len(single) == 1 and single._shapes._rows is None  # pylint: disable=protected-access

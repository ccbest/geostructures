
from datetime import datetime, time, timezone
import os
import tempfile
import warnings
from zipfile import ZipFile

import numpy as np
import pytest
import shapely

from geostructures.coordinates import Coordinate
from geostructures.multistructures import *
from geostructures import GeoBox, GeoCircle, GeoLineString, GeoPoint, GeoPolygon, GeoRing, MultiGeoPoint
from geostructures.time import TimeInterval
from geostructures.collections import Track, FeatureCollection
from geostructures.utils.logging import _WARNINGS

from tests.functions import assert_geopolygons_equal, assert_shape_equivalence


def test_collection_bool():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
    ])
    assert track1

    new_track = Track([])
    assert not new_track


def test_collection_contains():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
    ])
    assert GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)) in track1

    assert GeoPoint(Coordinate(2.0, 2.0), datetime(2020, 1, 1)) not in track1
    assert GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)) not in track1


def test_collection_iter():
    assert list(Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])) == [
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ]


def test_collection_bounds():
    col1 = FeatureCollection([
        GeoBox(Coordinate(-1., 0.), Coordinate(0., -5)),
        GeoBox(Coordinate(-0.5, 2.), Coordinate(2., -7)),
    ])
    assert col1.bounds == (-1, -7, 2, 2)


def test_collection_centroid():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(2.0, 2.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(3.0, 1.5), datetime(2020, 1, 3)),
    ])
    assert track1.centroid == Coordinate(2.0, 1.5)

    # Regression: Z/M-carrying members previously polluted or crashed centroid
    col = FeatureCollection([
        GeoPoint(Coordinate(1.0, 1.0, z=10., m=5.)),
        GeoPoint(Coordinate(3.0, 2.0, z=20., m=7.)),
    ])
    assert col.centroid == Coordinate(2.0, 1.5)
    assert col.centroid.z is None


def test_collection_len():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])
    assert len(track1) == 3
    track1 = track1[1:]
    assert len(track1) == 2


def test_collection_from_fastkml_folder():
    from fastkml import Folder
    folder = Folder(name='test folder')
    folder.append(
        GeoPoint(
            Coordinate(1., 0.),
            dt=datetime(2020, 1, 1),
            properties={'test': 'prop'}
        ).to_fastkml_placemark(
            description='test description',
            name='test name'
        )
    )
    actual = FeatureCollection.from_fastkml_folder(folder)
    expected = FeatureCollection([
        GeoPoint(
            Coordinate(1., 0.),
            dt=datetime(2020, 1, 1),
            properties={'test': 'prop'}
        )
    ])
    assert actual == expected


def test_collection_filter_by_dt():
    col = FeatureCollection([
        # Intersects in point in time
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=datetime(2020, 1, 1)
        ),
        # Intersects in timespan
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=TimeInterval(datetime(2019, 12, 1), datetime(2020, 1, 2))
        ),
        # Does not intersect in space
        GeoPoint(
            Coordinate(5.0, 5.0),
            dt=None
        ),
        # Does not intersect in time
        GeoPoint(
            Coordinate(0.0, 0.0),
            dt=datetime(2020, 1, 5)
        ),
        # Intersects in space, time eternal
        GeoPoint(
            Coordinate(0.0, 0.0),
            dt=None
        ),
    ])
    test_interval = TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2))
    assert col.filter_by_dt(test_interval) == FeatureCollection([
        # Intersects in point in time
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=datetime(2020, 1, 1)
        ),
        # Intersects in timespan
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=TimeInterval(datetime(2019, 12, 1), datetime(2020, 1, 2))
        ),
    ])

    # A bare datetime behaves like a zero-length interval: it matches both
    # the exact instant and any interval containing it
    assert col.filter_by_dt(datetime(2020, 1, 1)) == FeatureCollection([
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=datetime(2020, 1, 1)
        ),
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=TimeInterval(datetime(2019, 12, 1), datetime(2020, 1, 2))
        ),
    ])


def test_collection_filter_contained_by():
    col = FeatureCollection([
        GeoPoint(Coordinate(-1, 0)),
        GeoPoint(Coordinate(0, 0)),
        GeoPoint(Coordinate(1, 0)),
    ])
    expected = FeatureCollection([GeoPoint(Coordinate(0, 0))])
    actual = col.filter_contained_by(GeoCircle(Coordinate(0., 0.), 100))
    assert actual == expected


def test_collection_filter_contains():
    col = FeatureCollection([
        GeoCircle(Coordinate(-1, 0), 100),
        GeoCircle(Coordinate(0, 0), 100),
        GeoCircle(Coordinate(1, 0), 100),
    ])
    expected = FeatureCollection([GeoCircle(Coordinate(0, 0), 100)])
    actual = col.filter_contains(GeoPoint(Coordinate(0., 0.)))
    assert actual == expected


def test_collection_filter_by_intersection():
    col = FeatureCollection([
        # Intersects in point in time
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=datetime(2020, 1, 1)
        ),
        # Intersects in timespan
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=TimeInterval(datetime(2019, 12, 1), datetime(2020, 1, 2))
        ),
        # Does not intersect in space
        GeoPoint(
            Coordinate(5.0, 5.0),
            dt=None
        ),
        # Does not intersect in time
        GeoPoint(
            Coordinate(0.0, 0.0),
            dt=datetime(2020, 1, 5)
        ),
        # Intersects in space, time eternal
        GeoPoint(
            Coordinate(0.0, 1.0),
            dt=None
        ),
    ])

    intersecting_shape = GeoCircle(Coordinate(0.0, 1.0), 100)
    assert col.filter_by_intersection(intersecting_shape) == FeatureCollection([
        # Intersects in point in time
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=datetime(2020, 1, 1)
        ),
        # Intersects in timespan
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=TimeInterval(datetime(2019, 12, 1), datetime(2020, 1, 2))
        ),
        # Intersects in space, time eternal
        GeoPoint(
            Coordinate(0.0, 1.0),
            dt=None
        ),
    ])

    test_interval = TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2))
    intersecting_shape = GeoCircle(Coordinate(0.0, 1.0), 100, dt=test_interval)
    assert col.filter_by_intersection(intersecting_shape) == FeatureCollection([
        # Intersects in point in time
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=datetime(2020, 1, 1)
        ),
        # Intersects in timespan
        GeoCircle(
            Coordinate(0.0, 1.0),
            500,
            dt=TimeInterval(datetime(2019, 12, 1), datetime(2020, 1, 2))
        ),
        # Intersects in space, time eternal
        GeoPoint(
            Coordinate(0.0, 1.0),
            dt=None
        ),
    ])

def test_filter_by_property():
    collection = FeatureCollection(
        [
            GeoCircle(Coordinate(-0.118092, 51.509865), 500, properties={'example': 'red'}),
            GeoCircle(Coordinate(-0.141092, 51.529865), 500, properties={'example': 'property'}),
            GeoRing(Coordinate(-0.116092, 51.519865), inner_radius=800, outer_radius=1000, properties={'example': 'property'}),
            GeoRing(Coordinate(-0.101092, 51.514865), inner_radius=300, outer_radius=500, angle_min=60, angle_max=190, properties={'example': 'property1'}),
        ]
    )

    # Test for equality
    with pytest.warns(DeprecationWarning, match=r'filter_by_property is deprecated.*fc\.pipe\(.*as_frame') as caught:
        filtered = collection.filter_by_property('example', lambda x: x == 'red')
    assert [x.filename for x in caught] == [__file__]
    assert filtered == FeatureCollection([collection[0]])

    # Test for property not found
    with pytest.warns(DeprecationWarning), pytest.raises(KeyError):
        collection.filter_by_property('nonexistent_property', lambda x: x == 'red')

def test_collection_from_geopandas():
    col = FeatureCollection([
        GeoPolygon(
            [Coordinate(0.0, 1.0), Coordinate(1.0, 1.0), Coordinate(1.0, 0.0)],
            dt=datetime(2020, 1, 1)
        ),
        GeoLineString(
            [Coordinate(0.0, 1.0), Coordinate(1.0, 1.0), Coordinate(1.0, 0.0)],
            dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2))
        ),
        GeoPoint(
            Coordinate(0.0, 1.0),
            dt=None
        )
    ])
    df = col.to_geopandas()
    new_col = FeatureCollection.from_geopandas(df)

    assert col == new_col


def test_collection_to_geopandas_crs():
    col = FeatureCollection([
        GeoPoint(Coordinate(0.0, 1.0), properties={'name': 'a'}),
        GeoLineString(
            [Coordinate(0.0, 1.0), Coordinate(1.0, 1.0), Coordinate(1.0, 0.0)],
            properties={'name': 'b'},
        ),
    ])
    df = col.to_geopandas()

    assert df.crs == 'EPSG:4326'
    assert FeatureCollection.from_geopandas(df) == col


def test_collection_from_geopandas_missing_times():
    import geopandas as gpd
    import pandas as pd

    start, end = pd.Timestamp('2020-01-01', tz='UTC'), pd.Timestamp('2020-01-02', tz='UTC')
    df = gpd.GeoDataFrame(
        {
            'datetime_start': [start, start, pd.NaT, pd.NaT],
            'datetime_end': [end, pd.NaT, end, pd.NaT],
        },
        geometry=[shapely.Point(0, 0)] * 4,
    )
    col = FeatureCollection.from_geopandas(df)

    # A missing (NaT) endpoint leaves an instant at the other
    assert col[0].dt == TimeInterval(start, end)
    assert col[1].dt == TimeInterval(start, start)
    assert col[2].dt == TimeInterval(end, end)
    assert col[3].dt is None


def test_collection_from_geopandas_projected_crs():
    import geopandas as gpd

    df = gpd.GeoDataFrame(
        geometry=[shapely.Point(-76.0, 37.0)], crs='EPSG:4326'
    ).to_crs('EPSG:3857')
    col = FeatureCollection.from_geopandas(df)

    assert col[0].centroid.longitude == pytest.approx(-76.0, abs=1e-6)
    assert col[0].centroid.latitude == pytest.approx(37.0, abs=1e-6)


def test_collection_from_geopandas_wgs84_or_no_crs():
    import geopandas as gpd

    expected = FeatureCollection([GeoPoint(Coordinate(-76.0, 37.0))])
    for crs in ('EPSG:4326', None):
        df = gpd.GeoDataFrame(geometry=[shapely.Point(-76.0, 37.0)], crs=crs)
        assert FeatureCollection.from_geopandas(df) == expected


def test_collection_from_geopandas_leaves_frame_unchanged():
    import geopandas as gpd

    df = gpd.GeoDataFrame(geometry=[shapely.Point(-8460281.0, 4439106.0)], crs='EPSG:3857')
    FeatureCollection.from_geopandas(df)

    assert df.crs == 'EPSG:3857'
    assert df.geometry[0].equals(shapely.Point(-8460281.0, 4439106.0))


def _pyproj_transformer(from_crs, to_crs):
    """pyproj called directly, independent of geostructures' transformer cache"""
    from pyproj import Transformer
    return Transformer.from_crs(from_crs, to_crs, always_xy=True)


def _geopandas_shapes(dt=None):
    return [
        GeoPoint(Coordinate(-76.0, 37.0), dt=dt, properties={'name': 'a', 'n': 1}),
        GeoPoint(Coordinate(-76.0, 37.0, z=4.5), dt=dt, properties={'name': 'b', 'n': 2}),
        GeoLineString(
            [Coordinate(-76.0, 37.0), Coordinate(-75.0, 37.5), Coordinate(-75.0, 38.0)],
            dt=dt, properties={'name': 'c', 'n': 3},
        ),
        GeoPolygon(
            [Coordinate(-76.0, 37.0), Coordinate(-75.0, 37.0), Coordinate(-75.0, 38.0), Coordinate(-76.0, 37.0)],
            dt=dt, properties={'name': 'd', 'n': 4},
        ),
        GeoCircle(Coordinate(-76.0, 37.0), 2_000, dt=dt, properties={'name': 'e', 'n': 5}),
        MultiGeoPoint(
            [GeoPoint(Coordinate(-76.0, 37.0)), GeoPoint(Coordinate(-75.0, 38.0))],
            dt=dt, properties={'name': 'f', 'n': 6},
        ),
    ]


@pytest.mark.parametrize('crs', [None, 'EPSG:4326', 'epsg:4326', 'OGC:CRS84'])
def test_collection_to_geopandas_crs_default_unchanged(crs):
    import pandas as pd

    col = FeatureCollection(_geopandas_shapes())
    expected = col.to_geopandas()
    df = col.to_geopandas(crs=crs)

    assert df.crs == 'EPSG:4326'
    assert list(df.geometry.to_wkb()) == list(expected.geometry.to_wkb())
    pd.testing.assert_frame_equal(pd.DataFrame(df.drop(columns='geometry')), pd.DataFrame(expected.drop(columns='geometry')))


def test_collection_to_geopandas_crs_projects():
    import pandas as pd

    for cls, dt in ((FeatureCollection, None), (Track, datetime(2020, 1, 1, tzinfo=timezone.utc))):
        col = cls(_geopandas_shapes(dt))
        wgs84 = col.to_shapely()
        df = col.to_geopandas(crs='EPSG:3857')
        expected = col.to_geopandas().to_crs('EPSG:3857')

        assert df.crs == 'EPSG:3857'
        # Within 1e-6 of a metre of GeoPandas' own conversion
        assert df.geometry.geom_equals_exact(expected.geometry, tolerance=1e-6).all()
        assert list(df.geometry.has_z) == list(expected.geometry.has_z)
        pd.testing.assert_frame_equal(
            pd.DataFrame(df.drop(columns='geometry')), pd.DataFrame(expected.drop(columns='geometry'))
        )
        # Nothing cached on the collection changes
        assert all(shapely.equals_exact(a, b, 0) for a, b in zip(col.to_shapely(), wgs84))


def test_collection_to_geopandas_crs_include_properties():
    import pandas as pd

    col = FeatureCollection(_geopandas_shapes())
    df = col.to_geopandas(include_properties=['n'], crs='EPSG:3857')
    expected = col.to_geopandas(include_properties=['n'])

    assert list(df.columns) == list(expected.columns)
    pd.testing.assert_series_equal(df['n'], expected['n'])


@pytest.mark.skipif(not hasattr(shapely, 'has_m'), reason='M values need shapely 2.1 or later')
def test_collection_to_geopandas_crs_keeps_m():
    col = FeatureCollection([
        GeoPoint(Coordinate(-76.0, 37.0, m=3.5)),
        GeoLineString([Coordinate(-76.0, 37.0, z=1.0, m=2.0), Coordinate(-75.0, 38.0, z=3.0, m=4.0)]),
    ])
    df = col.to_geopandas(crs='EPSG:3857')
    transformer = _pyproj_transformer('EPSG:4326', 'EPSG:3857')

    point = shapely.get_coordinates(df.geometry[0], include_m=True)
    assert point.tolist() == [[*transformer.transform(-76.0, 37.0), 3.5]]
    line = shapely.get_coordinates(df.geometry[1], include_z=True, include_m=True)
    x, y = transformer.transform([-76.0, -75.0], [37.0, 38.0])
    np.testing.assert_array_equal(line, np.column_stack((x, y, [1.0, 3.0], [2.0, 4.0])))


def test_collection_to_geopandas_crs_empty_and_one_row():
    df = FeatureCollection([]).to_geopandas(crs='EPSG:3857')
    assert len(df) == 0 and df.crs == 'EPSG:3857'

    df = FeatureCollection([GeoPoint(Coordinate(-76.0, 37.0))]).to_geopandas(crs='EPSG:3857')
    assert shapely.get_coordinates(df.geometry).tolist() == [
        list(_pyproj_transformer('EPSG:4326', 'EPSG:3857').transform(-76.0, 37.0))
    ]


def test_collection_to_geopandas_crs_errors(monkeypatch):
    import sys
    from pyproj.exceptions import CRSError

    col = FeatureCollection([GeoPoint(Coordinate(0.0, 52.0)), GeoPoint(Coordinate(90.0, 0.0))])
    with pytest.raises(CRSError):
        col.to_geopandas(crs='not a crs')
    with pytest.raises(ValueError, match='EPSG:27700'):
        col.to_geopandas(crs='EPSG:27700')

    monkeypatch.setitem(sys.modules, 'pyproj', None)
    with pytest.raises(ImportError, match=r'geostructures\[proj\]'):
        col.to_geopandas(crs='EPSG:3857')


@pytest.mark.parametrize('crs', [None, 'EPSG:4326', 'epsg:4326', 'OGC:CRS84'])
def test_collection_from_geopandas_crs_default_unchanged(crs):
    import geopandas as gpd

    df = FeatureCollection(_geopandas_shapes()).to_geopandas()
    for frame in (df, df.set_crs(None, allow_override=True), df.to_crs('EPSG:3857')):
        assert list(FeatureCollection.from_geopandas(frame, crs=crs)) == list(FeatureCollection.from_geopandas(frame))

    # x stays longitude
    frame = gpd.GeoDataFrame(geometry=[shapely.Point(-76.0, 37.0)])
    assert FeatureCollection.from_geopandas(frame, crs=crs)[0].centroid.longitude == -76.0


def test_collection_from_geopandas_crs_for_frame_without_crs():
    projected = FeatureCollection(_geopandas_shapes()).to_geopandas(crs='EPSG:3857')
    no_crs = projected.set_crs(None, allow_override=True)

    col = FeatureCollection.from_geopandas(no_crs, crs='EPSG:3857')
    expected = FeatureCollection.from_geopandas(no_crs.set_crs('EPSG:3857'))
    assert len(col) == len(expected)
    for a, b in zip(col, expected):
        assert_shape_equivalence(a, b)
        assert a.properties == b.properties

    # The caller's frame is unchanged, and still has no CRS
    assert no_crs.crs is None
    assert list(no_crs.geometry.to_wkb()) == list(projected.geometry.to_wkb())


def test_collection_from_geopandas_crs_frame_crs_wins():
    projected = FeatureCollection(_geopandas_shapes()).to_geopandas(crs='EPSG:3857')
    assert list(FeatureCollection.from_geopandas(projected, crs='EPSG:27700')) == list(
        FeatureCollection.from_geopandas(projected)
    )


def test_collection_from_geopandas_crs_keeps_z_and_m():
    import geopandas as gpd

    transformer = _pyproj_transformer('EPSG:4326', 'EPSG:3857')
    x, y = transformer.transform(-76.0, 37.0)
    geometries = [shapely.Point(x, y, 5.0)]
    if hasattr(shapely, 'has_m'):
        geometries.append(shapely.from_wkt(f'POINT ZM ({x!r} {y!r} 1.5 2.5)'))
    col = FeatureCollection.from_geopandas(gpd.GeoDataFrame(geometry=geometries), crs='EPSG:3857')

    lon, lat = _pyproj_transformer('EPSG:3857', 'EPSG:4326').transform(x, y)
    assert (col[0].coordinate.longitude, col[0].coordinate.latitude, col[0].coordinate.z) == (lon, lat, 5.0)
    if hasattr(shapely, 'has_m'):
        assert (col[1].coordinate.z, col[1].coordinate.m) == (1.5, 2.5)


def test_collection_from_geopandas_crs_creates_no_shapes():
    import geopandas as gpd
    import pandas as pd

    rng = np.random.default_rng(0)
    df = gpd.GeoDataFrame(
        {'datetime_start': pd.Timestamp('2020-01-01', tz='UTC') + pd.to_timedelta(rng.integers(0, 86400, 200), unit='s')},
        geometry=gpd.points_from_xy(rng.uniform(-8.5e6, -8.3e6, 200), rng.uniform(4.4e6, 4.6e6, 200)),
    )
    col = FeatureCollection.from_geopandas(df, crs='EPSG:3857')
    col.bounds
    col.filter_by_dt(TimeInterval(datetime(2020, 1, 1, tzinfo=timezone.utc), datetime(2020, 1, 1, 6, tzinfo=timezone.utc)))
    assert col._shapes.created().sum() == 0


def test_collection_from_geopandas_crs_track():
    import geopandas as gpd
    import pandas as pd

    starts = pd.to_datetime(['2020-01-03', '2020-01-01', '2020-01-02'], utc=True)
    transformer = _pyproj_transformer('EPSG:4326', 'EPSG:3857')
    x, y = transformer.transform([-76.0, -75.0, -74.0], [37.0, 37.0, 37.0])
    df = gpd.GeoDataFrame({'datetime_start': starts}, geometry=gpd.points_from_xy(x, y))

    track = Track.from_geopandas(df, crs='EPSG:3857')
    assert [shape.start for shape in track] == sorted(starts.to_pydatetime())
    assert [round(shape.coordinate.longitude, 9) for shape in track] == [-75.0, -74.0, -76.0]

    df.loc[1, 'datetime_start'] = pd.NaT
    with pytest.raises(ValueError, match='must have an associated time value'):
        Track.from_geopandas(df, crs='EPSG:3857')


def test_collection_from_geopandas_crs_empty_and_one_row():
    import geopandas as gpd

    assert len(FeatureCollection.from_geopandas(gpd.GeoDataFrame(geometry=[]), crs='EPSG:3857')) == 0

    x, y = _pyproj_transformer('EPSG:4326', 'EPSG:3857').transform(-76.0, 37.0)
    col = FeatureCollection.from_geopandas(gpd.GeoDataFrame(geometry=[shapely.Point(x, y)]), crs='EPSG:3857')
    assert col[0].coordinate.longitude == pytest.approx(-76.0, abs=1e-9)


def test_collection_geopandas_crs_round_trip():
    cases = [
        ('EPSG:3857', FeatureCollection(_geopandas_shapes())),
        # Inside the British National Grid's area
        ('EPSG:27700', FeatureCollection([
            GeoPoint(Coordinate(-1.5, 52.0), properties={'name': 'a'}),
            GeoLineString([Coordinate(-2.0, 51.0), Coordinate(-1.0, 53.0)], properties={'name': 'b'}),
        ])),
    ]
    for crs, col in cases:
        df = col.to_geopandas(crs=crs)
        assert df.crs == crs
        back = FeatureCollection.from_geopandas(df)
        expected = FeatureCollection.from_geopandas(col.to_geopandas())
        for a, b in zip(back, expected):
            assert_shape_equivalence(a, b)
            assert a.properties == b.properties


def test_collection_from_geopandas_crs_errors(monkeypatch):
    import sys
    import geopandas as gpd
    from pyproj.exceptions import CRSError

    df = gpd.GeoDataFrame(geometry=[shapely.Point(0, 0)])
    with pytest.raises(CRSError):
        FeatureCollection.from_geopandas(df, crs='not a crs')
    with pytest.raises(ValueError, match='EPSG:27700'):
        FeatureCollection.from_geopandas(gpd.GeoDataFrame(geometry=[shapely.Point(1e12, 1e12)]), crs='EPSG:27700')

    # Existing errors, with their existing messages
    with pytest.raises(ValueError, match='Unrecognized geometry type: LinearRing'):
        FeatureCollection.from_geopandas(
            gpd.GeoDataFrame(geometry=[shapely.LinearRing([(0, 0), (1, 0), (1, 1)])]), crs='EPSG:3857'
        )
    with pytest.raises(ValueError, match='Empty geometries cannot be converted'):
        FeatureCollection.from_geopandas(gpd.GeoDataFrame(geometry=[shapely.Point()]), crs='EPSG:3857')

    monkeypatch.setitem(sys.modules, 'pyproj', None)
    with pytest.raises(ImportError, match=r'geostructures\[proj\]'):
        FeatureCollection.from_geopandas(df, crs='EPSG:3857')


def test_collection_from_geojson():
    gjson = {
        'type': 'FeatureCollection',
        'features': [
            {
                'type': 'Feature',
                'geometry': {
                    'type': 'Polygon',
                    'coordinates': [[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [0.0, 0.0]]]
                },
                'properties': {'datetime_start': '2020-01-01T00:00:00+00:00'},
                'id': 0
            },
            {
                'type': 'Feature',
                'geometry': {'type': 'Point', 'coordinates': [0.0, 2.0]},
                'properties': {
                    'datetime_start': '2020-01-01T00:00:00+00:00',
                    'datetime_end': '2020-01-02T00:00:00+00:00'
                },
                'id': 1
            },
            {
                'type': 'Feature',
                'geometry': {'type': 'LineString', 'coordinates': [[0.0, 0.0], [1.0, 1.0]]},
                'properties': {'datetime_end': '2020-01-02T00:00:00+00:00'},
                'id': 2
            },
            {
                'type': 'Feature',
                'geometry': {'type': 'MultiPoint', 'coordinates': [[0.0, 0.0], [1.0, 1.0]]},
                'properties': {},
                'id': 3
            },
            {
                'type': 'Feature',
                'geometry': {
                    'type': 'MultiLineString',
                    'coordinates': [
                        [[0.0, 0.0], [1.0, 1.0]],
                        [[1.0, 1.0], [2.0, 0.0]]
                    ]
                },
                'properties': {},
                'id': 3
            },
            {
                'type': 'Feature',
                'geometry': {
                    'type': 'MultiPolygon',
                    'coordinates': [
                        [[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [0.0, 0.0]]],
                        [[[0.0, 0.0], [1.0, -1.0], [2.0, 0.0], [0.0, 0.0]]],
                    ]
                },
                'properties': {},
                'id': 3
            }
        ]
    }
    expected_shapes = [
        GeoPolygon([Coordinate(0.0, 0.0), Coordinate(1.0, 1.0), Coordinate(2.0, 0.0), Coordinate(0.0, 0.0)], dt=datetime(2020, 1, 1)),
        GeoPoint(Coordinate(0.0, 2.0), dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2))),
        GeoLineString([Coordinate(0.0, 0.0), Coordinate(1.0, 1.0)], dt=datetime(2020, 1, 2)),
        MultiGeoPoint([GeoPoint(Coordinate(0.0, 0.0)), GeoPoint(Coordinate(1.0, 1.0))]),
        MultiGeoLineString([
            GeoLineString([Coordinate(0.0, 0.0), Coordinate(1.0, 1.0)]),
            GeoLineString([Coordinate(1.0, 1.0), Coordinate(2.0, 0.0)]),
        ]),
        MultiGeoPolygon([
            GeoPolygon([Coordinate(0.0, 0.0), Coordinate(1.0, 1.0), Coordinate(2.0, 0.0), Coordinate(0.0, 0.0)]),
            GeoPolygon([Coordinate(0.0, 0.0), Coordinate(1.0, -1.0), Coordinate(2.0, 0.0), Coordinate(0.0, 0.0)]),
        ])
    ]
    expected = FeatureCollection(expected_shapes)
    assert FeatureCollection.from_geojson(gjson) == expected

    with pytest.raises(ValueError):
        gjson = {
            'type': 'Not a FeatureCollection',
            'features': []
        }
        _ = FeatureCollection.from_geojson(gjson)

    with pytest.raises(ValueError):
        gjson = {
            'type': 'FeatureCollection',
            'features': [
                {
                    'type': 'Feature',
                    'geometry': {
                        'type': 'Test',
                    }
                }
            ]
        }
        _ = FeatureCollection.from_geojson(gjson)


def test_collection_from_shapely():
    gls = GeoLineString([Coordinate(0.0, 0.0), Coordinate(1.0, 1.0), Coordinate(2.0, 2.0)])
    gpolygon = GeoPolygon([Coordinate(0.0, 0.0), Coordinate(1.0, 1.0), Coordinate(2.0, 0.0), Coordinate(0.0, 0.0)])
    gpoint = GeoPoint(Coordinate(0.0, 0.0))
    expected = FeatureCollection([gls, gpolygon, gpoint])

    gcol = shapely.GeometryCollection([x.to_shapely() for x in expected])
    assert FeatureCollection.from_shapely(gcol) == expected


def test_collection_geospan():
    col1 = FeatureCollection([
        GeoBox(Coordinate(-1.1, 0.), Coordinate(0., -5)),
        GeoBox(Coordinate(-0.5, 2.), Coordinate(2., -7)),
    ])
    assert col1.geospan == 12.1


def test_collection_to_geojson():
    shapes = [
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
    ]
    col = FeatureCollection(shapes)
    assert col.to_geojson() == {
        'type': 'FeatureCollection',
        'features': [
            shapes[0].to_geojson(id=0),
            shapes[1].to_geojson(id=1)
        ]
    }

    # Assert properties end up in right place
    assert col.to_geojson(properties={'test_prop': 1}) == {
        'type': 'FeatureCollection',
        'features': [
            shapes[0].to_geojson(id=0, properties={'test_prop': 1}),
            shapes[1].to_geojson(id=1, properties={'test_prop': 1})
        ]
    }

    # Assert kwargs end up in correct place
    assert col.to_geojson(test_kwarg=1) == {
        'type': 'FeatureCollection',
        'features': [
            shapes[0].to_geojson(id=0, test_kwarg=1),
            shapes[1].to_geojson(id=1, test_kwarg=1),
        ]
    }


def test_collection_convex_hull():
    track = FeatureCollection(
        [
            GeoPoint(Coordinate(0.0, 0.0)),
            GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.)]),
            GeoBox(Coordinate(0.5, 1.), Coordinate(1., 0.)),
            MultiGeoPoint([
                GeoPoint(Coordinate(0., 1.)),
                GeoPoint(Coordinate(0., 0.5))
            ]),
        ]
    )
    assert track.convex_hull == GeoPolygon([
        Coordinate(0., 0.), Coordinate(1., 0.),
        Coordinate(1., 1.), Coordinate(0., 1.,),
        Coordinate(0, 0.)
    ])


def test_collection_repr_html(monkeypatch):
    import geostructures.collections as collections_module

    shapes = [GeoPoint(Coordinate(0.0, 0.0), dt=datetime(2020, 1, 1, tzinfo=timezone.utc), properties={'i': 1})]
    assert FeatureCollection(shapes)._repr_html_().startswith(
        '<p>FeatureCollection: 1 shape x 3 fields (GeoPoint)</p>'
    )
    assert Track(shapes)._repr_html_().startswith('<p>Track: 1 shape')

    # Without Polars a notebook falls back to repr()
    def _raise(package):
        raise ImportError(package)

    monkeypatch.setattr(collections_module, 'import_optional', _raise)
    assert FeatureCollection(shapes)._repr_html_() is None


def test_collection_to_polars():
    import polars as pl

    shapes = [
        GeoPoint(Coordinate(0.0, 0.0), dt=datetime(2020, 1, 2, tzinfo=timezone.utc), properties={'i': 1}),
        GeoPoint(Coordinate(1.0, 1.0), dt=datetime(2020, 1, 1, tzinfo=timezone.utc), properties={'i': 0}),
    ]

    frame = FeatureCollection(shapes).to_polars()
    assert isinstance(frame, pl.DataFrame)
    assert frame.columns == [
        'i', 'datetime_start', 'datetime_end', 'geometry_type', 'longitude', 'latitude',
    ]
    assert frame['i'].to_list() == [1, 0]

    # A Track's rows come out in time order
    frame = Track(shapes).to_polars(include_properties=['i'], geometry_as='wkt')
    assert frame['i'].to_list() == [0, 1]
    assert frame['geometry'].to_list() == ['POINT(1 1)', 'POINT(0 0)']

    assert isinstance(Track(shapes).to_polars(lazy=True), pl.LazyFrame)


def test_collection_to_from_shapefile(pyshp_round_trip, caplog):
    # Tests both to and from because of temporary file usage
    # Shapes will be assigned an ID when written to shapefile, so have to hard code in tests

    # Test the various shapes get written/read correctly
    # When the file gets read all bounded shapes will become polygons - check this assumption in next test
    shapecol = FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0), properties={'ID': 0}).to_polygon(),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0), properties={'ID': 1}).to_polygon(),
        GeoCircle(
            Coordinate(0.0, 2.0),
            1000,
            properties={'ID': 2},
            holes=[GeoCircle(Coordinate(0.0, 2.0), 500).to_polygon()]
        ).to_polygon(),
        GeoLineString([Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)], properties={'ID': 0}),
        GeoLineString([Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)], properties={'ID': 1}),
        GeoPoint(Coordinate(1.0, 0.0), properties={'ID': 0}),
        GeoPoint(Coordinate(2.0, 0.0), properties={'ID': 1}),
        MultiGeoPoint([GeoPoint(Coordinate(-1., 1.)), GeoPoint(Coordinate(-2, 1.))], properties={'ID': 0}),
        MultiGeoLineString([
            GeoLineString([Coordinate(0., 1.), Coordinate(1., 0.)]),
            GeoLineString([Coordinate(0., 0.), Coordinate(1., 1.)]),
        ], properties={'ID': 2}),
        MultiGeoPolygon(
            [
                GeoBox(
                    Coordinate(0., 1.),
                    Coordinate(1., 0.),
                    holes=[GeoBox(Coordinate(0.25, 0.75), Coordinate(0.75, 0.25)).to_polygon()]
                ).to_polygon(),
                GeoBox(Coordinate(1., 2.), Coordinate(2., 1.)).to_polygon(),
            ],
            properties={'ID': 2}
        )
    ])

    new = pyshp_round_trip(shapecol)
    assert set(new.geoshapes) == set(shapecol.geoshapes)

    # Test again with Z and M values
    shapecol = FeatureCollection([
        GeoBox(
            Coordinate(0.0, 1.0, 99., 100.),
            Coordinate(1.0, 0.0, 99., 100.),
            properties={'ID': 0}
        ).to_polygon(),
        GeoLineString(
            [Coordinate(0.0, 1.0, 99., 100.), Coordinate(1.0, 0.0, 99., 100.)],
            properties={'ID': 0}
        ),
        GeoPoint(Coordinate(1.0, 0.0, 99., 100.), properties={'ID': 0}),
        MultiGeoPoint(
            [GeoPoint(Coordinate(-1., 1., 99., 100.)), GeoPoint(Coordinate(-2, 1., 99., 100.))],
            properties={'ID': 0}
        ),
        MultiGeoLineString([
            GeoLineString([Coordinate(0., 1., 99., 100.), Coordinate(1., 0., 99., 100.)]),
            GeoLineString([Coordinate(0., 0., 99., 100.), Coordinate(1., 1., 99., 100.)]),
        ], properties={'ID': 2}),
        MultiGeoLineString([
            GeoLineString([Coordinate(0., 1., m=1), Coordinate(1., 0., m=1)]),
            GeoLineString([Coordinate(0., 0., m=2), Coordinate(1., 1., m=2)]),
        ], properties={'ID': 2}),
        MultiGeoPolygon(
            [
                GeoBox(
                    Coordinate(0., 1., 99., 100.),
                    Coordinate(1., 0., 99., 100.),
                    holes=[
                        GeoBox(Coordinate(0.25, 0.75, 99., 100.), Coordinate(0.75, 0.25, 99., 100.))
                    ]
                ).to_polygon(),
                GeoBox(Coordinate(1., 2., 99., 100.), Coordinate(2., 1., 99., 100.)).to_polygon(),
            ],
            properties={'ID': 2}
        )
    ])

    new = pyshp_round_trip(shapecol)
    assert set(new.geoshapes) == set(shapecol.geoshapes)

    # Test that non-polygons get written/read correctly (should be read as a polygon)
    shapecol = FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0), properties={'ID': 0}),
        GeoCircle(Coordinate(0.0, 2.0), 1000, properties={'ID': 1}),
        GeoRing(
            Coordinate(0.0, 2.0),
            1000,
            500,
            angle_min=10,
            angle_max=350,
            properties={'ID': 2}
        ),
    ])

    # Convert original shapes to expected polygons (Shapefiles don't support circles/boxes natively)
    expected_shapes = [x.to_polygon() for x in shapecol.geoshapes]

    with tempfile.TemporaryDirectory() as f:
        zip_path = os.path.join(f, 'test.zip')

        # Write
        with ZipFile(zip_path, 'w') as zfile:
            shapecol.to_shapefile(zfile)

        # Read
        new_shapecol = FeatureCollection.from_shapefile(zip_path)

        # 1. Verify counts
        assert len(new_shapecol) == len(expected_shapes)

        # 2. Match by ID and verify geometry approximately
        # Note: Shapefile properties are read back, so we use ID to align the shapes
        new_map = {int(s.properties['ID']): s for s in new_shapecol}
        exp_map = {int(s.properties['ID']): s for s in expected_shapes}

        assert new_map.keys() == exp_map.keys()

        for sid, new_shape in new_map.items():
            exp_shape = exp_map[sid]
            assert_geopolygons_equal(new_shape, exp_shape)

        # 3. Test nonexistent layer filter
        new_shapecol_empty = FeatureCollection.from_shapefile(
            zip_path,
            read_layers=['nonexistent']
        )
        assert new_shapecol_empty.geoshapes == ()

    # Test writing/reading properties
    pointcol = FeatureCollection([
        GeoPoint(
            Coordinate(1.0, 0.0),
            dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2)),  # start and end date
            properties={
                'ID': 0,  # numeric
                'ex_prop': 'test2',  # string
                'ex2': True,  # boolean
            }
        ),
        GeoPoint(
            Coordinate(2.0, 0.0),
            dt=datetime(2020, 1, 1), # one date only
            properties={
                'ID': 1,   # numeric
                'ex_prop': 'test',  # string
                'ex2': False,  # boolean
            }
        ),
    ])
    new = pyshp_round_trip(pointcol)
    assert set(new.geoshapes) == set(pointcol.geoshapes)


    orig = FeatureCollection([
        GeoPoint(
            Coordinate(1.0, 0.0),
            properties={'ID': 0, 'ex_prop': 'test2'}
        ),
        GeoPoint(
            Coordinate(2.0, 0.0),
            properties={'ID': 1, 'ex_prop': 'test'}
        ),
    ])
    expected = FeatureCollection([
        GeoPoint(
            Coordinate(1.0, 0.0),
            properties={'ex_prop': 'test2'}
        ),
        GeoPoint(
            Coordinate(2.0, 0.0),
            properties={'ex_prop': 'test'}
        ),
    ])
    new = pyshp_round_trip(orig, include_properties=['ex_prop'])
    assert set(new.geoshapes) == set(expected.geoshapes)

    # Test that writing mixed property data types logs a warning
    caplog.clear()
    pointcol = FeatureCollection([
        GeoPoint(Coordinate(1.0, 0.0), properties={'ID': 0, 'prop': 1}),
        GeoPoint(Coordinate(2.0, 0.0), properties={'ID': 1, 'prop': '2.0'}),
    ])
    pyshp_round_trip(pointcol)
    assert 'Conflicting data types found in properties' in caplog.text


def test_featurecollection_add():
    fcol1 = FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
    ])

    fcol2 = FeatureCollection([
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
    ])

    assert fcol1 + fcol2 == FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
    ])

    # A single shape can be added too
    box = GeoBox(Coordinate(0.0, 3.0), Coordinate(3.0, 0.0))
    assert fcol1 + box == FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        box,
    ])
    assert len(fcol1) == 1

    with pytest.raises(ValueError):
        _ = fcol1 + 2


def test_collection_geoshapes_assignment():
    fcol = FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
    ])
    assert isinstance(fcol.geoshapes, tuple)
    assert fcol.bounds == (0.0, 0.0, 2.0, 2.0)

    fcol.geoshapes = (GeoBox(Coordinate(0.0, 3.0), Coordinate(3.0, 0.0)),)
    # Cached values are discarded
    assert fcol.bounds == (0.0, 0.0, 3.0, 3.0)
    assert len(fcol) == 1

    with pytest.raises(TypeError):
        fcol.geoshapes = [1]


def _assert_columns_fresh(col):
    """A collection's cached arrays match those built from scratch"""
    from geostructures._columnar import ShapeColumns
    fresh = ShapeColumns(list(col))
    np.testing.assert_array_equal(col._columns.envelopes, fresh.envelopes)
    for a, b in zip(col._columns._times, fresh._times):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(col._columns._points, fresh._points):
        np.testing.assert_array_equal(a, b)


def _warm(col):
    """Compute every cached array, so modifications must discard or extend them"""
    _ = col._columns.envelopes, col._columns.has_dt, col._columns.is_point, col.geoshapes
    return col


def test_featurecollection_mutation():
    points = [GeoPoint(Coordinate(float(i), 0.0)) for i in range(5)]
    box = GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0))
    query = GeoBox(Coordinate(-0.5, 0.5), Coordinate(2.5, -0.5))

    fcol = _warm(FeatureCollection(points[:3]))
    fcol.append(points[3])
    assert fcol.geoshapes == tuple(points[:4])
    assert fcol.filter_by_intersection(query).geoshapes == tuple(points[:3])

    _warm(fcol).extend([points[4], box])
    assert fcol.geoshapes == (*points, box)
    _assert_columns_fresh(fcol)

    _warm(fcol).insert(0, box)
    assert fcol[0] == box and len(fcol) == 7
    del _warm(fcol)[0]
    assert fcol.geoshapes == (*points, box)

    _warm(fcol)[1] = box
    assert fcol.filter_by_intersection(query).geoshapes == (points[0], box, points[2], box)
    _warm(fcol)[1:3] = [points[1]]
    assert fcol.geoshapes == (points[0], points[1], points[3], points[4], box)
    _assert_columns_fresh(fcol)

    assert _warm(fcol).pop() == box
    _warm(fcol).remove(points[3])
    assert fcol.geoshapes == (points[0], points[1], points[4])
    assert fcol.index(points[4]) == 2 and fcol.count(points[0]) == 1
    with pytest.raises(ValueError):
        fcol.remove(box)

    fcol += box
    fcol += FeatureCollection([points[2]])
    assert fcol.geoshapes == (points[0], points[1], points[4], box, points[2])
    _assert_columns_fresh(fcol)

    with pytest.raises(TypeError):
        fcol.append(1)
    with pytest.raises(TypeError):
        fcol[0] = 1
    assert len(fcol) == 5

    fcol.clear()
    assert not fcol and fcol.geoshapes == ()

    # Subsets and copies are independent of the collection they came from
    fcol = FeatureCollection(points)
    sub, copy = fcol[:2], fcol.copy()
    fcol.append(box)
    assert len(sub) == 2 and len(copy) == 5


def test_collection_concatenation_reuses_columns():
    points = [GeoPoint(Coordinate(float(i), 0.0), dt=datetime(2020, 1, 5 - i)) for i in range(5)]
    a, b = _warm(FeatureCollection(points[:3])), FeatureCollection(points[3:])
    combined = a + b
    assert '_columns' in combined.__dict__
    assert combined.geoshapes == tuple(points)
    _assert_columns_fresh(combined)
    _assert_columns_fresh(a + points[4])

    # Only the groups already derived are carried over
    partial = FeatureCollection(points[:3])
    _ = partial._columns.envelopes
    combined = partial + b
    assert '_times' not in combined._columns.__dict__
    _assert_columns_fresh(combined)

    track = _warm(Track(points[:3])) + Track(points[3:])
    assert track.geoshapes == tuple(reversed(points))
    _assert_columns_fresh(track)


def test_track_mutation():
    shapes = [GeoPoint(Coordinate(float(i), 0.0), dt=datetime(2020, 1, i + 1)) for i in range(5)]
    track = _warm(Track([shapes[0], shapes[2]]))

    # Appended shapes take their place in time
    track.append(shapes[1])
    assert track.geoshapes == (shapes[0], shapes[1], shapes[2])
    _assert_columns_fresh(track)

    # Shapes starting at the same time go after those already present
    same = GeoPoint(Coordinate(9.0, 9.0), dt=datetime(2020, 1, 2))
    _warm(track).append(same)
    assert track.geoshapes == (shapes[0], shapes[1], same, shapes[2])
    _warm(track).extend([shapes[4], shapes[3]])
    assert track.geoshapes == (shapes[0], shapes[1], same, shapes[2], shapes[3], shapes[4])
    assert track.start == shapes[0].start and track.end == shapes[4].end

    # Replacing a shape re-orders the track
    late = GeoPoint(Coordinate(9.0, 9.0), dt=datetime(2021, 1, 1))
    _warm(track)[0] = late
    assert track.geoshapes == (shapes[1], same, shapes[2], shapes[3], shapes[4], late)
    _warm(track)[:2] = [shapes[0]]
    assert track.geoshapes == (shapes[0], shapes[2], shapes[3], shapes[4], late)
    _assert_columns_fresh(track)

    del _warm(track)[-1]
    track.remove(shapes[2])
    assert track.pop(0) == shapes[0]
    track += shapes[1]
    assert track.geoshapes == (shapes[1], shapes[3], shapes[4])
    assert track[datetime(2020, 1, 4)].geoshapes == (shapes[3],)

    with pytest.raises(ValueError):
        track.append(GeoPoint(Coordinate(0.0, 0.0)))
    with pytest.raises(ValueError):
        track[0] = GeoPoint(Coordinate(0.0, 0.0))
    with pytest.raises(TypeError):
        track.extend([1])
    assert len(track) == 3
    assert not hasattr(track, 'insert')


def test_collection_filter():
    shapes = [GeoPoint(Coordinate(float(i), 0.0), dt=datetime(2020, 1, i + 1)) for i in range(4)]
    fcol = FeatureCollection(shapes)
    with pytest.warns(DeprecationWarning, match=r'(?s)pipe.*as_frame.*use filter_by_predicate\(function\)') as caught:
        assert fcol.filter(lambda x: x.centroid.longitude > 1) == FeatureCollection(shapes[2:])
    assert [x.filename for x in caught] == [__file__]
    with pytest.warns(DeprecationWarning):
        assert fcol.filter(predicate=lambda x: x.centroid.longitude > 1) == FeatureCollection(shapes[2:])

    # Anything but one function says to use pipe, without the warning
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for args, kwargs in (((1,), {}), ((), {}), ((len, len), {}), ((), {'name': len}), ((), {'speed': 5})):
            with pytest.raises(TypeError, match=r'with pipe: fc\.pipe'):
                fcol.filter(*args, **kwargs)


def test_collection_filter_by_predicate():
    shapes = [GeoPoint(Coordinate(float(i), 0.0), dt=datetime(2020, 1, i + 1)) for i in range(4)]
    fcol = FeatureCollection(shapes)
    assert fcol.filter_by_predicate(lambda x: x.centroid.longitude > 1) == FeatureCollection(shapes[2:])

    track = Track(shapes)
    filtered = track.filter_by_predicate(lambda x: x.centroid.longitude % 2 == 0)
    assert isinstance(filtered, Track)
    assert filtered == Track([shapes[0], shapes[2]])
    assert track.filter_by_predicate(lambda x: False) == Track([])


def test_featurecollection_eq():
    fcol1 = FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
    ])
    fcol2 = FeatureCollection([
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
    ])
    assert fcol1 == FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
    ])
    assert fcol1 != fcol2

    assert fcol1 != 2


def test_featurecollection_getitem():
    fcol = FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
        GeoBox(Coordinate(0.0, 3.0), Coordinate(3.0, 0.0)),
    ])
    assert fcol[0] == GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0))
    assert fcol[0:2] == FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
    ])


def test_featurecollection_iter():
    fcol = FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
        GeoBox(Coordinate(0.0, 3.0), Coordinate(3.0, 0.0)),
    ])
    assert list(fcol) == [
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
        GeoBox(Coordinate(0.0, 3.0), Coordinate(3.0, 0.0)),
    ]


def test_featurecollection_len():
    fcol = FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
        GeoBox(Coordinate(0.0, 3.0), Coordinate(3.0, 0.0)),
    ])
    assert len(fcol) == 3
    fcol = fcol[1:]
    assert len(fcol) == 2


def test_featurecollection_repr():
    fcol = FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
        GeoBox(Coordinate(0.0, 3.0), Coordinate(3.0, 0.0)),
    ])
    assert repr(fcol) == '<FeatureCollection with 3 shapes>'

    fcol = FeatureCollection([])
    assert repr(fcol) == '<Empty FeatureCollection>'


def test_featurecollection_copy():
    fcol = FeatureCollection([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0)),
        GeoBox(Coordinate(0.0, 3.0), Coordinate(3.0, 0.0)),
    ])
    fcol_copy = fcol.copy()

    # Shallow copy; the shapes themselves are shared
    assert fcol == fcol_copy
    assert all(x is y for x, y in zip(fcol, fcol_copy))

    # A subset should no longer be equal
    assert fcol != fcol_copy[1:]


def test_track_init():
    _ = Track([
        GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0), dt=datetime(2020, 1, 1)),
        GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0), dt=datetime(2020, 1, 1)),
    ])

    with pytest.raises(ValueError):
        _ = Track([
            GeoBox(Coordinate(0.0, 1.0), Coordinate(1.0, 0.0)),
            GeoBox(Coordinate(0.0, 2.0), Coordinate(2.0, 0.0), dt=datetime(2020, 1, 1)),
        ])


def test_track_add():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
    ])
    track2 = Track([
        GeoPoint(Coordinate(2.0, 2.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(2.0, 2.0), datetime(2020, 1, 2)),
    ])
    track_new = track1 + track2
    assert all(x in track_new.geoshapes for x in track1)
    assert all(x in track_new.geoshapes for x in track2)

    # Make sure nothing mutated
    assert all([x not in track2.geoshapes for x in track1])
    assert all([x not in track1.geoshapes for x in track2])

    # A single shape is placed in time order
    point = GeoPoint(Coordinate(3.0, 3.0), datetime(2019, 12, 31))
    assert (track1 + point).first == point

    with pytest.raises(ValueError):
        _ = track1 + 2


def test_track_eq():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])
    assert track1 == Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])
    assert track1 != 'not a track'
    assert track1 != Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
    ])


def test_track_getitem():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])

    assert track1[:datetime(2020, 1, 2)] == Track([GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1))])
    assert track1[datetime(2020, 1, 2):] == Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3))
    ])

    assert track1[datetime(2020, 1, 2):datetime(2020, 1, 3)] == Track(
        [GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2))]
    )


def test_track_repr():
    track = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])
    assert repr(track) == '<Track with 3 shapes from 2020-01-01T00:00:00+00:00 - 2020-01-03T00:00:00+00:00>'

    track = Track([])
    assert repr(track) == '<Empty Track>'


def test_track_copy():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])
    new_track = track1.copy()
    assert new_track == track1
    assert new_track is not track1
    assert all(x is y for x, y in zip(new_track, track1))


def test_track_first():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])
    assert track1.first == GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1))
    track1 = track1[1:]
    assert track1.first == GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2))

    with pytest.raises(ValueError):
        _ = Track([]).first


def test_track_last():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])
    assert track1.last == GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3))
    track1 = track1[:-1]
    assert track1.last == GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2))

    with pytest.raises(ValueError):
        _ = Track([]).last


def test_track_start():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])
    assert track1.start == datetime(2020, 1, 1, tzinfo=timezone.utc)
    track1 = track1[1:]
    assert track1.start == datetime(2020, 1, 2, tzinfo=timezone.utc)

    with pytest.raises(ValueError):
        _ = Track([]).start


def test_track_finish():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])
    assert track1.end == datetime(2020, 1, 3, tzinfo=timezone.utc)
    track1 = track1[:-1]
    assert track1.end == datetime(2020, 1, 2, tzinfo=timezone.utc)

    with pytest.raises(ValueError):
        _ = Track([]).end


def test_track_speed_diffs():
    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 3)),
    ])
    np.testing.assert_array_equal(track1.speed_diffs, np.array([0., 0.]))

    track1 = Track([
        GeoPoint(Coordinate(1.0, 1.0), datetime(2020, 1, 1)),
        GeoPoint(Coordinate(2.0, 2.0), datetime(2020, 1, 2)),
        GeoPoint(Coordinate(3.0, 3.0), datetime(2020, 1, 3)),
    ])
    np.testing.assert_array_equal(
        np.round(track1.speed_diffs, 5),
        np.round(np.array([1.8197388, 1.81918463]), 5)
    )


def test_track_distances():
    track1 = Track(
        [
            GeoPoint(Coordinate('0.0000', '1.0000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('0.0010', '1.0010'), datetime(2020, 1, 1, 1)),
            GeoPoint(Coordinate('0.0020', '1.0020'), datetime(2020, 1, 1, 2)),
            GeoPoint(Coordinate('0.0030', '1.0030'), datetime(2020, 1, 1, 3)),
            GeoPoint(Coordinate('0.0040', '1.0040'), datetime(2020, 1, 1, 4)),
            GeoPoint(Coordinate('0.0050', '1.0050'), datetime(2020, 1, 1, 5)),
            GeoPoint(Coordinate('0.0060', '1.0060'), datetime(2020, 1, 1, 6)),
            GeoPoint(Coordinate('0.0070', '1.0070'), datetime(2020, 1, 1, 7)),
        ]
    )
    np.testing.assert_array_equal(
        np.round(track1.centroid_distances, 3),
        np.round(np.array(
            [
                157.241, 157.241, 157.241, 157.241, 157.241,
                157.241, 157.241
            ]
        ), 3)
    )

    with pytest.raises(ValueError):
        _ = Track([GeoPoint(Coordinate('0.0000', '1.0000'), datetime(2020, 1, 1))]).centroid_distances


def test_track_time_diffs():
    track1 = Track(
        [
            GeoPoint(Coordinate('0.0000', '1.0000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('0.0010', '1.0010'), datetime(2020, 1, 1, 1)),
            GeoPoint(Coordinate('0.0020', '1.0020'), datetime(2020, 1, 1, 2)),
            GeoPoint(Coordinate('0.0030', '1.0030'), datetime(2020, 1, 1, 3)),
            GeoPoint(Coordinate('0.0040', '1.0040'), datetime(2020, 1, 1, 4)),
            GeoPoint(Coordinate('0.0050', '1.0050'), datetime(2020, 1, 1, 5)),
            GeoPoint(Coordinate('0.0060', '1.0060'), datetime(2020, 1, 1, 6)),
            GeoPoint(Coordinate('0.0070', '1.0070'), datetime(2020, 1, 1, 7)),
        ]
    )

    assert track1.time_start_diffs[0] == track1.geoshapes[1].dt.start - track1.geoshapes[0].dt.start
    assert len(track1) - 1 == len(track1.time_start_diffs)

    with pytest.raises(ValueError):
        track1 = Track(
            [
                GeoPoint(Coordinate('0.0000', '1.0000'), datetime(2020, 1, 1))
            ]
        )
        _ = track1.time_start_diffs


def test_track_has_duplicates():
    track = Track(
        [
            GeoPoint(Coordinate('0.0000', '1.0000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('1.0000', '0.0000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('0.0010', '1.0010'), datetime(2020, 1, 1, 1))
        ]
    )
    assert track.has_duplicate_timestamps

    track = Track(
        [
            GeoPoint(Coordinate('0.0000', '1.0000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('1.0000', '0.0000'), datetime(2020, 1, 1, 0, 1)),
            GeoPoint(Coordinate('0.0010', '1.0010'), datetime(2020, 1, 1, 1))
        ]
    )
    assert not track.has_duplicate_timestamps


def test_track_convolve_duplicate_timestamps():
    track = Track(
        [
            GeoPoint(Coordinate('0.0000', '1.0000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('1.0000', '0.0000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('0.0010', '1.0010'), datetime(2020, 1, 1, 1))
        ]
    )
    expected = Track(
        [
            GeoPoint(Coordinate('0.5000', '0.5000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('0.0010', '1.0010'), datetime(2020, 1, 1, 1))
        ]
    )
    assert track.convolve_duplicate_timestamps() == expected

    # Regression: Z/M-carrying pings previously crashed the lon/lat averaging
    track = Track(
        [
            GeoPoint(Coordinate(0., 1., z=5., m=1.), datetime(2020, 1, 1)),
            GeoPoint(Coordinate(1., 0., z=6., m=2.), datetime(2020, 1, 1)),
        ]
    )
    assert track.convolve_duplicate_timestamps() == Track(
        [GeoPoint(Coordinate(0.5, 0.5), datetime(2020, 1, 1))]
    )

    track = Track(
        [
            GeoPoint(Coordinate('0.0000', '1.0000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('1.0000', '0.0000'), datetime(2020, 1, 1, 1)),
            GeoPoint(Coordinate('0.0010', '1.0010'), datetime(2020, 1, 1, 2))
        ]
    )
    assert track.convolve_duplicate_timestamps() == track


def test_track_filter_by_time():
    track1 = Track(
        [
            GeoPoint(Coordinate('0.0000', '1.0000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('0.0010', '1.0010'), datetime(2020, 1, 1, 1)),
            GeoPoint(Coordinate('0.0020', '1.0020'), datetime(2020, 1, 1, 2)),
            GeoPoint(Coordinate('0.0030', '1.0030'), datetime(2020, 1, 1, 3)),
            GeoPoint(Coordinate('0.0040', '1.0040'), datetime(2020, 1, 1, 4)),
            GeoPoint(Coordinate('0.0050', '1.0050'), datetime(2020, 1, 1, 5)),
            GeoPoint(Coordinate('0.0060', '1.0060'), datetime(2020, 1, 1, 6)),
            GeoPoint(Coordinate('0.0070', '1.0070'), datetime(2020, 1, 1, 7)),
            GeoPoint(Coordinate('0.0070', '1.0070'), TimeInterval(datetime(2020, 1, 1, 1), datetime(2020, 1, 1, 7))),
        ]
    )
    assert track1.filter_by_time(time(2, 30), time(5, 30)) == Track([
        GeoPoint(Coordinate('0.0030', '1.0030'), datetime(2020, 1, 1, 3)),
        GeoPoint(Coordinate('0.0040', '1.0040'), datetime(2020, 1, 1, 4)),
        GeoPoint(Coordinate('0.0050', '1.0050'), datetime(2020, 1, 1, 5)),
        GeoPoint(Coordinate('0.0070', '1.0070'), TimeInterval(datetime(2020, 1, 1, 1), datetime(2020, 1, 1, 7))),
    ])


def test_track_filter_impossible_journeys(caplog):
    track = Track([
        GeoPoint(Coordinate(0., 0.), dt=datetime(2020, 1, 1)),
        GeoPoint(Coordinate(0.0001, 0.0001), dt=datetime(2020, 1, 1, 0, 1)),
        GeoPoint(Coordinate(1., 1.), dt=datetime(2020, 1, 1, 0, 2)),  # impossible
        GeoPoint(Coordinate(1., 1.), dt=datetime(2020, 1, 1, 0, 3)),  # impossible
        GeoPoint(Coordinate(0.0002, 0.0002), dt=datetime(2020, 1, 1, 0, 4)),
        GeoPoint(Coordinate(0.0002, 0.0002), dt=datetime(2020, 1, 1, 0, 5)),  # zero movement
        GeoPoint(Coordinate(0.0003, 0.0003), dt=datetime(2020, 1, 1, 0, 5)),  # zero timediff - removed without divide by zero
    ])
    assert track.filter_impossible_journeys(5) == Track([
        GeoPoint(Coordinate(0., 0.), dt=datetime(2020, 1, 1)),
        GeoPoint(Coordinate(0.0001, 0.0001), dt=datetime(2020, 1, 1, 0, 1)),
        GeoPoint(Coordinate(0.0002, 0.0002), dt=datetime(2020, 1, 1, 0, 4)),
        GeoPoint(Coordinate(0.0002, 0.0002), dt=datetime(2020, 1, 1, 0, 5))
    ])

    track = Track([
        GeoPoint(Coordinate(0., 0.), dt=datetime(2020, 1, 1)),
        GeoPoint(Coordinate(0.0001, 0.0001), dt=datetime(2020, 1, 1)),
    ])
    _ = track.filter_impossible_journeys(5)
    assert 'Duplicate timestamps detected' in caplog.text


def test_track_intersects():
    track1 = Track(
        [
            GeoPoint(Coordinate('0.0000', '1.0000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('0.0010', '1.0010'), datetime(2020, 1, 1, 1)),
            GeoPoint(Coordinate('0.0020', '1.0020'), datetime(2020, 1, 1, 2)),
            GeoPoint(Coordinate('0.0030', '1.0030'), datetime(2020, 1, 1, 3)),
            GeoPoint(Coordinate('0.0040', '1.0040'), datetime(2020, 1, 1, 4)),
            GeoPoint(Coordinate('0.0050', '1.0050'), datetime(2020, 1, 1, 5)),
            GeoPoint(Coordinate('0.0060', '1.0060'), datetime(2020, 1, 1, 6)),
            GeoPoint(Coordinate('0.0070', '1.0070'), datetime(2020, 1, 1, 7)),
        ]
    )
    gbox = GeoBox(Coordinate(0., 2.), Coordinate(2., 0.))
    assert track1.intersects(gbox)

    gbox = GeoBox(Coordinate(5., 6.), Coordinate(6., 5.))
    assert not track1.intersects(gbox)

    # dt is Datetime
    gbox = GeoBox(Coordinate(0., 2.), Coordinate(2., 0.), dt=datetime(2020, 1, 1))
    assert track1.intersects(gbox)
    gbox = GeoBox(Coordinate(0., 2.), Coordinate(2., 0.), dt=datetime(2019, 1, 1))
    assert not track1.intersects(gbox)

    gbox = GeoBox(Coordinate(0., 2.), Coordinate(2., 0.), dt=datetime(2020, 1, 1))
    assert track1.intersects(gbox)
    gbox = GeoBox(Coordinate(0., 2.), Coordinate(2., 0.), dt=datetime(2019, 1, 1))
    assert not track1.intersects(gbox)

    # dt is TimeInterval
    gbox = GeoBox(Coordinate(0., 2.), Coordinate(2., 0.), dt=TimeInterval(datetime(2020, 1, 1), datetime(2020, 1, 2)))
    assert track1.intersects(gbox)
    gbox = GeoBox(Coordinate(0., 2.), Coordinate(2., 0.), dt=TimeInterval(datetime(2019, 1, 1), datetime(2019, 1, 2)))
    assert not track1.intersects(gbox)

    with pytest.raises(ValueError):
        _ = GeoBox(Coordinate(0., 2.), Coordinate(2., 0.), dt='not a datetime')
        track1.intersects(_)


def test_track_intersection():
    track1 = Track(
        [
            GeoPoint(Coordinate('0.0000', '1.0000'), datetime(2020, 1, 1)),
            GeoPoint(Coordinate('0.0010', '1.0010'), datetime(2020, 1, 1, 1)),
            GeoPoint(Coordinate('0.0020', '1.0020'), datetime(2020, 1, 1, 2)),
            GeoPoint(Coordinate('0.0030', '1.0030'), datetime(2020, 1, 1, 3)),
            GeoPoint(Coordinate('0.0040', '1.0040'), datetime(2020, 1, 1, 4)),
            GeoPoint(Coordinate('0.0050', '1.0050'), datetime(2020, 1, 1, 5)),
            GeoPoint(Coordinate('0.0060', '1.0060'), datetime(2020, 1, 1, 6)),
            GeoPoint(Coordinate('0.0070', '1.0070'), datetime(2020, 1, 1, 7)),
        ]
    )

    gbox = GeoBox(Coordinate(0., 2.), Coordinate(2., 0.))
    assert track1.filter_by_intersection(gbox) == track1

    gbox = GeoBox(Coordinate(0., 1.005), Coordinate(1., 0.))
    assert len(track1.filter_by_intersection(gbox)) == 6

    gbox = GeoBox(Coordinate(0., 2.), Coordinate(2., 0.), dt=datetime(2020, 1, 1, 3))
    assert len(track1.filter_by_intersection(gbox)) == 1


def test_collection_intersects_untimed_shapes():
    # A collection member without time information intersects a timed query
    # shape spatially, matching single-shape semantics
    col = FeatureCollection([GeoPoint(Coordinate(0., 0.))])
    timed_circle = GeoCircle(Coordinate(0., 0.), 500, dt=datetime(2020, 1, 1))
    assert col.intersects(timed_circle)

    # Timed members are still excluded when time doesn't match
    col = FeatureCollection([GeoPoint(Coordinate(0., 0.), dt=datetime(2019, 1, 1))])
    assert not col.intersects(timed_circle)


def test_collection_to_geojson_id_kwarg():
    col = FeatureCollection([GeoPoint(Coordinate(0., 0.))])
    assert col.to_geojson()['features'][0]['id'] == 0
    assert col.to_geojson(id='custom')['features'][0]['id'] == 'custom'


def test_track_from_shapely_returns_track():
    import shapely

    # Track.from_shapely used to silently return a FeatureCollection; shapely
    # geometries carry no time information, so it must now raise
    geom = shapely.GeometryCollection([shapely.Point(0., 0.)])
    assert isinstance(FeatureCollection.from_shapely(geom), FeatureCollection)
    with pytest.raises(ValueError):
        Track.from_shapely(geom)


def test_track_getitem():
    point1 = GeoPoint(Coordinate(0., 0.), dt=datetime(2020, 1, 1))
    point2 = GeoPoint(
        Coordinate(1., 1.),
        dt=TimeInterval(datetime(2020, 1, 2), datetime(2020, 1, 3))
    )
    track = Track([point1, point2])

    # Integer indexing returns the underlying shape
    assert track[0] == point1

    # Integer slicing returns a Track
    assert track[0:1] == Track([point1])

    # Datetime indexing returns shapes whose bounds contain the instant
    assert track[datetime(2020, 1, 2, 12)] == Track([point2])

    # Datetime slicing, including on an empty track
    assert track[datetime(2020, 1, 1):datetime(2020, 1, 2)] == Track([point1])
    assert Track([])[datetime(2020, 1, 1):datetime(2020, 1, 2)] == Track([])

    with pytest.raises(TypeError):
        _ = track['not an index']


def test_track_filter_impossible_journeys_empty():
    assert Track([]).filter_impossible_journeys(10) == Track([])


def test_track_distances_respect_geodesic_algorithm():
    from geostructures.geodesic import set_geodesic_algorithm

    def make_track():
        return Track([
            GeoPoint(Coordinate(0., 0.), dt=datetime(2020, 1, 1)),
            GeoPoint(Coordinate(1., 1.), dt=datetime(2020, 1, 2)),
        ])

    try:
        set_geodesic_algorithm('haversine')
        haversine_dist = make_track().centroid_distances[0]

        set_geodesic_algorithm('vincenty')
        vincenty_dist = make_track().centroid_distances[0]
    finally:
        set_geodesic_algorithm('haversine')

    # The two earth models agree to within ~0.5% but are not identical
    assert haversine_dist != vincenty_dist
    assert abs(haversine_dist - vincenty_dist) / haversine_dist < 0.01


def test_collection_filter_by_dt_invalid_type():
    col = FeatureCollection([GeoPoint(Coordinate(0., 0.), dt=datetime(2020, 1, 1))])
    with pytest.raises(ValueError):
        col.filter_by_dt('not a datetime')


def test_collection_to_fastkml_folder():
    col = FeatureCollection([GeoPoint(Coordinate(0., 0.))])
    folder = col.to_fastkml_folder('my folder')
    assert folder.name == 'my folder'
    assert len(folder.features) == 1


def test_collection_to_shapefile_m_values(pyshp_round_trip):
    # Shapes carrying only M values are written as the pyshp *M variants
    col = FeatureCollection([
        GeoPoint(Coordinate(0., 0., m=5.)),
        GeoLineString([Coordinate(0., 0., m=1.), Coordinate(1., 1., m=2.)]),
        GeoPolygon([
            Coordinate(0., 0., m=1.), Coordinate(1., 0., m=1.),
            Coordinate(1., 1., m=1.), Coordinate(0., 0., m=1.)
        ]),
    ])
    result = pyshp_round_trip(col)
    assert len(result) == 3
    assert all(shape.has_m for shape in result.geoshapes)

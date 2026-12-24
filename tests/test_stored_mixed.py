"""
Collections holding shapes of every type together in stores (step 4, phase
4.5a), against the same shapes in a list: every answer must be the same, only
the shapes a filter has to test exactly are created, and nothing that leaves a
collection carries rows it does not hold.
"""
# pylint: disable=protected-access
import copy
import pickle
import subprocess
import sys
from datetime import timedelta

import numpy as np
import pytest

from geostructures import (
    Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPoint, GeoPolygon,
    GeoRing, MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon, Track
)
from geostructures._columnar import ShapeColumns, points_in_shape, shape_envelope
from geostructures._line_store import LineStore
from geostructures._point_store import PointStore
from geostructures._shapely_io import LazyPoints
from geostructures._stored_shapes import LazyStored
from geostructures.geodesic import set_geodesic_algorithm
from geostructures.time import TimeInterval
from tests import (
    test_stored_multi_shapes, test_stored_parameters, test_stored_polygons, test_stored_shapes
)
from tests.test_line_store import LAYOUTS
from tests.test_ragged_io import _wkb
from tests.test_stored_shapes import QUERIES, T0, _change, _created, _outputs, _same, _stored, _times

WINDOW = TimeInterval(T0 + timedelta(hours=5), T0 + timedelta(hours=30))
CURVED = (GeoCircle, GeoEllipse, GeoRing)


def _points(n, layout='xy', seed=0):
    """n distinguishable points over the globe, some at the poles and the antimeridian"""
    rng = np.random.default_rng(seed)
    rows = np.column_stack([
        rng.uniform(-180, 180, n), rng.uniform(-90, 90, n), *(rng.uniform(-1e4, 1e4, n) for _ in layout[2:])
    ])
    rows[::11, 0], rows[::13, 1] = -180, 90
    names = ['longitude', 'latitude', *layout[2:]]
    return [
        GeoPoint(Coordinate(**dict(zip(names, row))), dt=dt)
        for row, dt in zip(rows.tolist(), _times(n))
    ]


MAKERS = {
    GeoPoint: _points,
    GeoLineString: test_stored_shapes._lines,
    GeoPolygon: test_stored_polygons._polygons,
    MultiGeoPoint: lambda *args: test_stored_multi_shapes._multis(4, *args),
    MultiGeoLineString: lambda *args: test_stored_multi_shapes._multis(5, *args),
    MultiGeoPolygon: lambda *args: test_stored_multi_shapes._multis(6, *args),
    **{
        kind: lambda *args, kind=kind: test_stored_parameters._shapes(kind, *args)
        for kind in (GeoBox, *CURVED)
    },
}


def _mix(n, kinds=tuple(MAKERS), layouts=tuple(LAYOUTS), seed=0):
    """
    n shapes of these types and layouts, every other one of the first type
    (points), shuffled; each has a number and time of its own
    """
    order = [kinds[0] if i % 2 or len(kinds) == 1 else kinds[1:][i // 2 % (len(kinds) - 1)] for i in range(n)]
    picked = np.random.default_rng(seed)
    pools = {
        (kind, layout): iter(MAKERS[kind](order.count(kind), layout, seed)) for kind in kinds for layout in layouts
    }
    shapes = [next(pools[order[i], layouts[picked.integers(len(layouts))]]) for i in picked.permutation(n)]
    return [
        x._copy_with(dt=dt, _properties={'id': i, 'name': f'shape {i}'})
        for i, (x, dt) in enumerate(zip(shapes, _times(n)))
    ]


def _whole(shape):
    """Everything that defines a shape, in order: its type and values, with those of its holes or parts"""
    names = {
        GeoPoint: ['coordinate'], GeoLineString: ['vertices'], GeoPolygon: ['outline'],
        GeoBox: ['nw_bound', 'se_bound'], GeoCircle: ['center', 'radius'],
        GeoEllipse: ['center', 'semi_major', 'semi_minor', 'rotation'],
        GeoRing: ['center', 'inner_radius', 'outer_radius', 'angle_min', 'angle_max'],
    }.get(type(shape), [])

    def values(x):
        if isinstance(x, Coordinate):
            return x.longitude, x.latitude, x.z, x.m
        return [values(y) for y in x] if isinstance(x, (list, tuple)) else x

    return (
        type(shape), [values(getattr(shape, name)) for name in names],
        [_whole(x) for x in (*getattr(shape, 'geoshapes', ()), *getattr(shape, 'holes', ()))],
    )


def _exact(fc, shapes):
    """As _same, and every value of each shape, in order (which a multi-shape's == does not look at)"""
    _same(fc, shapes)
    assert [_whole(x) for x in fc] == [_whole(x) for x in shapes]


def _same_ragged(mine, theirs):
    assert mine[0] == theirs[0]
    np.testing.assert_array_equal(mine[1], theirs[1])
    assert mine[1].dtype == theirs[1].dtype and mine[1].flags.c_contiguous
    assert len(mine[2]) == len(theirs[2])
    for a, b in zip(mine[2], theirs[2]):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype


# ---------------------------------------------------------------- the builder

def test_from_shapes_one_store_for_each_type_and_layout():
    shapes = _mix(800)
    held = LazyStored.from_shapes(shapes)
    keys = [(x.shape_type, x.layout) for x in held.geometry.stores]
    assert len(keys) == len(set(keys)) == len(MAKERS) * len(LAYOUTS)
    assert held.geometry._which.dtype == np.int8 and held.geometry._positions.dtype == np.intp
    _exact(FeatureCollection._from_lazy(held), shapes)


def test_shapes_equal_the_public_constructors():
    fc, shapes = _stored(_mix(200)), _mix(200)
    for mine, theirs in zip(fc, shapes):
        assert mine == theirs and theirs == mine
        assert hash(mine) == hash(theirs)
    # Pickled before anything is read of either
    for mine, theirs in zip(_stored(_mix(200)), _mix(200)):
        if not isinstance(mine, (MultiGeoLineString, MultiGeoPolygon, GeoPolygon)):
            assert pickle.dumps(mine) == pickle.dumps(theirs)
        assert _whole(pickle.loads(pickle.dumps(mine))) == _whole(theirs)
        assert repr(mine) == repr(theirs)


def test_points_alone_are_lazy_points():
    points = _mix(20, [GeoPoint], ['xyz'])
    held = LazyStored.from_shapes(points)
    assert type(held) is LazyPoints and held.points.has_z
    _exact(FeatureCollection._from_lazy(held), points)
    # Of several layouts, no one point store holds them
    points = _mix(40, [GeoPoint])
    held = LazyStored.from_shapes(points)
    assert type(held) is LazyStored and {type(x) for x in held.geometry.stores} == {PointStore}
    _exact(FeatureCollection._from_lazy(held), points)


def test_one_type_keeps_the_plain_form():
    held = LazyStored.from_shapes(_mix(20, [GeoCircle], ['xy']))
    assert held.geometry._which is None and held.geometry._positions is None
    # So does what is left of a mix, once on its own
    shapes = _mix(100, layouts=['xy'])
    rows = np.array([i for i, x in enumerate(shapes) if type(x) is GeoLineString])
    alone = _stored(shapes)._subset(rows).copy()._shapes.geometry
    assert alone._which is None and alone._positions is None
    assert [type(x) for x in alone.stores] == [LineStore]


@pytest.mark.parametrize('shape, match', [
    (GeoPoint(Coordinate(0, 0, float('nan'))), 'NaN Z or M'),
    (GeoPoint(Coordinate(0, 0, m=float('nan'))), 'NaN Z or M'),
    (GeoLineString([Coordinate(0, 0, float('nan')), Coordinate(1, 1, 1)]), 'NaN Z or M'),
    (GeoPolygon([Coordinate(0, 0), Coordinate(9, 0), Coordinate(9, 9)], holes=[GeoCircle(Coordinate(6, 3), 5)]),
     'a hole that is not a GeoPolygon'),
    (GeoBox(Coordinate(0, 9), Coordinate(9, 0), holes=[GeoCircle(Coordinate(6, 3), 5)]), 'GeoBox with holes'),
    (MultiGeoPolygon([GeoCircle(Coordinate(6, 3), 5)]), 'part that is not a GeoPolygon'),
    (type('Mine', (GeoPoint,), {})(Coordinate(0, 0)), 'No store holds a Mine'),
])
def test_from_shapes_refuses(shape, match):
    with pytest.raises(ValueError, match=match):
        LazyStored.from_shapes([*_mix(20), shape])


# --------------------------------------------------------- bounds and envelopes

def test_bounds_and_envelopes(geodesic_algorithm):
    n = 200 if geodesic_algorithm == 'haversine' else 60
    shapes = _mix(n)
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    assert fc.bounds == listed.bounds and all(type(x) is float for x in fc.bounds)
    assert fc.geospan == listed.geospan
    np.testing.assert_array_equal(fc._shapes.geometry.bounds(), [x.bounds for x in shapes])
    np.testing.assert_array_equal(fc._columns.envelopes, [shape_envelope(x) for x in shapes])
    for idx in ([5, 5, n - 1, 0], list(range(n - 1, 0, -2))):
        part = [shapes[i] for i in idx]
        subset = _stored(shapes)._subset(np.array(idx))
        assert subset.bounds == FeatureCollection(part).bounds
        np.testing.assert_array_equal(subset._columns.envelopes, [shape_envelope(x) for x in part])
        assert _created(subset) == 0
    assert _created(fc) == 0


def test_bounds_follow_the_algorithm():
    # A circle at the east edge of the rest, where the algorithms disagree
    def make():
        return [GeoPoint(Coordinate(0, 50)), GeoLineString([Coordinate(1, 50), Coordinate(2, 51)]),
                GeoCircle(Coordinate(10, 50), 5e5)]

    fc, expected = _stored(make()), {}
    try:
        for algorithm in ('haversine', 'vincenty', 'haversine'):
            set_geodesic_algorithm(algorithm)
            expected[algorithm] = FeatureCollection(make()).bounds
            for each in (fc, fc.copy(), pickle.loads(pickle.dumps(fc)), fc._subset(np.array([2, 0]))):
                assert each.bounds[2] == expected[algorithm][2]
            assert fc.bounds == expected[algorithm]
    finally:
        set_geodesic_algorithm('haversine')
    assert expected['haversine'] != expected['vincenty'] and _created(fc) == 0


def test_point_columns():
    shapes = _mix(100)
    is_point, lons, lats = _stored(shapes)._shapes.point_columns()
    listed = ShapeColumns(shapes)
    np.testing.assert_array_equal(is_point, listed.is_point)
    np.testing.assert_array_equal(lons, listed.point_lons)
    np.testing.assert_array_equal(lats, listed.point_lats)


# --------------------------------------------------------------------- filters

RULES = {
    'filter_by_intersection': ShapeColumns.time_intersects,
    'filter_contained_by': ShapeColumns.time_within,
    'filter_contains': ShapeColumns.time_contains,
}
# Shapes some of the queries hold, or are held by
PLACED = [
    GeoPoint(Coordinate(1, 1)), GeoPoint(Coordinate(0, 0)),
    GeoLineString([Coordinate(-100, -50), Coordinate(100, 50)]),
    GeoPolygon([Coordinate(-50, -50), Coordinate(50, -50), Coordinate(50, 50), Coordinate(-50, 50)]),
    MultiGeoPoint([GeoPoint(Coordinate(1, 1)), GeoPoint(Coordinate(2, 2))]),
    MultiGeoLineString([GeoLineString([Coordinate(1, 1), Coordinate(2, 2)])]),
    MultiGeoPolygon([GeoPolygon([Coordinate(1, 1), Coordinate(2, 1), Coordinate(2, 2)])]),
    GeoBox(Coordinate(-80, 60), Coordinate(80, -60)), GeoCircle(Coordinate(0, 0), 7e6),
    GeoEllipse(Coordinate(1, 1), 1000, 500, 30), GeoRing(Coordinate(0, 0), 10, 7e6, 300, 480),
]


def _check_filters(query, dt, n):
    shapes = [
        *(x._copy_with(dt=dt, _properties={'id': -i}) for i, x in enumerate(PLACED, 1)), *_mix(n, seed=5)
    ]
    if dt is not None:
        query = query._copy_with(dt=dt)
    listed, kept_any = FeatureCollection(shapes), 0
    columns = listed._columns
    for name, rule in RULES.items():
        fc = _stored(shapes)
        kept = getattr(fc, name)(query)
        _exact(kept, getattr(listed, name)(query).geoshapes)
        kept_any += len(kept)
        needed = columns.envelope_overlaps(shape_envelope(query))
        if dt is not None:
            needed &= ~columns.has_dt | rule(columns, dt)
        one = np.zeros(1)
        if name != 'filter_contains' and points_in_shape(query, one, one) is not None:
            # Points are settled from their coordinates
            needed &= ~columns.is_point
        assert int(fc._shapes.created().sum()) <= needed.sum() + len(kept) < len(shapes)
        # (_exact created those kept.) Alone, a filter creates exactly those it tests
        fc = _stored(shapes)
        getattr(fc, name)(query)
        assert _created(fc) == needed.sum()
        assert isinstance(kept._shapes, LazyStored)
    fc = _stored(shapes)
    assert fc.intersects(query) == listed.intersects(query)
    return kept_any


@pytest.mark.parametrize('query', QUERIES, ids=lambda x: type(x).__name__)
@pytest.mark.parametrize('dt', [None, WINDOW])
def test_spatial_filters(query, dt):
    _check_filters(query, dt, 300)


@pytest.mark.parametrize('algorithm', ['vincenty', 'karney'])
def test_spatial_filters_on_the_ellipsoid(algorithm):
    if algorithm == 'karney':
        pytest.importorskip('geographiclib')
    set_geodesic_algorithm(algorithm)
    try:
        assert sum(_check_filters(QUERIES[i], None, 60) for i in (0, 3, 5))
    finally:
        set_geodesic_algorithm('haversine')


def test_time_filters_create_no_shape():
    shapes = _mix(200)
    fc = _stored(shapes)
    for dt in (WINDOW, T0 + timedelta(hours=4)):
        kept = fc.filter_by_dt(dt)
        assert _created(fc) == _created(kept) == 0 < len(kept)
        _same(kept, FeatureCollection(shapes).filter_by_dt(dt).geoshapes)
        fc = _stored(shapes)


# ------------------------------------------------------------------------ rows

def test_rows_stay_matched():
    shapes = _mix(400)
    fc = _stored(shapes)
    first, rng = fc[10], np.random.default_rng(0)
    held, expected = fc._shapes, shapes
    for idx in (
        np.flatnonzero(rng.random(400) < .7),  # a filter
        rng.permutation(200),  # a sort
        np.array([5, 5, 5, *range(150)]),  # a repeated row
        np.arange(3, 120, 2),  # a slice
    ):
        held, expected = held.take(idx), [expected[i] for i in idx]
        assert held.geometry.stores is fc._shapes.geometry.stores
        # As taken; in stores of its own; and what is taken from those
        for each, rows in (
            (held, expected), (held.compacted(), expected), (held.compacted()[::-3], expected[::-3]),
        ):
            chain = FeatureCollection._from_lazy(each)
            assert chain.bounds == FeatureCollection(rows).bounds
            np.testing.assert_array_equal(chain._columns.envelopes, [shape_envelope(x) for x in rows])
            _exact(chain, rows)
    assert fc._shapes[8:12][2] is first and fc._shapes.take(np.array([-390]))[0] is first
    _exact(fc, shapes)


def test_stores_are_read_only():
    fc = _stored(_mix(400))
    assert fc._shapes.compacted() is fc._shapes
    for each in (fc, fc._subset(np.arange(0, 400, 2)).copy(), pickle.loads(pickle.dumps(fc))):
        stores = [x for x in each._shapes.geometry.stores if isinstance(x, PointStore)]
        assert len(stores) == len(LAYOUTS)
        for store in stores:
            for array in (store.longitudes, store.latitudes, store.z, store.m):
                assert array is None or not array.flags.writeable
                if array is not None and array.base is not None:
                    with pytest.raises(ValueError, match='WRITEABLE'):
                        array.flags.writeable = True


def test_track():
    shapes = [
        x._copy_with(dt=TimeInterval(T0 + timedelta(hours=i), T0 + timedelta(hours=i + 1)))
        for i, x in enumerate(_mix(100))
    ]
    shuffled = [shapes[i] for i in np.random.default_rng(2).permutation(100)]
    track, listed = _stored(shuffled, Track), Track(shuffled)
    _exact(track, listed.geoshapes)
    assert track.bounds == listed.bounds
    window = slice(T0 + timedelta(hours=10), T0 + timedelta(hours=20))
    _same(track[window], listed[window].geoshapes)
    with pytest.raises(ValueError, match='associated time'):
        _stored(_mix(20), Track)


# ---------------------------------------- in place, adding, and looking shapes up

@pytest.mark.parametrize('name', [
    'append', 'extend', 'insert', 'pop', 'remove', 'clear', 'set', 'set slice', 'delete', '+=',
])
def test_in_place_changes_leave_the_parent_and_siblings(name):
    shapes, extra = _mix(60), GeoPoint(Coordinate(1, 2), properties={'id': -1})
    parent = _stored(shapes)
    subset, sibling = parent._subset(np.arange(5, 45)), parent._subset(np.arange(40))
    subset.bounds  # pylint: disable=pointless-statement
    listed = FeatureCollection(shapes[5:45])
    _change(subset, name, extra)
    _change(listed, name, extra)
    _exact(subset, listed.geoshapes)
    if len(listed):
        assert subset.bounds == listed.bounds
    _exact(parent, shapes)
    _exact(sibling, shapes[:40])


def test_add_and_look_up():
    shapes, extra = _mix(60), _mix(20, seed=8)
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    fc.bounds, fc._columns.envelopes, fc._columns.is_point  # pylint: disable=pointless-statement,expression-not-assigned
    for other in (_stored(extra), FeatureCollection(extra), extra[0]):
        total = fc + other
        _exact(total, (listed + other).geoshapes)
        assert total.bounds == (listed + other).bounds
        np.testing.assert_array_equal(total._columns.envelopes, [shape_envelope(x) for x in total])
        np.testing.assert_array_equal(total._columns.is_point, [type(x) is GeoPoint for x in total])
    for shape in (shapes[3], shapes[-1]):
        assert shape in _stored(shapes)
        assert fc.index(shape) == listed.index(shape) and fc.count(shape) == listed.count(shape)
    assert GeoPoint(Coordinate(1, 2)) not in fc


# -------------------------------------------------------------------- ways out

def test_outputs_equal_the_list(tmp_path):
    for package in ('shapely', 'geopandas', 'polars', 'pandas', 'fastkml'):
        pytest.importorskip(package)
    shapes = _mix(100)
    fc = _stored(shapes)
    listed = _outputs(FeatureCollection(shapes), tmp_path)
    for name, value in _outputs(fc, tmp_path).items():
        assert value == listed[name], name
    assert [x.to_wkt() for x in fc] == [x.to_wkt() for x in shapes]
    assert fc._rows_with_m() == [i for i, x in enumerate(shapes) if x.has_m]
    assert _wkb(fc.to_shapely('EPSG:3857')) == _wkb(FeatureCollection(shapes).to_shapely('EPSG:3857'))
    with pytest.raises(ValueError, match='frames hold points only'):
        fc.as_frame('polars')


def test_shapefile(pyshp_round_trip):
    pytest.importorskip('shapefile')
    shapes = _mix(60, layouts=['xy'])
    assert list(pyshp_round_trip(_stored(shapes))) == list(pyshp_round_trip(FeatureCollection(shapes)))


def test_to_shapely_creates_no_shape(geodesic_algorithm):
    pytest.importorskip('shapely')
    shapes = _mix(200)
    fc = _stored(shapes)
    assert _wkb(fc.to_shapely()) == _wkb(FeatureCollection(shapes).to_shapely())
    assert _created(fc) == 0


@pytest.mark.parametrize('layouts', [['xy'], ['xym'], list(LAYOUTS)], ids=['xy', 'xym', 'every layout'])
@pytest.mark.parametrize('kinds, geometry_type', [
    ([GeoPoint], 0),
    ([GeoPoint, MultiGeoPoint], 4),
    ([GeoLineString, MultiGeoLineString], 5),
    ([GeoPolygon, GeoBox, *CURVED], 3),
    ([GeoPolygon, MultiGeoPolygon, GeoBox, *CURVED], 6),
], ids=['points', 'multipoints', 'multilinestrings', 'polygons', 'multipolygons'])
def test_types_that_make_one_ragged_array(kinds, geometry_type, layouts):
    pytest.importorskip('shapely')
    # Some points besides, which are not taken
    shapes = _mix(120, kinds, layouts)
    fc = _stored([*shapes, *_mix(20)])._subset(np.arange(120))
    listed = FeatureCollection(shapes)
    for kwargs in ({}, {'include_z': True}, {'include_z': False}, {'crs': 'EPSG:3857'}):
        if 'crs' in kwargs:
            pytest.importorskip('pyproj')
        mine = fc.to_ragged_array(**kwargs)
        assert mine[0] == geometry_type
        _same_ragged(mine, listed.to_ragged_array(**kwargs))
        with pytest.raises(ValueError, match='WRITEABLE'):
            mine[1].flags.writeable = True
    assert _created(fc) == 0


def test_types_that_make_no_ragged_array():
    pytest.importorskip('shapely')
    for kinds in ([GeoPoint, GeoLineString], [GeoLineString, MultiGeoPolygon], list(MAKERS)):
        shapes = _mix(40, kinds)
        for fc in (_stored(shapes), FeatureCollection(shapes)):
            with pytest.raises(ValueError, match='combination is not supported'):
                fc.to_ragged_array()


@pytest.mark.parametrize('layouts', [['xy'], ['xym'], list(LAYOUTS)], ids=['xy', 'xym', 'every layout'])
def test_the_points_of_a_mix(layouts):
    """What a list of points alone allows, a mix allows once only its points are left"""
    pl = pytest.importorskip('polars')
    pytest.importorskip('pandas')
    shapes = _mix(80, layouts=layouts)
    rows = [i for i, x in enumerate(shapes) if type(x) is GeoPoint]
    fc, listed = _stored(shapes)._subset(rows), FeatureCollection([shapes[i] for i in rows])
    for geometry_as in ('geostructures', 'wkt'):
        assert fc.to_polars(geometry_as=geometry_as).equals(listed.to_polars(geometry_as=geometry_as))
    assert fc.to_pandas().equals(listed.to_pandas())
    # In stores of their own, too
    for each in (fc, fc.copy(), fc.copy()[::-1]):
        points = listed.geoshapes[::-1] if each[0] != listed[0] else listed.geoshapes
        np.testing.assert_array_equal(each._columns.point_coords, FeatureCollection(list(points))._columns.point_coords)
        for query in QUERIES[:2]:
            _exact(each.filter_by_intersection(query), FeatureCollection(list(points)).filter_by_intersection(query))
    if len(layouts) == 1:
        kept = pl.col('id') > 20
        _exact(fc.as_frame('polars').filter(kept), listed.as_frame('polars').filter(kept).geoshapes)
    else:
        for each in (fc, listed):
            with pytest.raises(ValueError, match='some of the points have Z'):
                each.as_frame('polars')


@pytest.mark.parametrize('share', [.01, .5])
def test_a_subset_ships_its_own_rows(share, tmp_path):
    shapes = _mix(800)
    rows = np.sort(np.random.default_rng(1).permutation(800)[:int(800 * share)])
    subset, alone = _stored(shapes)._subset(rows), _stored([shapes[i] for i in rows])
    # (A mix's stores are in the order of the parent's, not of its own first rows)
    size = len(pickle.dumps(alone._shapes.geometry))
    assert abs(len(pickle.dumps(subset._shapes.compacted().geometry)) - size) < 100
    assert abs(len(pickle.dumps(subset)) - len(pickle.dumps(alone))) < 400
    held = {(x.shape_type, x.layout): len(x) for x in alone._shapes.geometry.stores}
    for new in (pickle.loads(pickle.dumps(subset)), copy.deepcopy(subset), subset.copy(), subset.copy().copy()):
        assert {(x.shape_type, x.layout): len(x) for x in new._shapes.geometry.stores} == held
        assert new.bounds == alone.bounds
        _exact(new, alone.geoshapes)

    for package in ('shapely', 'geopandas', 'polars', 'pandas', 'fastkml'):
        pytest.importorskip(package)
    expected = _outputs(FeatureCollection([shapes[i] for i in rows]), tmp_path)
    for name, value in _outputs(subset, tmp_path).items():
        assert value == expected[name], name


def test_a_subset_of_few_types_ships_only_those():
    shapes = _mix(400, layouts=['xy'])
    rows = [i for i, x in enumerate(shapes) if type(x) in (GeoPoint, GeoRing)]
    for new in (_stored(shapes)._subset(rows).copy(), pickle.loads(pickle.dumps(_stored(shapes)._subset(rows)))):
        assert {x.shape_type for x in new._shapes.geometry.stores} == {GeoPoint, GeoRing}
        _exact(new, [shapes[i] for i in rows])


def test_empty_subset():
    pytest.importorskip('shapely')
    fc = _stored(_mix(40))._subset(np.zeros(40, dtype=bool))
    assert len(fc) == len(fc.copy()) == len(fc.to_shapely()) == 0
    assert len(fc.filter_by_intersection(QUERIES[0])) == 0
    with pytest.raises(ValueError):
        fc.bounds  # pylint: disable=pointless-statement


def test_without_shapely():
    script = '''
import sys
sys.modules['shapely'] = None
import pickle
from geostructures import *
from geostructures._stored_shapes import LazyStored
square = [Coordinate(0, 0), Coordinate(1, 0), Coordinate(1, 1), Coordinate(0, 1), Coordinate(0, 0)]
fc = FeatureCollection._from_lazy(LazyStored.from_shapes([
    GeoPoint(Coordinate(5, 5)), GeoPolygon(square), GeoBox(Coordinate(0, 1), Coordinate(1, 0)),
    MultiGeoPolygon([GeoPolygon(square)] * 2), MultiGeoPoint([GeoPoint(Coordinate(6, 6))] * 2),
]))
assert fc.bounds == (0., 0., 6., 6.)
assert len(fc.filter_by_intersection(GeoBox(Coordinate(.5, 9), Coordinate(9, .5)))) == 5
for each in (fc, fc.copy(), pickle.loads(pickle.dumps(fc))):
    kind, coords, offsets = each._subset([1, 2, 3]).to_ragged_array()
    assert kind.name == 'MULTIPOLYGON' and kind == 6
    assert [x.tolist() for x in offsets] == [[0, 5, 10, 15, 20], [0, 1, 2, 3, 4], [0, 1, 2, 4]]
    kind, coords, offsets = each._subset([0, 4]).to_ragged_array()
    assert kind.name == 'MULTIPOINT' and coords.tolist() == [[5, 5], [6, 6], [6, 6]]
'''
    subprocess.run([sys.executable, '-c', script], check=True)


# ------------------------------------------ shapes changed in place (deprecated)

@pytest.mark.parametrize('created_first', [False, True])
def test_answers_follow_shapes_changed_in_place(created_first):
    def near():
        return [
            GeoPoint(Coordinate(1, 1), properties={'id': 0}), GeoPoint(Coordinate(2, 2), properties={'id': 1}),
            GeoCircle(Coordinate(3, 3), 100, properties={'id': 2}),
            GeoLineString([Coordinate(4, 4), Coordinate(5, 5)], properties={'id': 3}),
        ]

    fc, listed = _stored(near()), FeatureCollection(near())
    if created_first:
        list(fc)  # pylint: disable=expression-not-assigned
    for each in (fc, listed):
        each[1].coordinate = Coordinate(100, 45)
        each[2].center = Coordinate(101, 45)
        each[0].dt = TimeInterval(T0, T0)
    assert sorted(fc._shapes.changed()) == [1, 2]
    subset, listed_subset = fc._subset(np.arange(1, 4)), FeatureCollection(listed.geoshapes[1:])
    queries = GeoBox(Coordinate(99, 47), Coordinate(102, 44)), GeoBox(Coordinate(1.9, 2.1), Coordinate(3.1, 1.9))
    for mine, theirs in (
        (subset, listed_subset), (fc.copy(), listed), (pickle.loads(pickle.dumps(fc)), listed), (fc, listed),
    ):
        assert mine.bounds == theirs.bounds
        np.testing.assert_array_equal(mine._columns.envelopes, theirs._columns.envelopes)
        for query in queries:
            for name in RULES:
                _same(getattr(mine, name)(query), getattr(theirs, name)(query).geoshapes)
    pytest.importorskip('shapely')
    assert _wkb(fc.to_shapely()) == _wkb(listed.to_shapely())
    _same_ragged(fc._subset([0, 1]).to_ragged_array(), FeatureCollection(listed.geoshapes[:2]).to_ragged_array())

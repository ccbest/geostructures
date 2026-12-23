"""
Collections holding boxes, circles (step 4, phase 4.4a), ellipses and rings
(4.4b) in stores, against
the same shapes in a list: every answer must be the same, under each geodesic
algorithm, and only the shapes a filter has to test exactly are created.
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
    GeoRing, Track
)
from geostructures._columnar import ShapeColumns, shape_envelope
from geostructures._stored_shapes import LazyStored
from geostructures.geodesic import set_geodesic_algorithm
from geostructures.time import TimeInterval, _TimeColumns
from tests.test_line_store import LAYOUTS
from tests.test_parameter_stores import KINDS, STORES, drawable, public_shapes
from tests.test_ragged_io import _wkb
from tests.test_stored_shapes import QUERIES, T0, _change, _created, _outputs, _same, _stored, _times

def _same_ragged(mine, theirs):
    assert mine[0] == theirs[0] == 3
    np.testing.assert_array_equal(mine[1], theirs[1])
    assert mine[1].dtype == theirs[1].dtype and mine[1].flags.c_contiguous
    assert len(mine[2]) == len(theirs[2]) == 2
    for a, b in zip(mine[2], theirs[2]):
        np.testing.assert_array_equal(a, b)
        assert a.dtype == b.dtype


LAYOUT_OR_MIX = pytest.mark.parametrize('mix', [False, True], ids=['one layout', 'every layout'])


def _columns(kind, n, layout='xy', seed=0):
    return drawable(kind, n, layout, seed)


def _shapes(kind, n, layout='xy', seed=0, timed=False):
    """n distinguishable shapes, made by the public constructor"""
    dts = _times(n) if not timed else [
        TimeInterval(T0 + timedelta(hours=i), T0 + timedelta(hours=i + 1)) for i in range(n)
    ]
    return [
        shape._copy_with(dt=dt, _properties={'id': i, 'name': f'shape {i}'})
        for i, (shape, dt) in enumerate(zip(public_shapes(kind, _columns(kind, n, layout, seed), layout), dts))
    ]


def _make(kind, n, mix=False, seed=0):
    """n shapes of one layout, or taking each in turn"""
    if not mix:
        return _shapes(kind, n, seed=seed)
    every = [_shapes(kind, n, layout, seed) for layout in LAYOUTS]
    return [every[i % 4][i] for i in range(n)]


# ------------------------------------------------------------------ the ways in

@KINDS
def test_from_shapes(kind):
    shapes = _make(kind, 40, mix=True)
    held = LazyStored.from_shapes(shapes)
    assert [x.layout for x in held.geometry.stores] == list(LAYOUTS)
    assert {type(x) for x in held.geometry.stores} == {STORES[kind]}
    _same(FeatureCollection._from_lazy(held), shapes)
    geometry = LazyStored.from_shapes(_make(kind, 5)).geometry
    assert geometry._which is None and geometry._positions is None
    with pytest.raises(ValueError, match='WRITEABLE'):
        geometry.stores[0].columns[0].flags.writeable = True


@KINDS
def test_from_parameters(kind):
    columns, dts = _columns(kind, 40, 'xyz'), _times(40)
    held = LazyStored.from_parameters(
        STORES[kind], columns, 'xyz', _TimeColumns.from_intervals(dts), [{'id': i} for i in range(40)]
    )
    _same(FeatureCollection._from_lazy(held), [
        x._copy_with(dt=dt, _properties={'id': i})
        for i, (x, dt) in enumerate(zip(public_shapes(kind, columns, 'xyz'), dts))
    ])
    assert np.shares_memory(held.geometry.stores[0].columns[0], columns[0])
    plain = LazyStored.from_parameters(STORES[kind], _columns(kind, 10))
    _same(FeatureCollection._from_lazy(plain), public_shapes(kind, _columns(kind, 10)))


NW, SE, HERE = Coordinate(0, 9), Coordinate(9, 0), Coordinate(4, 4)


@pytest.mark.parametrize('shapes, match', [
    ([GeoBox(NW, SE, holes=[GeoCircle(HERE, 50)])], 'No store holds a GeoBox with holes'),
    ([GeoCircle(HERE, 5e5, holes=[GeoBox(NW, SE)])], 'No store holds a GeoCircle with holes'),
    ([GeoEllipse(HERE, 5e5, 4e5, 0, holes=[GeoBox(NW, SE)])], 'No store holds a GeoEllipse with holes'),
    ([GeoRing(HERE, 5e4, 4e5, holes=[GeoBox(NW, SE)])], 'No store holds a GeoRing with holes'),
    ([GeoEllipse(HERE, 50, 40, float('inf'))], 'must be finite'),
    ([GeoRing(HERE, 50, 60, 0, float('nan'))], 'must be finite'),
    ([GeoRing(HERE, 50, 60), GeoEllipse(HERE, 50, 40, 0)], 'both ellipses and rings'),
    ([GeoBox(Coordinate(0, 9, 1.), SE)], 'on both corners or neither'),
    ([GeoCircle(Coordinate(4, 4, float('nan')), 50)], 'must be finite'),
    ([GeoCircle(HERE, float('nan'))], 'must be finite'),
    ([type('Mine', (GeoCircle,), {})(HERE, 50)], 'No store holds a Mine'),
    ([GeoBox(NW, SE), GeoCircle(HERE, 50)], 'both boxes and circles'),
])
def test_from_shapes_refuses(shapes, match):
    with pytest.raises(ValueError, match=match):
        LazyStored.from_shapes(shapes)


# --------------------------------------------- bounds, envelopes, filters and rows

@KINDS
@LAYOUT_OR_MIX
def test_bounds_and_envelopes(geodesic_algorithm, kind, mix):
    # (Ellipses and rings are sampled at hundreds of points)
    n = 24 if kind in (GeoEllipse, GeoRing) and geodesic_algorithm != 'haversine' else 120
    shapes = _make(kind, n, mix)
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    assert fc.bounds == listed.bounds and all(type(x) is float for x in fc.bounds)
    assert fc.geospan == listed.geospan
    np.testing.assert_array_equal(fc._columns.envelopes, [shape_envelope(x) for x in shapes])
    for idx in ([5, 5, n - 1, 0], list(range(n - 1, 0, -2))):
        part = [shapes[i] for i in idx]
        subset = _stored(shapes)._subset(np.array(idx))
        assert subset.bounds == FeatureCollection(part).bounds
        np.testing.assert_array_equal(subset._columns.envelopes, [shape_envelope(x) for x in part])
        assert _created(subset) == 0
    assert _created(fc) == 0


@pytest.mark.parametrize('kind, sizes', [
    (GeoCircle, [[5e5, 4e5]]),
    (GeoEllipse, [[5e5, 4e5], [3e5, 1e5], [20., 400.]]),
    (GeoRing, [[3e5, 1e5], [5e5, 4e5], [0., 20.], [360., 100.]]),
], ids=lambda x: getattr(x, '__name__', ''))
def test_bounds_of_curved_shapes_follow_the_algorithm(monkeypatch, kind, sizes):
    # Within the globe, where the algorithms disagree
    columns = np.array([[10., 20.], [50., 40.], *sizes])
    circles = public_shapes(kind, columns)
    fc = _stored(circles)
    subset, expected = fc._subset(np.array([1])), {}
    try:
        for algorithm in ('haversine', 'vincenty', 'haversine', 'vincenty'):
            set_geodesic_algorithm(algorithm)
            fresh = public_shapes(kind, columns)
            expected[algorithm] = FeatureCollection(fresh).bounds
            for each in (fc, copy.copy(fc), pickle.loads(pickle.dumps(fc)), fc.copy()):
                assert each.bounds == each.bounds == expected[algorithm]
            assert fc.geospan == FeatureCollection(fresh).geospan
            assert subset.bounds == fresh[1].bounds
        assert expected['haversine'] != expected['vincenty']
        assert _created(fc) == 0

        # Kept with the algorithm it is for: not worked out again until that changes
        monkeypatch.setattr(type(fc._shapes.geometry), 'bounds', None)
        assert fc.bounds == expected['vincenty']
        # Once in a list, as any list's
        fc.append(circles[0])
        assert fc.bounds is fc.bounds and 'bounds' in vars(fc)
    finally:
        set_geodesic_algorithm('haversine')


def test_other_collections_keep_their_bounds_as_before():
    circles = public_shapes(GeoCircle, np.array([[10.], [50.], [5e5]]))
    listed, boxes = FeatureCollection(circles), _stored([GeoBox(NW, SE)])
    try:
        before = listed.bounds, boxes.bounds
        set_geodesic_algorithm('vincenty')
        assert (listed.bounds, boxes.bounds) == before
        assert vars(listed)['bounds'] is listed.bounds and vars(boxes)['bounds'] is boxes.bounds
    finally:
        set_geodesic_algorithm('haversine')
    assert FeatureCollection.bounds is vars(FeatureCollection.__mro__[1])['bounds']


def _placed(kind):
    """Shapes some of the queries hold, or are held by"""
    if kind is GeoBox:
        return [GeoBox(Coordinate(1, 2), Coordinate(2, 1)), GeoBox(Coordinate(-80, 60), Coordinate(80, -60)),
                GeoBox(Coordinate(-10, 1), Coordinate(20, 0))]
    if kind is GeoEllipse:
        return [GeoEllipse(Coordinate(1, 1), 1000, 500, 30), GeoEllipse(Coordinate(0, 0), 8e6, 7e6, 0),
                GeoEllipse(Coordinate(5, 5), 9e5, 7e5, 400)]
    if kind is GeoRing:
        return [GeoRing(Coordinate(1, 1), 0, 1000), GeoRing(Coordinate(0, 0), 10, 7e6, 300, 480),
                GeoRing(Coordinate(4.2, 1.2), 9e4, 9e5)]
    return [GeoCircle(Coordinate(1, 1), 1000), GeoCircle(Coordinate(0, 0), 7e6), GeoCircle(Coordinate(5, 5), 9e5)]


@KINDS
@pytest.mark.parametrize('query', [
    *QUERIES, GeoPoint(Coordinate(1.5, 1.5)), GeoBox(Coordinate(4, 1.5), Coordinate(4.5, 1)),
], ids=lambda x: type(x).__name__)
@pytest.mark.parametrize('dt', [None, TimeInterval(T0 + timedelta(hours=5), T0 + timedelta(hours=30))])
def test_spatial_filters(kind, query, dt):
    _check_filters(kind, query, dt, 200)


@KINDS
@pytest.mark.parametrize('algorithm', ['vincenty', 'karney'])
def test_spatial_filters_on_the_ellipsoid(kind, algorithm):
    if algorithm == 'karney':
        pytest.importorskip('geographiclib')
    set_geodesic_algorithm(algorithm)
    try:
        for query in (QUERIES[0], QUERIES[3], QUERIES[5]):
            _check_filters(kind, query, None, 30)
    finally:
        set_geodesic_algorithm('haversine')


def _check_filters(kind, query, dt, n):
    shapes = _make(kind, n, mix=True, seed=5)
    shapes[:3] = [x._copy_with(dt=dt, _properties={'id': i}) for i, x in enumerate(_placed(kind))]
    # (Small ones, so that some envelopes miss the query)
    if dt is not None:
        query = query._copy_with(dt=dt)
    listed = FeatureCollection(shapes)
    for name, rule in {
        'filter_by_intersection': ShapeColumns.time_intersects,
        'filter_contained_by': ShapeColumns.time_within,
        'filter_contains': ShapeColumns.time_contains,
    }.items():
        fc = _stored(shapes)
        kept = getattr(fc, name)(query)
        _same(kept, getattr(listed, name)(query).geoshapes)
        candidates = listed._columns.envelope_overlaps(shape_envelope(query))
        if dt is not None:
            candidates &= ~listed._columns.has_dt | rule(listed._columns, dt)
        assert _created(fc) <= candidates.sum() < len(shapes)
        assert isinstance(kept._shapes, LazyStored)
    fc = _stored(shapes)
    assert fc.intersects(query) == listed.intersects(query)


@KINDS
def test_time_filters_create_no_shape(kind):
    shapes = _make(kind, 200)
    fc, dt = _stored(shapes), TimeInterval(T0 + timedelta(hours=3), T0 + timedelta(hours=9))
    kept = fc.filter_by_dt(dt)
    assert _created(fc) == _created(kept) == 0 < len(kept)
    _same(kept, FeatureCollection(shapes).filter_by_dt(dt).geoshapes)


@KINDS
@LAYOUT_OR_MIX
def test_rows_stay_matched(kind, mix):
    shapes = _make(kind, 200, mix)
    fc = _stored(shapes)
    first = fc[10]
    assert fc[10] is first
    rng = np.random.default_rng(0)
    held, expected = fc._shapes, shapes
    for idx in (
        np.flatnonzero(rng.random(200) < .7), rng.permutation(100), np.array([5, 5, 5, *range(80)]),
        np.arange(3, 60, 4),
    ):
        held, expected = held.take(idx), [expected[i] for i in idx]
        assert held.geometry.stores is fc._shapes.geometry.stores
        for each in (held, held.compacted()):
            chain = FeatureCollection._from_lazy(each)
            assert chain.bounds == FeatureCollection(expected).bounds
            _same(chain, expected)
    assert fc._shapes[8:12][2] is first
    _same(fc, shapes)


@KINDS
def test_track(kind):
    shapes = _shapes(kind, 60, timed=True)
    shuffled = [shapes[i] for i in np.random.default_rng(2).permutation(60)]
    track, listed = _stored(shuffled, Track), Track(shuffled)
    _same(track, listed.geoshapes)
    assert track.bounds == listed.bounds
    window = slice(T0 + timedelta(hours=10), T0 + timedelta(hours=20))
    _same(track[window], listed[window].geoshapes)


@KINDS
@pytest.mark.parametrize('name', ['append', 'insert', 'pop', 'remove', 'set slice', 'delete', '+='])
def test_in_place_changes_leave_the_parent_and_siblings(kind, name):
    shapes, extra = _make(kind, 30, mix=True), GeoPoint(Coordinate(1, 2), properties={'id': -1})
    parent = _stored(shapes)
    subset, sibling = parent._subset(np.arange(5, 25)), parent._subset(np.arange(20))
    subset.bounds  # pylint: disable=pointless-statement
    listed = FeatureCollection(shapes[5:25])
    _change(subset, name, extra)
    _change(listed, name, extra)
    _same(subset, listed.geoshapes)
    assert subset.bounds == listed.bounds
    _same(parent, shapes)
    _same(sibling, shapes[:20])


# ------------------------------------------------------------------ the ways out

@KINDS
@LAYOUT_OR_MIX
def test_outputs_equal_the_list(kind, mix, tmp_path):
    for package in ('shapely', 'geopandas', 'polars', 'pandas', 'fastkml'):
        pytest.importorskip(package)
    shapes = _make(kind, 40, mix)
    stored = _outputs(_stored(shapes), tmp_path)
    listed = _outputs(FeatureCollection(shapes), tmp_path)
    for name, value in listed.items():
        assert stored[name] == value, name


@KINDS
def test_shapefile_and_m(kind, pyshp_round_trip):
    pytest.importorskip('shapefile')
    # (Curved shapes whose centres have Z cannot be written beside others, from a list either)
    shapes = _make(kind, 40, mix=kind is GeoBox)
    assert list(pyshp_round_trip(_stored(shapes))) == list(pyshp_round_trip(FeatureCollection(shapes)))
    shapes = _make(kind, 40, mix=True)
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    # What is drawn from a coordinate has no M
    assert fc._rows_with_m() == listed._rows_with_m() == []


@KINDS
@LAYOUT_OR_MIX
def test_shapely_and_ragged_arrays(geodesic_algorithm, kind, mix):
    pytest.importorskip('shapely')
    shapes = _make(kind, 80 if geodesic_algorithm != 'karney' else 40, mix)
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    assert _wkb(fc.to_shapely()) == _wkb(listed.to_shapely())
    for include_z in (None, True, False):
        _same_ragged(fc.to_ragged_array(include_z), listed.to_ragged_array(include_z))
    assert _created(fc) == 0
    out = fc.to_ragged_array()[1]
    with pytest.raises(ValueError, match='WRITEABLE'):
        out.flags.writeable = True


@pytest.mark.parametrize('layouts', [['xyz'], ['xyzm'], list(LAYOUTS)], ids=['xyz', 'xyzm', 'every layout'])
@pytest.mark.parametrize('every', [True, False], ids=['every radius 0', 'some radii 0'])
def test_exports_of_circles_of_radius_0(geodesic_algorithm, layouts, every):
    """Under Vincenty alone, a circle of radius 0 is drawn with its centre's Z"""
    shapely = pytest.importorskip('shapely')
    shapes = [
        GeoCircle(Coordinate(i, i / 2, **dict(zip(layouts[i % len(layouts)][2:], (i + .5, 7.)))),
                  0. if every or i % 3 == 0 else 100. * i, dt=T0, properties={'id': i})
        for i in range(24)
    ]
    for idx in (range(24), [3, 3, 0], [1, 2], [23, 2, 6, 4]):
        fc = _stored(shapes)._subset(np.array(idx))
        listed = FeatureCollection([shapes[i] for i in idx])
        made = fc.to_shapely()
        assert _wkb(made) == _wkb(listed.to_shapely())
        for include_z in (None, True, False):
            _same_ragged(fc.to_ragged_array(include_z), listed.to_ragged_array(include_z))
        assert _created(fc) == 0
        assert _wkb(made) == _wkb([x.to_shapely() for x in fc])
        assert shapely.has_z(made).tolist() == [
            geodesic_algorithm == 'vincenty' and x.radius == 0 and x.center.z is not None for x in listed
        ]
    pytest.importorskip('geopandas')
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    mine, theirs = fc.to_geopandas(), listed.to_geopandas()
    assert _wkb(mine.geometry) == _wkb(theirs.geometry)
    assert mine.drop(columns='geometry').equals(theirs.drop(columns='geometry'))


@pytest.mark.parametrize('layouts', [['xyz'], list(LAYOUTS)], ids=['xyz', 'every layout'])
def test_exports_of_rings_with_a_radius_of_0(geodesic_algorithm, layouts):
    """Under Vincenty alone, that ring of the polygon is drawn with its centre's Z"""
    pytest.importorskip('shapely')
    pytest.importorskip('geopandas')
    shapes = [
        GeoRing(Coordinate(i, i / 2, **dict(zip(layouts[i % len(layouts)][2:], (i + .5, 7.)))),
                0. if i % 3 == 0 else 50., 0. if i % 4 == 0 else 100. * i, properties={'id': i})
        for i in range(24)
    ]
    for idx in (range(24), [3, 3, 0], [1, 2], [23, 2, 6, 4]):
        fc = _stored(shapes)._subset(np.array(idx))
        listed = FeatureCollection([shapes[i] for i in idx])
        assert _wkb(fc.to_shapely()) == _wkb(listed.to_shapely())
        for include_z in (None, True, False):
            _same_ragged(fc.to_ragged_array(include_z), listed.to_ragged_array(include_z))
        assert _created(fc) == 0
        assert _wkb(fc.to_geopandas().geometry) == _wkb(listed.to_geopandas().geometry)


@KINDS
def test_crs(kind):
    pytest.importorskip('pyproj')
    pytest.importorskip('shapely')
    shapes = [x for x in _make(kind, 200) if max(map(abs, x.bounds[1::2])) < 80]
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    assert _wkb(fc.to_shapely('EPSG:3857')) == _wkb(listed.to_shapely('EPSG:3857'))
    _same_ragged(fc.to_ragged_array(crs='EPSG:3857'), listed.to_ragged_array(crs='EPSG:3857'))


def test_without_shapely():
    script = '''
import sys
sys.modules['shapely'] = None
import pickle
from geostructures import Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoEllipse, GeoRing
from geostructures._stored_shapes import LazyStored
for shapes, size in (
    ([GeoBox(Coordinate(i, 2), Coordinate(i + 1, 1)) for i in range(5)], 5),
    ([GeoCircle(Coordinate(i, 2), 1000) for i in range(5)], 37),
    ([GeoEllipse(Coordinate(i, 2), 1000, 500, 30) for i in range(5)], 73),
    ([GeoRing(Coordinate(i, 2), 500, 1000, 0, 90) for i in range(5)], 23),
):
    fc = FeatureCollection._from_lazy(LazyStored.from_shapes(shapes))
    assert len(fc.filter_by_intersection(GeoBox(Coordinate(1.9, 3), Coordinate(2.1, 0)))) > 0
    for each in (fc, fc.copy(), pickle.loads(pickle.dumps(fc)).copy()):
        kind, coords, offsets = each.to_ragged_array()
        assert kind == 3 and kind.name == 'POLYGON'
        assert offsets[0].tolist() == list(range(0, 5 * size + 1, size)) and len(coords) == 5 * size
        assert offsets[1].tolist() == [0, 1, 2, 3, 4, 5]
'''
    subprocess.run([sys.executable, '-c', script], check=True)


@KINDS
@pytest.mark.parametrize('share', [.01, .5])
@LAYOUT_OR_MIX
def test_a_subset_ships_its_own_rows(kind, share, mix):
    shapes = _make(kind, 400, mix)
    rows = np.sort(np.random.default_rng(1).permutation(400)[:int(400 * share)])
    subset, alone = _stored(shapes)._subset(rows), _stored([shapes[i] for i in rows])
    shipped = subset._shapes.compacted().geometry
    assert len(pickle.dumps(shipped)) == len(pickle.dumps(alone._shapes.geometry))
    # (The times' time zones take up to a few hundred bytes more)
    assert abs(len(pickle.dumps(subset)) - len(pickle.dumps(alone))) < 300
    for new in (pickle.loads(pickle.dumps(subset)), copy.deepcopy(subset), subset.copy(), subset.copy().copy()):
        assert sum(len(x) for x in new._shapes.geometry.stores) == len(rows)
        assert new.bounds == alone.bounds
        _same(new, alone.geoshapes)

    pytest.importorskip('shapely')
    listed = FeatureCollection([shapes[i] for i in rows])
    out = subset.to_ragged_array()
    assert len(out[2][1]) == len(rows) + 1
    _same_ragged(out, listed.to_ragged_array())
    assert _wkb(subset.to_shapely()) == _wkb(listed.to_shapely())


@KINDS
def test_empty_subset(kind):
    pytest.importorskip('shapely')
    fc = _stored(_make(kind, 10))._subset(np.zeros(10, dtype=bool))
    assert len(fc) == len(fc.copy()) == len(fc.to_shapely()) == 0
    with pytest.raises(ValueError):
        fc.bounds  # pylint: disable=pointless-statement


# ------------------------------------------ shapes changed in place (deprecated)

FAR = Coordinate(101, 46)


@pytest.mark.parametrize('kind, name, value', [
    (GeoBox, 'nw_bound', Coordinate(-100, 46)),
    (GeoBox, 'se_bound', Coordinate(101, -46)),
    (GeoBox, 'holes', (GeoPolygon([Coordinate(1, 1), Coordinate(2, 1), Coordinate(2, 2), Coordinate(1, 1)]),)),
    (GeoCircle, 'center', FAR),
    (GeoCircle, 'radius', 2e6),
    (GeoCircle, 'holes', (GeoCircle(Coordinate(3, 1.5), 10),)),
    (GeoEllipse, 'center', FAR),
    (GeoEllipse, 'semi_major', 2e6),
    (GeoEllipse, 'semi_minor', 1e4),
    (GeoEllipse, 'rotation', 90.),
    (GeoEllipse, 'holes', (GeoCircle(Coordinate(3, 1.5), 10),)),
    (GeoRing, 'center', FAR),
    (GeoRing, 'inner_radius', 0.),
    (GeoRing, 'outer_radius', 2e6),
    (GeoRing, 'angle_min', 90.),
    (GeoRing, 'angle_max', 90.),
    (GeoRing, 'holes', (GeoCircle(Coordinate(3, 1.8), 10),)),
])
@pytest.mark.parametrize('created_first', [False, True])
def test_answers_follow_a_shape_changed_in_place(kind, name, value, created_first):
    def near():
        if kind is GeoBox:
            return [GeoBox(Coordinate(i, 2), Coordinate(i + 1, 1), properties={'id': i}) for i in range(10)]
        sizes = {GeoCircle: (5e4,), GeoEllipse: (5e4, 3e4, 10.), GeoRing: (2e4, 5e4)}[kind]
        return [kind(Coordinate(i, 1.5), *sizes, properties={'id': i}) for i in range(10)]

    fc, listed = _stored(near()), FeatureCollection(near())
    if created_first:
        list(fc)  # pylint: disable=expression-not-assigned
    fc._shapes.geometry.envelopes()
    for each in (fc, listed):
        setattr(each[3], name, value)
    assert fc._shapes.changed() == [3]
    subset, listed_subset = fc._subset(np.arange(2, 9)), FeatureCollection(listed.geoshapes[2:9])
    queries = (GeoBox(Coordinate(99, 47), Coordinate(102, 44)), GeoBox(Coordinate(2.9, 1.6), Coordinate(3.2, 1.2)))
    for mine, theirs in (
        (subset, listed_subset), (fc.copy(), listed), (pickle.loads(pickle.dumps(fc)), listed), (fc, listed),
    ):
        assert mine.bounds == theirs.bounds
        np.testing.assert_array_equal(mine._columns.envelopes, theirs._columns.envelopes)
        for query in queries:
            for filtered in ('filter_by_intersection', 'filter_contained_by', 'filter_contains'):
                _same(getattr(mine, filtered)(query), getattr(theirs, filtered)(query).geoshapes)
    pytest.importorskip('shapely')
    _same_ragged(fc.to_ragged_array(), listed.to_ragged_array())
    assert _wkb(fc.to_shapely()) == _wkb(listed.to_shapely())


@KINDS
def test_only_shapes_given_other_values_count_as_changed(kind):
    fc = _stored(_make(kind, 10))
    back = pickle.loads(pickle.dumps(_created_all(fc)))
    fc[1].dt = TimeInterval(T0, T0)
    fc[2].set_property('seen', True)
    # Anywhere at all
    GeoLineString([NW, SE]).dt = None
    for each in (fc, back):
        assert each._shapes.changed() == []


def _created_all(fc):
    list(fc)  # pylint: disable=expression-not-assigned
    return fc

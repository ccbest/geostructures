"""
Collections holding the shapes no single array holds (step 4, phase 4.5b):
polygons, boxes and curved shapes with holes of any type, multipolygons with
any parts, and shapes held as themselves, against the same shapes in a list.
"""
# pylint: disable=protected-access
import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest

from geostructures import (
    Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPoint, GeoPolygon,
    GeoRing, MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon, Track
)
from geostructures._columnar import ShapeColumns, shape_envelope
from geostructures._const import EARTH_RADIUS_METERS
from geostructures._multi_stores import MixedMultiPolygonStore, MultiPolygonStore
from geostructures._object_store import ObjectStore
from geostructures._parameter_stores import _outlines_by_array
from geostructures._stored_shapes import LazyStored
from geostructures.geodesic import set_geodesic_algorithm
from geostructures.time import TimeInterval
from tests.test_line_store import LAYOUTS
from tests.test_ragged_io import _wkb
from tests.test_stored_mixed import RULES, WINDOW, _exact, _mix, _same_ragged, _whole
from tests.test_stored_shapes import QUERIES, T0, _change, _created, _object, _same, _stored, _times

POLYGON_LIKE = [GeoPolygon, GeoBox, GeoCircle, GeoEllipse, GeoRing]
NAN = float('nan')
PACKAGES = ('shapely', 'geopandas', 'polars', 'pandas', 'fastkml', 'pyproj')


class MyPoint(GeoPoint):
    """A user's own point"""


class MyCircle(GeoCircle):
    """A user's own circle"""


class MyPolygon(GeoPolygon):
    """A user's own polygon"""


def _area(kind, lon, lat, size, layout='xy', holes=None, number=1):
    """A shape of the kind, about size degrees across, around a position"""
    values = {'z': 5. * number, 'm': 7. * number}

    def at(x, y):
        return Coordinate(lon + x * size, lat + y * size, **{k: v for k, v in values.items() if k in layout})

    if kind is GeoPolygon:
        return GeoPolygon([at(-.5, -.5), at(.5, -.5), at(.6, .5), at(-.5, .4), at(-.5, -.5)], holes=holes)
    if kind is GeoBox:
        return GeoBox(at(-.5, .5), at(.5, -.5), holes=holes)
    meters = size * 5e4
    sizes = {
        GeoCircle: (meters,), GeoEllipse: (meters, meters / 2, 30 * number),
        GeoRing: (meters / 3, meters) if number % 2 else (meters / 3, meters, 20, 200),
    }[kind]
    return kind(at(0, 0), *sizes, holes=holes)


def _holes(rng, lon, lat, size, count, kinds=tuple(POLYGON_LIKE), layouts=tuple(LAYOUTS)):
    """count holes of any type and layout inside a shape of that size"""
    return [
        _area(
            kinds[rng.integers(len(kinds))], lon + (k - 1) * size / 5, lat, size / 8,
            layouts[rng.integers(len(layouts))], number=k + 1,
        )
        for k in range(count)
    ]


def _places(rng, n):
    """n positions, half within a few degrees of 0, 0, some beside the antimeridian and near a pole"""
    lons, lats = rng.uniform(-170, 170, n), rng.uniform(-80, 80, n)
    lons[::2], lats[::2] = lons[::2] / 40, lats[::2] / 40
    lons[1::16], lats[3::16] = 179.2, 88.5
    return zip(lons.tolist(), lats.tolist())


def _numbered(shapes, times=None):
    """The shapes, each with a number and time of its own"""
    out = [copy.copy(x) for x in shapes]
    # (_copy_with makes a geostructures shape of a subclass)
    for i, (x, dt) in enumerate(zip(out, times or _times(len(shapes)))):
        x.__dict__.update(dt=dt, _properties={'id': i, 'name': f'shape {i}'})
    return out


def _holed(n, layouts=tuple(LAYOUTS), seed=0, counts=(0, 1, 2, 3)):
    """n polygon-like shapes of every type and layout, with these many holes in turn, of every type and layout"""
    rng, out = np.random.default_rng(seed), []
    for i, (lon, lat) in enumerate(_places(rng, n)):
        kind, count = POLYGON_LIKE[i % 5], counts[i // 5 % len(counts)]
        size = min(1.5, 179.9 - lon)
        out.append(_area(
            kind, lon, lat, size, layouts[rng.integers(len(layouts))],
            _holes(rng, lon, lat, size, count, layouts=layouts) or None, i,
        ))
    return _numbered(out)


def _multis(n, layouts=tuple(LAYOUTS), seed=1):
    """n multipolygons of one to three parts of every type and layout, some with holes"""
    rng, out = np.random.default_rng(seed), []
    for i, (lon, lat) in enumerate(_places(rng, n)):
        out.append(MultiGeoPolygon([
            _area(
                POLYGON_LIKE[rng.integers(5)], lon, lat - 3 * k, .7, layouts[rng.integers(len(layouts))],
                _holes(rng, lon, lat - 3 * k, .7, int(rng.integers(3)), layouts=layouts) or None, k,
            )
            for k in range(i % 3 + 1)
        ]))
    return _numbered(out)


SQUARE = [Coordinate(0, 0), Coordinate(9, 0), Coordinate(9, 9), Coordinate(0, 9), Coordinate(0, 0)]


def _objects():
    """Shapes that only an object store holds"""
    return _numbered([
        MyPoint(Coordinate(1, 1)), MyCircle(Coordinate(2, 2), 5_000), MyPolygon(SQUARE),
        GeoPoint(Coordinate(3, 3, NAN)), GeoPoint(Coordinate(3, 3, 1, NAN)),
        GeoLineString([Coordinate(0, 0, NAN), Coordinate(5, 5, 1)]),
        GeoLineString([Coordinate(0, 0, 1), Coordinate(5, 5)]),
        GeoPolygon([Coordinate(x.longitude, x.latitude, NAN if x.longitude else 2.) for x in SQUARE]),
        GeoPolygon(SQUARE, holes=[MyCircle(Coordinate(4, 4), 5_000)]),
        GeoBox(Coordinate(0, 9), Coordinate(9, 0), holes=[GeoCircle(Coordinate(4, 4), 5_000, dt=T0)]),
        MultiGeoPoint([MyPoint(Coordinate(1, 1)), GeoPoint(Coordinate(2, 2))]),
        MultiGeoLineString([
            GeoLineString([Coordinate(0, 0, 1), Coordinate(1, 1, 1)]), GeoLineString([Coordinate(5, 5), Coordinate(6, 6)]),
        ]),
        MultiGeoPolygon([GeoPolygon(SQUARE), MyPolygon(SQUARE)]),
    ])


def _every(n, seed=0):
    """Every kind of shape: n that single arrays hold, some with holes, some multipolygons, and objects; shuffled"""
    shapes = [*_mix(n, seed=seed), *_holed(n // 2, seed=seed), *_multis(n // 4, seed=seed), *_objects()]
    return _numbered([shapes[i] for i in np.random.default_rng(seed).permutation(len(shapes))])


def _answers(fc, tmp_path):
    """Every output as text (the NaN of an object equals nothing), or the error it raises"""
    from geostructures.serializers import serialize_kml

    def kml():
        serialize_kml(fc, tmp_path / 'out.kml')
        return (tmp_path / 'out.kml').read_text()

    def text(call):
        try:
            return str(call())
        except Exception as exc:  # pylint: disable=broad-except
            return type(exc).__name__, str(exc)

    return {name: text(call) for name, call in {
        'geojson': fc.to_geojson, 'shapely': lambda: _wkb(fc.to_shapely()),
        'geopandas': lambda: fc.to_geopandas().astype(str).to_dict('records'),
        'polars': lambda: fc.to_polars(geometry_as='wkt').to_dicts(),
        'pandas': lambda: fc.to_pandas().astype(str).to_dict('records'),
        'html': fc._repr_html_, 'centroid': lambda: fc.centroid, 'hull': lambda: fc.convex_hull,
        'kml': kml, 'wkt': lambda: [x.to_wkt() for x in fc], 'ragged': fc.to_ragged_array,
        'web mercator': lambda: _wkb(fc.to_shapely('EPSG:3857')),
    }.items()}


def _held_as_objects(fc):
    return fc._shapes.geometry.objects()


def _listed(shapes):
    """
    The same shapes for a list: each made again, but for objects, so that
    nothing either collection works out of a shape is there for the other.
    (One with a NaN equals only itself)
    """
    kept = _held_as_objects(_stored(shapes))
    return FeatureCollection([
        x if keep else x._copy_with(dt=x.dt, _properties=dict(x._properties)) for x, keep in zip(shapes, kept)
    ])


# ------------------------------------------------------------------- what is held

@pytest.mark.parametrize('kind', POLYGON_LIKE)
@pytest.mark.parametrize('layout', LAYOUTS)
def test_holes_of_each_type(kind, layout):
    """None, one, several, and one of each type and layout"""
    small = {hole: _area(hole, 4, 4, .1, 'xym') for hole in POLYGON_LIKE}
    choices = [
        None, [], *([x] for x in small.values()), list(small.values()), list(small.values())[::-1],
        [_area(GeoPolygon, 4, 4, .1, other) for other in LAYOUTS], [_area(GeoBox, 4, 4, .1, other) for other in LAYOUTS],
    ]
    shapes = [_area(kind, 4, 4, 1, layout, holes) for holes in choices]
    fc = _stored(shapes)
    assert not _held_as_objects(fc).any() and len(fc._shapes.geometry.stores) == 1
    _exact(fc, shapes)
    for mine, theirs in zip(_stored(shapes), shapes):
        assert hash(mine) == hash(theirs) and repr(mine) == repr(theirs)
        assert type(mine.holes) is type(theirs.holes) and mine.holes == theirs.holes
    if kind is not GeoPolygon:
        # Pickled before anything is read of either (a polygon's vertices are read to pickle it)
        plain = [_area(kind, 4, 4, 1, layout, holes) for holes in (None, [small[GeoCircle], small[GeoBox]])]
        for mine, theirs in zip(_stored(plain), plain):
            assert pickle.dumps(mine) == pickle.dumps(theirs)
    for mine, theirs in zip(fc, shapes):
        assert _whole(pickle.loads(pickle.dumps(mine))) == _whole(theirs)


def test_a_store_without_holes_has_no_table():
    for shapes in (_holed(40, counts=(0,)), [
        GeoPolygon(SQUARE, holes=[_area(GeoPolygon, 4, 4, 1)]), GeoPolygon(SQUARE, holes=[]), GeoPolygon(SQUARE),
    ]):
        stores = _stored(shapes)._shapes.geometry.stores
        assert stores and all(x.holes is None for x in stores)
    # Nor what is taken from one, once no row with a hole is left
    shapes = _holed(80, ['xy'])
    rows = [i for i, x in enumerate(shapes) if not x.holes]
    fc = _stored(shapes)
    assert all(x.holes is not None for x in fc._shapes.geometry.stores)
    for each in (fc._subset(rows).copy(), pickle.loads(pickle.dumps(fc._subset(rows)))):
        assert all(x.holes is None for x in each._shapes.geometry.stores)
        _exact(each, [shapes[i] for i in rows])
    # A row without holes has an empty range
    for store in fc._shapes.geometry.stores:
        counts = np.diff(store.holes.offsets)
        assert (counts == 0).any() and counts.sum() == len(store.holes.shapes)


def test_a_polygons_own_holes_stay_rings():
    ring, circle = _area(GeoPolygon, 3, 3, 1), GeoCircle(Coordinate(6, 6), 500)
    fc = _stored([GeoPolygon(SQUARE, holes=[ring, circle]), GeoPolygon(SQUARE, holes=[circle, ring])])
    store, = fc._shapes.geometry.stores
    # In the second, the ring would come before the circle were it one
    assert np.diff(store.offsets).tolist() == [2, 1] and np.diff(store.holes.offsets).tolist() == [1, 2]
    assert [[type(x) for x in shape.holes] for shape in fc] == [[GeoPolygon, GeoCircle], [GeoCircle, GeoPolygon]]


def test_multipolygons_of_any_parts():
    shapes = _multis(120)
    fc = _stored(shapes)
    types = {type(x) for x in fc._shapes.geometry.stores}
    assert types == {MixedMultiPolygonStore, MultiPolygonStore}
    _exact(fc, shapes)
    assert fc._shapes.geometry.has_m().tolist() == [x.has_m for x in shapes]
    for mine, theirs in zip(_stored(shapes), shapes):
        assert hash(mine) == hash(theirs) and repr(mine) == repr(theirs)


def test_objects_are_given_back_themselves():
    shapes = [*_mix(30), *_objects()]
    fc, rng = _stored(shapes), np.random.default_rng(0)
    objects = _held_as_objects(fc)
    assert objects.tolist() == [False] * 30 + [True] * len(_objects())
    assert fc._shapes.created().tolist() == objects.tolist()
    assert fc._shapes.type_names() == [type(x).__name__ for x in shapes]
    assert sum(isinstance(x, ObjectStore) for x in fc._shapes.geometry.stores) == 1
    idx = rng.permutation(len(shapes))
    for each, rows in ((fc, range(len(shapes))), (fc._subset(idx), idx), (fc._subset(idx).copy(), idx)):
        for i, shape in zip(rows, each):
            assert (shape is shapes[i]) == objects[i]
    # Alone, too
    alone = _stored(_objects())
    assert [type(x) for x in alone._shapes.geometry.stores] == [ObjectStore]
    assert alone._shapes.type_names() == [type(x).__name__ for x in _objects()]
    assert alone.bounds == FeatureCollection(_objects()).bounds


def test_a_hole_given_holes_in_place():
    """Which the constructors refuse"""
    shape = GeoPolygon(SQUARE, holes=[_area(GeoPolygon, 4, 4, 1)])
    shape.holes[0].holes = (GeoCircle(Coordinate(4, 4), 5_000),)
    assert _object(shape) is shape


def test_an_object_keeps_the_properties_it_is_given_later():
    shapes = [MyPoint(Coordinate(1, 1), properties={'a': 1}), GeoPoint(Coordinate(2, 2), properties={'a': 2})]
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    shapes[0]._properties['a'] = 9
    assert [fc._shapes[i].properties for i in (0, 1)] == [{'a': 9}, {'a': 2}]
    pytest.importorskip('polars')
    assert _stored(shapes)._repr_html_() == listed._repr_html_()
    assert fc.to_polars(geometry_as='wkt').equals(listed.to_polars(geometry_as='wkt'))


# --------------------------------------------------------- bounds and envelopes

@pytest.mark.parametrize('make', [_holed, _multis, _every])
def test_bounds_and_envelopes(geodesic_algorithm, make):
    shapes = make(200 if geodesic_algorithm == 'haversine' else 60)
    n, listed = len(shapes), _listed(shapes)
    fc = _stored(shapes)
    assert fc.bounds == listed.bounds and all(type(x) is float for x in fc.bounds)
    np.testing.assert_array_equal(fc._shapes.geometry.bounds(), [x.bounds for x in listed])
    np.testing.assert_array_equal(fc._columns.envelopes, [shape_envelope(x) for x in listed])
    for idx in ([5, 5, n - 1, 0], list(range(n - 1, 0, -2))):
        part = [listed[i] for i in idx]
        for each in (_stored(shapes)._subset(np.array(idx)), _stored(shapes)._subset(np.array(idx)).copy()):
            assert each.bounds == FeatureCollection(part).bounds
            np.testing.assert_array_equal(each._shapes.geometry.bounds(), [x.bounds for x in part])
            np.testing.assert_array_equal(each._columns.envelopes, [shape_envelope(x) for x in part])
            assert _created(each) == _held_as_objects(each).sum()
    assert _created(fc) == _held_as_objects(fc).sum()


def test_an_envelope_takes_in_holes_outside():
    """A hole may reach beyond its shape, and shape_envelope takes it in"""
    for kind in POLYGON_LIKE:
        shapes = [
            _area(kind, 0, 0, 1), _area(kind, 5, 5, 1, holes=[GeoCircle(Coordinate(5.5, 5), 90_000)]),
            _area(kind, 9, 9, 1, holes=[GeoBox(Coordinate(9, 20), Coordinate(30, 9)), GeoBox(Coordinate(1, 9), Coordinate(9, 5))]),
        ]
        expected = [shape_envelope(x) for x in shapes]
        assert expected[2][0] < 2 and expected[2][3] > 19
        fc = _stored(shapes)
        # A few of many are worked out alone
        many = _stored([shapes[0]] * 200 + shapes)._subset([202, 200, 201])
        np.testing.assert_array_equal(fc._columns.envelopes, expected)
        np.testing.assert_array_equal(many._columns.envelopes, [expected[i] for i in (2, 0, 1)])
        assert fc.bounds == FeatureCollection(shapes).bounds


@pytest.mark.parametrize('make', [
    lambda: [MultiGeoPolygon([GeoCircle(Coordinate(10, 50), 5e5)])],
    lambda: [MyCircle(Coordinate(10, 50), 5e5)],
], ids=['a part', 'an object'])
def test_bounds_follow_the_algorithm(make):
    fc, expected = _stored([GeoPoint(Coordinate(0, 50)), *make()]), []
    try:
        for algorithm in ('haversine', 'vincenty', 'haversine'):
            set_geodesic_algorithm(algorithm)
            expected.append(FeatureCollection([GeoPoint(Coordinate(0, 50)), *make()]).bounds)
            if type(make()[0]) is MultiGeoPolygon:
                # (An object keeps its own bounds, in a list too)
                assert fc.bounds == expected[-1]
            assert fc._shapes.geometry.bounds_follow_algorithm
    finally:
        set_geodesic_algorithm('haversine')
    assert expected[0] != expected[1]


def test_point_columns():
    shapes = _every(80)
    is_point, lons, lats = _stored(shapes)._shapes.point_columns()
    listed = ShapeColumns(shapes)
    np.testing.assert_array_equal(is_point, listed.is_point)
    np.testing.assert_array_equal(lons, listed.point_lons)
    np.testing.assert_array_equal(lats, listed.point_lats)


# --------------------------------------------------------------------- filters

@pytest.mark.parametrize('query', QUERIES, ids=lambda x: type(x).__name__)
@pytest.mark.parametrize('dt', [None, WINDOW])
def test_filters(query, dt):
    shapes = _every(120, seed=5)
    listed = _listed(shapes)
    query = query if dt is None else query._copy_with(dt=dt)
    columns = listed._columns
    for name, rule in RULES.items():
        fc = _stored(shapes)
        kept = getattr(fc, name)(query)
        # Only what needs the exact test is created, beside the objects
        needed = columns.envelope_overlaps(shape_envelope(query))
        if dt is not None:
            needed &= ~columns.has_dt | rule(columns, dt)
        assert _created(fc) <= (needed | _held_as_objects(fc)).sum() < len(shapes)
        _exact(kept, getattr(listed, name)(query).geoshapes)
    assert _stored(shapes).intersects(query) == listed.intersects(query)


def test_time_filter_and_track():
    shapes = _every(80)
    fc = _stored(shapes)
    kept = fc.filter_by_dt(WINDOW)
    assert _created(fc) == _held_as_objects(fc).sum()
    _exact(kept, FeatureCollection(shapes).filter_by_dt(WINDOW).geoshapes)
    timed = _numbered(shapes, [TimeInterval(T0, T0)] * len(shapes))
    _exact(_stored(timed, Track), Track(timed).geoshapes)


# ------------------------------------------------------------------------ rows

def test_rows_stay_matched():
    shapes = _every(160)
    fc, n, rng = _stored(shapes), len(shapes), np.random.default_rng(0)
    held, expected = fc._shapes, shapes
    for idx in (np.flatnonzero(rng.random(n) < .7), rng.permutation(150), np.array([5, 5, 5, *range(120)]), np.arange(3, 120, 2)):
        held, expected = held.take(idx), [expected[i] for i in idx]
        for each, rows in (
            (held, expected), (held.compacted(), expected), (held.compacted()[::-3], expected[::-3]),
        ):
            chain = FeatureCollection._from_lazy(each)
            assert chain.bounds == FeatureCollection(rows).bounds
            np.testing.assert_array_equal(chain._columns.envelopes, [shape_envelope(x) for x in rows])
            _exact(chain, rows)
    _exact(fc, shapes)


@pytest.mark.parametrize('share', [.01, .5])
def test_a_subset_ships_its_own_rows(share, tmp_path):
    shapes = _every(800)
    rows = np.flatnonzero(np.random.default_rng(1).random(len(shapes)) < share)
    subset, alone = _stored(shapes)._subset(rows), _stored([shapes[i] for i in rows])
    # Its own holes, parts and objects alone. (The stores are in the order of the parent's)
    assert abs(len(pickle.dumps(subset)) - len(pickle.dumps(alone))) < .03 * len(pickle.dumps(alone)) + 500

    def sizes(geometry):
        out = {}
        for x in geometry.stores:
            table = getattr(x, 'parts', getattr(x, 'holes', None))
            out[getattr(x, 'shape_type', None), x.layout, type(x)] = len(x), table and sizes(table.shapes)
        return out

    for new in (pickle.loads(pickle.dumps(subset)), copy.deepcopy(subset), subset.copy(), subset.copy().copy()):
        assert sizes(new._shapes.geometry) == sizes(alone._shapes.geometry)
        assert new.bounds == alone.bounds and len(new) == len(alone)
        # (A NaN pickled equals nothing)
        whole = [i for i, x in enumerate(alone) if 'nan' not in str(_whole(x))]
        assert [_whole(new[i]) for i in whole] == [_whole(alone[i]) for i in whole]
        assert [str(_whole(x)) for x in new] == [str(_whole(x)) for x in alone]
        assert [x.properties for x in new] == [x.properties for x in alone]

    for package in PACKAGES:
        pytest.importorskip(package)
    assert _answers(subset, tmp_path) == _answers(_listed([shapes[i] for i in rows]), tmp_path)


def test_concat():
    """Stores and tables joined: rows of one type and layout in one store, the holes with them"""
    first, second = _every(60), [*_every(40, seed=3), *_holed(10, seed=4)]
    plain, points = _holed(20, counts=(0,)), _mix(5, [GeoPoint], ['xy'])
    for a, b in ((first, second), (plain, second), (second, plain), (plain, plain), (points, points), ([], second)):
        # (An empty collection has one store, of no lines)
        joined = LazyStored(_geometry(a).concat(_geometry(b)))
        keys = [(type(x), x.layout) for x in joined.geometry.stores]
        assert len(keys) == len(set(keys))
        assert [_whole_text(x) for x in joined] == [_whole_text(x) for x in (*a, *b)]
        np.testing.assert_array_equal(joined.geometry.envelopes(), [shape_envelope(x, pad=False) for x in (*a, *b)])
    # Of a subset, only its rows
    part = _geometry(first).take(np.arange(0, 60, 7)).concat(_geometry(second).take(np.array([3, 1])))
    assert sum(len(x) for x in part.stores) == len(part) == 11
    # With no holes on either side there is still no table
    held = _geometry(plain).concat(_geometry(plain))
    assert all(x.holes is None for x in held.stores)


def _geometry(shapes):
    held = LazyStored.from_shapes(shapes)
    if isinstance(held, LazyStored):
        return held.geometry
    # Points alone
    return LazyStored.from_shapes([*shapes, GeoLineString(SQUARE)]).geometry.take(np.arange(len(shapes)))


def _whole_text(shape):
    return str(_whole(shape))


# ---------------------------------------------- in place, adding, and changed shapes

@pytest.mark.parametrize('name', [
    'append', 'extend', 'insert', 'pop', 'remove', 'clear', 'set', 'set slice', 'delete', '+=',
])
def test_in_place_changes_leave_the_parent_and_siblings(name):
    shapes, extra = _every(40), GeoPoint(Coordinate(1, 2), properties={'id': -1})
    parent = _stored(shapes)
    subset, sibling = parent._subset(np.arange(5, 45)), parent._subset(np.arange(40))
    listed = FeatureCollection(shapes[5:45])
    _change(subset, name, extra)
    _change(listed, name, extra)
    _exact(subset, listed.geoshapes)
    if len(listed):
        assert subset.bounds == listed.bounds
    _exact(parent, shapes)
    _exact(sibling, shapes[:40])


def test_add_and_look_up():
    shapes, extra = _every(40), _every(20, seed=8)
    fc, listed = _stored(shapes), FeatureCollection(shapes)
    fc.bounds, fc._columns.envelopes  # pylint: disable=pointless-statement,expression-not-assigned
    for other in (_stored(extra), FeatureCollection(extra), extra[0]):
        total = fc + other
        _exact(total, (listed + other).geoshapes)
        assert total.bounds == (listed + other).bounds
    for shape in shapes:
        assert shape in fc and fc.index(shape) == listed.index(shape)


def test_answers_follow_shapes_changed_in_place():
    def near():
        def hole():
            return GeoCircle(Coordinate(1, 1), 100)

        return _numbered([
            GeoBox(Coordinate(0, 2), Coordinate(2, 0), holes=[hole()]), GeoPolygon(SQUARE, holes=[hole()]),
            GeoPolygon(SQUARE, holes=[hole()]), GeoCircle(Coordinate(1, 1), 9_000, holes=[hole()]),
            MultiGeoPolygon([hole(), GeoPolygon(SQUARE)]), MyCircle(Coordinate(1, 1), 50),
            GeoPolygon(SQUARE, holes=[_area(GeoPolygon, 4, 4, 1), hole()]),
            GeoEllipse(Coordinate(1, 1), 9, 5, 0, holes=[hole()]),
        ])

    far = GeoCircle(Coordinate(60, 60), 5e5)
    fc, listed = _stored(near()), FeatureCollection(near())
    assert len(list(fc)) == 8 and fc._shapes.changed() == []
    for each in (fc, listed):
        # A hole swapped, and one moved where it is; a part moved, and an object
        each[0].holes = (far,)
        each[1].holes[0].center = far.center
        each[2].holes = ()
        each[4].geoshapes[0].center = far.center
        each[5].center = Coordinate(50, 50)
    # (An object is what its store holds)
    assert fc._shapes.changed() == [0, 1, 2, 4]
    for mine in (fc, fc.copy(), pickle.loads(pickle.dumps(fc)), fc._subset(np.arange(8))):
        assert mine.bounds == listed.bounds
        np.testing.assert_array_equal(mine._columns.envelopes, [shape_envelope(x) for x in listed])
        _same(mine.filter_by_intersection(GeoBox(Coordinate(40, 70), Coordinate(70, 40))),
              listed.filter_by_intersection(GeoBox(Coordinate(40, 70), Coordinate(70, 40))).geoshapes)
    pytest.importorskip('shapely')
    assert _wkb(fc.to_shapely()) == _wkb(listed.to_shapely())
    _same_ragged(fc.to_ragged_array(), listed.to_ragged_array())


# -------------------------------------------------------------------- ways out

@pytest.mark.parametrize('make', [
    lambda: _holed(60), lambda: _holed(60, ['xy']), lambda: _holed(60, ['xyz']), lambda: _multis(60),
    lambda: _multis(60, ['xy']), lambda: _every(60), lambda: [*_holed(20, ['xy']), *_objects()[:3]],
    *(lambda i=i: _objects()[i:i + 1] for i in range(len(_objects()))),
], ids=[
    'holed', 'holed, xy', 'holed, xyz', 'multipolygons', 'multipolygons, xy', 'every', 'holed and subclasses',
    *(f'object {i}' for i in range(len(_objects()))),
])
def test_outputs_equal_the_list(make, tmp_path):
    for package in PACKAGES:
        pytest.importorskip(package)
    shapes = make()
    fc = _stored(shapes)
    expected = _answers(_listed(shapes), tmp_path)
    for name, value in _answers(fc, tmp_path).items():
        assert value == expected[name], name
    if {x.has_z for x in shapes} == {False}:
        # Every one of these can be given in every way, but not all in one ragged array
        assert not [name for name, value in expected.items() if isinstance(value, tuple) and name != 'ragged']
    assert fc._rows_with_m() == [i for i, x in enumerate(shapes) if x.has_m]


def test_shapefile(pyshp_round_trip):
    pytest.importorskip('shapefile')
    shapes = [*_holed(40, ['xy']), *_multis(20, ['xy']), MyCircle(Coordinate(1, 1), 50, properties={'id': 1})]
    assert list(pyshp_round_trip(_stored(shapes))) == list(pyshp_round_trip(FeatureCollection(shapes)))


@pytest.mark.parametrize('layouts', [['xy'], ['xym'], ['xyz'], list(LAYOUTS)], ids=['xy', 'xym', 'xyz', 'every layout'])
@pytest.mark.parametrize('make, geometry_type', [
    (_holed, 3), (_multis, 6), (lambda n, layouts: [*_holed(n, layouts), *_multis(n, layouts)], 6),
], ids=['polygons', 'multipolygons', 'both'])
def test_to_shapely_and_ragged(geodesic_algorithm, make, geometry_type, layouts):
    pytest.importorskip('shapely')
    shapes = make(80, layouts)
    fc = _stored([*shapes, *_mix(10)])._subset(np.arange(len(shapes)))
    listed = _listed(shapes)
    assert _wkb(fc.to_shapely()) == _wkb([x.to_shapely() for x in listed])
    listed = _listed(shapes)
    for kwargs in ({}, {'include_z': True}, {'include_z': False}):
        mine = fc.to_ragged_array(**kwargs)
        assert mine[0] == geometry_type
        _same_ragged(mine, listed.to_ragged_array(**kwargs))
    assert _created(fc) == 0


def test_objects_among_ragged_arrays():
    """Read through Shapely, as a list's are"""
    pytest.importorskip('shapely')
    shapes = [*_holed(20), MyCircle(Coordinate(1, 1), 5_000), MyPolygon(SQUARE)]
    _same_ragged(_stored(shapes).to_ragged_array(), _listed(shapes).to_ragged_array())
    _same_ragged(_stored(shapes[-2:]).to_ragged_array(), _listed(shapes[-2:]).to_ragged_array())


@pytest.mark.filterwarnings('ignore:invalid value')
def test_a_hole_that_cannot_be_drawn():
    """Rounding may leave a point at a pole without a position: no Coordinate takes that, wherever in a ring it is"""
    pytest.importorskip('shapely')
    lats = np.random.default_rng(0).uniform(-85, 85, 30_000)
    # (The first position is north of the centre, so that of a circle at the south pole is further on)
    for pole in (90, -90):
        radii = np.radians(np.abs(pole - lats)) * EARTH_RADIUS_METERS
        drawn = _outlines_by_array(np.full(len(lats), 178.), lats, radii)
        row = np.flatnonzero(np.isnan(drawn).any(axis=1))[0] // (len(drawn) // len(lats))
        circle = GeoCircle(Coordinate(178, lats[row]), radii[row])
        assert np.isnan(circle._ring_arrays()[0]).any()
        for parent in (GeoBox(Coordinate(0, 9), Coordinate(9, 0), holes=[circle]), GeoPolygon(SQUARE, holes=[circle])):
            for fc in (FeatureCollection([parent]), _stored([parent])):
                with pytest.raises(ValueError):
                    fc.to_shapely()


def test_empty_subset():
    pytest.importorskip('shapely')
    for shapes in (_multis(20), _holed(20), _objects()):
        fc = _stored(shapes)._subset(np.zeros(len(shapes), dtype=bool))
        assert len(fc) == len(fc.copy()) == len(fc.to_shapely()) == len(pickle.loads(pickle.dumps(fc))) == 0
        assert len(fc.filter_by_intersection(QUERIES[0])) == 0
        assert fc._shapes.geometry.envelopes().shape == (0, 4)


def test_without_shapely():
    script = '''
import sys
sys.modules['shapely'] = None
import pickle
from geostructures import *
from geostructures._stored_shapes import LazyStored
square = [Coordinate(0, 0), Coordinate(9, 0), Coordinate(9, 9), Coordinate(0, 9), Coordinate(0, 0)]
hole = GeoBox(Coordinate(1, 2), Coordinate(2, 1))
class Mine(GeoPoint): pass
mine = Mine(Coordinate(20, 5))
fc = FeatureCollection._from_lazy(LazyStored.from_shapes([
    GeoPolygon(square, holes=[hole]), MultiGeoPolygon([hole, GeoPolygon(square)]), mine,
    GeoLineString([Coordinate(5, 5, float('nan')), Coordinate(6, 6, 1.)]),
]))
assert fc.bounds == (0., 0., 20., 9.) and fc[2] is mine
assert len(fc.filter_by_intersection(GeoBox(Coordinate(4, 9), Coordinate(9, 4)))) == 3
for each in (fc, fc.copy()):
    kind, coords, offsets = each._subset([0, 1]).to_ragged_array()
    assert kind.name == 'MULTIPOLYGON'
    assert [x.tolist() for x in offsets] == [[0, 5, 10, 15, 20], [0, 2, 3, 4], [0, 1, 3]]
    # The hole, clockwise
    assert coords[5:10].tolist() == [[1, 2], [2, 2], [2, 1], [1, 1], [1, 2]]
'''
    subprocess.run([sys.executable, '-c', script], check=True)

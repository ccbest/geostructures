"""
from_shapely into the array stores: each shape against the one
shape_from_shapely makes, which is how they were all made before, and each
answer of the collection against the same shapes in a list.
"""
# pylint: disable=protected-access
import copy
import pickle

import numpy as np
import pytest

from geostructures import FeatureCollection, GeoLineString, GeoPoint, MultiGeoPoint
from geostructures import _shapely_stores
from geostructures._object_store import ObjectStore
from geostructures._point_store import PointStore
from geostructures._ragged_io import side_by_side
from geostructures._shapely_io import LazyPoints, LazyShapes, shape_from_shapely
from geostructures._stored_shapes import LazyStored
from tests.functions import built_from_shapely
from tests.test_ragged_io import _wkb
from tests.test_stored_holes_objects import _whole_text
from tests.test_stored_in_place import CHANGES, _alike, _built, _Given
from tests.test_stored_mixed import RULES, _whole
from tests.test_stored_shapes import QUERIES, _created, _outputs

shapely = pytest.importorskip('shapely')

KINDS = ['Point', 'LineString', 'Polygon', 'MultiPoint', 'MultiLineString', 'MultiPolygon']
LAYOUTS = ['', 'Z', 'M', 'ZM']
# Their M cannot be read before Shapely 2.1
HAS_M = hasattr(shapely, 'has_m')
# (Shapely 2.0 says one whose first Z is NaN has none, and it was read so)
NAN_Z = [
    'LINESTRING Z (0 0 1, 1 1 NaN, 2 2 3)', 'MULTIPOINT Z ((0 0 1), (3 3 NaN))',
    'POLYGON Z ((0 0 1, 5 0 1, 5 5 1, 0 0 1), (3 1 1, 4 1 NaN, 4 2 1, 3 1 1))',
    'MULTILINESTRING Z ((0 0 1, 1 1 1), (0 0 NaN, 1 1 NaN))',
    'MULTIPOLYGON Z (((0 0 1, 5 0 1, 5 5 1, 0 0 1)), ((7 0 NaN, 8 0 1, 8 5 1, 7 0 NaN)))',
]
if HAS_M:
    NAN_Z += ['POINT Z (1 2 NaN)', 'POLYGON Z ((0 0 NaN, 0 5 1, 5 5 1, 0 0 NaN))']
# Read before, though no array gives them back
ODD = [
    'MULTILINESTRING ((0 0, 1 1), EMPTY)', 'MULTILINESTRING (EMPTY, (0 0, 1 1), (2 2, 3 3))',
    'POLYGON ((0 0, 1 1, 0 0))', 'POLYGON ((0 0, 5 0, 5 5, 0 0), (3 1, 4 2, 3 1))',
    'MULTIPOLYGON (((0 0, 5 0, 5 5, 0 0)), ((7 7, 8 8, 7 7)))',
]
# Read before, though asking for the shape raises
UNMADE = [
    'MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), EMPTY)', 'MULTIPOLYGON (EMPTY, ((0 0, 1 0, 1 1, 0 0)))',
    'POLYGON ((0 0, 1 0, 1 1, 0 0), EMPTY)',
]


def _place(rng):
    """A longitude and latitude: anywhere, at a pole or the antimeridian, or past them"""
    lon, lat, pick = rng.uniform(-180, 180), rng.uniform(-88, 88), rng.random()
    if pick < .15:
        lat = rng.choice([-90., 90., -89.5, 89.5])
    elif pick < .3:
        lon = rng.choice([-180., 180., -179.5, 179.5])
    elif pick < .4:
        lon += rng.choice([-360, 360, 720])
    elif pick < .5:
        lat = rng.choice([-1, 1]) * rng.uniform(90, 95)
    return lon, lat


def _random_wkt(rng, kind, layout):
    """One geometry of the kind and layout: rings in both orders, some closed at another Z or M, up to two holes"""
    def positions(rows):
        return [[*row, *rng.uniform(-1e3, 1e3, len(layout))] for row in rows]

    def text(rows):
        return '(' + ', '.join(' '.join(map(repr, map(float, row))) for row in rows) + ')'

    def line():
        lon, lat = _place(rng)
        return text(positions(np.add([lon, lat], rng.normal(0, 2, (rng.integers(2, 12), 2)).cumsum(axis=0))))

    def polygon():
        (lon, lat), rings = _place(rng), []
        for k in range(1 + rng.choice([0, 0, 1, 2])):
            angles, size = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(3, 12))), 3 / (1 + 5 * bool(k))
            ring = positions(np.column_stack([lon + k + size * np.cos(angles), lat + size * np.sin(angles)]))
            ring = ring[::-1] if rng.random() < .5 else ring
            end = positions([ring[0][:2]])[0] if rng.random() < .1 else ring[0]
            rings.append(text([*ring, end]))
        return '(' + ', '.join(rings) + ')'

    several = range(rng.integers(1, 4))
    body = {
        'Point': lambda: text(positions([_place(rng)])),
        'LineString': line,
        'Polygon': polygon,
        'MultiPoint': lambda: '(' + ', '.join(text(positions([_place(rng)])) for _ in several) + ')',
        'MultiLineString': lambda: '(' + ', '.join(line() for _ in several) + ')',
        'MultiPolygon': lambda: '(' + ', '.join(polygon() for _ in several) + ')',
    }[kind]()
    return f'{kind.upper()} {layout} {body}'


def _geometries(n, kinds=tuple(KINDS), layouts=tuple(LAYOUTS), seed=0):
    """n geometries of these types and layouts, in no order"""
    rng = np.random.default_rng(seed)
    return shapely.from_wkt([_random_wkt(rng, rng.choice(kinds), rng.choice(layouts)) for _ in range(n)])


def _with_odd(n, seed=0):
    """Those, with one in ten that no array holds, and which are"""
    geometries = _geometries(n, seed=seed)
    # (A multilinestring with an empty part has no bounds, as before)
    odd = shapely.from_wkt(NAN_Z + ODD[2:])
    rows = np.arange(4, n, 10)
    geometries[rows] = odd[np.arange(len(rows)) % len(odd)]
    return geometries, rows


def _read(geometries, crs=None):
    fc = FeatureCollection.from_shapely(geometries, crs=crs)
    assert type(fc._shapes) is LazyStored  # pylint: disable=unidiomatic-typecheck
    return fc


def _objects(fc):
    return np.flatnonzero(fc._shapes.geometry.objects()).tolist()


def _same_shapes(fc, geometries):
    """Each shape of fc is the one shape_from_shapely makes, in everything it gives"""
    made = [shape_from_shapely(x) for x in geometries]
    assert len(fc) == len(made)
    assert fc._shapes.type_names() == [type(x).__name__ for x in made]
    for mine, theirs in zip(fc, made):
        # (Pickled before anything is read of either)
        assert pickle.dumps(mine) == pickle.dumps(theirs)
        assert repr(mine) == repr(theirs) and _whole_text(mine) == _whole_text(theirs)
        assert hash(mine) == hash(theirs) or 'nan' in _whole_text(mine)
        assert mine == theirs or 'nan' in _whole_text(mine)
        assert mine.to_wkt() == theirs.to_wkt()
        assert mine.dt is None and mine.properties == {}


# ---------------------------------------------------------- the shapes, as before

@pytest.mark.parametrize('layout', LAYOUTS)
@pytest.mark.parametrize('kind', KINDS[1:])
def test_each_type_and_layout(kind, layout):
    geometries = _geometries(60, [kind], [layout])
    fc, before = _read(geometries), built_from_shapely(geometries)
    assert [(x.shape_type.__name__, x.layout) for x in fc._shapes.geometry.stores] == [
        (type(before[0]).__name__, 'xy' + (layout.lower() if HAS_M else 'z' * ('Z' in layout or layout == 'M')))
    ]
    assert fc.bounds == before.bounds
    np.testing.assert_array_equal(fc._columns.envelopes, before._columns.envelopes)
    assert _wkb(fc.to_shapely()) == _wkb(before.to_shapely())
    assert _created(fc) == 0
    _same_shapes(fc, geometries)


@pytest.mark.parametrize('seed', range(3))
def test_a_mix(seed):
    geometries = _geometries(400, seed=seed)
    fc, before = _read(geometries), built_from_shapely(geometries)
    assert len(fc._shapes.geometry.stores) == len(KINDS) * (4 if HAS_M else 2)
    assert fc.bounds == before.bounds
    np.testing.assert_array_equal(fc._columns.envelopes, before._columns.envelopes)
    assert _wkb(fc.to_shapely()) == _wkb(before.to_shapely())
    assert _created(fc) == 0
    _same_shapes(fc, geometries)


def test_points_alone():
    geometries = _geometries(40, ['Point'], ['Z'])
    assert type(FeatureCollection.from_shapely(geometries)._shapes) is LazyPoints  # pylint: disable=unidiomatic-typecheck
    # Where only some have Z they are held as a mix is
    geometries = _geometries(40, ['Point'], ['', 'Z'])
    fc = _read(geometries)
    assert {type(x) for x in fc._shapes.geometry.stores} == {PointStore}
    _same_shapes(fc, geometries)


def test_nothing():
    fc = _read([])
    assert len(fc) == 0 and list(fc) == [] and len(fc.to_shapely()) == 0


@pytest.mark.parametrize('block', [1, 50])
def test_read_in_blocks(monkeypatch, block):
    geometries, rows = _with_odd(200)
    monkeypatch.setattr(_shapely_stores, '_BLOCK', block)
    fc = _read(geometries)
    assert _objects(fc) == rows.tolist()
    _same_shapes(fc, geometries)


@pytest.mark.parametrize('wkt', NAN_Z + ODD)
def test_what_no_array_gives_back(wkt):
    """Held as itself, and nothing beside it is"""
    odd = shapely.from_wkt(wkt)
    geometries = [*_geometries(30, seed=4), odd, *_geometries(30, seed=5)]
    fc = _read(geometries)
    assert _objects(fc) == [30]
    _same_shapes(fc, geometries)
    # And on its own (but for a point, whose own store may hold a NaN Z)
    if odd.geom_type != 'Point':
        fc = _read([odd, odd])
        assert [type(x) for x in fc._shapes.geometry.stores] == [ObjectStore]
        _same_shapes(fc, [odd, odd])


def test_only_what_no_array_gives_back():
    """Of several types, in the source's order, which is not that of the types"""
    geometries = shapely.from_wkt([*NAN_Z[::-1], *ODD[::-1], *NAN_Z])
    kinds = shapely.get_type_id(geometries).tolist()
    assert kinds != sorted(kinds)
    for each in (geometries, geometries[::-1], geometries[[5, 2]], geometries[[2, 5]]):
        fc = _read(each)
        assert [type(x) for x in fc._shapes.geometry.stores] == [ObjectStore]
        _same_shapes(fc, each)
    # Of one type, with and without Z
    each = shapely.from_wkt([
        'LINESTRING Z (0 0 1, 1 1 NaN)', 'POLYGON ((0 0, 1 1, 0 0))', 'LINESTRING Z (5 5 1, 1 1 NaN)',
    ])
    _same_shapes(_read(each), each)


def test_one_store_whose_rows_are_not_in_order():
    points = _geometries(3, ['Point'], [''])
    store = _read([*points, shapely.Point(1, 2, 3)])._shapes.geometry.stores[0]
    geometry = side_by_side([(np.array([2, 0, 1]), store), (np.array([], dtype=int), store)])
    assert [geometry.shape(i, None, None) for i in range(3)] == [shape_from_shapely(points[k]) for k in (1, 2, 0)]
    assert side_by_side([(np.arange(3), store)]).stores[0] is store


def test_rings_put_right_in_every_block(monkeypatch):
    """Blocks that grow (a ring closed at another height), shrink (one no array holds) or are left with nothing"""
    geometries = shapely.from_wkt([
        'POLYGON Z ((0 0 1, 0 1 2, 1 1 3, 0 0 9))', 'POLYGON Z ((0 0 1, 1 1 1, 0 0 2))',
        'POLYGON Z ((0 0 1, 1 1 NaN, 1 0 1, 0 0 1))', 'POLYGON Z ((5 0 1, 5 1 2, 6 1 3, 5 0 1), (5 0 1, 5 1 1, 5 0 2))',
        'POLYGON Z ((0 0 1, 1 1 1, 0 0 1))',
    ] * 3)
    for block in (1, 7, 13, 1 << 20):
        monkeypatch.setattr(_shapely_stores, '_BLOCK', block)
        fc = _read(geometries)
        assert _objects(fc) == [2, 4, 7, 9, 12, 14]
        _same_shapes(fc, geometries)
        assert _wkb(fc.to_shapely()) == _wkb(built_from_shapely(geometries).to_shapely())


@pytest.mark.skipif(not HAS_M, reason='Shapely 2.0 reads no M')
@pytest.mark.parametrize('wkt', [
    'LINESTRING M (0 0 1, 1 1 NaN)', 'POLYGON ZM ((0 0 1 2, 1 0 1 NaN, 1 1 1 2, 0 0 1 2))',
])
def test_a_nan_m(wkt):
    geometries = [*_geometries(5), shapely.from_wkt(wkt)]
    fc = _read(geometries)
    assert _objects(fc) == [5]
    _same_shapes(fc, geometries)


def test_empty_points_of_a_multipoint_are_left_out():
    geometries = shapely.from_wkt([
        'MULTIPOINT (EMPTY, (1 2))', 'MULTIPOINT ((3 4), (5 6))', 'MULTIPOINT ((7 8), EMPTY, (9 10))', 'POINT (0 0)',
    ])
    fc = _read(geometries)
    assert _objects(fc) == []
    assert [len(x.geoshapes) for x in fc[:3]] == [1, 2, 2]
    _same_shapes(fc, geometries)


def test_a_ring_closed_at_another_height():
    geometries = shapely.from_wkt([
        'POLYGON Z ((0 0 1, 0 1 2, 1 1 3, 0 0 9))', 'POLYGON Z ((0 0 1, 1 1 1, 0 0 2))', 'LINESTRING (0 0, 0 0)',
    ])
    fc = _read(geometries)
    assert _objects(fc) == []
    _same_shapes(fc, geometries)


@pytest.mark.parametrize('wkt', UNMADE)
def test_a_shape_that_cannot_be_made(wkt):
    """Read, as before, and the error is raised when that shape is asked for"""
    geometries = [*_geometries(3), shapely.from_wkt(wkt)]
    fc = FeatureCollection.from_shapely(geometries)
    assert len(fc) == 4
    assert [_whole(x) for x in fc[:3]] == [_whole(shape_from_shapely(x)) for x in geometries[:3]]
    for ask in (lambda: fc[3], lambda: fc.bounds, fc.to_shapely):
        with pytest.raises(IndexError):
            ask()


@pytest.mark.parametrize('bad,match', [
    (None, 'Unrecognized geometry type: None'),
    ('LINESTRING EMPTY', 'Empty geometries cannot be converted'),
    ('MULTIPOLYGON EMPTY', 'Empty geometries cannot be converted'),
    ('GEOMETRYCOLLECTION (POINT (0 0))', 'Unrecognized geometry type: GeometryCollection'),
    ('LINEARRING (0 0, 1 0, 1 1, 0 0)', 'Unrecognized geometry type: LinearRing'),
    ('LINESTRING (0 0, inf 1)', 'may not contain NaN or infinite'),
])
def test_errors_are_raised_by_the_read(bad, match):
    geometries = [*_geometries(3), None if bad is None else shapely.from_wkt(bad)]
    with pytest.raises(ValueError, match=match):
        FeatureCollection.from_shapely(geometries)


def test_crs():
    pytest.importorskip('pyproj')
    geometries = _geometries(200, seed=2)
    geometries = np.array([shapely.transform(x, lambda c: c * 1e4) if not getattr(x, 'has_m', False) else x
                           for x in geometries], dtype=object)
    fc, before = _read(geometries, 'EPSG:3857'), built_from_shapely(geometries, 'EPSG:3857')
    assert fc.bounds == before.bounds
    assert [_whole(x) for x in fc] == [_whole(x) for x in before]


# ---------------------------------------------------------------- nothing is built

def test_no_shape_is_built(monkeypatch):
    geometries, rows = _with_odd(300)
    built, made = _built(monkeypatch), []

    def shape(geometry):
        made.append(geometry)
        return shape_from_shapely(geometry)

    monkeypatch.setattr(_shapely_stores, 'shape_from_shapely', shape)
    fc = _read(geometries)
    # Those no array holds, once each, and no other
    assert sorted(map(id, made)) == sorted(id(geometries[i]) for i in rows)
    arrays = _read(np.delete(geometries, rows))
    lines = _read(_geometries(50, ['LineString', 'MultiLineString']))
    made.clear()
    for each in (fc, arrays, lines):
        each._columns.envelopes  # pylint: disable=pointless-statement,expression-not-assigned
        each[::2].copy()
        pickle.dumps(each)
    for each in (arrays, lines):
        each.bounds  # pylint: disable=pointless-statement
        each.to_shapely()
    assert lines.to_ragged_array()[0] == shapely.GeometryType.MULTILINESTRING
    assert not built and not made


def test_the_source_is_neither_changed_nor_kept():
    geometries, _ = _with_odd(100)
    given, before = geometries.copy(), _wkb(geometries)
    fc = _read(geometries)
    expected = [_whole_text(shape_from_shapely(x)) for x in given]
    assert all(x is y for x, y in zip(geometries, given)) and _wkb(geometries) == before
    geometries[:] = shapely.Point(0, 0)
    assert [_whole_text(x) for x in fc] == expected


def test_stores_are_read_only():
    fc = _read(_geometries(60))
    for store in fc._shapes.geometry.stores:
        for array in (getattr(store, 'coords', None), *getattr(store, 'levels', ())):
            if array is not None:
                with pytest.raises(ValueError):
                    array.flags.writeable = True


# ---------------------------------------------------------------- against a list

@pytest.mark.parametrize('query', QUERIES, ids=lambda x: type(x).__name__)
def test_filters(query):
    geometries = _geometries(300, seed=7)
    listed = FeatureCollection([shape_from_shapely(x) for x in geometries])
    for name in RULES:
        fc = _read(geometries)
        kept = getattr(fc, name)(query)
        assert _created(fc) < len(fc)
        assert isinstance(kept._shapes, LazyStored)
        assert [_whole(x) for x in kept] == [_whole(x) for x in getattr(listed, name)(query)]


def test_slices_copies_and_pickles():
    geometries, _ = _with_odd(120)
    listed = [shape_from_shapely(x) for x in geometries]
    fc = _read(geometries)
    for item in (slice(10, 50), slice(None, None, -3), slice(0, 0)):
        expected = [_whole_text(x) for x in listed[item]]
        part = fc[item]
        for each in (part, part.copy(), copy.deepcopy(part), pickle.loads(pickle.dumps(part))):
            assert [_whole_text(x) for x in each] == expected


@pytest.mark.parametrize('name', CHANGES)
def test_in_place_changes(monkeypatch, name):
    geometries, _ = _with_odd(24)
    extra = [GeoPoint(x.centroid) for x in built_from_shapely(_geometries(6, ['LineString'], ['']))]
    fc, listed = _read(geometries), FeatureCollection([shape_from_shapely(x) for x in geometries])
    given = _Given(extra, listed[2])
    built = _built(monkeypatch)
    CHANGES[name](fc, given)
    assert len(built) <= {'pop': 1, 'pop, negative': 1, 'remove': 5}.get(name, 0)
    monkeypatch.undo()
    CHANGES[name](listed, given)
    assert isinstance(fc._shapes, (LazyStored, LazyPoints))
    _alike(fc, listed)


def test_outputs(tmp_path):
    for package in ('geopandas', 'polars', 'pandas', 'fastkml'):
        pytest.importorskip(package)
    geometries = _geometries(80, seed=3)
    mine = _outputs(_read(geometries), tmp_path)
    theirs = _outputs(FeatureCollection([shape_from_shapely(x) for x in geometries]), tmp_path)
    for name, value in theirs.items():
        assert mine[name] == value, name


def test_a_subset_ships_its_own_coordinates():
    geometries = _geometries(2_000, seed=1)
    rows = np.sort(np.random.default_rng(1).permutation(2_000)[:20])
    subset, alone = _read(geometries)._subset(rows), _read(geometries[rows])
    for new in (subset.copy(), pickle.loads(pickle.dumps(subset))):
        size = len(pickle.dumps(new._shapes.geometry))
        assert abs(size - len(pickle.dumps(alone._shapes.geometry))) < 200
    assert _wkb(subset.to_shapely()) == _wkb(alone.to_shapely())
    lines = _read(_geometries(400, ['LineString'], ['']))
    assert len(lines[:4].to_ragged_array()[1]) == sum(len(x.vertices) for x in lines[:4])


def test_from_geopandas_still_keeps_the_geometries():
    gpd = pytest.importorskip('geopandas')
    fc = FeatureCollection.from_geopandas(gpd.GeoDataFrame(geometry=_geometries(10, ['LineString'], [''])))
    assert type(fc._shapes) is LazyShapes  # pylint: disable=unidiomatic-typecheck
    assert isinstance(fc[0], GeoLineString) and not isinstance(fc[0], MultiGeoPoint)

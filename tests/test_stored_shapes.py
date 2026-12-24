"""
Collections holding their shapes in stores (step 4, phase 4.2a: lines),
against the same shapes in a list: every answer must be the same, and only
the shapes a filter has to test exactly are created.
"""
# pylint: disable=protected-access
import copy
import pickle
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from geostructures import (
    Coordinate, FeatureCollection, GeoBox, GeoCircle, GeoLineString, GeoPoint, GeoPolygon,
    GeoRing, Track
)
from geostructures._columnar import ShapeColumns, shape_envelope
from geostructures._object_store import ObjectStore
from geostructures._stored_shapes import LazyStored, StoredGeometry
from geostructures.time import TimeInterval, _TimeColumns
from tests.test_line_store import LAYOUTS, public_lines, random_lines

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _times(n):
    """An hour each, an instant every third row, none every seventh"""
    return [
        None if i % 7 == 6 else TimeInterval(
            T0 + timedelta(hours=i % 50), T0 + timedelta(hours=i % 50 + (0 if i % 3 == 0 else 1))
        )
        for i in range(n)
    ]


def _lines(n, layout='xy', seed=0, timed=False):
    """
    n distinguishable lines, made by the public constructor, of two vertices
    or more (the exact tests and most exports take no line of one)
    """
    dts = _times(n) if not timed else [
        TimeInterval(T0 + timedelta(hours=i), T0 + timedelta(hours=i + 1)) for i in range(n)
    ]
    return [
        GeoLineString(list(line.vertices), dt=dt, properties={'id': i, 'name': f'line {i}'})
        for i, (line, dt) in enumerate(zip(public_lines(*random_lines(n, layout, seed, 2), layout), dts))
    ]


def _mixed_layouts(n, seed=0):
    """n lines, taking each layout in turn"""
    every = {layout: _lines(n, layout, seed) for layout in LAYOUTS}
    names = list(LAYOUTS)
    return [every[names[i % 4]][i] for i in range(n)]


def _stored(shapes, cls=FeatureCollection):
    return cls._from_lazy(LazyStored.from_shapes(shapes))


def _object(shape):
    """What a collection gives for shape, which no array is to hold"""
    held = LazyStored.from_shapes([shape])
    assert [type(x) for x in held.geometry.stores] == [ObjectStore]
    assert held.type_names() == [type(shape).__name__]
    return held[0]


def _created(fc):
    return int(fc._shapes.created().sum())


def _same(fc, shapes):
    """fc holds exactly shapes, in order, each part of each row its own"""
    assert len(fc) == len(shapes)
    names = fc._shapes.type_names() if isinstance(fc._shapes, LazyStored) else None
    assert names is None or names == [type(x).__name__ for x in shapes]
    for mine, theirs in zip(fc, shapes):
        assert mine == theirs
        assert mine.properties == theirs.properties
        assert mine.dt == theirs.dt


QUERIES = [
    GeoBox(Coordinate(-30, 20), Coordinate(30, -20)),
    GeoBox(Coordinate(-180, 90), Coordinate(0, 88)),
    GeoPolygon([Coordinate(179, 10), Coordinate(-179, 10), Coordinate(-179, -10),
                Coordinate(179, -10), Coordinate(179, 10)]),
    GeoCircle(Coordinate(10, 89), 400_000),
    GeoRing(Coordinate(0, 0), 1_000_000, 4_000_000),
    GeoLineString([Coordinate(-100, -50), Coordinate(100, 50)]),
    GeoPoint(Coordinate(0, 0)),
]


# --------------------------------------------------------------- the two builders

@pytest.mark.parametrize('layout', LAYOUTS)
def test_from_lines(layout):
    coords, offsets = random_lines(40, layout)
    dts = _times(40)
    held = LazyStored.from_lines(
        coords, offsets, layout, _TimeColumns.from_intervals(dts), [{'id': i} for i in range(40)]
    )
    expected = [
        GeoLineString(list(x.vertices), dt=dt, properties={'id': i})
        for i, (x, dt) in enumerate(zip(public_lines(coords, offsets, layout), dts))
    ]
    _same(FeatureCollection._from_lazy(held), expected)
    assert np.shares_memory(held.geometry.stores[0].coords, coords)


def test_from_lines_without_times_or_properties():
    coords, offsets = random_lines(10)
    _same(FeatureCollection._from_lazy(LazyStored.from_lines(coords, offsets)), public_lines(coords, offsets))


def test_from_lines_refuses_parts_that_do_not_match():
    coords, offsets = random_lines(10)
    with pytest.raises(ValueError, match='one time and one set of properties'):
        LazyStored.from_lines(coords, offsets, properties=[{}] * 9)
    with pytest.raises(ValueError, match='one time and one set of properties'):
        LazyStored.from_lines(coords, offsets, times=_TimeColumns.untimed(11))


def test_from_shapes_one_store_for_each_layout():
    lines = _mixed_layouts(40)
    held = LazyStored.from_shapes(lines)
    assert [x.layout for x in held.geometry.stores] == list(LAYOUTS)
    _same(FeatureCollection._from_lazy(held), lines)
    # One layout needs no arrays saying where each row is
    geometry = LazyStored.from_shapes(_lines(5)).geometry
    assert geometry._which is None and geometry._positions is None


def test_from_shapes_reads_lines_held_as_arrays():
    lines = list(_stored(_lines(10, 'xyz')))
    assert all(x._stored_array() is not None for x in lines)
    _same(_stored(lines), lines)
    assert all('vertices' not in x.__dict__ for x in lines)


@pytest.mark.parametrize('shape', [
    type('Mine', (GeoLineString,), {})([Coordinate(0, 0), Coordinate(1, 1)]),
    GeoLineString([Coordinate(0, 0, 1), Coordinate(1, 1)]),
    GeoLineString([]),
    GeoLineString([Coordinate(0, 0, float('nan')), Coordinate(1, 1, 1)]),
], ids=['subclass', 'Z on some vertices', 'no vertex', 'NaN Z'])
def test_from_shapes_holds_as_itself(shape):
    assert _object(shape) is shape


def test_empty():
    pytest.importorskip('shapely')
    fc, listed = _stored([]), FeatureCollection([])
    assert len(fc) == 0 and list(fc) == []
    assert len(fc.filter_by_intersection(QUERIES[0])) == 0
    assert len(fc.to_shapely()) == 0
    for collection in (fc, listed):
        with pytest.raises(ValueError):
            collection.bounds  # pylint: disable=pointless-statement


# ------------------------------------------------------------- bounds and envelopes

@pytest.mark.parametrize('make', [_lines, _mixed_layouts])
def test_bounds_and_envelopes(geodesic_algorithm, make):
    lines = make(2_000)
    fc, listed = _stored(lines), FeatureCollection(lines)
    assert fc.bounds == listed.bounds
    assert all(type(x) is float for x in fc.bounds)
    np.testing.assert_array_equal(fc._columns.envelopes, [shape_envelope(x) for x in lines])
    np.testing.assert_array_equal(fc._columns.envelopes, listed._columns.envelopes)
    assert fc.geospan == listed.geospan
    # Subsets, with and without the parent's arrays, few rows and many
    for idx in ([5, 5, 1999, 0], list(range(1999, 0, -2))):
        part = [lines[i] for i in idx]
        fresh = _stored(lines)
        for source in (fc, fresh):
            subset = source._subset(np.array(idx))
            assert subset.bounds == FeatureCollection(part).bounds
            np.testing.assert_array_equal(subset._columns.envelopes, [shape_envelope(x) for x in part])
        assert _created(fresh) == 0
    assert _created(fc) == 0


# ------------------------------------------------------------------------- filters

@pytest.mark.parametrize('query', QUERIES, ids=lambda x: type(x).__name__)
@pytest.mark.parametrize('dt', [None, TimeInterval(T0 + timedelta(hours=5), T0 + timedelta(hours=30))])
def test_spatial_filters(query, dt):
    lines = _mixed_layouts(1_500, seed=5)
    # Some lines the queries hold or are held by
    lines[:3] = [
        GeoLineString([Coordinate(-100, -50), Coordinate(0, 0), Coordinate(100, 50)], dt=dt, properties={'id': 0}),
        GeoLineString([Coordinate(1, 1), Coordinate(2, 2)], dt=dt, properties={'id': 1}),
        GeoLineString([Coordinate(-100, -50), Coordinate(100, 50)], dt=dt, properties={'id': 2}),
    ]
    if dt is not None:
        query = query.copy()
        query.set_dt(dt)
    listed = FeatureCollection(lines)
    rules = {
        'filter_by_intersection': ShapeColumns.time_intersects,
        'filter_contained_by': ShapeColumns.time_within,
        'filter_contains': ShapeColumns.time_contains,
    }
    for name, rule in rules.items():
        fc = _stored(lines)
        kept = getattr(fc, name)(query)
        _same(kept, getattr(listed, name)(query).geoshapes)
        # Only lines whose envelope and time leave the answer open were created
        candidates = listed._columns.envelope_overlaps(shape_envelope(query))
        if dt is not None:
            candidates &= ~listed._columns.has_dt | rule(listed._columns, dt)
        assert _created(fc) <= candidates.sum() < len(lines)
        assert isinstance(kept._shapes, LazyStored)

    # intersects stops at the first line that does
    fc = _stored(lines)
    assert fc.intersects(query) == listed.intersects(query)
    hits = _stored(lines)._columns.envelope_overlaps(shape_envelope(query)).sum()
    assert _created(fc) <= hits


def test_random_queries_equal_the_list():
    lines = _lines(800, seed=9)
    fc, listed = _stored(lines), FeatureCollection(lines)
    rng = np.random.default_rng(4)
    found = 0
    for _ in range(25):
        lon, lat, size = rng.uniform(-150, 150), rng.uniform(-70, 70), rng.uniform(1, 19)
        query = GeoBox(Coordinate(lon, lat + size), Coordinate(lon + size, lat))
        for name in ('filter_by_intersection', 'filter_contained_by', 'filter_contains'):
            kept = getattr(fc, name)(query)
            _same(kept, getattr(listed, name)(query).geoshapes)
            found += len(kept)
    assert found


def test_time_filters_create_no_shape():
    lines = _lines(300)
    fc, listed = _stored(lines), FeatureCollection(lines)
    dt = TimeInterval(T0 + timedelta(hours=3), T0 + timedelta(hours=9))
    kept = fc.filter_by_dt(dt)
    kept_at = fc.filter_by_dt(T0 + timedelta(hours=4))
    assert _created(fc) == _created(kept) == 0
    _same(kept, listed.filter_by_dt(dt).geoshapes)
    _same(kept_at, listed.filter_by_dt(T0 + timedelta(hours=4)).geoshapes)


# --------------------------------------------------------------------- shapes, rows

def test_one_shape_by_index():
    lines = _mixed_layouts(40)
    fc = _stored(lines)
    for i in (3, 17, -1):
        assert fc[i] == lines[i] and fc[i].properties == lines[i].properties
        # Kept, and handed out again
        assert fc[i] is fc[i]
        k, store = i % 4, fc._shapes.geometry.stores[i % 4]
        assert store.layout == list(LAYOUTS)[k]
        assert np.shares_memory(fc[i]._stored_array()[0], store.coords)
        assert pickle.dumps(_stored(lines)[i]) == pickle.dumps(_mixed_layouts(40)[i])
    assert _created(fc) == 3
    with pytest.raises(IndexError):
        fc[40]  # pylint: disable=pointless-statement


@pytest.mark.parametrize('make', [_lines, _mixed_layouts])
def test_rows_stay_matched(make):
    lines = make(200)
    fc = _stored(lines)
    first = fc[10]
    rng = np.random.default_rng(0)
    chain, expected = fc, lines
    for idx in (
        np.flatnonzero(rng.random(200) < 0.7),  # a filter
        rng.permutation(100),  # a sort
        np.array([5, 5, 5, *range(80)]),  # a repeated row
    ):
        chain = chain._subset(idx) if idx[0] <= idx[-1] and len(set(idx)) == len(idx) else (
            FeatureCollection._from_lazy(chain._shapes.take(idx))
        )
        expected = [expected[i] for i in idx]
        assert chain._shapes.geometry.stores is fc._shapes.geometry.stores
        assert chain.bounds == FeatureCollection(expected).bounds
        _same(chain, expected)
    _same(chain[3:60:4], expected[3:60:4])
    assert fc._shapes.geometry.stores[0].coords.flags.writeable is False
    # A mask, a slice and a negative position; a shape already created is carried
    held = fc._shapes
    assert held.take(np.arange(200) == 10)[0] is first
    assert held[8:12][2] is first
    assert held.take(np.array([-190]))[0] is first
    _same(fc, lines)


def test_take_with_properties_as_a_list():
    coords, offsets = random_lines(10)
    held = LazyStored.from_lines(coords, offsets, properties=[{'id': i} for i in range(10)])
    assert [x.properties['id'] for x in held.take(np.array([7, 2]))] == [7, 2]


def test_take_copies_no_coordinates():
    fc = _stored(_mixed_layouts(100))
    subset = fc._subset(np.arange(0, 100, 3))
    assert subset._shapes.geometry.stores is fc._shapes.geometry.stores
    assert isinstance(subset._shapes.geometry, StoredGeometry)


def test_track():
    lines = _lines(60, timed=True)
    shuffled = [lines[i] for i in np.random.default_rng(2).permutation(60)]
    track, listed = _stored(shuffled, Track), Track(shuffled)
    assert isinstance(track._shapes, LazyStored)
    _same(track, listed.geoshapes)
    assert track.bounds == listed.bounds
    _same(track.filter_by_intersection(QUERIES[0]), listed.filter_by_intersection(QUERIES[0]).geoshapes)
    window = slice(T0 + timedelta(hours=10), T0 + timedelta(hours=20))
    _same(track[window], listed[window].geoshapes)
    with pytest.raises(ValueError, match='associated time'):
        _stored(_lines(10), Track)


# ------------------------------------------------ in place: by creating the shapes

def _change(fc, name, extra):
    if name == 'append':
        fc.append(extra)
    elif name == 'extend':
        fc.extend([extra, extra])
    elif name == 'insert':
        fc.insert(3, extra)
    elif name == 'pop':
        fc.pop(2)
    elif name == 'remove':
        fc.remove(fc[4])
    elif name == 'clear':
        fc.clear()
    elif name == 'set':
        fc[1] = extra
    elif name == 'set slice':
        fc[1:5] = [extra]
    elif name == 'delete':
        del fc[::2]
    else:
        fc += [extra]


@pytest.mark.parametrize('name', [
    'append', 'extend', 'insert', 'pop', 'remove', 'clear', 'set', 'set slice', 'delete', '+=',
])
def test_in_place_changes_leave_the_parent_and_siblings(name):
    lines, extra = _mixed_layouts(30), GeoPoint(Coordinate(1, 2), properties={'id': -1})
    parent = _stored(lines)
    subset, sibling, copied = parent._subset(np.arange(5, 25)), parent._subset(np.arange(20)), copy.copy(parent)
    subset.bounds  # pylint: disable=pointless-statement
    listed = FeatureCollection(lines[5:25])
    _change(subset, name, extra)
    _change(listed, name, extra)
    _same(subset, listed.geoshapes)
    if len(listed):
        assert subset.bounds == listed.bounds
    _change(copied, name, extra)
    _same(parent, lines)
    _same(sibling, lines[:20])


def test_add():
    lines, extra = _lines(20), _lines(5, seed=8)
    fc, listed = _stored(lines), FeatureCollection(lines)
    fc.bounds  # pylint: disable=pointless-statement
    for other in (_stored(extra), FeatureCollection(extra), extra[0]):
        total = fc + other
        _same(total, (listed + other).geoshapes)
        assert total.bounds == (listed + other).bounds
        np.testing.assert_array_equal(total._columns.envelopes, [shape_envelope(x) for x in total])


# ------------------------------------------- ways out: the same as the list's

def _outputs(fc, tmp_path):
    """Every output that takes lines, as something == compares"""
    from geostructures.serializers import serialize_kml

    out = {
        'geojson': fc.to_geojson(),
        'shapely': [x.wkb for x in fc.to_shapely()],
        'geopandas': fc.to_geopandas().astype(str).to_dict('records'),
        'polars': fc.to_polars(geometry_as='wkt').to_dicts(),
        'pandas': fc.to_pandas().astype(str).to_dict('records'),
        'html': fc._repr_html_(),
        'centroid': fc.centroid,
        'hull': fc.convex_hull,
    }
    serialize_kml(fc, tmp_path / 'out.kml')
    out['kml'] = (tmp_path / 'out.kml').read_text()
    return out


@pytest.mark.parametrize('make', [_lines, _mixed_layouts])
def test_outputs_equal_the_list(make, tmp_path):
    for package in ('shapely', 'geopandas', 'polars', 'pandas', 'fastkml'):
        pytest.importorskip(package)
    lines = make(60)
    stored = _outputs(_stored(lines), tmp_path)
    listed = _outputs(FeatureCollection(lines), tmp_path)
    for name, value in listed.items():
        assert stored[name] == value, name


def test_ragged_array_shapefile_and_light_frame(pyshp_round_trip):
    pytest.importorskip('shapely')
    lines = _lines(40, 'xyz')
    fc, listed = _stored(lines), FeatureCollection(lines)
    mine, theirs = fc.to_ragged_array(), listed.to_ragged_array()
    assert mine[0] == theirs[0]
    np.testing.assert_array_equal(mine[1], theirs[1])
    np.testing.assert_array_equal(mine[2][0], theirs[2][0])
    assert list(pyshp_round_trip(fc)) == list(pyshp_round_trip(listed))
    assert fc.as_frame('light') is fc


def test_rows_with_m():
    lines = _mixed_layouts(8)
    for fc in (_stored(lines), FeatureCollection(lines)):
        assert fc._rows_with_m() == [2, 3, 6, 7]
    assert _stored(_lines(3, 'xym'))._rows_with_m() == [0, 1, 2]
    assert _stored(_lines(3))._rows_with_m() == []


def test_frames_are_refused_as_for_any_lines():
    pytest.importorskip('polars')
    fc = _stored(_lines(5))
    with pytest.raises(ValueError, match='frames hold points only'):
        fc.as_frame('polars')
    with pytest.raises(AttributeError, match='frames hold points only'):
        fc.sort  # pylint: disable=pointless-statement


def test_pickle():
    lines = _mixed_layouts(40)
    fc = _stored(lines)
    new = pickle.loads(pickle.dumps(fc))
    _same(new, lines)
    assert new.bounds == fc.bounds
    assert not any(x.coords.flags.writeable for x in new._shapes.geometry.stores)

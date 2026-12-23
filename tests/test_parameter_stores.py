"""
The box and circle stores (step 4, phase 4.4a) and the ellipse and ring stores
(4.4b): the values that define each shape as arrays, the shapes they hand out,
and the bounds, envelopes and outlines worked out from the arrays, which must
be exactly those the shapes themselves give.
"""
# pylint: disable=protected-access
import math
import pickle
import warnings

import numpy as np
import pytest

from geostructures import Coordinate, GeoBox, GeoCircle, GeoEllipse, GeoRing
from geostructures import _parameter_stores
from geostructures._bounds import circle_bounds, ellipse_bounds, ring_bounds
from geostructures._columnar import shape_envelope
from geostructures._const import EARTH_RADIUS_METERS
from geostructures._parameter_stores import BoxStore, CircleStore, EllipseStore, RingStore
from geostructures.geodesic import set_geodesic_algorithm
from tests.test_line_store import LAYOUTS

STORES = {GeoBox: BoxStore, GeoCircle: CircleStore, GeoEllipse: EllipseStore, GeoRing: RingStore}
KINDS = pytest.mark.parametrize('kind', STORES, ids=lambda x: x.__name__)
DRAWN = pytest.mark.parametrize('kind', [GeoEllipse, GeoRing], ids=lambda x: x.__name__)
# How many floats hold one
FLOATS = {GeoBox: 4, GeoCircle: 3, GeoEllipse: 5, GeoRing: 6}


def _extra(rng, n, layout):
    return [rng.uniform(-1e4, 1e4, n) for _ in layout[2:]]


def random_circles(n, layout='xy', seed=0):
    """
    The columns of n circles: a fifth each over the globe, around either
    pole, around the antimeridian, touching a pole exactly, and small; with
    radii from a millimeter to past the far side of the earth, some of 0
    """
    rng = np.random.default_rng(seed)
    kind = np.arange(n) % 5
    lons, lats = rng.uniform(-180, 180, n), rng.uniform(-90, 90, n)
    lats = np.where(kind == 1, rng.choice([-1, 1], n) * rng.uniform(89, 90, n), lats)
    lons = np.where(kind == 2, (rng.uniform(179, 181, n) + 180) % 360 - 180, lons)
    radii = 10 ** rng.uniform(-3, 7.4, n)
    radii = np.where(kind == 3, np.radians(90 - np.abs(lats)) * EARTH_RADIUS_METERS, radii)
    radii = np.where(kind == 4, rng.uniform(1, 5_000, n), radii)
    radii[rng.random(n) < .01] = 0.
    edge = rng.random(n) < .02
    lons[edge] = rng.choice([-180., 0., np.nextafter(180, 0)], edge.sum())
    lats[edge] = rng.choice([-90., 0., 90.], edge.sum())
    return [lons, lats, *_extra(rng, n, layout), radii]


def random_boxes(n, layout='xy', seed=0):
    """The columns of n boxes: a third over the globe, the rest small, with some at the edges and some flat"""
    rng = np.random.default_rng(seed)
    lons, lats = rng.uniform(-180, 180, (2, n)), rng.uniform(-90, 90, (2, n))
    small = np.arange(n) % 3 > 0
    lons[1, small] = np.clip(lons[0, small] + rng.uniform(0, 1, small.sum()), -180, np.nextafter(180, 0))
    lats[1, small] = np.clip(lats[0, small] + rng.uniform(0, 1, small.sum()), -90, 90)
    lons[0, ::50], lons[1, ::50] = -180, np.nextafter(180, 0)
    lats[0, ::70], lats[1, ::70] = -90, 90
    lons[0, ::90] = lons[1, ::90]
    # Exactly half way round, which is no crossing
    lons[0, 1::90], lons[1, 1::90] = -90, 90
    lons, lats = np.sort(lons, axis=0), np.sort(lats, axis=0)
    return [
        lons[0], lats[1], *_extra(rng, n, layout),
        lons[1], lats[0], *_extra(rng, n, layout),
    ]


def random_ellipses(n, layout='xy', seed=0):
    """
    The columns of n ellipses, placed and as large as random_circles', up to 6
    (and one in 500, 300) times as long as wide, a tenth of them wider than
    long; turned as far as two turns either way, but not those touching a pole
    """
    *centers, major = random_circles(n, layout, seed)
    rng, rows = np.random.default_rng(seed + 1), np.arange(n)
    major = np.maximum(major, .001)
    ratio = np.where(rows % 10 == 6, rng.uniform(.06, 1, n), 10 ** rng.uniform(0, .8, n))
    ratio[5::500], ratio[1::50] = 300., 1.
    return [*centers, major, major / ratio, np.where(rows % 5 == 3, 0., rng.uniform(-720, 720, n))]


def random_rings(n, layout='xy', seed=0):
    """
    The columns of n rings, placed and as large as random_circles', of every
    kind of angle: a third full rings, the rest wedges, some past 360 or below
    0 degrees, a full turn from elsewhere or more than a turn; with some inner
    radii of 0 and some as long as the outer
    """
    *centers, outer = random_circles(n, layout, seed)
    rng, rows = np.random.default_rng(seed + 1), np.arange(n)
    inner = outer * rng.uniform(0, 1, n)
    inner[::7], inner[1::50] = 0., outer[1::50]
    low, span = rng.uniform(0, 270, n), rng.uniform(0, 90, n)
    low = np.where(rows % 6 == 1, rng.uniform(300, 360, n), np.where(rows % 6 == 2, rng.uniform(-360, 0, n), low))
    span = np.where(rows % 6 == 4, rng.uniform(90, 360, n), span)
    low[5::12], span[5::12] = 10., 360.
    low[11::12], span[11::12] = 0., rng.uniform(360, 720, len(span[11::12]))
    low[::3], span[::3] = 0., 360.
    return [*centers, inner, outer, low, low + span]


RANDOM = {GeoBox: random_boxes, GeoCircle: random_circles, GeoEllipse: random_ellipses, GeoRing: random_rings}


def public_shapes(kind, columns, layout='xy', **kwargs):
    """The shapes the public constructor makes from the columns"""
    names, width = ['longitude', 'latitude', *layout[2:]], len(layout)
    out = []
    for row in zip(*(x.tolist() for x in columns)):
        first = Coordinate(**dict(zip(names, row)))
        others = [Coordinate(**dict(zip(names, row[width:])))] if kind is GeoBox else row[width:]
        out.append(kind(first, *others, **kwargs))
    return out


def _make(kind, n, layout='xy', seed=0):
    columns = RANDOM[kind](n, layout, seed)
    return STORES[kind].from_arrays(*columns, layout=layout), public_shapes(kind, columns, layout)


def drawable(kind, n, layout='xy', seed=0):
    """
    Random columns, without the shapes main cannot always draw: a curved one
    that touches a pole exactly may have no first position, and a wedge with
    one radius of 0 and Z mixes positions with and without Z under Vincenty
    """
    columns = RANDOM[kind](n, layout, seed)
    for i in {GeoBox: [], GeoCircle: [-1], GeoEllipse: [-3], GeoRing: [-4, -3]}[kind]:
        columns[i] = np.where(np.arange(n) % 5 == 3, columns[i] * .99, columns[i])
    if kind is GeoRing and 'z' in layout:
        wedge = (columns[-2] != 0) | (columns[-1] != 360)
        columns[-4] = np.where(wedge & (columns[-4] == 0) & (columns[-3] != 0), .5, columns[-4])
    return columns


# ------------------------------------------------- numpy against Python's math

@pytest.mark.parametrize('name', _parameter_stores._MATH)
def test_functions_give_maths_values_on_this_machine(name):
    """
    Every CI machine runs this: whichever of numpy's function and math's was
    chosen, it gives math's value for every one of far more values than it was
    chosen on, bit for bit, in arrays of any length
    """
    function, by_float = _parameter_stores._exact(name), _parameter_stores._MATH[name]
    rng = np.random.default_rng(11)
    end = {'arcsin': 1., 'degrees': 4 * math.pi, 'radians': 720.}.get(name, math.pi)
    values = np.concatenate([
        rng.uniform(-end, end, 200_000), end * 10 ** rng.uniform(-15, 0, 100_000),
        end * (1 - 10 ** rng.uniform(-15, 0, 100_000)),
    ])
    expected = np.array([by_float(x) for x in values.tolist()])
    assert function(values).tobytes() == expected.tobytes()
    assert np.concatenate([function(x) for x in np.array_split(values[:9_000], 1_000)]).tobytes() == (
        expected[:9_000].tobytes()
    )
    assert len(function(values[:0])) == 0


@pytest.fixture
def fresh_choices():
    """The choices between numpy and math made again in the test, and once more after it"""
    choices = _parameter_stores._exact, _parameter_stores._outlines_match, _parameter_stores._points_match
    for choice in choices:
        choice.cache_clear()
    yield
    for choice in choices:
        choice.cache_clear()


@pytest.mark.parametrize('name', _parameter_stores._MATH)
@pytest.mark.parametrize('fault', ['one in a thousand', 'short arrays'])
def test_functions_fall_back_to_math_where_numpy_differs(monkeypatch, fresh_choices, name, fault):
    by_float = np.vectorize(_parameter_stores._MATH[name], otypes=[float])

    def off(x):
        out = by_float(x)
        wrong = np.arange(len(x)) % 1000 == 999 if fault == 'one in a thousand' else np.full(len(x), len(x) == 7)
        return np.where(wrong, np.nextafter(out, np.inf), out)

    monkeypatch.setattr(_parameter_stores.np, name, off)
    function = _parameter_stores._exact(name)
    assert function is not off
    values = np.linspace(-1, 1, 2_001)
    assert function(values).tobytes() == by_float(values).tobytes()


@pytest.mark.parametrize('by', ['math', 'numpy'])
def test_circles_by_either_route(monkeypatch, by):
    # numpy's route is exact only where numpy is, so its values may be out in the last bit
    def choice(name):
        if by == 'numpy':
            return getattr(np, name)
        return lambda x: np.array([_parameter_stores._MATH[name](v) for v in x.tolist()], dtype=float)

    monkeypatch.setattr(_parameter_stores, '_exact', choice)
    columns = random_circles(2_000)
    shapes = public_shapes(GeoCircle, columns)
    check = np.testing.assert_array_equal if by == 'math' else np.testing.assert_allclose
    check(_parameter_stores._circle_bounds(*columns), [x.bounds for x in shapes])
    check(_parameter_stores._circle_envelopes(*columns), [shape_envelope(x, pad=False) for x in shapes])


# ----------------------------------------------------------- bounds and envelopes

@KINDS
@pytest.mark.parametrize('layout', LAYOUTS)
def test_bounds_and_envelopes_equal_the_shapes(geodesic_algorithm, kind, layout):
    n = 10_000 if layout == 'xy' else 500
    if kind is not GeoBox and geodesic_algorithm != 'haversine':
        # Each is searched for, or sampled at hundreds of points
        n = n // 20 if kind is GeoCircle else 80 if geodesic_algorithm == 'vincenty' else 20
    # (An ellipse that touches a pole exactly may have no bounds: see test_no_bounds_at_a_pole)
    columns = drawable(kind, n, layout, 3) if kind is GeoEllipse else RANDOM[kind](n, layout, 3)
    store, shapes = STORES[kind].from_arrays(*columns, layout=layout), public_shapes(kind, columns, layout)
    bounds = store.bounds()
    np.testing.assert_array_equal(bounds, [x.bounds for x in shapes])
    np.testing.assert_array_equal(store.envelopes(), [shape_envelope(x, pad=False) for x in shapes])
    # Few rows and many, before and after every one is known
    for source in (store, STORES[kind](*store.columns, layout=layout)):
        for idx in (np.array([7, 7, 0, n - 1]), np.arange(n - 1, 0, -2)):
            np.testing.assert_array_equal(source.bounds(idx), bounds[idx])
            np.testing.assert_array_equal(source.envelopes(idx), store.envelopes()[idx])


@pytest.mark.filterwarnings('ignore:invalid value')
def test_no_bounds_at_a_pole():
    """Rounding can leave a sampled position at a pole without a value, and then neither gives bounds"""
    lats = np.random.default_rng(0).uniform(0, 85, 2_000)
    reach = np.radians(90 - lats) * EARTH_RADIUS_METERS
    store = EllipseStore(np.zeros(2_000), lats, reach, reach / 2, np.zeros(2_000))
    refused = 0
    for i in range(2_000):
        try:
            expected = store.shape(i).bounds
        except ValueError:
            refused += 1
            with pytest.raises(ValueError, match='must be finite numbers'):
                store.bounds(np.array([i]))
        else:
            assert tuple(store.bounds(np.array([i]))[0]) == expected
    assert 0 < refused < 2_000


def test_envelopes_that_span_every_longitude():
    store, _ = _make(GeoCircle, 10_000)
    envelopes = store.envelopes()
    everywhere, pole = np.isinf(envelopes[:, 0]), np.abs(envelopes[:, 1::2]).max(axis=1) == 90
    assert 0 < pole.sum() < everywhere.sum() < len(store)
    assert 0 < np.isinf(_make(GeoBox, 1_000)[0].envelopes()[:, 0]).sum() < 1_000


def test_negative_and_enormous_radii():
    # GeoCircle takes any
    lons, lats = np.array([10., 179.99, 0., 30.]), np.array([5., 40., 0., -89.])
    radii = np.array([-100., -5e4, 1e12, 5e7])
    shapes = public_shapes(GeoCircle, [lons, lats, radii])
    store = CircleStore.from_arrays(lons, lats, radii)
    np.testing.assert_array_equal(store.bounds(), [x.bounds for x in shapes])
    np.testing.assert_array_equal(store.envelopes(), [shape_envelope(x, pad=False) for x in shapes])


@pytest.mark.parametrize('kind, sizes', [
    (GeoEllipse, [[-100., 5e4, 1e9, 5e7], [-50., -10., 1., 4e7], [0., 1e4, -1e4, 370.]]),
    (GeoRing, [[500., -10., 1e9, 2.], [-100., -5e4, 1e8, 5e7], [0., 0., 50., -90.], [360., 90., 20., 90.]]),
], ids=['GeoEllipse', 'GeoRing'])
def test_sizes_no_ellipse_or_ring_should_have(kind, sizes):
    # The constructors take these too: negative, enormous, or the wrong way round
    columns = [np.array([10., 179.99, 0., 30.]), np.array([5., 40., 0., -89.]), *map(np.array, sizes)]
    store, shapes = STORES[kind].from_arrays(*columns), public_shapes(kind, columns)
    np.testing.assert_array_equal(store.bounds(), [x.bounds for x in shapes])
    np.testing.assert_array_equal(store.envelopes(), [shape_envelope(x, pad=False) for x in shapes])


@DRAWN
def test_bounds_of_ellipses_and_rings_are_kept_for_the_algorithm(monkeypatch, kind):
    name, function = ('ellipse_bounds', ellipse_bounds) if kind is GeoEllipse else ('ring_bounds', ring_bounds)
    worked_out = []
    monkeypatch.setattr(_parameter_stores, name, lambda *x: worked_out.append(x) or function(*x))
    store, _ = _make(kind, 30)
    envelopes, by_algorithm = store.envelopes(), {}
    try:
        for algorithm in ('haversine', 'vincenty', 'haversine'):
            set_geodesic_algorithm(algorithm)
            fresh = store.take(np.arange(30))
            worked_out.clear()
            for idx in ([3, 3, 5], [5, 9], [3, 5, 9]):
                part = fresh.bounds(np.array(idx))
                np.testing.assert_array_equal(part, store.bounds()[idx])
            # Each once: three here, and all thirty of store
            assert len(worked_out) == 33
            by_algorithm[algorithm] = store.bounds().copy()
            np.testing.assert_array_equal(by_algorithm[algorithm], [x.bounds for x in _make(kind, 30)[1]])
            assert store.envelopes() is envelopes
        assert (by_algorithm['haversine'] != by_algorithm['vincenty']).any()
    finally:
        set_geodesic_algorithm('haversine')


def test_bounds_follow_the_algorithm_and_envelopes_do_not(monkeypatch):
    store, shapes = _make(GeoCircle, 60)
    searched = []
    monkeypatch.setattr(_parameter_stores, 'circle_bounds', lambda *x: searched.append(x) or circle_bounds(*x))
    envelopes = store.envelopes()
    by_algorithm = {}
    try:
        for algorithm in ('haversine', 'vincenty', 'haversine', 'vincenty'):
            set_geodesic_algorithm(algorithm)
            bounds = store.bounds().copy()
            np.testing.assert_array_equal(bounds, [circle_bounds(x.center, x.radius) for x in shapes])
            np.testing.assert_array_equal(by_algorithm.setdefault(algorithm, bounds), bounds)
            assert store.envelopes() is envelopes
        assert (by_algorithm['haversine'] != by_algorithm['vincenty']).any()

        # Only the circles asked for are searched, and each once
        fresh = store.take(np.arange(60))
        searched.clear()
        for idx in ([3, 3, 5], [5, 9], [3, 5, 9]):
            np.testing.assert_array_equal(fresh.bounds(np.array(idx)), by_algorithm['vincenty'][idx])
        assert len(searched) == 3
        fresh.bounds()
        fresh.bounds()
        assert len(searched) == 60
    finally:
        set_geodesic_algorithm('haversine')


# ----------------------------------------------------------------------- outlines

@pytest.mark.filterwarnings('ignore:invalid value')
@KINDS
@pytest.mark.parametrize('layout', LAYOUTS)
def test_outlines_equal_the_shapes(geodesic_algorithm, kind, layout):
    n = 6_000 if layout == 'xy' and geodesic_algorithm == 'haversine' else 200
    if kind in (GeoEllipse, GeoRing) and geodesic_algorithm == 'karney':
        n = 60
    columns = drawable(kind, n, layout, seed=6)
    if 'z' in layout:
        # (Those of radius 0 whose centre has Z are in test_outlines_of_radius_0 and test_rings_with_a_radius_of_0)
        for i in {GeoCircle: [-1], GeoRing: [-4, -3]}.get(kind, []):
            columns[i] = np.maximum(columns[i], .001)
    store, shapes = STORES[kind].from_arrays(*columns, layout=layout), public_shapes(kind, columns, layout)
    coords, (rings, polygons) = store.ragged()
    expected = [x._ring_arrays() for x in shapes]
    np.testing.assert_array_equal(coords, np.concatenate([ring for x in expected for ring in x]))
    assert coords.shape[1] == (3 if kind is GeoBox and 'z' in layout else 2)
    np.testing.assert_array_equal(np.diff(rings), [len(ring) for x in expected for ring in x])
    np.testing.assert_array_equal(np.diff(polygons), [len(x) for x in expected])
    assert set(np.diff(polygons).tolist()) == ({1, 2} if kind is GeoRing else {1})
    shapely = pytest.importorskip('shapely')
    assert shapely.to_wkb(store.geometries()).tolist() == [x.to_shapely().wkb for x in shapes]


@pytest.mark.parametrize('layout', LAYOUTS)
@pytest.mark.parametrize('radii', ['every one 0', 'some 0', 'none 0'])
def test_outlines_of_radius_0(geodesic_algorithm, layout, radii):
    """Vincenty gives the centre itself back at a distance of 0, so its Z is drawn too; the others never do"""
    columns = drawable(GeoCircle, 40, layout, seed=8)
    columns[-1] = np.where(np.arange(40) % 3 == 0, 0., np.maximum(columns[-1], .001))
    rows = {'every one 0': slice(None, None, 3), 'some 0': slice(None), 'none 0': slice(1, None, 3)}[radii]
    columns = [x[rows] for x in columns]
    store, shapes = CircleStore.from_arrays(*columns, layout=layout), public_shapes(GeoCircle, columns, layout)
    with_z = (columns[-1] == 0) & ('z' in layout and geodesic_algorithm == 'vincenty')
    expected = [x._ring_arrays()[0] for x in shapes]
    assert [x.shape[1] == 3 for x in expected] == with_z.tolist()

    coords = store.ragged()[0]
    assert coords.shape[1] == (3 if with_z.any() else 2)
    for drawn, ring in zip(coords.reshape(len(shapes), -1, coords.shape[1]), expected):
        np.testing.assert_array_equal(drawn[:, :ring.shape[1]], ring)
        assert np.isnan(drawn[:, ring.shape[1]:]).all()
    shapely = pytest.importorskip('shapely')
    made = store.geometries()
    assert shapely.has_z(made).tolist() == with_z.tolist()
    assert shapely.to_wkb(made).tolist() == [x.to_shapely().wkb for x in shapes]


@pytest.mark.filterwarnings('ignore:invalid value')
def test_outlines_with_a_position_lost_at_a_pole():
    # Rounding takes the sine of a latitude at a pole past 1
    lats = np.random.default_rng(0).uniform(-85, 85, 30_000)
    lons = np.full(len(lats), 178.)
    for pole in (-90, 90):
        columns = lons, lats, np.radians(np.abs(pole - lats)) * EARTH_RADIUS_METERS
        expected = np.concatenate([x._ring_arrays()[0] for x in public_shapes(GeoCircle, columns)])
        assert np.isnan(expected).any()
        # (Circles beside it are still wrapped)
        np.testing.assert_array_equal(_parameter_stores._outlines_by_array(*columns), expected)

    # At the north pole that is the first position, and Shapely takes no such ring
    lost = np.flatnonzero(np.isnan(expected[::37]).any(axis=1))[:1]
    store = CircleStore(*columns).take(lost)
    with pytest.raises(ValueError, match='starts at a pole'):
        store.ragged()
    shapely = pytest.importorskip('shapely')
    with pytest.raises(shapely.errors.GEOSException):
        store.shape(0).to_shapely()


@pytest.mark.parametrize('layout', LAYOUTS)
def test_rings_with_a_radius_of_0(geodesic_algorithm, layout):
    """As for circles, that arc alone is drawn with Z, and one ring of a polygon can have it without the other"""
    shapely = pytest.importorskip('shapely')
    n = 24
    inner, outer = np.tile([0., 50., 0., 50.], 6), np.tile([900., 900., 0., 0.], 6)
    *centers, _ = random_circles(n, layout, seed=8)
    columns = [*centers, inner, outer, np.zeros(n), np.full(n, 360.)]
    with_z = 'z' in layout and geodesic_algorithm == 'vincenty'
    for rows in (slice(None), slice(1, None, 4), slice(2, None, 4)):
        own = [x[rows] for x in columns]
        store, shapes = RingStore.from_arrays(*own, layout=layout), public_shapes(GeoRing, own, layout)
        made, theirs = store.geometries(), [x.to_shapely() for x in shapes]
        assert shapely.to_wkb(made).tolist() == shapely.to_wkb(theirs).tolist()
        assert shapely.has_z(made).tolist() == (with_z & ((own[-4] == 0) | (own[-3] == 0))).tolist()
        assert store.ragged()[0].shape[1] == (3 if shapely.has_z(made).any() else 2)

    # A wedge is one ring, which cannot have Z on one arc alone
    columns[-1] = np.full(n, 200.)
    for row, mixes in enumerate((True, False, False, True)):
        own = [x[row::4] for x in columns]
        store, shapes = RingStore.from_arrays(*own, layout=layout), public_shapes(GeoRing, own, layout)
        if with_z and mixes:
            with pytest.raises(ValueError, match='the other arc has none'):
                store.ragged()
            with pytest.raises(ValueError, match='inhomogeneous'):
                shapes[0].to_shapely()
        else:
            assert shapely.to_wkb(store.geometries()).tolist() == [x.to_shapely().wkb for x in shapes]


def test_ellipses_of_few_points(geodesic_algorithm):
    """Wider than long, down to the two points Shapely still makes a ring of"""
    shapely = pytest.importorskip('shapely')
    minor = np.array([18., 17., 30., 12.1, 12., 10., 1., 35.9])
    columns = [np.arange(8.), np.arange(8.), np.ones(8), minor, np.arange(8.) * 50]
    store, shapes = EllipseStore.from_arrays(*columns), public_shapes(GeoEllipse, columns)
    expected = [x.to_shapely() for x in shapes]
    assert shapely.to_wkb(store.geometries()).tolist() == shapely.to_wkb(expected).tolist()
    _, coords, offsets = shapely.to_ragged_array(expected)
    mine, mine_offsets = store.ragged()
    np.testing.assert_array_equal(mine, coords)
    for a, b in zip(mine_offsets, offsets):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('kind, sizes, error', [
    (GeoEllipse, (1., 36., 0.), ValueError),
    (GeoEllipse, (0., 5., 0.), ValueError),
    (GeoEllipse, (5., 0., 0.), ZeroDivisionError),
    (GeoEllipse, (0., 0., 0.), ZeroDivisionError),
    (GeoEllipse, (-5., 2., 0.), ValueError),
])
def test_shapes_that_cannot_be_drawn(kind, sizes, error):
    pytest.importorskip('shapely')
    columns = [np.array([x]) for x in (1., 2., *sizes)]
    store, (shape,) = STORES[kind].from_arrays(*columns), public_shapes(kind, columns)
    with pytest.raises(ValueError, match=f'{kind.__name__} at .* cannot be drawn'):
        store.ragged()
    with pytest.raises(error):
        shape.to_shapely()
    # They have bounds and envelopes all the same
    np.testing.assert_array_equal(store.bounds(), [shape.bounds])
    np.testing.assert_array_equal(store.envelopes(), [shape_envelope(shape, pad=False)])


@pytest.mark.filterwarnings('ignore:invalid value')
@DRAWN
def test_ellipses_and_rings_with_a_position_lost_at_a_pole(kind):
    lats = np.random.default_rng(0).uniform(-85, 85, 20_000)
    lons, reach = np.full(len(lats), 178.), np.radians(90 - lats) * EARTH_RADIUS_METERS
    # The point at the pole is the first of some, and further on in others
    turned = {False: (0., (0., 360.)), True: (90., (-100., 100.))}
    for later, (rotation, angles) in turned.items():
        if kind is GeoEllipse:
            # (Turned a quarter, its short axis points north, and one of its 40 points is there)
            axes = (reach * 1.11, reach) if later else (reach, reach * .9)
            columns = [lons, lats, *axes, np.full(len(lats), rotation)]
        else:
            columns = [lons, lats, reach / 2, reach, *(np.full(len(lats), x) for x in angles)]
        store = STORES[kind](*columns)
        shapes = public_shapes(kind, columns)
        rings = [x._ring_arrays() for x in shapes]
        lost = np.array([any(np.isnan(ring).any() for ring in x) for x in rings])
        first = np.array([any(np.isnan(ring[0]).any() for ring in x) for x in rings])
        assert lost.any() and first.any() != later
        drawn = store.take(np.flatnonzero(~first))
        np.testing.assert_array_equal(
            drawn.ragged()[0], np.concatenate([ring for x, bad in zip(rings, first) if not bad for ring in x])
        )
        if first.any():
            with pytest.raises(ValueError, match='starts at a pole'):
                store.ragged()


@DRAWN
@pytest.mark.parametrize('route', ['math', 'one at a time'])
def test_ellipses_and_rings_by_the_other_route(monkeypatch, fresh_choices, kind, route):
    if route == 'math':
        monkeypatch.setattr(_parameter_stores, '_exact', lambda name: lambda x: np.array(
            [_parameter_stores._MATH[name](v) for v in x.tolist()], dtype=float))
    else:
        by_array = _parameter_stores._points_by_array
        monkeypatch.setattr(_parameter_stores, '_points_by_array', lambda *x: np.nextafter(by_array(*x), np.inf))
        assert not _parameter_stores._points_match()
    columns = drawable(kind, 1_000)
    shapes = public_shapes(kind, columns)
    store = STORES[kind](*columns)
    np.testing.assert_array_equal(
        store.ragged()[0], np.concatenate([ring for x in shapes for ring in x._ring_arrays()]))
    np.testing.assert_array_equal(store.envelopes(), [shape_envelope(x, pad=False) for x in shapes])


def test_blocks_hold_every_shape_once(monkeypatch):
    monkeypatch.setattr(_parameter_stores, '_BLOCK_POINTS', 100)
    counts = np.array([40, 60, 1, 500, 99, 1, 1, 3])
    blocks = list(_parameter_stores._blocks(counts))
    assert [counts[x].tolist() for x in blocks] == [[40, 60], [1], [500], [99, 1], [1, 3]]
    assert not list(_parameter_stores._blocks(counts[:0]))
    for kind in (GeoEllipse, GeoRing):
        columns = drawable(kind, 60)
        np.testing.assert_array_equal(STORES[kind](*columns).ragged()[0], np.concatenate(
            [ring for x in public_shapes(kind, columns) for ring in x._ring_arrays()]))


def test_outlines_one_at_a_time_where_many_differ(monkeypatch, fresh_choices):
    by_array = _parameter_stores._outlines_by_array
    monkeypatch.setattr(_parameter_stores, '_outlines_by_array', lambda *x: np.nextafter(by_array(*x), np.inf))
    assert not _parameter_stores._outlines_match()
    columns = random_circles(200)
    columns[-1] *= .99
    expected = np.concatenate([x._ring_arrays()[0] for x in public_shapes(GeoCircle, columns)])
    np.testing.assert_array_equal(CircleStore(*columns).ragged()[0], expected)


def test_many_outlines_match_on_this_machine():
    # If it fails, circles are drawn one at a time (and are still right), and the array path needs a look
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert _parameter_stores._outlines_match()
        assert _parameter_stores._points_match()


# --------------------------------------------------------------- the stores' arrays

@KINDS
def test_init_and_from_arrays_keep_the_arrays(kind):
    columns = RANDOM[kind](40, 'xyz')
    for make in (STORES[kind], STORES[kind].from_arrays):
        store = make(*columns, layout='xyz')
        assert len(store) == 40 and store.layout == 'xyz' and not store.has_m
        assert len(store.columns) == len(columns)
        for mine, theirs in zip(store.columns, columns):
            assert np.shares_memory(mine, theirs)
            assert not mine.flags.writeable and theirs.flags.writeable
    assert sum(x.nbytes for x in STORES[kind](*RANDOM[kind](10)).columns) == 10 * 8 * FLOATS[kind]


@KINDS
@pytest.mark.parametrize('layout', LAYOUTS)
def test_shapes_equal_the_public_constructors(kind, layout):
    store, shapes = _make(kind, 200, layout, seed=1)
    for i, theirs in enumerate(shapes):
        mine = store.shape(i)
        assert type(mine) is kind and mine == theirs and theirs == mine
        assert hash(mine) == hash(theirs) and repr(mine) == repr(theirs)
        assert pickle.dumps(mine) == pickle.dumps(theirs)
    timed = store.shape(0, None, {'id': 1})
    assert timed.properties == {'id': 1} and timed.dt is None


def test_values_out_of_range_are_wrapped():
    lons, lats = np.array([190., -181., 540., 10., 180.]), np.array([0., 10., 0., 95., -100.])
    given = [lons, lats, np.arange(5)]
    before = [x.copy() for x in given]
    store = CircleStore.from_arrays(*given)
    assert [store.shape(i) for i in range(5)] == public_shapes(GeoCircle, before)
    sizes = [np.arange(2, 7.), np.arange(1, 6.), np.arange(5.), np.arange(100, 105.)]
    assert [EllipseStore.from_arrays(*before[:2], *sizes[:3]).shape(i) for i in range(5)] == (
        public_shapes(GeoEllipse, [*before[:2], *sizes[:3]]))
    assert [RingStore.from_arrays(*before[:2], *sizes).shape(i) for i in range(5)] == (
        public_shapes(GeoRing, [*before[:2], *sizes]))
    corners = [np.array(x) for x in ([-190., 5.], [95., 8.], [175., 6.], [80., 7.])]
    boxes = BoxStore.from_arrays(corners[0] - 360, corners[1], corners[2], corners[3])
    assert [boxes.shape(i) for i in range(2)] == public_shapes(
        GeoBox, [corners[0] - 360, corners[1], corners[2], corners[3]])
    for mine, theirs in zip(given, before):
        np.testing.assert_array_equal(mine, theirs)


@pytest.mark.parametrize('store, columns, match', [
    (CircleStore, ([0.], [0.]), r'define a GeoCircle \(xy\)'),
    (BoxStore, ([0.], [0.], [0.]), r'define a GeoBox \(xy\)'),
    (EllipseStore, ([0.], [0.], [2.], [1.]), r'define a GeoEllipse \(xy\)'),
    (RingStore, ([0.], [0.], [1.], [2.], [0.]), r'define a GeoRing \(xy\)'),
    (EllipseStore, ([0.], [0.], [2.], [1.], [np.nan]), 'must be finite'),
    (RingStore, ([0.], [0.], [1.], [2.], [0.], [np.inf]), 'must be finite'),
    (CircleStore, ([0.], [0.], [1., 2.]), 'one value per shape'),
    (CircleStore, ([[0.]], [[0.]], [[1.]]), 'one-dimensional'),
    (CircleStore, ([0.], [0.], [np.nan]), 'must be finite'),
    (CircleStore, ([0.], [0.], [np.inf]), 'must be finite'),
    (CircleStore, ([np.nan], [0.], [1.]), 'must be finite'),
    (BoxStore, ([1.], [1.], [0.], [0.]), 'must lie west'),
    # 180 is held as -180
    (BoxStore, ([1.], [1.], [180.], [0.]), 'must lie west'),
    (BoxStore, ([0.], [0.], [1.], [1.]), 'must lie north'),
])
def test_from_arrays_refuses(store, columns, match):
    with pytest.raises(ValueError, match=match):
        store.from_arrays(*columns)


def test_from_arrays_refuses_a_nan_z():
    with pytest.raises(ValueError, match='must be finite'):
        CircleStore.from_arrays([0.], [0.], [np.nan], [5.], layout='xyz')


@KINDS
def test_take_and_concat(kind):
    store, shapes = _make(kind, 30, 'xym')
    idx = np.array([4, 4, -1, 0])
    taken = store.take(idx)
    assert [taken.shape(i) for i in range(4)] == [shapes[i] for i in idx]
    joined = taken.concat(store)
    assert joined.layout == 'xym' and len(joined) == 34
    assert [joined.shape(i) for i in range(34)] == [*(shapes[i] for i in idx), *shapes]
    with pytest.raises(ValueError, match='same layout'):
        store.concat(_make(kind, 3)[0])
    for column in taken.columns:
        with pytest.raises(ValueError, match='WRITEABLE'):
            column.flags.writeable = True


@KINDS
def test_pickle_is_read_only_and_holds_no_worked_out_values(kind):
    store, _ = _make(kind, 50, 'xyz')
    before = pickle.dumps(store)
    store.envelopes()
    store.bounds()
    assert pickle.dumps(store) == before
    new = pickle.loads(before)
    assert new.layout == 'xyz'
    for mine, theirs in zip(new.columns, store.columns):
        np.testing.assert_array_equal(mine, theirs)
        with pytest.raises(ValueError, match='WRITEABLE'):
            mine.flags.writeable = True


@KINDS
def test_no_shapes(kind):
    store = STORES[kind].from_arrays(*([],) * FLOATS[kind])
    assert len(store) == 0
    assert store.bounds().shape == store.envelopes().shape == (0, 4)
    coords, offsets = store.ragged()
    assert len(coords) == 0 and [x.tolist() for x in offsets] == [[0], [0]]

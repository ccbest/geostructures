"""
Phase 3.7: every reader into every writer (STEP-3.md section 10).

One all-point collection (with and without Z) and one polygon collection, each
with times and three property types (int, float, str), go through every reader, then (where it is
allowed) through as_frame('light'), as_frame('polars') and as_frame('pandas'),
then through every writer. Each cell checks the writer's output against the
output the same writer gives for the same collection built from a list of
shapes: geometry within 1e-12 degrees, times equal, properties equal, types
equal. A cell that cannot apply asserts its documented error; a cell whose tool
is not installed is skipped, naming it. Every output is checked for the hidden
__row and __gs_* columns. Because each cell compares a reader's output with the
same writer on a list-built collection, a writer bug that both paths share passes
here; each writer's own tests pin its output.

Each reader keeps only what its source can carry, so the list-built collection
a reader is compared with is the reference collection as that source holds it
(see READERS): a shapefile writes floats as whole numbers and adds an ID field,
KML holds every property as text and adds the folder's name, and Shapely and
ragged arrays hold no times or properties.
"""
# pylint: disable=protected-access
from datetime import datetime, timedelta, timezone
from functools import partial
import importlib
import io
import json
import math
import re
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple
import zipfile

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoPoint, GeoPolygon, Track
from geostructures.time import TimeInterval

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
TOL = 1e-12
HIDDEN = ('__row', '__gs_')
N = 4

_NUMBER = re.compile(r'-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?')


# ---------------------------------------------------------------- the collections

def _dt(i: int):
    """An instant for even rows, a half-hour interval for odd ones"""
    start = T0 + timedelta(hours=i)
    return TimeInterval(start, start + timedelta(minutes=30)) if i % 2 else start


def _props(i: int) -> Dict[str, Any]:
    return {'count': i, 'speed': 1.5 * i, 'name': f'p{i}'}


def _lonlat(i: int) -> Tuple[float, float]:
    return 10 + i * 0.123456789, 50 - i * 0.0987654321


def _point(
    i: int, props: Optional[Dict[str, Any]] = None, dt: Any = 'own', z: bool = False
) -> GeoPoint:
    return GeoPoint(
        Coordinate(*_lonlat(i), z=100.25 * i if z else None),
        dt=_dt(i) if dt == 'own' else dt,
        properties=_props(i) if props is None else props,
    )


def _polygon(i: int, props: Optional[Dict[str, Any]] = None, dt: Any = 'own') -> GeoPolygon:
    x, y = _lonlat(i)
    ring = [(x, y), (x + 0.1, y), (x + 0.1, y + 0.1), (x, y + 0.1), (x, y)]
    return GeoPolygon(
        [Coordinate(*c) for c in ring],
        dt=_dt(i) if dt == 'own' else dt,
        properties=_props(i) if props is None else props,
    )


MAKERS = {'points': _point, 'points with z': partial(_point, z=True), 'polygons': _polygon}


def _reference(kind: str, cls=FeatureCollection):
    """The collection every source is made from, built from a list of shapes"""
    return cls([MAKERS[kind](i) for i in range(N)])


# ---------------------------------------------------------------- tools

def _needs(*modules: str) -> None:
    """Skip the cell, naming the tool, when one of modules is not installed"""
    for module in modules:
        try:
            importlib.import_module(module)
        except ImportError:  # pragma: no cover
            pytest.skip(f'{module} is not installed')


# ---------------------------------------------------------------- the readers

def _write_shapefile(fc) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as zip_file:
        fc.to_shapefile(zip_file)
    return buffer.getvalue()


def _dbf_field_order(data: bytes) -> List[str]:
    """The data fields of the (single) layer of a shapefile archive, in file order"""
    import shapefile

    with zipfile.ZipFile(io.BytesIO(data)) as zip_file:
        stem = [x for x in zip_file.namelist() if x.endswith('.dbf')][0][:-4]
        reader = shapefile.Reader(
            shp=io.BytesIO(zip_file.read(stem + '.shp')),
            dbf=io.BytesIO(zip_file.read(stem + '.dbf')),
            shx=io.BytesIO(zip_file.read(stem + '.shx')),
        )
        return [x[0] for x in reader.fields[1:]]


def _from_shapefile(cls, fc, tmp_path):
    path = tmp_path / 'source.zip'
    path.write_bytes(_write_shapefile(fc))
    return cls.from_shapefile(path)


def _shapefile_props(i: int, source) -> Dict[str, Any]:
    """
    What a shapefile holds of _props(i): floats keep their decimals, an ID
    field is added, and the fields come in the file's order
    """
    order = _dbf_field_order(_write_shapefile(source))
    values = {**_props(i), 'ID': i}
    return {x: values[x] for x in order if x in values}


def _kml_props(i: int) -> Dict[str, Any]:
    """KML holds each property as text, and the reader adds the folder's name"""
    return {**{k: str(v) for k, v in _props(i).items()}, 'sub_folder_0': 'folder'}


class Reader(NamedTuple):
    modules: Tuple[str, ...]
    read: Callable[..., Any]
    # The reference shape i as this reader's source holds it
    expected: Callable[..., Any]
    # The error a polygon source raises, where the reader takes points only
    polygon_error: Optional[str] = None


def _same(maker, i, source):  # pylint: disable=unused-argument
    return maker(i)


READERS: Dict[str, Reader] = {
    'from_geojson': Reader(
        (), lambda cls, fc, tmp: cls.from_geojson(fc.to_geojson()), _same,
    ),
    'from_shapefile': Reader(
        ('shapefile',), _from_shapefile,
        lambda maker, i, source: maker(i, _shapefile_props(i, source)),
    ),
    'from_fastkml_folder': Reader(
        ('fastkml',),
        lambda cls, fc, tmp: cls.from_fastkml_folder(fc.to_fastkml_folder('folder')),
        lambda maker, i, source: maker(i, _kml_props(i)),
    ),
    'from_geopandas': Reader(
        ('geopandas',), lambda cls, fc, tmp: cls.from_geopandas(fc.to_geopandas()), _same,
    ),
    'from_shapely': Reader(
        ('shapely',), lambda cls, fc, tmp: cls.from_shapely(fc.to_shapely()),
        lambda maker, i, source: maker(i, {}, None),
    ),
    'from_ragged_array': Reader(
        ('shapely',), lambda cls, fc, tmp: cls.from_ragged_array(*fc.to_ragged_array()),
        lambda maker, i, source: maker(i, {}, None),
    ),
    'from_polars': Reader(
        ('polars',),
        lambda cls, fc, tmp: cls.from_polars(fc.to_polars(geometry_as=_frame_form(fc))),
        _same, 'Only points are read from WKT',
    ),
    'from_polars lazy': Reader(
        ('polars',),
        lambda cls, fc, tmp: cls.from_polars(fc.to_polars(lazy=True, geometry_as=_frame_form(fc))),
        _same, 'Only points are read from WKT',
    ),
    'from_pandas': Reader(
        ('pandas',), lambda cls, fc, tmp: cls.from_pandas(fc.to_pandas()),
        _same, 'Only points are read from WKT',
    ),
    'FeatureCollection(shapes)': Reader(
        (), lambda cls, fc, tmp: FeatureCollection(list(fc)), _same,
    ),
    'Track(shapes)': Reader(
        (), lambda cls, fc, tmp: Track(list(fc)), _same,
    ),
}


def _frame_form(fc) -> str:
    """Polars' default form for points; WKT, the only form that holds a polygon, otherwise"""
    return 'geostructures' if all(isinstance(x, GeoPoint) for x in fc) else 'wkt'


HOLDERS = ('as read', 'light', 'polars', 'pandas')
HOLDER_MODULES = {'as read': (), 'light': (), 'polars': ('polars',), 'pandas': ('pandas',)}


# ---------------------------------------------------------------- the writers, and what a user sees

def _approx(actual: Any, expected: Any, path: str = 'output') -> None:
    """Equal, with floats within TOL and WKT text compared number by number"""
    if isinstance(expected, float) and isinstance(actual, float):
        assert (math.isnan(actual) and math.isnan(expected)) or abs(actual - expected) <= TOL, path
        return
    assert type(actual) is type(expected), f'{path}: {type(actual)} != {type(expected)}'
    if isinstance(expected, dict):
        assert list(actual) == list(expected), path
        for key, value in expected.items():
            _approx(actual[key], value, f'{path}[{key!r}]')
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            _approx(a, e, f'{path}[{i}]')
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, path
        if expected.dtype.kind == 'f':
            np.testing.assert_allclose(actual, expected, rtol=0, atol=TOL, err_msg=path)
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=path)
    elif isinstance(expected, str) and _NUMBER.search(expected) and '(' in expected:
        # WKT, or KML text with coordinates in it
        assert _NUMBER.sub('#', actual) == _NUMBER.sub('#', expected), path
        _approx(
            [float(x) for x in _NUMBER.findall(actual)],
            [float(x) for x in _NUMBER.findall(expected)],
            path,
        )
    else:
        assert actual == expected, path


def _frame_view(df) -> Dict[str, Any]:
    """A Polars or pandas frame as its names, types and values"""
    if hasattr(df, 'schema'):
        return {
            'columns': df.columns,
            'dtypes': [str(x) for x in df.dtypes],
            'values': {name: df[name].to_list() for name in df.columns},
        }
    return {
        'columns': [str(x) for x in df.columns],
        'dtypes': [str(x) for x in df.dtypes],
        'index': df.index.tolist(),
        'values': {
            # NaT and NaN are missing values; neither equals itself
            str(name): [None if _missing(v) else v for v in df[name].tolist()]
            for name in df.columns
        },
    }


def _missing(value: Any) -> bool:
    import pandas as pd

    return value is None or value is pd.NaT or (isinstance(value, float) and math.isnan(value))


def _shown_text(value: Any) -> str:
    """Every name and text of an output a user can see"""
    import_name = type(value).__module__.split('.')[0]
    if import_name == 'polars':
        if hasattr(value, 'collect'):
            schema = list(value.collect_schema().names())
            value = value.collect()
        else:
            schema = value.columns
        return ' '.join([str(schema), str(value), repr(value), value._repr_html_()])
    if import_name in ('pandas', 'geopandas'):
        return ' '.join([str(list(value.columns)), str(value), repr(value), value._repr_html_()])
    if isinstance(value, dict):
        return json.dumps(value, default=str)
    if isinstance(value, bytes):
        return value.decode('latin-1')
    if hasattr(value, 'to_string'):
        return value.to_string()
    return repr(value)


def _geometry_view(geometries) -> Dict[str, Any]:
    import shapely

    return {
        'types': shapely.get_type_id(geometries).tolist(),
        'coords': shapely.get_coordinates(geometries, include_z=True),
        'parts': shapely.get_num_coordinates(geometries).tolist(),
    }


def _write_geojson(fc):
    out = fc.to_geojson()
    return out, out


def _write_shapefile_view(fc):
    import shapefile

    data = _write_shapefile(fc)
    view = {}
    with zipfile.ZipFile(io.BytesIO(data)) as zip_file:
        names = sorted(zip_file.namelist())
        for stem in sorted({x[:-4] for x in names if x.endswith('.shp')}):
            reader = shapefile.Reader(
                shp=io.BytesIO(zip_file.read(stem + '.shp')),
                dbf=io.BytesIO(zip_file.read(stem + '.dbf')),
                shx=io.BytesIO(zip_file.read(stem + '.shx')),
            )
            # The dbf's field order follows a Python set (as it always has), so
            # fields are compared by name
            fields = sorted([list(x) for x in reader.fields[1:]])
            records = [dict(sorted(x.as_dict().items())) for x in reader.records()]
            shapes = [
                [x.shapeType, [list(p) for p in x.points], list(x.parts), list(getattr(x, 'z', []))]
                for x in reader.shapes()
            ]
            view[stem] = {
                'fields': fields,
                'records': records,
                'shapes': shapes,
                'prj': zip_file.read(stem + '.prj').decode(),
            }
    return {'files': names, 'layers': view}, data


def _write_kml(fc):
    folder = fc.to_fastkml_folder('out')
    text = folder.to_string()
    return text, folder


def _write_geopandas(fc):
    gdf = fc.to_geopandas()
    view = _frame_view(gdf.drop(columns='geometry'))
    view['geometry'] = _geometry_view(gdf.geometry.values)
    view['crs'] = str(gdf.crs)
    view['all_columns'] = [str(x) for x in gdf.columns]
    return view, gdf


def _write_shapely(fc):
    out = fc.to_shapely()
    return _geometry_view(out), out


def _write_ragged(fc):
    geometry_type, coords, offsets = fc.to_ragged_array()
    return {'type': int(geometry_type), 'coords': coords, 'offsets': list(offsets)}, coords


def _write_polars(fc, geometry_as: str, lazy: bool):
    import polars as pl

    out = fc.to_polars(lazy=lazy, geometry_as=geometry_as)
    assert isinstance(out, pl.LazyFrame if lazy else pl.DataFrame)
    return _frame_view(out.collect() if lazy else out), out


def _write_pandas(fc):
    out = fc.to_pandas()
    return _frame_view(out), out


class Writer(NamedTuple):
    modules: Tuple[str, ...]
    write: Callable[[Any], Tuple[Any, Any]]
    # The error a polygon collection raises, where the writer takes points only
    polygon_error: Optional[str] = None


GEOSTRUCTURES_POINTS_ONLY = "writes points only in this version"

WRITERS: Dict[str, Writer] = {
    'to_geojson': Writer((), _write_geojson),
    'to_shapefile': Writer(('shapefile',), _write_shapefile_view),
    'to_fastkml_folder': Writer(('fastkml',), _write_kml),
    'to_geopandas': Writer(('geopandas',), _write_geopandas),
    'to_shapely': Writer(('shapely',), _write_shapely),
    'to_ragged_array': Writer(('shapely',), _write_ragged),
    'to_polars geostructures': Writer(
        ('polars',), partial(_write_polars, geometry_as='geostructures', lazy=False),
        GEOSTRUCTURES_POINTS_ONLY,
    ),
    'to_polars geostructures lazy': Writer(
        ('polars',), partial(_write_polars, geometry_as='geostructures', lazy=True),
        GEOSTRUCTURES_POINTS_ONLY,
    ),
    'to_polars wkt': Writer(('polars',), partial(_write_polars, geometry_as='wkt', lazy=False)),
    'to_polars wkt lazy': Writer(('polars',), partial(_write_polars, geometry_as='wkt', lazy=True)),
    'to_pandas': Writer(('pandas',), _write_pandas),
}


# ---------------------------------------------------------------- shapes

def _shape_view(shape) -> Dict[str, Any]:
    """A shape as its class, vertices, time and properties"""
    if isinstance(shape, GeoPoint):
        vertices = [shape.centroid.to_float()]
    else:
        vertices = [c.to_float() for c in shape.outline]
    return {
        'class': type(shape).__name__,
        'vertices': [list(v) for v in vertices],
        'dt': shape.dt,
        'properties': dict(shape._properties),
    }


def _assert_same_shapes(actual, expected) -> None:
    assert len(actual) == len(expected)
    for i, (a, e) in enumerate(zip(actual, expected)):
        a_view, e_view = _shape_view(a), _shape_view(e)
        # Dict order is the reader's column order; the writers check that
        a_view['properties'] = dict(sorted(a_view['properties'].items()))
        e_view['properties'] = dict(sorted(e_view['properties'].items()))
        _approx(a_view, e_view, f'shape {i}')


def _read(reader_name: str, kind: str, tmp_path, cls=FeatureCollection):
    reader = READERS[reader_name]
    source = _reference(kind, cls)
    collection = reader.read(cls, source, tmp_path)
    expected_shapes = [reader.expected(MAKERS[kind], i, source) for i in range(N)]
    expected = type(collection)(expected_shapes)
    return collection, expected


def _hold(fc, holder: str):
    return fc if holder == 'as read' else fc.as_frame(holder)


# ---------------------------------------------------------------- the matrix

# Each from_ reader is run as FeatureCollection.from_... and Track.from_...; the
# two list constructors name their class themselves
CLASSES = {'FeatureCollection': FeatureCollection, 'Track': Track}
UNTIMED = ('from_shapely', 'from_ragged_array')

CELLS = [
    (kind, cls, reader, holder, writer)
    for kind in MAKERS
    for cls in CLASSES
    for reader in READERS
    for holder in HOLDERS
    for writer in WRITERS
    if cls == 'FeatureCollection' or reader.startswith('from_')
]


@pytest.mark.filterwarnings('ignore')
@pytest.mark.parametrize('kind, cls, reader, holder, writer', CELLS)
def test_reader_into_writer(kind, cls, reader, holder, writer, tmp_path):
    _needs(*READERS[reader].modules, *HOLDER_MODULES[holder], *WRITERS[writer].modules)
    if kind == 'polygons' and READERS[reader].polygon_error:
        with pytest.raises(ValueError, match=READERS[reader].polygon_error):
            _read(reader, kind, tmp_path, CLASSES[cls])
        return
    if cls == 'Track' and reader in UNTIMED:
        # Shapely and ragged arrays carry no times, and a Track needs them
        with pytest.raises(ValueError, match='must have an associated time value'):
            _read(reader, kind, tmp_path, CLASSES[cls])
        return

    collection, expected = _read(reader, kind, tmp_path, CLASSES[cls])
    assert type(collection) is CLASSES[cls] or reader.endswith('(shapes)')
    if kind == 'polygons' and holder in ('polars', 'pandas'):
        with pytest.raises(ValueError, match='frames hold points only'):
            _hold(collection, holder)
        return

    collection = _hold(collection, holder)
    # The reader gives the shapes its source holds, in each holder
    _assert_same_shapes(list(collection), list(expected))

    if kind == 'polygons' and WRITERS[writer].polygon_error:
        with pytest.raises(ValueError, match=WRITERS[writer].polygon_error):
            WRITERS[writer].write(collection)
        return

    actual_view, actual_out = WRITERS[writer].write(collection)
    expected_view, _ = WRITERS[writer].write(expected)
    _approx(actual_view, expected_view, f'{reader} -> {holder} -> {writer}')

    shown = _shown_text(actual_out)
    for name in HIDDEN:
        assert name not in shown, f'{name} shown by {reader} -> {holder} -> {writer}'


# ---------------------------------------------------------------- round trips (section 10)

@pytest.mark.parametrize('cls', [FeatureCollection, Track])
@pytest.mark.parametrize('lazy', [False, True])
@pytest.mark.parametrize('geometry_as', ['geostructures', 'wkt'])
def test_from_polars_round_trip(cls, lazy, geometry_as):
    """from_polars(fc.to_polars()) gives back an equal collection, in either form"""
    _needs('polars')
    fc = _reference('points', cls)
    back = cls.from_polars(fc.to_polars(lazy=lazy, geometry_as=geometry_as))
    assert type(back) is cls
    _assert_same_shapes(list(back), list(fc))


@pytest.mark.parametrize('cls', [FeatureCollection, Track])
def test_from_pandas_round_trip(cls):
    """from_pandas(fc.to_pandas()) gives back an equal collection, through WKT"""
    _needs('pandas')
    fc = _reference('points', cls)
    back = cls.from_pandas(fc.to_pandas())
    assert type(back) is cls
    _assert_same_shapes(list(back), list(fc))


def test_polars_frame_round_trip():
    """A frame that came in goes out with its columns, names and types"""
    pl = pytest.importorskip('polars')
    for geometry_as in ('geostructures', 'wkt'):
        frame = _reference('points').to_polars(geometry_as=geometry_as)
        out = FeatureCollection.from_polars(frame).to_polars(geometry_as=geometry_as)
        assert out.select(frame.columns).equals(frame)
        assert isinstance(out, pl.DataFrame)


def test_pandas_frame_round_trip():
    """A pandas frame that came in goes out with its columns, names and types"""
    pytest.importorskip('pandas')
    from pandas.testing import assert_frame_equal

    df = _reference('points').to_pandas()
    out = FeatureCollection.from_pandas(df).to_pandas()
    assert_frame_equal(out[df.columns], df)


def test_wkt_round_trip_polygons_refused():
    """
    to_polars and to_pandas write polygons as WKT, but from_polars and
    from_pandas read WKT points only in this version
    """
    _needs('polars', 'pandas')
    fc = _reference('polygons')
    with pytest.raises(ValueError, match='Only points are read from WKT'):
        FeatureCollection.from_polars(fc.to_polars(geometry_as='wkt'))
    with pytest.raises(ValueError, match='Only points are read from WKT'):
        FeatureCollection.from_pandas(fc.to_pandas())


def test_matrix_covers_every_cell():
    """Every reader, holder and writer the brief names is in the table"""
    assert set(READERS) == {
        'from_geojson', 'from_shapefile', 'from_fastkml_folder', 'from_geopandas',
        'from_shapely', 'from_ragged_array', 'from_polars', 'from_polars lazy',
        'from_pandas', 'FeatureCollection(shapes)', 'Track(shapes)',
    }
    assert set(WRITERS) == {
        'to_geojson', 'to_shapefile', 'to_fastkml_folder', 'to_geopandas', 'to_shapely',
        'to_ragged_array', 'to_polars geostructures', 'to_polars geostructures lazy',
        'to_polars wkt', 'to_polars wkt lazy', 'to_pandas',
    }
    from_readers = len([x for x in READERS if x.startswith('from_')])
    assert len(CELLS) == len(MAKERS) * (len(READERS) + from_readers) * len(HOLDERS) * len(WRITERS)

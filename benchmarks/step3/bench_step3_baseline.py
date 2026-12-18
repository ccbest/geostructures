"""Step 3, phase 3.1, item 1: today's baseline for every converter of STEP-3.md section 3.

Time and memory for 1 million points, 100,000 twenty-vertex polygons and a mixed
file (a third points, a third ten-vertex lines, a third polygons; 99,999 features),
plus to_polars at 11 million points. Measures the tree as it is; no prototype here.

    <worktree>/.venv/Scripts/python bench_step3_baseline.py [section,...] [n_points]

sections: points, polygons, mixed, to_polars11m, all (default all). n_points
defaults to 1_000_000. KML is measured at 100,000 points here (fastkml is the
cost; bench_step3_kml.py has the sizes KML comes in).

Memory: tracemalloc, one extra run per converter: the Python bytes the result
still holds (numpy included; Polars' own buffers are not seen) and the peak.
"""
from __future__ import annotations

import gc
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import bench_step3_common as c  # noqa: E402

import geostructures  # noqa: E402,F401
from geostructures import FeatureCollection  # noqa: E402


def mem_line(label, fn):
    held, peak, _ = c.memory(fn)
    c.line(f'  memory: {label}', f'held {held / 1e6:9.1f} MB   peak {peak / 1e6:9.1f} MB')


def created(fc) -> int:
    shapes = fc.__dict__.get('_shapes')
    if hasattr(shapes, 'created'):
        return int(shapes.created().sum())
    return len(shapes) if shapes is not None else -1


def converters(label: str, gj: dict, kml_n: int | None, tmp: Path, polars_points: bool = False):
    import polars as pl
    import shapely
    from fastkml import KML

    c.header(f'{label}: {len(gj["features"]):,} features')

    # ---- readers. from_geojson removes the time properties from the dict it is given
    # (get_dt_from_geojson_props pops them), so each run reads a fresh dict
    text = json.dumps(gj)
    del gj
    gc.collect()
    c.line('GeoJSON text', f'{len(text) / 1e6:,.0f} MB')
    c.bench('json.loads of the text (the reader\'s own parse)', lambda: json.loads(text))
    fc = FeatureCollection.from_geojson(json.loads(text))
    c.bench('from_geojson(json.loads(text)) (subtract the line above)',
            lambda: FeatureCollection.from_geojson(json.loads(text)))
    mem_line('from_geojson(json.loads(text))', lambda: FeatureCollection.from_geojson(json.loads(text)))
    del text
    c.line('  shapes built by from_geojson', f'{created(fc):,}')

    shapes = list(fc)
    c.bench('FeatureCollection(list of shapes)', lambda: FeatureCollection(shapes))

    zpath = tmp / f'{label}.zip'
    with zipfile.ZipFile(zpath, 'w') as z:
        fc.to_shapefile(z)
    c.line('shapefile written by to_shapefile', f'{zpath.stat().st_size / 1e6:.1f} MB')
    c.bench('from_shapefile', lambda: FeatureCollection.from_shapefile(zpath))
    mem_line('from_shapefile', lambda: FeatureCollection.from_shapefile(zpath))

    gdf = fc.to_geopandas()
    c.bench('from_geopandas', lambda: FeatureCollection.from_geopandas(gdf))
    mem_line('from_geopandas', lambda: FeatureCollection.from_geopandas(gdf))

    geoms = fc.to_shapely()
    c.bench('from_shapely', lambda: FeatureCollection.from_shapely(geoms))
    try:
        rag = shapely.to_ragged_array(geoms)
        c.bench('from_ragged_array', lambda: FeatureCollection.from_ragged_array(*rag))
    except Exception as e:  # mixed types
        c.line('from_ragged_array', f'not possible: {type(e).__name__}: {e}')

    if polars_points:
        frame = pl.DataFrame({'longitude': gdf.geometry.x.to_numpy(),
                              'latitude': gdf.geometry.y.to_numpy()})
        c.bench('from_polars (lon, lat only)', lambda: FeatureCollection.from_polars(frame))

    # ---- writers, on a collection whose shapes are already built (from_geojson)
    c.bench('to_geojson', lambda: fc.to_geojson())
    mem_line('to_geojson', lambda: fc.to_geojson())

    def shp():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as z:
            fc.to_shapefile(z)
        return buf
    c.bench('to_shapefile', shp)
    mem_line('to_shapefile', shp)

    c.bench('to_geopandas', lambda: fc.to_geopandas())
    mem_line('to_geopandas', lambda: fc.to_geopandas())
    c.bench('to_shapely', lambda: fc.to_shapely())
    try:
        fc.to_ragged_array()
        c.bench('to_ragged_array', lambda: fc.to_ragged_array())
    except Exception as e:
        c.line('to_ragged_array', f'not possible: {type(e).__name__}: {e}')
    # Phase 3.7: after step 3, to_polars() writes points only in geostructures'
    # own form (the label is gone); other shapes go out as WKT
    if hasattr(fc, 'as_frame') and label != 'points':
        c.bench("to_polars(geometry_as='wkt')", lambda: fc.to_polars(geometry_as='wkt'))
        mem_line("to_polars(geometry_as='wkt')", lambda: fc.to_polars(geometry_as='wkt'))
    else:
        c.bench('to_polars (label)', lambda: fc.to_polars())
        mem_line('to_polars (label)', lambda: fc.to_polars())
    c.bench('to_wkt, every shape', lambda: [s.to_wkt() for s in shapes])

    # A lazily read collection (from_geopandas): writers that build every shape
    lazy_fc = FeatureCollection.from_geopandas(gdf)
    form = {'geometry_as': 'wkt'} if hasattr(fc, 'as_frame') and label != 'points' else {}
    c.bench('to_polars on from_geopandas (shapes not built)',
            lambda: FeatureCollection.from_geopandas(gdf).to_polars(**form), runs=5)
    c.bench('to_geojson on from_geopandas (builds every shape)',
            lambda: FeatureCollection.from_geopandas(gdf).to_geojson())
    del lazy_fc

    if kml_n:
        sub = FeatureCollection(shapes[:kml_n])
        kml_n = len(sub)
        c.bench(f'to_fastkml_folder ({kml_n:,} features)', lambda: sub.to_fastkml_folder('x'))
        folder = sub.to_fastkml_folder('x')
        text = KML(features=[folder]).to_string()
        c.bench(f'  KML text parsed by fastkml ({kml_n:,} features)',
                lambda: KML.from_string(text))
        parsed = KML.from_string(text).features[0]
        c.bench(f'from_fastkml_folder, parsed folder ({kml_n:,} features)',
                lambda: FeatureCollection.from_fastkml_folder(parsed))
        mem_line('from_fastkml_folder', lambda: FeatureCollection.from_fastkml_folder(parsed))
    del fc, shapes, gdf, geoms
    gc.collect()


def to_polars_11m():
    import polars as pl
    import pandas as pd
    c.header('to_polars at 11 million points (Polars-held and pandas-held, reference frame)')
    frame = pl.read_parquet(c.reference_parquet(11_000_000))
    fields = dict(time_start_field='t', time_end_field='t', lon_field='lon', lat_field='lat')
    fc = FeatureCollection.from_polars(frame, **fields)
    c.bench('to_polars(), Polars-held, 11M rows', lambda: fc.to_polars(), runs=1, warm=False)
    c.line('  shapes built', f'{created(fc):,}')
    pdf = pd.DataFrame({name: frame.get_column(name).to_numpy() for name in frame.columns})
    del frame
    gc.collect()
    pfc = FeatureCollection.from_pandas(pdf, **fields)
    c.bench('to_polars(), pandas-held, 11M rows', lambda: pfc.to_polars(), runs=1, warm=False)


def main():
    sections = (sys.argv[1] if len(sys.argv) > 1 else 'all').split(',')
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
    c.print_header('Step 3, phase 3.1, item 1: today\'s baseline (bench_step3_baseline.py)')
    with tempfile.TemporaryDirectory(dir=c.DATA_DIR) as tmp:
        tmp = Path(tmp)
        if sections[0] == 'all' or 'points' in sections:
            converters('points', c.geojson_points(n), 100_000, tmp, polars_points=True)
        if sections[0] == 'all' or 'polygons' in sections:
            converters('polygons', c.geojson_polygons(100_000), 10_000, tmp)
        if sections[0] == 'all' or 'mixed' in sections:
            converters('mixed', c.geojson_mixed(99_999), 10_000, tmp)
    if sections[0] == 'all' or 'to_polars11m' in sections:
        to_polars_11m()


if __name__ == '__main__':
    main()

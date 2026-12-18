"""Step 3, phase 3.1: shared helpers for the bench_step3_*.py scripts.

Not a benchmark itself. Gives every script the same header (tree, versions,
machine), the same timing rule (min / median / max over 5 runs after one
warm-up; fewer only for a run over a minute, and then said), and the test
files of STEP-3.md section 6 (GeoJSON, shapefile, KML), generated here.

Data files go to STEP1_DATA (outside the repository and the planning folder).
Needs numpy and the tree under test (PYTHONPATH or the worktree's .venv);
polars, pandas, shapely, pyshp and fastkml only where a generator uses them.
"""
from __future__ import annotations

import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
import warnings
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

warnings.simplefilter('ignore')

DATA_DIR = Path(os.environ.get('STEP1_DATA', Path.home() / 'gs_bench_data_s3'))
T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
LONG_RUN_S = 60.0


def tree_commit() -> str:
    """The commit of the geostructures tree imported"""
    import geostructures
    root = Path(geostructures.__file__).resolve().parent.parent
    try:
        out = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                             capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # pragma: no cover
        out = 'unknown'
    return f'{root} at {out}'


def versions() -> str:
    parts = [f'python {sys.version.split()[0]}', f'numpy {np.__version__}']
    for name in ('polars', 'pandas', 'shapely', 'pyproj', 'shapefile', 'fastkml', 'geopandas',
                 'pyogrio'):
        try:
            mod = __import__(name)
            parts.append(f'{name} {getattr(mod, "__version__", "?")}')
        except Exception:
            parts.append(f'{name} absent')
    try:
        import pandas as pd
        parts.append(f'pandas copy_on_write={pd.get_option("mode.copy_on_write")}'
                     if pd.__version__.startswith('2') else 'pandas 3 (copy-on-write always)')
    except Exception:
        pass
    return ', '.join(parts)


def machine() -> str:
    # Phase 3.7: the machine the script runs on (3.1 named Rob's PC here)
    try:
        ram = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30
        ram_text = f', {ram:.1f} GB RAM'
    except (AttributeError, ValueError, OSError):
        ram_text = ''
    return f'{platform.platform()}; {platform.processor() or platform.machine()}, {os.cpu_count()} cores{ram_text}'



def print_header(title: str, runs_note: str = '') -> None:
    print(title)
    print(f'Date: {datetime.now().strftime("%d %B %Y %H:%M")}')
    print(f'Tree: {tree_commit()}')
    print(f'Versions: {versions()}')
    print(f'Machine: {machine()}')
    print(f'Data: STEP1_DATA={DATA_DIR}')
    print('Timings: ms, min / median / max over 5 runs after one warm-up, unless the line says '
          'otherwise (a run over a minute is run fewer times and says how many).' + runs_note)
    sys.stdout.flush()


def header(title: str) -> None:
    print(f'\n=== {title} ===', flush=True)


def timed(fn, runs: int = 5, warm: bool = True):
    """(min, median, max) in ms and the number of runs. A first run over a minute
    is kept as the only run. Never fewer than five runs otherwise (the brief's rule)."""
    runs = max(runs, 5)
    first = None
    if warm:
        gc.collect()
        t = time.perf_counter()
        fn()
        first = time.perf_counter() - t
        if first > LONG_RUN_S:
            return (first * 1e3,) * 3, 1
    out = []
    for _ in range(runs):
        gc.collect()
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1e3)
        if not warm and out[0] > LONG_RUN_S * 1e3:
            break
    return (min(out), statistics.median(out), max(out)), len(out)


def row(label: str, stats, n_runs: int = 5, extra: str = '') -> None:
    lo, med, hi = stats
    note = '' if n_runs == 5 else f'  ({n_runs} run{"s" if n_runs != 1 else ""})'
    print(f'  {label:<64s} {lo:10.1f} {med:10.1f} {hi:10.1f}{note}{extra}', flush=True)


def line(label: str, value: str) -> None:
    print(f'  {label:<64s} {value}', flush=True)


def bench(label: str, fn, runs: int = 5, warm: bool = True, extra: str = '') -> float:
    stats, n = timed(fn, runs, warm)
    row(label, stats, n, extra)
    return stats[1]


def memory(fn):
    """(Python bytes still held by the result, peak bytes) from tracemalloc, and the result.
    tracemalloc sees numpy and Python allocations, not Polars' own buffers."""
    gc.collect()
    tracemalloc.start()
    out = fn()
    gc.collect()
    held, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return held, peak, out


# ---------------------------------------------------------------- test files

NAMES = np.array([f'VESSEL {i:05d}' for i in range(20_000)], dtype=object)


def _iso(micros: int) -> str:
    return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=int(micros))
            ).strftime('%Y-%m-%dT%H:%M:%SZ')


def point_properties(n: int, seed: int = 1, times: bool = True, nested: bool = True):
    """GeoJSON-like properties for n points: strings, numbers, a key some rows lack,
    nested values, and ISO times ('...Z') under datetime_start / datetime_end"""
    rng = np.random.default_rng(seed)
    t0 = int(T0.timestamp() * 1e6)
    starts = t0 + rng.integers(0, 30 * 144, n) * 600_000_000
    names = NAMES[rng.integers(0, len(NAMES), n)]
    speeds = rng.uniform(0, 25, n).round(3)
    counts = rng.integers(0, 1000, n)
    r = rng.random(n)
    vtype = np.array(['cargo', 'tanker', 'fishing', 'tug', 'other'])[rng.integers(0, 5, n)]
    iso = {}
    rows = []
    for i in range(n):
        props = {'name': names[i], 'vessel_type': str(vtype[i]), 'speed': float(speeds[i])}
        if r[i] > 0.05:
            props['count'] = int(counts[i])
        if nested and r[i] < 0.1:
            props['tags'] = ['a', 'b'] if r[i] < 0.05 else ['c']
        if times:
            s = int(starts[i])
            text = iso.get(s)
            if text is None:
                text = iso[s] = _iso(s)
            props['datetime_start'] = text
            props['datetime_end'] = text
        rows.append(props)
    return rows


def point_coords(n: int, seed: int = 2):
    rng = np.random.default_rng(seed)
    return rng.uniform(-80.0, -60.0, n).round(6), rng.uniform(20.0, 45.0, n).round(6)


def polygon_rings(n: int, k: int = 20, seed: int = 3):
    """n closed rings of k distinct vertices (k + 1 positions), counter-clockwise"""
    rng = np.random.default_rng(seed)
    cx, cy = rng.uniform(-80, -60, n), rng.uniform(20, 45, n)
    r = rng.uniform(0.01, 0.2, n)
    ang = np.linspace(0, 2 * np.pi, k, endpoint=False)
    xs = (cx[:, None] + r[:, None] * np.cos(ang)).round(6)
    ys = (cy[:, None] + r[:, None] * np.sin(ang)).round(6)
    return [np.column_stack([np.append(x, x[0]), np.append(y, y[0])]) for x, y in zip(xs, ys)]


def geojson_points(n: int, seed: int = 1, z: bool = False) -> dict:
    lons, lats = point_coords(n, seed + 1)
    props = point_properties(n, seed)
    feats = []
    for i in range(n):
        coords = [float(lons[i]), float(lats[i])] + ([float(i % 100)] if z else [])
        feats.append({'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': coords},
                      'properties': props[i]})
    return {'type': 'FeatureCollection', 'features': feats}


def geojson_polygons(n: int, k: int = 20) -> dict:
    rings = polygon_rings(n, k)
    props = point_properties(n, 4)
    return {'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring.tolist()]},
         'properties': props[i]} for i, ring in enumerate(rings)]}


def geojson_mixed(n: int) -> dict:
    """A third points, a third 10-vertex lines, a third 20-vertex polygons"""
    m = n // 3
    pts = geojson_points(n - 2 * m, 7)['features']
    polys = geojson_polygons(m)['features']
    rings = polygon_rings(m, 10, 9)
    props = point_properties(m, 8)
    lines = [{'type': 'Feature', 'geometry': {'type': 'LineString',
                                              'coordinates': ring[:-1].tolist()},
              'properties': props[i]} for i, ring in enumerate(rings)]
    feats = [f for trio in zip(pts, lines, polys) for f in trio] + pts[len(lines):]
    return {'type': 'FeatureCollection', 'features': feats}


def geojson_text(gj: dict) -> str:
    return json.dumps(gj)


def write_shapefile(path: Path, n: int, kind: str = 'point', prj: str | None = None) -> Path:
    """A zip of .shp/.shx/.dbf (and .prj if given): points, or 20-vertex polygons, with
    a name, a speed, a count and ISO times in datetime_s / datetime_e"""
    import shapefile
    path.parent.mkdir(parents=True, exist_ok=True)
    base = path.with_suffix('')
    props = point_properties(n, 11, nested=False)
    with shapefile.Writer(str(base)) as w:
        w.field('name', 'C')
        w.field('vessel_typ', 'C')
        w.field('speed', 'N', decimal=3)
        w.field('count', 'N')
        w.field('datetime_s', 'C')
        w.field('datetime_e', 'C')
        if kind == 'point':
            lons, lats = point_coords(n, 12)
            for i in range(n):
                w.point(float(lons[i]), float(lats[i]))
                p = props[i]
                w.record(p['name'], p['vessel_type'], p['speed'], p.get('count'),
                         p['datetime_start'][:-1], p['datetime_end'][:-1])
        else:
            for i, ring in enumerate(polygon_rings(n, 20, 13)):
                w.poly([ring[::-1].tolist()])  # clockwise outer ring, as shapefiles want
                p = props[i]
                w.record(p['name'], p['vessel_type'], p['speed'], p.get('count'),
                         p['datetime_start'][:-1], p['datetime_end'][:-1])
    if path.exists():
        path.unlink()
    with zipfile.ZipFile(path, 'w') as z:
        for ext in ('.shp', '.shx', '.dbf'):
            z.write(f'{base}{ext}', f'{base.name}{ext}')
            os.remove(f'{base}{ext}')
        if prj is not None:
            z.writestr(f'{base.name}.prj', prj)
    return path


def kml_points_text(n: int, seed: int = 21) -> str:
    """A KML document of n point placemarks, each with a name, ExtendedData and a
    TimeStamp, as Google Earth and GDAL write them"""
    lons, lats = point_coords(n, seed)
    props = point_properties(n, seed + 1, nested=False)
    parts = [
             '<kml xmlns="http://www.opengis.net/kml/2.2"><Document><Folder><name>pts</name>']
    for i in range(n):
        p = props[i]
        parts.append(
            f'<Placemark><name>{p["name"]}</name><TimeStamp><when>{p["datetime_start"]}</when>'
            f'</TimeStamp><ExtendedData><Data name="speed"><value>{p["speed"]}</value></Data>'
            f'<Data name="vessel_type"><value>{p["vessel_type"]}</value></Data></ExtendedData>'
            f'<Point><coordinates>{lons[i]},{lats[i]}</coordinates></Point></Placemark>')
    parts.append('</Folder></Document></kml>')
    return ''.join(parts)


def reference_parquet(n: int) -> Path:
    """Step 1's reference frame (bench_step1_held_form.py data)"""
    sys.path.insert(0, str(Path(__file__).parent))
    import bench_step1_held_form as s1
    return s1.ensure_data(n)

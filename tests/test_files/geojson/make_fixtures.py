"""
Makes the expected outputs the GeoJSON reader tests compare against. Run it
on origin/main (not on the branch under test), from a checkout of main:

    PYTHONPATH=<main checkout> python tests/test_files/geojson/make_fixtures.py

It writes, for each input file in this folder (*.geojson) and each reading
listed in CASES:

- expected/<case>.json: every shape main's from_geojson builds (its class, its
  __geo_interface__, its dt and its properties with each value's type), and
  main's to_geojson output, with and without arguments

A properties of null raises on main, so the case 'properties_null' is made
from the same file with each null properties removed (what main does for a
feature with no properties), which is what the fix gives.
"""
import copy
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

from geostructures import FeatureCollection, Track

HERE = Path(__file__).parent

# case name: (input file, collection class, from_geojson keywords)
CASES = {
    'points_iso': ('points_iso.geojson', 'FeatureCollection', {}),
    'points_iso_track': ('points_track.geojson', 'Track', {}),
    'points_z': ('points_z.geojson', 'FeatureCollection', {}),
    'points_naive': ('points_naive.geojson', 'FeatureCollection', {}),
    'points_format': ('points_format.geojson', 'FeatureCollection',
                      {'time_format': '%Y-%m-%d %H:%M:%S'}),
    'points_format_zone': ('points_format_zone.geojson', 'FeatureCollection',
                           {'time_format': '%Y-%m-%dT%H:%M:%S%z'}),
    'points_own_keys': ('points_own_keys.geojson', 'FeatureCollection',
                        {'time_start_property': 'start', 'time_end_property': 'end'}),
    'points_no_times': ('points_no_times.geojson', 'FeatureCollection', {}),
    'points_wrap': ('points_wrap.geojson', 'FeatureCollection', {}),
    'properties_null': ('properties_null.geojson', 'FeatureCollection', {}),
    'points_mixed_z': ('points_mixed_z.geojson', 'FeatureCollection', {}),
    'points_z_null': ('points_z_null.geojson', 'FeatureCollection', {}),
    'points_z_null_some': ('points_z_null_some.geojson', 'FeatureCollection', {}),
    'mixed': ('mixed.geojson', 'FeatureCollection', {}),
    'polygons': ('polygons.geojson', 'FeatureCollection', {}),
}

# to_geojson arguments compared, by name
WRITES = {
    'plain': ((), {}),
    'properties': ((), {'properties': {'source': 'test', 'speed': -1}}),
    'kwargs': ((), {'id': 'same', 'include_bbox': True, 'k': 8, 'extra': [1, 2]}),
}


def _value(value):
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def shape_record(shape) -> dict:
    """Everything compared about one shape, as JSON"""
    dt = None
    if shape.dt is not None:
        dt = [shape.dt.start.isoformat(), shape.dt.end.isoformat(),
              repr(shape.dt.start.tzinfo), repr(shape.dt.end.tzinfo)]
    props = shape.properties
    return {
        'class': type(shape).__name__,
        'geometry': shape.__geo_interface__,
        'has_z': shape.has_z,
        'dt': dt,
        'properties': {k: _value(v) for k, v in props.items()},
        'property_types': {k: type(v).__name__ for k, v in props.items()},
    }


def main() -> None:
    out = HERE / 'expected'
    out.mkdir(exist_ok=True)
    classes = {'FeatureCollection': FeatureCollection, 'Track': Track}
    for case, (name, cls, kwargs) in CASES.items():
        gj = json.loads((HERE / name).read_text())
        if case == 'properties_null':
            for feature in gj['features']:
                if feature.get('properties', 1) is None:
                    del feature['properties']
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fc = classes[cls].from_geojson(copy.deepcopy(gj), **kwargs)
            record = {
                'file': name,
                'class': cls,
                'kwargs': kwargs,
                'collection': type(fc).__name__,
                'shapes': [shape_record(x) for x in fc],
                'to_geojson': {
                    label: json.dumps(fc.to_geojson(*args, **kw), sort_keys=True)
                    for label, (args, kw) in WRITES.items()
                },
            }
        (out / f'{case}.json').write_text(json.dumps(record, indent=1, sort_keys=True) + '\n')
        print(case, len(record['shapes']), file=sys.stderr)


if __name__ == '__main__':
    main()

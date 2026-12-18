"""Phase 3.7: from_geojson on 100,000 twenty-vertex polygons and on the mixed file.

Re-times the read after the up-front NaN/infinity check moved from
np.isfinite to math.isfinite. Run on each tree with PYTHONPATH=<tree>.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bench_step3_common as c  # noqa: E402

from geostructures import FeatureCollection  # noqa: E402


def main() -> None:
    c.print_header('Step 3, phase 3.7: from_geojson on polygons and mixed (bench_step3_geojson_check.py)')
    for label, gj in (('polygons', c.geojson_polygons(100_000)), ('mixed', c.geojson_mixed(99_999))):
        text = json.dumps(gj)
        c.header(f'{label}: {len(gj["features"]):,} features')
        c.bench('json.loads of the text', lambda: json.loads(text))
        c.bench('from_geojson(json.loads(text)) (subtract the line above)',
                lambda: FeatureCollection.from_geojson(json.loads(text)))


if __name__ == '__main__':
    main()

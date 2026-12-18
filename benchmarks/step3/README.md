# Step 3 measurements (phase 3.7)

The baseline for the next step: step 3's converters before (`6775148`, the
start of step 3) and after (`0d4ef4f`, `main` with phases 3.2 to 3.6), on one
machine with one environment (a cloud container: Linux, 4 cores, 15.7 GB,
Python 3.13.18, numpy 2.5.5, Polars 1.44.2, pandas 3.1.2, no pyarrow).
Phase 3.1's own figures (Rob's PC) are in the planning folder.

| Script | What | Results |
|---|---|---|
| `bench_step3_baseline.py` | phase 3.1's item 1: every converter of `STEP-3.md` section 3 on 1M points, 100,000 polygons and a mixed file, and `to_polars` at 11M | `s3_7_baseline_before_results.txt`; after: `s3_7_baseline_after_results.txt` (points; it stopped at the polygons' `to_polars()`, see below) and `s3_7_baseline_after_part2_results.txt` (polygons, mixed, 11M) |
| `bench_step3_close.py` | new in 3.7: `to_polars`, `to_pandas` and every `as_frame` cell at 1M and 11M, and a list-built collection's table | `s3_7_close_before_results.txt`, `s3_7_close_after_results.txt` |
| `bench_step3_geojson_check.py` | new in 3.7: `from_geojson` on 100,000 polygons and the mixed file, to re-time the fix to the up-front coordinate check | `s3_7_geojson_check_results.txt` (6775148, 0d4ef4f, and the fix) |
| `bench_step3_common.py` | phase 3.1's shared helpers (timing, headers, test files) | |
| `bench_step1_held_form.py` | a stand-in for step 1's reference frame (the original was not kept): phase 3.2c's frame, 90 row groups | |

Run each script on a tree with `PYTHONPATH=<tree>` and `STEP1_DATA=<data folder>`
(outside the repository). Timings are ms, min / median / max over 5 runs after
one warm-up; a run over a minute runs once and says so.

Changed from phase 3.1's copies, only where they had to change:

- `bench_step3_common.machine()` names the machine it runs on (3.1 named Rob's PC).
- `bench_step3_baseline.py`: after step 3, `to_polars()` on polygons or a mixed
  collection raises (geostructures' own form is for points only), and the label
  it used to write is gone, so on a tree with `as_frame` those two files are
  written with `geometry_as='wkt'`. The two figures are not the same work: WKT
  writes every vertex, the label wrote a class name.

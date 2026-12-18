"""Phase 3.7: a stand-in for step 1's reference frame.

bench_step1_held_form.py itself was not kept, so this makes the frame phase
3.2c used in its place (benchmarks/phase-3.2c/bench_tables_out.py): track_id,
lon, lat, t (UTC, one a second), speed, heading, vessel_type, written as
Parquet in 90 row groups. bench_step3_common.reference_parquet calls
ensure_data(n).
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get('STEP1_DATA', Path.home() / 'gs_bench_data_s3'))


def ensure_data(n: int) -> Path:
    """The path of the n-row reference frame, written first if it is not there"""
    import polars as pl

    path = DATA_DIR / f'points90_{n}.parquet'
    if path.exists():
        return path
    rng = np.random.default_rng(1)
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    frame = pl.DataFrame({
        'track_id': rng.integers(0, 10_000, n),
        'lon': rng.uniform(-180, 180, n),
        'lat': rng.uniform(-90, 90, n),
        't': pl.datetime_range(t0, t0 + timedelta(seconds=n - 1), '1s', eager=True, time_zone='UTC'),
        'speed': rng.uniform(0, 25, n),
        'heading': rng.uniform(0, 360, n),
        'vessel_type': pl.Series(rng.choice(['cargo', 'tanker', 'fishing', 'tug'], n)),
    })
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path, row_group_size=-(-n // 90))
    return path

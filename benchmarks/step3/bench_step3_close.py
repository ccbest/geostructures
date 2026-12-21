"""Step 3, phase 3.7: to_polars, to_pandas and as_frame, before and after step 3.

The library's own calls (3.1 measured prototypes of them in bench_step3_tables.py
and bench_step3_lazy.py). Run on each tree with the same environment:

    PYTHONPATH=<tree> python bench_step3_close.py [n,...]

n defaults to 1_000_000 and 11_000_000. A call the tree does not have (to_pandas,
as_frame and geometry_as before step 3) prints n/a. Data is the reference frame
of bench_step1_held_form.py (the stand-in), in STEP1_DATA.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bench_step3_common as c  # noqa: E402

from geostructures import FeatureCollection  # noqa: E402

FIELDS = dict(time_start_field='t', time_end_field='t', lon_field='lon', lat_field='lat')
AFTER = hasattr(FeatureCollection, 'as_frame')


def na(label: str) -> None:
    c.line(label, 'n/a (not in this tree)')


def tables(n: int) -> None:
    import pandas as pd
    import polars as pl

    path = c.reference_parquet(n)
    frame = pl.read_parquet(path)
    fc = FeatureCollection.from_polars(frame, **FIELDS)
    # Runs over a minute (to_polars before step 3, at 11M) run once
    long = dict(runs=5, warm=n < 5_000_000 or AFTER)

    c.header(f'to_polars and to_pandas, Polars-held, {n:,} rows')
    c.bench('bare: frame.select(pl.all())', lambda: frame.select(pl.all()))
    c.bench('to_polars()', lambda: fc.to_polars(), **long)
    c.bench('to_polars(lazy=True)', lambda: fc.to_polars(lazy=True), **long)
    if AFTER:
        c.bench('to_polars(return_geometry=False)', lambda: fc.to_polars(return_geometry=False))
        c.bench("to_polars(geometry_as='wkt')", lambda: fc.to_polars(geometry_as='wkt'))
        c.bench('to_pandas(return_geometry=False)', lambda: fc.to_pandas(return_geometry=False))
        c.bench('to_pandas() (WKT)', lambda: fc.to_pandas())
    else:
        for label in ('to_polars(return_geometry=False)', "to_polars(geometry_as='wkt')",
                      'to_pandas(return_geometry=False)', 'to_pandas() (WKT)'):
            na(label)

    c.header(f'to_polars, LazyFrame-held (scan_parquet), {n:,} rows')
    c.bench('bare: scan_parquet().collect()', lambda: pl.scan_parquet(path).collect())
    lazy = FeatureCollection.from_polars(pl.scan_parquet(path), **FIELDS)
    if AFTER:
        c.bench('to_polars(lazy=True) (plan only)', lambda: lazy.to_polars(lazy=True))
        c.bench('to_polars(lazy=True).collect()', lambda: lazy.to_polars(lazy=True).collect())
    else:
        c.bench('to_polars(lazy=True)', lambda: lazy.to_polars(lazy=True), **long)
        na('to_polars(lazy=True).collect()')


    c.header(f'to_polars and to_pandas, pandas-held, {n:,} rows')
    pdf = pd.DataFrame({name: frame.get_column(name).to_numpy() for name in frame.columns})
    # to_numpy drops the time zone; put UTC back, as the Polars frame has it
    pdf['t'] = pdf['t'].dt.tz_localize('UTC')
    pfc = FeatureCollection.from_pandas(pdf, **FIELDS)
    c.bench('bare: df.copy() (deep)', lambda: pdf.copy())
    c.bench('to_polars()', lambda: pfc.to_polars(), **long)
    if AFTER:
        c.bench('to_pandas(return_geometry=False)', lambda: pfc.to_pandas(return_geometry=False))
        c.bench('to_pandas() (WKT)', lambda: pfc.to_pandas())
    else:
        na('to_pandas(return_geometry=False)')
        na('to_pandas() (WKT)')

    c.header(f'as_frame, {n:,} rows')
    if not AFTER:
        na('as_frame (every cell)')
        return
    c.bench("Polars eager -> as_frame('pandas')", lambda: fc.as_frame('pandas'))
    c.bench("Polars eager -> as_frame('light')", lambda: fc.as_frame('light'))
    c.bench("pandas -> as_frame('polars')", lambda: pfc.as_frame('polars'))
    c.bench("pandas -> as_frame('light')", lambda: pfc.as_frame('light'))
    fresh = lambda: FeatureCollection.from_polars(pl.scan_parquet(path), **FIELDS)  # noqa: E731
    c.bench("LazyFrame -> as_frame('polars') (itself; includes from_polars)",
            lambda: fresh().as_frame('polars'))
    c.bench("LazyFrame -> as_frame('pandas') (collects; includes from_polars)",
            lambda: fresh().as_frame('pandas'))
    c.bench("LazyFrame -> as_frame('light') (collects; includes from_polars)",
            lambda: fresh().as_frame('light'))
    light = fc.as_frame('light')
    c.bench("light -> as_frame('polars')", lambda: light.as_frame('polars'))
    c.bench("light -> as_frame('pandas')", lambda: light.as_frame('pandas'))

    gc.collect()


def list_built(n: int) -> None:
    import polars as pl

    c.header(f'A collection built from a list of {n:,} shapes')
    frame = pl.read_parquet(c.reference_parquet(n))
    shapes = list(FeatureCollection.from_polars(frame, **FIELDS))
    del frame
    gc.collect()
    c.bench('FeatureCollection(shapes)', lambda: FeatureCollection(shapes))
    c.bench('FeatureCollection(shapes).to_polars() (builds the table)',
            lambda: FeatureCollection(shapes).to_polars(), runs=5)
    if AFTER:
        fc = FeatureCollection(shapes)
        fc.to_polars()
        c.bench('  the same collection again (table kept)', lambda: fc.to_polars())
        c.bench("FeatureCollection(shapes).as_frame('polars')",
                lambda: FeatureCollection(shapes).as_frame('polars'))
        c.bench("FeatureCollection(shapes).as_frame('pandas')",
                lambda: FeatureCollection(shapes).as_frame('pandas'))
        c.bench('FeatureCollection(shapes).to_pandas()',
                lambda: FeatureCollection(shapes).to_pandas())
    else:
        na("as_frame('polars') / as_frame('pandas') / to_pandas()")


def main() -> None:
    sizes = [int(x.replace('_', '')) for x in sys.argv[1:]] or [1_000_000, 11_000_000]
    c.print_header('Step 3, phase 3.7: to_polars, to_pandas and as_frame (bench_step3_close.py)')
    for n in sizes:
        tables(n)
    list_built(1_000_000)


if __name__ == '__main__':
    main()

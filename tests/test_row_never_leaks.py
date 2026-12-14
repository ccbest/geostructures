"""
STEP-2.md section 10, "nothing lent stays behind": no output a user can reach
from a frame call holds '__row'. One call per row of CALLS, on an eager Polars,
a lazy Polars and a pandas-held collection. Known leaks are strict xfails, so
each one flips to a failure the moment it is fixed and must be unmarked.
"""
# pylint: disable=protected-access
import contextlib
from datetime import datetime, timedelta, timezone
import io
import warnings

import numpy as np
import pytest

from geostructures import FeatureCollection, GeoPoint
from geostructures._frame_calls import NotACollectionWarning

pl = pytest.importorskip('polars')
pd = pytest.importorskip('pandas')

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
KW = dict(lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t')


def _collection(kind):
    ids = np.arange(5)
    data = {
        'id': ids, 'lon': ids * 1.5, 'lat': ids * 0.5,
        't': [T0 + timedelta(hours=int(i)) for i in ids], 'name': [f'p{i}' for i in ids],
    }
    if kind == 'pandas':
        return FeatureCollection.from_pandas(pd.DataFrame(data), **KW)
    frame = pl.DataFrame(data).with_columns(pl.col('t').dt.replace_time_zone('UTC'))
    fc = FeatureCollection.from_polars(frame, **KW)
    return fc.lazy() if kind == 'lazy' else fc


def _visible(value):
    """Everything a user can see of value: its repr, names, schema, and rows once run"""
    if isinstance(value, pl.LazyFrame):
        value = value.collect()
    if isinstance(value, FeatureCollection):
        value = value.lazy().collect() if hasattr(value, 'collect_schema') else value
    parts = [repr(value)]
    for name in ('columns', 'schema', 'dtypes', 'index'):
        with contextlib.suppress(Exception):
            parts.append(repr(list(getattr(value, name))))
    if isinstance(value, (pl.DataFrame, pd.DataFrame, pd.Series, pl.Series)):
        if hasattr(value, 'to_string'):
            parts.append(value.to_string())
        else:
            parts.append(str(value.to_dicts() if hasattr(value, 'to_dicts') else value.to_list()))
    return '\n'.join(parts)


def _leak(reason):
    return pytest.mark.xfail(strict=True, reason=reason)


# (kind, label, call). label is only the test id
CALLS = [
    # Reads and descriptions
    *[(k, 'repr', repr) for k in ('eager', 'lazy', 'pandas')],
    *[(k, 'dir', dir) for k in ('eager', 'lazy', 'pandas')],
    *[(k, 'columns', lambda fc: fc.columns) for k in ('eager', 'lazy', 'pandas')],
    *[(k, 'dtypes', lambda fc: fc.dtypes) for k in ('eager', 'lazy', 'pandas')],
    ('eager', 'schema', lambda fc: fc.schema),
    *[(k, 'collect_schema', lambda fc: fc.collect_schema()) for k in ('eager', 'lazy')],
    *[(k, 'head', lambda fc: fc.head()) for k in ('eager', 'lazy', 'pandas')],
    ('eager', 'glimpse', lambda fc: fc.glimpse(return_type='string')),
    *[(k, 'show', lambda fc: _stdout(fc.show)) for k in ('eager', 'lazy')],
    ('eager', 'iter_rows', lambda fc: list(fc.iter_rows(named=True))),
    ('eager', 'to_dict', lambda fc: fc.to_dict(as_series=False)),
    ('eager', 'write_csv', lambda fc: fc.write_csv()),
    ('lazy', 'collect', lambda fc: fc.collect()),
    ('pandas', 'info', lambda fc: _stdout(fc.info)),
    ('pandas', 'memory_usage', lambda fc: fc.memory_usage()),
    ('pandas', 'to_records', lambda fc: fc.to_records()),
    ('pandas', 'itertuples', lambda fc: list(fc.itertuples())),
    ('pandas', 'to_csv', lambda fc: fc.to_csv()),
    ('pandas', 'keys', lambda fc: fc.keys()),
    # Lazy plans run outside collect()
    ('lazy', 'execute', lambda fc: fc.execute()),
    ('lazy', 'fetch', lambda fc: fc.fetch()),
    # The plan a summary runs or shows is never numbered
    ('lazy', 'profile', lambda fc: fc.profile()[1]),
    ('lazy', 'explain', lambda fc: fc.explain()),
    ('lazy', 'count', lambda fc: fc.count()._repr_html_() + fc.count().explain()),
    # Reshapes that turn column names into values
    *[(k, 'unpivot', lambda fc: fc.unpivot(index='id')) for k in ('eager', 'lazy')],
    ('eager', 'pivot', lambda fc: fc.pivot('name', index='id', values='lon')),
    ('lazy', 'pivot', lambda fc: fc.pivot('name', on_columns=['p0', 'p1'], index='id', values='lon')),
    ('pandas', 'melt', lambda fc: fc.melt(id_vars='id')),
    ('pandas', 'stack', lambda fc: fc.stack()),
    ('pandas', 'unstack', lambda fc: fc.unstack()),
    ('pandas', 'pivot', lambda fc: fc.pivot(index='id', columns='name', values='lon')),
    ('pandas', 'pivot_table', lambda fc: fc.pivot_table(index='name', values='lon')),
    # Renames of every column
    *[(k, 'suffix_all', lambda fc: fc.select(pl.all().name.suffix('_x'))) for k in ('eager', 'lazy')],
    *[(k, 'rename_upper', lambda fc: fc.rename(str.upper)) for k in ('eager', 'lazy')],
    ('pandas', 'add_suffix', lambda fc: fc.add_suffix('_x')),
    ('pandas', 'add_prefix', lambda fc: fc.add_prefix('x_')),
    ('pandas', 'rename_upper', lambda fc: fc.rename(columns=str.upper)),
    # Asking for it by name
    ('eager', 'get_column', lambda fc: _raises(lambda: fc.get_column('__row'))),
    *[(k, 'getitem', lambda fc: _raises(lambda: fc['__row'])) for k in ('eager', 'pandas')],
    ('pandas', 'get', lambda fc: fc.get('__row')),
]


def _raises(func):
    """What a user sees of func: its result, or the type of the error it raised"""
    try:
        return func()
    except Exception as error:  # pylint: disable=broad-except
        return type(error).__name__


def _stdout(func):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        func()
    return buf.getvalue()


@pytest.mark.parametrize('kind,label,call', CALLS, ids=lambda x: x if isinstance(x, str) else '')
def test_row_never_leaks(kind, label, call):  # pylint: disable=unused-argument
    fc = _collection(kind)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        visible = _visible(call(fc))
    assert '__row' not in visible.lower()


# ---------------------------------------------------------------- renames


def _names(col):
    """A collection's columns, as the user sees them"""
    return list(col.collect_schema().names() if hasattr(col, 'collect_schema') else col.columns)


RENAMES = [
    ('eager', lambda fc: fc.rename(str.upper), ['ID', 'NAME']),
    ('eager', lambda fc: fc.select(pl.all().name.suffix('_x')), ['id_x', 'name_x']),
    ('lazy', lambda fc: fc.rename(str.upper), ['ID', 'NAME']),
    ('lazy', lambda fc: fc.select(pl.all().name.suffix('_x')), ['id_x', 'name_x']),
    ('pandas', lambda fc: fc.add_suffix('_x'), ['id_x', 'name_x']),
    ('pandas', lambda fc: fc.add_prefix('x_'), ['x_id', 'x_name']),
    ('pandas', lambda fc: fc.rename(columns=str.upper), ['ID', 'NAME']),
]


@pytest.mark.parametrize('kind,call,data', RENAMES)
def test_a_rename_of_every_column_stays_a_collection(kind, call, data):
    fc = _collection(kind)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out = call(fc)
    assert type(out) is FeatureCollection
    # The data columns keep their new names; the lent ones are lent again
    assert _names(out) == data + ['lon', 'lat', 't']
    assert [{k: x.properties[k] for k in data} for x in out] == [
        dict(zip(data, (x.properties['id'], x.properties['name']))) for x in fc
    ]
    assert [(x.coordinate, x.dt) for x in out] == [(x.coordinate, x.dt) for x in fc]
    assert '__row' not in _visible(out).lower()


@pytest.mark.parametrize('kind', ['eager', 'lazy'])
def test_a_rename_that_adds_a_column_is_the_tools_own(kind):
    # '__row' renamed is found by its type
    fc = _collection(kind)
    with pytest.warns(NotACollectionWarning, match='plain Polars frame'):
        out = fc.select(pl.all().name.suffix('_x'), pl.lit(1).alias('extra'))
    assert isinstance(out, pl.LazyFrame if kind == 'lazy' else pl.DataFrame)
    assert '__row' not in _visible(out).lower()
    assert 'extra' in _names(out) and 'id_x' in _names(out)


def test_a_pandas_rename_to_a_lent_name_is_the_tools_own():
    # '__row' renamed is found by its place, where the frame keeps its columns
    fc = _collection('pandas')
    with pytest.warns(NotACollectionWarning, match='plain pandas frame'):
        out = fc.rename(columns={'__row': 'r', 'name': 'lon'})
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ['id', 'lon', 'lon', 'lat', 't']


def test_a_data_column_renamed_to_the_row_numbers_is_kept():
    fc = _collection('pandas')
    with pytest.warns(NotACollectionWarning, match='plain pandas frame'):
        out = fc.rename(columns={'id': '__row'})
    # The user's column, renamed: the lent one is gone, found by its place
    assert list(out.columns) == ['__row', 'name', 'lon', 'lat', 't']
    assert out['__row'].tolist() == [x.properties['id'] for x in fc]


def test_a_pandas_row_renamed_among_other_changes_is_found_by_its_memory():
    fc = _collection('pandas')
    with pytest.warns(NotACollectionWarning):
        out = fc.pipe(lambda d: d.rename(columns={'__row': 'r'}).drop(columns='name'))
    assert list(out.columns) == ['id', 'lon', 'lat', 't']
    with pytest.warns(NotACollectionWarning):
        out = fc.pipe(lambda d: d.rename(columns={'__row': 'r', 'name': 'n'}).drop(columns='id'))
    assert list(out.columns) == ['n', 'lon', 'lat', 't']


def test_a_pandas_row_copied_is_found_by_its_values():
    # Where pandas copied it, the one int64 column of a new name holding its
    # values; id (0, 1, 2, ... too) had its name in the frame, so is kept
    fc = _collection('pandas')
    with pytest.warns(NotACollectionWarning):
        out = fc.pipe(lambda d: d.rename(columns={'__row': 'r'}).drop(columns='name').copy())
    assert list(out.columns) == ['id', 'lon', 'lat', 't']
    # Two of new names holding them: neither is dropped
    with pytest.warns(NotACollectionWarning):
        out = fc.pipe(lambda d: d.rename(columns={'__row': 'r', 'id': 'j'}).drop(columns='name').copy())
    assert list(out.columns) == ['j', 'r', 'lon', 'lat', 't']


def test_a_rename_of_a_lent_column_is_discarded():
    for kind, call in (
        ('eager', lambda fc: fc.rename({'lon': 'x'})),
        ('lazy', lambda fc: fc.rename({'lon': 'x', 'id': 'ID'})),
        ('pandas', lambda fc: fc.rename(columns={'lon': 'x', 't': 'when'})),
    ):
        fc = _collection(kind)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            out = call(fc)
        assert type(out) is FeatureCollection
        assert 'x' not in _names(out) and 'lon' in _names(out)
        assert [x.coordinate for x in out] == [x.coordinate for x in fc]


@pytest.mark.parametrize('kind', ['eager', 'lazy'])
def test_a_rename_that_changes_a_type_is_the_tools_own(kind):
    # '__row' renamed is found by its place, the frame keeping its columns
    fc = _collection(kind)
    with pytest.warns(NotACollectionWarning, match='plain Polars frame'):
        out = fc.select(pl.all().exclude('id').name.suffix('_x'), pl.col('id').cast(pl.Float64).name.suffix('_x'))
    assert isinstance(out, pl.LazyFrame if kind == 'lazy' else pl.DataFrame)
    assert '__row' not in _visible(out).lower() and '__gs' not in _visible(out)
    assert _names(out) == ['name_x', 'lon_x', 'lat_x', 't_x', 'id_x']


# ---------------------------------------------------------------- what a user sees of a collection


@pytest.mark.parametrize('kind', ['eager', 'lazy', 'pandas'])
def test_a_collections_display_never_shows_the_row_numbers(kind):
    fc = _collection(kind)
    if kind == 'pandas':
        chained = fc.query('id > 0').sort_values('name').assign(x=1)
    else:
        chained = fc.filter(pl.col('id') > 0).sort('name').with_columns(x=pl.lit(1))
    for col in (fc, chained, chained[1:3]):
        assert '__row' not in repr(col) + col._repr_html_()


@pytest.mark.filterwarnings('ignore::DeprecationWarning')  # profile, deprecated in Polars
def test_a_lazy_chains_summaries_are_planned_without_row_numbers():
    chained = _collection('lazy').filter(pl.col('id') > 0).sort('name').with_columns(x=pl.lit(1))
    assert '__row' not in chained.explain()
    assert '__row' not in _visible(chained.profile()[1])
    assert '__row' not in _visible(chained.count())


def test_a_lazy_inspect_prints_no_row_numbers():
    # inspect() prints the frame when its plan runs: on the unnumbered plan,
    # for a collection read from a LazyFrame (which keeps the row-order
    # check's columns) and after a chain
    frame = pl.DataFrame({'id': np.arange(5), 'lon': np.arange(5) * 1.5, 'lat': np.arange(5) * 0.5})
    fc = FeatureCollection.from_polars(frame.lazy(), lon_field='lon', lat_field='lat')
    chained = fc.filter(pl.col('id') > 0).sort('id', descending=True).with_columns(x=pl.lit(1))
    for col in (fc, chained):
        out = col.inspect()
        assert isinstance(out, pl.LazyFrame)
        printed = _stdout(out.collect)
        assert 'id' in printed and 'lon' in printed
        assert '__row' not in printed and '__gs_' not in printed


@pytest.mark.parametrize('kind', ['eager', 'pandas'])
def test_a_shape_put_back_adds_no_columns(kind):
    # A shape's properties carry its time as datetime_start and datetime_end,
    # and may carry a lent name; neither becomes a data column
    fc = _collection(kind)
    columns = _names(fc)
    fc[0] = fc[0]
    shape = fc[1]
    fc[1] = GeoPoint(shape.coordinate, dt=shape.dt, properties={**shape.properties, 'lon': 99.0})
    fc.append(GeoPoint(shape.coordinate, dt=shape.dt, properties=shape.properties))
    assert _names(fc) == columns
    assert fc[1].coordinate == shape.coordinate and fc[-1].properties == shape.properties


def test_a_lazy_plan_as_built_is_refused():
    chained = _collection('lazy').filter(pl.col('id') > 0)
    for call in (lambda x: x.serialize(), lambda x: x.explain(optimized=False)):
        with pytest.raises(TypeError, match=r'would show the plan as geostructures built it.*collect\(\) it first'):
            call(chained)
    assert '__row' not in chained.explain()
    assert '__row' not in chained.collect().lazy().filter(pl.col('id') > 1).explain()


@pytest.mark.parametrize('call', [
    lambda fc: fc.filter(items=['id', 'name']),
    lambda fc: fc.pipe(lambda d: d[['id', 'name']]),
    lambda fc: fc.filter(like='i'),
])
def test_a_users_column_holding_the_row_numbers_is_kept(call):
    # id is 0, 1, 2, ... as '__row' is; a name the frame had is never taken for it
    fc = _collection('pandas')
    with pytest.warns(NotACollectionWarning):
        out = call(fc)
    assert 'id' in out.columns and out['id'].tolist() == list(range(5))
    assert '__row' not in out.columns


@pytest.mark.filterwarnings('ignore::DeprecationWarning')  # approx_n_unique, deprecated in Polars
def test_a_lazy_summary_stays_lazy():
    chained = _collection('lazy').filter(pl.col('id') > 0).sort('name')
    out = chained.count()
    assert isinstance(out, pl.LazyFrame)
    assert '__row' not in out.explain()
    assert out.collect().row(0)[0] == 4
    assert chained.approx_n_unique().collect().width == 5

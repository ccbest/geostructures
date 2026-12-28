"""
STEP-2.md section 10, "nothing lent stays behind": '__row' is in the frame the
function given to pipe sees, and in nothing pipe gives back that is a frame or
a collection, nor in any output of the collection. On an eager Polars, a lazy
Polars and a pandas-held collection.
"""
# pylint: disable=protected-access
import contextlib
from datetime import datetime, timedelta, timezone
import warnings

import numpy as np
import pytest

from geostructures import FeatureCollection, GeoPoint
from geostructures._frame_calls import NotACollectionWarning
from tests.functions import lent_names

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
    if isinstance(value, FeatureCollection):
        # What it shows, its shapes' data, and each output it writes
        parts = [repr(value), value._repr_html_(), repr(value[:3].geoshapes), repr([x.properties for x in value])]
        parts += [_visible(out) for out in (
            value.to_polars(), value.to_polars(lazy=True), value.to_pandas(), value.to_geojson()
        )]
        return '\n'.join(parts)
    parts = [repr(value)]
    if isinstance(value, pl.LazyFrame):
        # (Its explain() text shows how the plan was built, '__row' included)
        value = value.collect()
        parts.append(repr(value))
    for name in ('columns', 'schema', 'dtypes', 'index'):
        with contextlib.suppress(Exception):
            parts.append(repr(list(getattr(value, name))))
    if isinstance(value, (pl.DataFrame, pd.DataFrame, pd.Series, pl.Series)):
        if hasattr(value, 'to_string'):
            parts.append(value.to_string())
        else:
            parts.append(str(value.to_dicts() if hasattr(value, 'to_dicts') else value.to_list()))
    return '\n'.join(parts)


KINDS = ('eager', 'lazy', 'pandas')

# (kind, label, call). label is only the test id
CALLS = [
    # The collection itself
    *[(k, 'repr', repr) for k in KINDS],
    *[(k, 'dir', dir) for k in KINDS],
    *[(k, 'itself', lambda fc: fc) for k in KINDS],
    *[(k, 'getitem', lambda fc: _raises(lambda: fc['__row'])) for k in ('eager', 'pandas')],
    ('lazy', 'collect', lambda fc: fc.collect()),
    ('eager', 'lazy', lambda fc: fc.lazy()),
    # The collections pipe gives
    *[(k, 'unchanged', lambda fc: fc.pipe(lambda d: d)) for k in KINDS],
    *[(k, 'head', lambda fc: fc.pipe(lambda d: d.head())) for k in KINDS],
    *[(k, 'sort', lambda fc: fc.pipe(lambda d: d.sort('name', descending=True))) for k in ('eager', 'lazy')],
    *[(k, 'with_columns', lambda fc: fc.pipe(lambda d: d.with_columns(x=1))) for k in ('eager', 'lazy')],
    *[(k, 'select', lambda fc: fc.pipe(lambda d: d.select('id', '__row'))) for k in ('eager', 'lazy')],
    *[(k, 'struct', lambda fc: fc.pipe(lambda d: d.with_columns(s=pl.struct(pl.all())))) for k in ('eager', 'lazy')],
    *[(k, 'copied', lambda fc: fc.pipe(lambda d: d.with_columns(mine=pl.col('__row')))) for k in ('eager', 'lazy')],
    ('lazy', 'collected chain', lambda fc: fc.pipe(lambda d: d.sort('name')).collect()),
    ('pandas', 'sort_values', lambda fc: fc.pipe(lambda d: d.sort_values('name', ascending=False))),
    ('pandas', 'assign', lambda fc: fc.pipe(lambda d: d.assign(x=1))),
    ('pandas', 'columns', lambda fc: fc.pipe(lambda d: d[['id', '__row']])),
    ('pandas', 'copied', lambda fc: fc.pipe(lambda d: d.assign(mine=d['__row']))),
    # The plain frames pipe gives, with a warning
    *[(k, 'dropped', lambda fc: fc.pipe(lambda d: d.drop('__row'))) for k in ('eager', 'lazy')],
    ('pandas', 'dropped', lambda fc: fc.pipe(lambda d: d.drop(columns='__row'))),
    *[(k, 'aggregate', lambda fc: fc.pipe(lambda d: d.select(pl.all().count()))) for k in ('eager', 'lazy')],
    *[(k, 'group_by', lambda fc: fc.pipe(lambda d: d.group_by('name').agg(pl.all()))) for k in ('eager', 'lazy')],
    ('pandas', 'groupby', lambda fc: fc.pipe(lambda d: d.groupby('name').count())),
    ('pandas', 'row', lambda fc: fc.pipe(lambda d: d.iloc[0])),
    # Renames of every column
    *[(k, 'suffix_all', lambda fc: fc.pipe(lambda d: d.select(pl.all().name.suffix('_x')))) for k in ('eager', 'lazy')],
    *[(k, 'rename_upper', lambda fc: fc.pipe(lambda d: d.rename(str.upper))) for k in ('eager', 'lazy')],
    ('pandas', 'add_suffix', lambda fc: fc.pipe(lambda d: d.add_suffix('_x'))),
    ('pandas', 'add_prefix', lambda fc: fc.pipe(lambda d: d.add_prefix('x_'))),
    ('pandas', 'rename_upper', lambda fc: fc.pipe(lambda d: d.rename(columns=str.upper))),
]


def _raises(func):
    """What a user sees of func: its result, or the type of the error it raised"""
    try:
        return func()
    except Exception as error:  # pylint: disable=broad-except
        return type(error).__name__


@pytest.mark.parametrize('kind,label,call', CALLS, ids=lambda x: x if isinstance(x, str) else '')
def test_row_never_leaks(kind, label, call):  # pylint: disable=unused-argument
    fc = _collection(kind)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        visible = _visible(call(fc)).lower()
    assert '__row' not in visible and '__gs_' not in visible


@pytest.mark.parametrize('kind', KINDS)
def test_the_function_sees_the_row_numbers_and_the_result_does_not(kind):
    seen = _collection(kind).pipe(
        lambda d: d.collect_schema().names() if hasattr(d, 'collect_schema') else list(d.columns)
    )
    assert '__row' in seen


# ---------------------------------------------------------------- renames


def _names(col):
    """A frame's columns, or a collection's data and lent ones"""
    if isinstance(col, FeatureCollection):
        return lent_names(col)
    return col.collect_schema().names() if isinstance(col, pl.LazyFrame) else list(col.columns)


RENAMES = [
    ('eager', lambda fc: fc.pipe(lambda d: d.rename(str.upper)), ['ID', 'NAME']),
    ('eager', lambda fc: fc.pipe(lambda d: d.select(pl.all().name.suffix('_x'))), ['id_x', 'name_x']),
    ('lazy', lambda fc: fc.pipe(lambda d: d.rename(str.upper)), ['ID', 'NAME']),
    ('lazy', lambda fc: fc.pipe(lambda d: d.select(pl.all().name.suffix('_x'))), ['id_x', 'name_x']),
    ('pandas', lambda fc: fc.pipe(lambda d: d.add_suffix('_x')), ['id_x', 'name_x']),
    ('pandas', lambda fc: fc.pipe(lambda d: d.add_prefix('x_')), ['x_id', 'x_name']),
    ('pandas', lambda fc: fc.pipe(lambda d: d.rename(columns=str.upper)), ['ID', 'NAME']),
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
        out = fc.pipe(lambda d: d.select(pl.all().name.suffix('_x'), pl.lit(1).alias('extra')))
    assert isinstance(out, pl.LazyFrame if kind == 'lazy' else pl.DataFrame)
    assert '__row' not in _visible(out).lower()
    assert 'extra' in _names(out) and 'id_x' in _names(out)


def test_a_pandas_rename_to_a_lent_name_is_the_tools_own():
    # '__row' renamed is found by its place, where the frame keeps its columns
    fc = _collection('pandas')
    with pytest.warns(NotACollectionWarning, match='plain pandas frame'):
        out = fc.pipe(lambda d: d.rename(columns={'__row': 'r', 'name': 'lon'}))
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ['id', 'lon', 'lon', 'lat', 't']


def test_a_data_column_renamed_to_the_row_numbers_is_kept():
    fc = _collection('pandas')
    with pytest.warns(NotACollectionWarning, match='plain pandas frame'):
        out = fc.pipe(lambda d: d.rename(columns={'id': '__row'}))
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


def test_a_pandas_row_copied_is_found_by_its_type():
    # Where pandas copied it, the column of a new name of '__row''s own type;
    # id (0, 1, 2, ... too) had its name in the frame, so is kept
    fc = _collection('pandas')
    with pytest.warns(NotACollectionWarning):
        out = fc.pipe(lambda d: d.rename(columns={'__row': 'r'}).drop(columns='name').copy())
    assert list(out.columns) == ['id', 'lon', 'lat', 't']
    # A data column renamed too, holding the same values, is data
    with pytest.warns(NotACollectionWarning):
        out = fc.pipe(lambda d: d.rename(columns={'__row': 'r', 'id': 'j'}).drop(columns='name').copy())
    assert list(out.columns) == ['j', 'lon', 'lat', 't']


def test_a_rename_of_a_lent_column_is_discarded():
    for kind, call in (
        ('eager', lambda fc: fc.pipe(lambda d: d.rename({'lon': 'x'}))),
        ('lazy', lambda fc: fc.pipe(lambda d: d.rename({'lon': 'x', 'id': 'ID'}))),
        ('pandas', lambda fc: fc.pipe(lambda d: d.rename(columns={'lon': 'x', 't': 'when'}))),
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
        out = fc.pipe(lambda d: d.select(pl.all().exclude('id').name.suffix('_x'), pl.col('id').cast(pl.Float64).name.suffix('_x')))
    assert isinstance(out, pl.LazyFrame if kind == 'lazy' else pl.DataFrame)
    assert '__row' not in _visible(out).lower() and '__gs' not in _visible(out)
    assert _names(out) == ['name_x', 'lon_x', 'lat_x', 't_x', 'id_x']


# ---------------------------------------------------------------- what a user sees of a collection


@pytest.mark.parametrize('kind', ['eager', 'lazy', 'pandas'])
def test_a_collections_display_never_shows_the_row_numbers(kind):
    fc = _collection(kind)
    if kind == 'pandas':
        chained = fc.pipe(lambda d: d.query('id > 0').sort_values('name').assign(x=1))
    else:
        chained = fc.pipe(lambda d: d.filter(pl.col('id') > 0).sort('name').with_columns(x=pl.lit(1)))
    for col in (fc, chained, chained[1:3]):
        assert '__row' not in repr(col) + col._repr_html_()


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


@pytest.mark.parametrize('call', [
    lambda fc: fc.pipe(lambda d: d.filter(items=['id', 'name'])),
    lambda fc: fc.pipe(lambda d: d[['id', 'name']]),
    lambda fc: fc.pipe(lambda d: d.filter(like='i')),
])
def test_a_users_column_holding_the_row_numbers_is_kept(call):
    # id is 0, 1, 2, ... as '__row' is; a name the frame had is never taken for it
    fc = _collection('pandas')
    with pytest.warns(NotACollectionWarning):
        out = call(fc)
    assert 'id' in out.columns and out['id'].tolist() == list(range(5))
    assert '__row' not in out.columns

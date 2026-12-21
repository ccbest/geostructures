"""
The light table's faster builder, the light table into Polars and pandas and
back, the object-column rule, and Polars and pandas without pyarrow
(phase 3.3a; S3-1 design note sections 2.10 and 4, items 2, 3 and 12)
"""

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import math
import sys
import warnings
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from geostructures import Coordinate, FeatureCollection, GeoPoint
from geostructures import _light_frames, _polars_io
from geostructures._light_frames import (
    light_to_pandas, light_to_polars, pandas_to_light, polars_series, polars_to_light,
)
from geostructures._light_table import _MISSING, LightTable, _column, _fast_column

pl = pytest.importorskip('polars')
pd = pytest.importorskip('pandas')
from polars.testing import assert_series_equal  # noqa: E402

PARIS = ZoneInfo('Europe/Paris')
T = datetime(2024, 1, 1, 12, tzinfo=timezone.utc)
PANDAS_3 = int(pd.__version__.split('.')[0]) >= 3


def _same(a, b) -> bool:
    """Equal values of the same types, all the way down (1, 1.0 and True are not the same)"""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and math.isnan(a):
        return math.isnan(b)
    return a == b


def _equal(a, b) -> bool:
    """Equal values, NaN equal to NaN, of any type"""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


# Section 2.10's kinds: name, values, the light table's dtype, the Polars
# dtype, whether each value comes back from Polars the same (value and type),
# and whether it comes back from pandas the same
KINDS = [
    ('strings, one missing', ['a', 'b', None, 'd'], 'T', pl.String, True, True),
    ('floats', [1.5, 2.5, float('nan'), 4.0], 'float64', pl.Float64, True, False),
    ('ints', [1, 2, 3, 4], 'int64', pl.Int64, True, True),
    ('bools', [True, False, True, True], 'bool', pl.Boolean, True, True),
    ('int with a missing value', [1, None, 3, 4], 'object', pl.Int64, True, True),
    ('bool with a missing value', [True, None, False, True], 'object', pl.Boolean, True, True),
    ('ints and floats', [1, 2.5, 3, 4], 'object', pl.Float64, False, True),
    ('float holding NaN and None', [1.5, float('nan'), None, 4.0], 'object', pl.Float64, True, True),
    ('naive datetimes', [datetime(2024, 1, 1), None, datetime(2024, 1, 2), datetime(2024, 1, 3)],
     'datetime64[us]', pl.Datetime('us'), True, True),
    ('zoned datetimes, one zone', [T, T + timedelta(hours=1), None, T], 'object', pl.Datetime('us', 'UTC'), True, True),
    ('zoned datetimes, two zones', [T, T.astimezone(PARIS), T, T], 'object', pl.Datetime('us', 'UTC'), True, True),
    ('ints outside int64', [1, 2 ** 70, 3, 4], 'object', pl.Int128, True, True),
    ('only None', [None, None, None, None], 'object', pl.Null, True, True),
    ('lists', [['a', 'b'], ['c'], None, []], 'object', pl.List(pl.String), True, True),
    ('dicts, same keys', [{'s': 'ais', 'q': 1}, {'s': 'x', 'q': 2}, None, {'s': 'y', 'q': 3}],
     'object', pl.Struct({'s': pl.String, 'q': pl.Int64}), True, True),
    ('dicts, different keys', [{'s': 'ais'}, {'q': 2}, None, {'s': 'y', 'q': [1]}], 'object', pl.Object, True, True),
    ('ints and strings', [1, 'x', 3, 'y'], 'object', pl.Object, True, True),
    ('numpy scalars', [np.float32(1.5), np.float32(2.5), np.float32(3.5), np.float32(4.5)],
     'object', pl.Float32, False, True),
]
IDS = [x[0] for x in KINDS]


def _table(values) -> LightTable:
    return LightTable.from_rows([{'x': v} for v in values])


def _hidden(columns) -> bool:
    return any(str(x).startswith(('__row', '__gs_')) for x in columns)


# ---------------------------------------------------------------- item 1: the faster builder


def _today(rows) -> LightTable:
    """LightTable.from_rows as it was before 3.3a: every column through _column"""
    rows = list(rows)
    columns, present, nan_is_none = {}, {}, set()
    for name in dict.fromkeys(key for row in rows for key in row):
        values, mask, nan_none = _column([row.get(name, _MISSING) for row in rows])
        columns[name] = values
        if mask is not None:
            present[name] = mask
        if nan_none:
            nan_is_none.add(name)
    return LightTable(columns, present, len(rows), frozenset(nan_is_none))


def _identical(a: LightTable, b: LightTable) -> None:
    assert a.columns == b.columns and len(a) == len(b)
    for name in a.columns:
        x, y = a.frame[name], b.frame[name]
        assert x.dtype == y.dtype, name
        if x.dtype.kind in 'fM':
            assert np.array_equal(x, y, equal_nan=True), name
        else:
            assert all(_same(p, q) for p, q in zip(x.tolist(), y.tolist())), name
    assert a._present.keys() == b._present.keys()
    assert all(np.array_equal(a._present[x], b._present[x]) for x in a._present)
    assert a._nan_is_none == b._nan_is_none
    assert all(_same(a[i], b[i]) for i in range(len(a)))


@pytest.mark.parametrize('values', [x[1] for x in KINDS] + [
    [2 ** 63 - 1, -2 ** 63], [1, 2 ** 63], [1, -2 ** 63 - 1], [1.0, float('nan')], [True, 1], [1, 1.0],
    [np.float64(1.0), 2.0], [float('nan')] * 3, ['a', 'b'], [datetime(2024, 1, 1, tzinfo=PARIS)],
], ids=IDS + ['int64 bounds', 'above int64', 'below int64', 'float NaN', 'bool and int', 'int and float',
               'numpy float', 'all NaN', 'strings', 'zoned'])
def test_the_faster_builder_is_identical_to_todays(values):
    rows = [{'x': v} for v in values]
    _identical(LightTable.from_rows(rows), _today(rows))
    # With a key some rows lack, too
    rows = rows + [{}, {'y': 1}]
    _identical(LightTable.from_rows(rows), _today(rows))


def test_the_faster_builder_on_geojson_like_rows():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(2000):
        row = {'name': f'f{i % 7}', 'speed': float(rng.random()), 'count': int(i), 'flag': bool(i % 2)}
        if i % 3:
            row['maybe'] = None if i % 5 == 0 else float(i)
        if i % 11 == 0:
            row['tags'] = {'k': i}
        rows.append(row)
    _identical(LightTable.from_rows(rows), _today(rows))


@pytest.mark.parametrize('values, dtype', [
    ([1.5, 2.5], np.float64), (['a', 'b'], 'T'), ([True, False], bool), ([1, 2], np.int64),
])
def test_fast_column_makes_a_complete_one_type_column_in_one_call(values, dtype):
    out, mask, nan_none = _fast_column(values)
    assert out.dtype.kind == 'T' if dtype == 'T' else out.dtype == dtype
    assert mask is None and nan_none is False and out.tolist() == values


# ---------------------------------------------------------------- item 3: the light table into Polars and back


@pytest.mark.parametrize('name, values, light, dtype, back, _', KINDS, ids=IDS)
def test_light_table_to_polars_and_back(name, values, light, dtype, back, _):
    table = _table(values)
    assert table.frame['x'].dtype.kind == 'T' if light == 'T' else str(table.frame['x'].dtype) == light
    frame = light_to_polars(table)
    assert frame.columns == ['x'] and frame.height == len(values)
    assert frame['x'].dtype == dtype
    # Every value stays equal in the Polars type
    assert all(_equal(a, b) for a, b in zip(frame['x'].to_list(), values))
    again = polars_to_light(frame)
    rows = [{'x': v} for v in values]
    assert all(_same(again[i], rows[i]) for i in range(len(rows))) is back
    assert all(_equal(again[i]['x'], rows[i]['x']) for i in range(len(rows)))
    assert not _hidden(frame.columns)


def test_light_table_to_polars_cases_back_is_not_the_same_type():
    """Where the 2.10 table says "no": equal values of another type"""
    again = polars_to_light(light_to_polars(_table([1, 2.5])))
    assert type(again[0]['x']) is float
    again = polars_to_light(light_to_polars(_table([np.float32(1.5)])))
    assert type(again[0]['x']) is float
    again = polars_to_light(light_to_polars(_table([T.astimezone(PARIS), T])))
    assert again[0]['x'] == T and again[0]['x'].utcoffset() == timedelta(0)


def test_light_table_to_polars_a_key_some_rows_lack_is_none():
    rows = [{'a': 1}, {'b': 2}, {'a': None}]
    frame = light_to_polars(LightTable.from_rows(rows))
    assert frame.to_dicts() == [{'a': 1, 'b': None}, {'a': None, 'b': 2}, {'a': None, 'b': None}]
    again = polars_to_light(frame)
    assert again[0] == {'a': 1, 'b': None} and again[2] == {'a': None, 'b': None}
    rows = [{'s': 'x', 'd': datetime(2024, 1, 1), 'i': 1, 'b': True}, {}]
    frame = light_to_polars(LightTable.from_rows(rows))
    assert frame.dtypes == [pl.String, pl.Datetime('us'), pl.Int64, pl.Boolean]
    assert frame.row(1) == (None, None, None, None)


@pytest.mark.parametrize('rows', [
    [{'s': None}, {'s': 'a'}],
    [{}, {'s': 'a'}],
    [{}, {'s': 'a'}, {'s': None}],
])
def test_light_table_to_polars_strings_whose_first_value_is_missing(rows):
    frame = light_to_polars(LightTable.from_rows(rows))
    assert frame['s'].dtype == pl.String
    assert frame['s'].to_list() == [row.get('s') for row in rows]
    shapes = [GeoPoint(Coordinate(1.0, 2.0), properties=row) for row in rows]
    assert FeatureCollection(shapes).to_polars()['s'].dtype == pl.String


def test_light_table_to_polars_float_missing_and_nan():
    rows = [{'f': 1.0}, {}, {'f': float('nan')}, {'g': 1.0}, {'g': None}]
    frame = light_to_polars(LightTable.from_rows(rows))
    # An absent key is null; NaN stays NaN; a None is null
    assert frame['f'].is_null().to_list() == [False, True, False, True, True]
    assert math.isnan(frame['f'][2])
    assert frame['g'].to_list() == [None, None, None, 1.0, None]


@pytest.mark.parametrize('values, dtype', [
    ([1, 2 ** 53, 0.5, None], pl.Float64),
    ([1, 2 ** 70, None], pl.Int128),
    ([-(2 ** 53), 0.5], pl.Float64),
    ([1, 2 ** 53 + 1, 0.5], pl.Object),
    ([2 ** 130, 1], pl.Object),
    ([[1], [2.5]], pl.Object),
    ([[1], ['a']], pl.Object),
    ([(1, 2), (3, 4)], pl.Object),
    ([object(), object()], pl.Object),
    ([True, 1], pl.Object),
    ([datetime(2024, 1, 1), T], pl.Object),
    ([date(2024, 1, 1), None], pl.Date),
    ([timedelta(1), None], pl.Duration('us')),
    ([Decimal('1.5'), None], pl.Decimal),
])
def test_light_table_to_polars_object_rule(values, dtype):
    frame = light_to_polars(_table(values))
    if dtype == pl.Decimal:
        assert isinstance(frame['x'].dtype, pl.Decimal)
    else:
        assert frame['x'].dtype == dtype
    assert all(_equal(a, b) for a, b in zip(frame['x'].to_list(), values))


def test_light_table_to_polars_decimals_with_nan_or_infinity_are_object():
    # Polars panicked on them (QA 3.3a L4)
    values = [Decimal('NaN'), Decimal('-Infinity'), Decimal('1.5'), None]
    frame = light_to_polars(_table(values))
    assert frame['x'].dtype == pl.Object
    assert frame['x'][0].is_nan() and frame['x'].to_list()[1:] == values[1:]
    shapes = [GeoPoint(Coordinate(1.0, 2.0), properties={'d': x}) for x in values]
    assert FeatureCollection(shapes).to_polars()['d'].to_list()[1:] == values[1:]


class _Str(str):
    """A subclass of str"""


NAN = float('nan')
# QA M1: values that stay equal in a typed column, as main typed them
TYPED_AGAIN = [
    ([np.float64(1.5), np.float64('nan')], pl.Float64),
    ([np.float32('nan'), None], pl.Float32),
    ([np.float64(1.5), 2.5, None], pl.Float64),
    ([np.float32(1.5), 0.1], pl.Float64),
    ([np.int64(1), 2, None], pl.Int64),
    ([np.int64(1), 2.5], pl.Float64),
    ([np.bool_(True), False, None], pl.Boolean),
    ([[1.0, NAN], [2.0]], pl.List(pl.Float64)),
    ([{'a': NAN}, {'a': 1.0}], pl.Struct({'a': pl.Float64})),
    (['a', _Str('b'), None], pl.String),
    ([np.array([1, 2]), np.array([3])], pl.List(pl.Int64)),
]


@pytest.mark.parametrize('values, dtype', TYPED_AGAIN, ids=[str(x[0]) for x in TYPED_AGAIN])
def test_the_rule_types_numpy_scalars_nan_and_subclasses(values, dtype):
    for out in (light_to_polars(_table(values))['x'], _listed(values).to_polars()['x']):
        assert out.dtype == dtype
        assert _light_frames._equal(out.to_list(), [x.tolist() if isinstance(x, np.ndarray) else x for x in values])


@pytest.mark.parametrize('a, b, equal', [
    ([1.0, NAN], [1.0, float('nan')], True),
    ({'a': [NAN]}, {'a': [float('nan')]}, True),
    ({'a': 1}, {'b': 1}, False),
    ((1, 2), [1, 2], False),
    ([1, 2], [1], False),
    (np.array([1, 2]), [1, 2], True),
    (np.array([1, 2]), np.array([1, 3]), False),
    (1, 1.0, True),
    (1, 2, False),
    (NAN, 1.0, False),
    ([True], [1], False),
    ({'a': 1.0}, {'a': True}, False),
    (np.bool_(True), True, True),
])
def test_equal_is_nan_aware_all_the_way_down(a, b, equal):
    assert _light_frames._equal(a, b) is equal


def test_equal_without_one_answer_is_false():
    class _Odd:
        def __eq__(self, other):
            raise TypeError('no answer')

    assert _light_frames._equal(_Odd(), 1) is False


def test_the_rule_gives_object_where_a_numpy_value_would_change():
    out = light_to_polars(_table([np.int64(2 ** 60), 0.5]))
    assert out['x'].dtype == pl.Object
    # Polars would make these one type that changes a value
    assert light_to_polars(_table([np.int32(1), 'a']))['x'].dtype == pl.Object
    assert light_to_polars(_table([date(2024, 1, 1), datetime(2024, 1, 1)]))['x'].dtype == pl.Object
    # A bool and an int are not the same value, inside a list too
    values = [[True], [1]]
    for out in (light_to_polars(_table(values)), _listed(values).to_polars()):
        assert out['x'].dtype == pl.Object
    again = polars_to_light(light_to_polars(_table(values)))
    assert all(_same(again[i]['x'], v) for i, v in enumerate(values))


class _Pytz(timezone.__base__):  # type: ignore[name-defined]
    """A zone that names itself as pytz's do"""
    zone = 'Europe/Paris'

    def utcoffset(self, dt):
        return PARIS.utcoffset(dt.replace(tzinfo=None))

    def dst(self, dt):
        return PARIS.dst(dt.replace(tzinfo=None))

    def tzname(self, dt):
        return 'Paris'


@pytest.mark.parametrize('tz, zone', [
    (timezone.utc, 'UTC'),
    (timezone(timedelta(hours=-5, minutes=-30)), '-05:30'),
    (_Pytz(), 'Europe/Paris'),
])
def test_light_table_to_polars_zone_names(tz, zone):
    assert _light_frames._zone_name(datetime(2024, 1, 1, tzinfo=tz)) == zone
    values = [datetime(2024, 1, 1, 12, tzinfo=tz), None]
    frame = light_to_polars(_table(values))
    assert frame['x'].to_list()[0] == values[0]


def test_light_table_to_polars_zone_polars_does_not_know_is_utc():
    class _Unknown(timezone.__base__):  # type: ignore[name-defined]
        key = 'Not/AZone'

        def utcoffset(self, dt):
            return timedelta(hours=2)

        def dst(self, dt):
            return timedelta(0)

    value = datetime(2024, 1, 1, 12, tzinfo=_Unknown())
    frame = light_to_polars(_table([value]))
    assert frame['x'].dtype == pl.Datetime('us', 'UTC') and frame['x'][0] == value


def test_light_table_to_polars_one_named_zone_keeps_it():
    values = [datetime(2024, 1, 1, tzinfo=PARIS), None, datetime(2024, 7, 1, tzinfo=PARIS)]
    frame = light_to_polars(_table(values))
    assert frame['x'].dtype == pl.Datetime('us', 'Europe/Paris')
    assert all(_same(a, b) for a, b in zip(frame['x'].to_list(), values))


def test_light_table_to_polars_without_rows_or_columns():
    assert light_to_polars(LightTable({}, {}, 3)).shape == (3, 0)
    assert light_to_polars(LightTable.from_rows([])).shape == (0, 0)


def test_polars_series_of_one_column():
    values, mask, nan_none = _fast_column([1.0, _MISSING, None])
    assert polars_series(pl, 'v', values, mask, nan_none).to_list() == [1.0, None, None]


# ---------------------------------------------------------------- the light table into pandas and back


@pytest.mark.parametrize('name, values, light, _, __, back', KINDS, ids=IDS)
def test_light_table_to_pandas_and_back(name, values, light, _, __, back):
    table = _table(values)
    frame = light_to_pandas(table)
    assert frame.columns.tolist() == ['x'] and len(frame) == len(values)
    assert isinstance(frame.index, pd.RangeIndex)
    kind = table.frame['x'].dtype.kind
    if kind == 'O':
        # pandas keeps every object column as object, its values as they are
        assert frame['x'].dtype == object
        assert all(_same(a, b) for a, b in zip(frame['x'].tolist(), values))
    elif kind == 'T':
        assert pd.api.types.is_string_dtype(frame['x'].dtype)
        assert str(frame['x'].dtype) == ('str' if PANDAS_3 else 'object')
    else:
        assert frame['x'].dtype == table.frame['x'].dtype
    again = pandas_to_light(frame)
    rows = [{'x': v} for v in values]
    assert all(_same(again[i], rows[i]) for i in range(len(rows))) is back
    assert not _hidden(frame.columns)


def test_light_table_to_pandas_float_nan_comes_back_as_none():
    """Where the 2.10 table says "no": in pandas NaN is a missing value"""
    again = pandas_to_light(light_to_pandas(_table([1.5, float('nan')])))
    assert again[1] == {'x': None}


def test_light_table_to_pandas_a_key_some_rows_lack_is_missing():
    rows = [{'a': 1, 's': 'x', 'f': 1.0}, {'b': 2}, {'a': None}]
    frame = light_to_pandas(LightTable.from_rows(rows))
    assert frame['a'].tolist() == [1, None, None]
    assert frame['b'].tolist() == [None, 2, None]
    assert frame['s'].isna().tolist() == [False, True, True]
    assert frame['f'].isna().tolist() == [False, True, True]
    again = pandas_to_light(frame)
    assert again[1] == {'a': None, 's': None, 'f': None, 'b': 2}


def test_light_table_to_pandas_copies():
    table = _table([1.0, 2.0])
    frame = light_to_pandas(table)
    frame.loc[0, 'x'] = 9.0
    assert table[0] == {'x': 1.0}


def test_light_table_to_pandas_without_rows_or_columns():
    assert light_to_pandas(LightTable({}, {}, 3)).shape == (3, 0)
    assert light_to_pandas(LightTable.from_rows([])).shape == (0, 0)


# ---------------------------------------------------------------- a frame into a light table


def _as_rows(frame) -> LightTable:
    """What polars_to_light and pandas_to_light give: from_rows of the values as Python ones"""
    return LightTable.from_rows(frame.to_dicts())


def test_polars_to_light_is_from_rows_of_its_values():
    frame = pl.DataFrame({
        'f': [1.0, 2.0, 3.0], 'f_null': [1.0, None, 3.0], 'f_nan_null': [1.0, float('nan'), None],
        'f32': pl.Series([1.0, 2.0, None], dtype=pl.Float32), 'all_null': pl.Series([None] * 3, dtype=pl.Float64),
        'i': [1, 2, 3], 'i_null': [1, None, 3], 'i8': pl.Series([1, 2, 3], dtype=pl.Int8),
        'u64': pl.Series([1, 2, 2 ** 63], dtype=pl.UInt64), 'u64_small': pl.Series([1, 2, 3], dtype=pl.UInt64),
        'i128': pl.Series([1, 2 ** 70, 3], dtype=pl.Int128),
        'b': [True, False, True], 'b_null': [True, None, False],
        's': ['a', None, 'c'], 's_null': pl.Series([None] * 3, dtype=pl.String),
        'cat': pl.Series(['a', None, 'b'], dtype=pl.Categorical),
        'dt': [datetime(2024, 1, 1), None, datetime(2024, 1, 2)],
        'dt_ns': pl.Series([datetime(2024, 1, 1), None, datetime(2024, 1, 2)], dtype=pl.Datetime('ns')),
        'dt_null': pl.Series([None] * 3, dtype=pl.Datetime('us')),
        'dtz': pl.Series([T, None, T], dtype=pl.Datetime('us', 'Europe/Paris')),
        'd': [date(2024, 1, 1), None, date(2024, 1, 2)],
        'lst': [[1], None, [2, 3]], 'st': [{'a': 1}, None, {'a': 2}],
        'obj': pl.Series([1, 'x', None], dtype=pl.Object), 'null': [None, None, None],
    })
    _identical(polars_to_light(frame), _as_rows(frame))
    assert polars_to_light(pl.DataFrame()).columns == []
    assert len(polars_to_light(pl.DataFrame(height=2))) == 2


def _pandas_frame():
    return pd.DataFrame({
        'f': [1.0, 2.0, 3.0], 'f_nan': [1.0, np.nan, 3.0], 'f_all_nan': [np.nan] * 3,
        'f32': np.array([1.0, 2.0, 3.0], dtype=np.float32),
        'i': [1, 2, 3], 'u64': np.array([1, 2, 2 ** 63], dtype=np.uint64), 'i8': np.array([1, 2, 3], dtype=np.int8),
        'b': [True, False, True], 'Int64': pd.array([1, None, 3], dtype='Int64'),
        'boolean': pd.array([True, None, False], dtype='boolean'),
        's': pd.array(['a', None, 'c'], dtype='string'), 's_obj': pd.Series(['a', None, 'c'], dtype=object),
        'cat': pd.Series(['a', None, 'b'], dtype='category'),
        'dt': pd.to_datetime(['2024-01-01', None, '2024-01-02']).as_unit('ns'),
        'dt_all_nat': pd.Series([pd.NaT] * 3, dtype='datetime64[us]'),
        'dtz': pd.to_datetime(['2024-01-01', None, '2024-01-02']).tz_localize('Europe/Paris'),
        'obj': pd.Series([1, 'x', None], dtype=object), 'obj_nan': pd.Series([1.0, np.nan, None], dtype=object),
        'lst': pd.Series([[1], None, [2]], dtype=object),
    }, index=[10, 11, 12])


def test_pandas_to_light_is_from_rows_of_its_values():
    frame = _pandas_frame()
    table = pandas_to_light(frame)
    rows = []
    for i in range(len(frame)):
        row = {}
        for name in frame.columns:
            value = frame[name].iloc[i]
            if frame[name].dtype != object and pd.isna(value):
                value = None
            elif isinstance(value, pd.Timestamp):
                value = value.to_pydatetime()
            elif isinstance(value, np.generic):
                value = value.item()
            row[name] = value
        rows.append(row)
    _identical(table, LightTable.from_rows(rows))
    assert table[1]['dtz'] is None and table[0]['dtz'] == datetime(2024, 1, 1, tzinfo=PARIS)
    assert type(table[0]['dt']) is datetime and table[0]['s'] == 'a' and table[1]['s'] is None
    assert table[1]['obj_nan'] != table[1]['obj_nan']  # an object column's NaN is kept
    assert pandas_to_light(pd.DataFrame()).columns == []


# ---------------------------------------------------------------- to_polars on a collection without a frame


def _listed(values, lacking=False):
    shapes = [GeoPoint(Coordinate(1.0, 2.0), properties={'x': v}) for v in values]
    if lacking:
        shapes.append(GeoPoint(Coordinate(3.0, 4.0), properties={'y': 1}))
    return FeatureCollection(shapes)


@pytest.mark.parametrize('name, values, _, dtype, __, ___', KINDS, ids=IDS)
def test_to_polars_on_a_list_built_collection_works_for_every_kind(name, values, _, dtype, __, ___):
    for lacking in (False, True):
        out = _listed(values, lacking).to_polars()
        assert out['x'].dtype == dtype
        got = out['x'].to_list()
        assert all(_equal(a, b) for a, b in zip(got, values))
        if lacking:
            assert got[-1] is None and out['y'].to_list() == [None] * len(values) + [1]
        assert not _hidden(out.columns)
    # The shapes keep their own values
    fc = _listed(values)
    fc.to_polars()
    assert all(_same(x.properties['x'], v) for x, v in zip(fc, values))


def test_to_polars_mixed_zones_and_ints_with_strings():
    fc = _listed([T, T.astimezone(PARIS)])
    assert fc.to_polars()['x'].dtype == pl.Datetime('us', 'UTC')
    assert _listed([1, 'a']).to_polars()['x'].dtype == pl.Object
    out = _listed([3, 3.5]).to_polars()
    assert out['x'].dtype == pl.Float64 and out['x'].to_list() == [3.0, 3.5]


def test_to_polars_include_properties_on_a_list_built_collection():
    fc = FeatureCollection([GeoPoint(Coordinate(1.0, 2.0), properties={'a': 1, 'b': 'x'})])
    out = fc.to_polars(include_properties=['b', 'missing'])
    assert out.columns[:2] == ['b', 'missing'] and out['missing'].to_list() == [None]


# ---------------------------------------------------------------- item 4: Polars and pandas without pyarrow


@pytest.fixture(params=['absent', 'present'])
def pyarrow(request, monkeypatch):
    """Runs a test with the tools' own conversion (pyarrow) and without it (numpy)"""
    if request.param == 'present':
        pytest.importorskip('pyarrow')
    monkeypatch.setattr(_polars_io, '_pyarrow', lambda: request.param == 'present')
    return request.param


def _ns(values, unit='ns'):
    return pd.Series(pd.to_datetime(values)).dt.as_unit(unit)


# A pandas column, and the Polars column pyarrow makes of it
PANDAS_TO_POLARS = [
    ('float NaN is null', pd.Series([1.0, np.nan, 3.0]), pl.Series([1.0, None, 3.0])),
    ('float32', pd.Series([1.0, np.nan], dtype='float32'), pl.Series([1.0, None], dtype=pl.Float32)),
    ('int', pd.Series([1, 2]), pl.Series([1, 2])),
    ('int8', pd.Series([1, 2], dtype='int8'), pl.Series([1, 2], dtype=pl.Int8)),
    ('uint64', pd.Series([1, 2 ** 63], dtype='uint64'), pl.Series([1, 2 ** 63], dtype=pl.UInt64)),
    ('bool', pd.Series([True, False]), pl.Series([True, False])),
    ('Int64', pd.Series([1, None], dtype='Int64'), pl.Series([1, None])),
    ('boolean', pd.Series([True, None], dtype='boolean'), pl.Series([True, None])),
    ('Float64', pd.Series([1.0, None], dtype='Float64'), pl.Series([1.0, None])),
    ('strings, object', pd.Series(['a', None], dtype=object), pl.Series(['a', None])),
    ('strings, string', pd.Series(['a', None], dtype='string'), pl.Series(['a', None])),
    ('category', pd.Series(['a', None, 'b'], dtype='category'), pl.Series(['a', None, 'b'], dtype=pl.Categorical)),
    ('category, ordered', pd.Series(pd.Categorical(['b', 'a', None], categories=['b', 'a'], ordered=True)),
     pl.Series(['b', 'a', None], dtype=pl.Categorical)),
    ('category of ints', pd.Series([1, None, 2], dtype='category'), pl.Series([1, None, 2])),
    ('datetime ns', _ns(['2024-01-01', None]), pl.Series([datetime(2024, 1, 1), None], dtype=pl.Datetime('ns'))),
    ('datetime us', _ns(['2024-01-01', None], 'us'), pl.Series([datetime(2024, 1, 1), None], dtype=pl.Datetime('us'))),
    ('datetime ms', _ns(['2024-01-01', None], 'ms'), pl.Series([datetime(2024, 1, 1), None], dtype=pl.Datetime('ms'))),
    ('datetime s', _ns(['2024-01-01', None], 's'), pl.Series([datetime(2024, 1, 1), None], dtype=pl.Datetime('ms'))),
    ('zoned ns', _ns(['2024-01-01', None]).dt.tz_localize('Europe/Paris'),
     pl.Series([datetime(2024, 1, 1, tzinfo=PARIS), None], dtype=pl.Datetime('ns', 'Europe/Paris'))),
    ('zoned us', _ns(['2024-01-01', None], 'us').dt.tz_localize('UTC'),
     pl.Series([datetime(2024, 1, 1, tzinfo=timezone.utc), None], dtype=pl.Datetime('us', 'UTC'))),
    ('timedelta ns', pd.Series(pd.to_timedelta([1, None], unit='s')).dt.as_unit('ns'),
     pl.Series([timedelta(seconds=1), None], dtype=pl.Duration('ns'))),
    ('timedelta us', pd.Series(pd.to_timedelta([1, None], unit='s')).dt.as_unit('us'),
     pl.Series([timedelta(seconds=1), None], dtype=pl.Duration('us'))),
    ('Int8', pd.Series([1, None], dtype='Int8'), pl.Series([1, None], dtype=pl.Int8)),
    ('UInt32', pd.Series([1, None], dtype='UInt32'), pl.Series([1, None], dtype=pl.UInt32)),
    ('Float32', pd.Series([1.0, None], dtype='Float32'), pl.Series([1.0, None], dtype=pl.Float32)),
    ('Int16, complete', pd.Series([1, 2], dtype='Int16'), pl.Series([1, 2], dtype=pl.Int16)),
    ('object ints', pd.Series([1, None], dtype=object), pl.Series([1, None])),
    ('object ints and floats', pd.Series([1, 2.5, None], dtype=object), pl.Series([1.0, 2.5, None])),
    ('object float NaN and None', pd.Series([1.0, np.nan, None], dtype=object), pl.Series([1.0, None, None])),
    ('object lists', pd.Series([[1], None, [2, 3]], dtype=object), pl.Series([[1], None, [2, 3]])),
    ('object dicts', pd.Series([{'a': 1}, None, {'a': 2}], dtype=object), pl.Series([{'a': 1}, None, {'a': 2}])),
    ('object dicts, different keys', pd.Series([{'a': 1}, None, {'b': 2}], dtype=object),
     pl.Series([{'a': 1, 'b': None}, None, {'a': None, 'b': 2}])),
    ('object dates', pd.Series([date(2024, 1, 1), None], dtype=object), pl.Series([date(2024, 1, 1), None])),
    ('object only None', pd.Series([None, None], dtype=object), pl.Series([None, None], dtype=pl.String)),
]


@pytest.mark.parametrize('name, column, expected', PANDAS_TO_POLARS, ids=[x[0] for x in PANDAS_TO_POLARS])
def test_pandas_to_polars_as_pyarrow_makes_it(pyarrow, name, column, expected):
    out = _polars_io._from_pandas(pl, column.to_frame('x'), ['x'])['x']
    assert_series_equal(out, expected.alias('x'), categorical_as_str=True)


def test_pandas_to_polars_without_pyarrow_where_pyarrow_cannot(monkeypatch):
    """pyarrow refuses these; the numpy path keeps every value"""
    monkeypatch.setattr(_polars_io, '_pyarrow', lambda: False)
    frame = pd.DataFrame({
        'mixed': pd.Series([1, 'x'], dtype=object),
        'big': pd.Series([2 ** 70, None], dtype=object),
        'dicts, nested different': pd.Series([{'a': 1}, {'a': {'b': 1}}], dtype=object),
        'ints beyond 2**53 and floats': pd.Series([2 ** 60 + 1, 0.5], dtype=object),
    })
    out = _polars_io._from_pandas(pl, frame, list(frame.columns))
    assert out['mixed'].dtype == pl.Object and out['mixed'].to_list() == [1, 'x']
    assert out['big'].dtype == pl.Int128 and out['big'].to_list() == [2 ** 70, None]
    assert out['dicts, nested different'].dtype == pl.Object
    assert out['dicts, nested different'].to_list() == [{'a': 1}, {'a': {'b': 1}}]
    assert out['ints beyond 2**53 and floats'].dtype == pl.Object


def _pandas_series(values, dtype=None):
    return pd.Series(values, dtype=dtype, name='x')


# A Polars column, and the pandas column pyarrow makes of it
POLARS_TO_PANDAS = [
    ('float null and NaN', pl.Series([1.0, None, float('nan')]), _pandas_series([1.0, np.nan, np.nan])),
    ('float32', pl.Series([1.0, None], dtype=pl.Float32), _pandas_series([1.0, np.nan], 'float32')),
    ('int', pl.Series([1, 2]), _pandas_series([1, 2])),
    ('int with null', pl.Series([1, None]), _pandas_series([1.0, np.nan])),
    ('uint8 with null', pl.Series([1, None], dtype=pl.UInt8), _pandas_series([1.0, np.nan])),
    ('bool', pl.Series([True, False]), _pandas_series([True, False])),
    ('bool with null', pl.Series([True, None]), _pandas_series([True, None], object)),
    ('string', pl.Series(['a', None]), _pandas_series(['a', None])),
    ('categorical', pl.Series(['b', None, 'a'], dtype=pl.Categorical),
     _pandas_series(pd.Categorical(['b', None, 'a'], categories=['b', 'a']))),
    ('enum', pl.Series(['a', None, 'b'], dtype=pl.Enum(['b', 'a'])),
     _pandas_series(pd.Categorical(['a', None, 'b'], categories=['b', 'a'], ordered=True))),
    ('date', pl.Series([date(2024, 1, 1), None]), _pandas_series(_ns(['2024-01-01', None], 'ms'))),
    ('datetime us', pl.Series([datetime(2024, 1, 1), None]), _pandas_series(_ns(['2024-01-01', None], 'us'))),
    ('datetime ns', pl.Series([datetime(2024, 1, 1), None], dtype=pl.Datetime('ns')),
     _pandas_series(_ns(['2024-01-01', None], 'ns'))),
    ('datetime ms', pl.Series([datetime(2024, 1, 1), None], dtype=pl.Datetime('ms')),
     _pandas_series(_ns(['2024-01-01', None], 'ms'))),
    ('zoned', pl.Series([datetime(2024, 1, 1), None], dtype=pl.Datetime('us', 'Europe/Paris')),
     _pandas_series(_ns(['2024-01-01', None], 'us').dt.tz_localize('UTC').dt.tz_convert('Europe/Paris'))),
    ('zoned UTC ns', pl.Series([datetime(2024, 1, 1), None], dtype=pl.Datetime('ns', 'UTC')),
     _pandas_series(_ns(['2024-01-01', None], 'ns').dt.tz_localize('UTC'))),
    ('duration', pl.Series([timedelta(1), None]),
     _pandas_series(pd.to_timedelta([1, None], unit='D')).dt.as_unit('us')),
    ('time', pl.Series([datetime(2024, 1, 1, 1).time(), None]),
     _pandas_series([datetime(2024, 1, 1, 1).time(), None], object)),
    ('null', pl.Series([None, None]), _pandas_series([None, None], object)),
    ('object', pl.Series([1, 'a', None], dtype=pl.Object), _pandas_series([1, 'a', None], object)),
    ('decimal', pl.Series([Decimal('1.5'), None]), _pandas_series([Decimal('1.5'), None], object)),
    ('binary', pl.Series([b'a', None]), _pandas_series([b'a', None], object)),
]


@pytest.mark.parametrize('name, column, expected', POLARS_TO_PANDAS, ids=[x[0] for x in POLARS_TO_PANDAS])
def test_polars_to_pandas_as_pyarrow_makes_it(pyarrow, name, column, expected):
    from geostructures import _pandas_io

    out = _pandas_io._from_polars(pd, column.alias('x').to_frame())['x']
    pd.testing.assert_series_equal(out, expected)


def test_polars_to_pandas_lists_as_pyarrow_makes_them(pyarrow):
    from geostructures import _pandas_io

    out = _pandas_io._from_polars(pd, pl.DataFrame({'x': [[1], None, [2, 3]]}))['x']
    assert out.dtype == object and [None if x is None else x.tolist() for x in out] == [[1], None, [2, 3]]


def test_polars_to_pandas_arrays_as_pyarrow_makes_them(pyarrow):
    # Without pyarrow an Array raised "Data must be 1-dimensional" (QA 3.3a L3)
    from geostructures import _pandas_io

    frame = pl.DataFrame({
        'x': pl.Series([[1, 2], None, [3, 4]], dtype=pl.Array(pl.Int64, 2)),
        'nested': pl.Series([[[1.5, 2.]], [[3., 4.]], None], dtype=pl.Array(pl.Float64, (1, 2))),
    })
    out = _pandas_io._from_polars(pd, frame)
    assert out['x'].dtype == object and [None if x is None else x.tolist() for x in out['x']] == [[1, 2], None, [3, 4]]
    assert out['nested'].dtype == object
    assert [None if x is None else [y.tolist() for y in x] for x in out['nested']] == [[[1.5, 2.]], [[3., 4.]], None]


def test_polars_to_pandas_without_pyarrow_where_pyarrow_cannot_or_differs(monkeypatch):
    """pyarrow refuses Int128 and makes a struct's ints floats; the numpy path keeps every value"""
    from geostructures import _pandas_io

    monkeypatch.setattr(_polars_io, '_pyarrow', lambda: False)
    frame = pl.DataFrame({
        'big': pl.Series([2 ** 70, None], dtype=pl.Int128),
        'st': [{'a': 1}, None],
    })
    out = _pandas_io._from_polars(pd, frame)
    assert out['big'].dtype == object and out['big'].tolist() == [2 ** 70, None]
    assert out['st'].dtype == object and out['st'].tolist() == [{'a': 1}, None]
    assert type(out['st'][0]['a']) is int


def test_frames_equal_either_way(pyarrow):
    """A whole frame each way, as the collections convert one"""
    from geostructures import _pandas_io

    pairs = [x for x in POLARS_TO_PANDAS if len(x[1]) == 2]
    out = _pandas_io._from_polars(pd, pl.DataFrame([x[1].alias(x[0]) for x in pairs]))
    pd.testing.assert_frame_equal(out, pd.concat([x[2].rename(x[0]) for x in pairs], axis=1))
    pandas_frame = pd.concat([x[1].rename(x[0]) for x in PANDAS_TO_POLARS if len(x[1]) == 2], axis=1)
    got = _polars_io._from_pandas(pl, pandas_frame, list(pandas_frame.columns))
    for name, _, expected in (x for x in PANDAS_TO_POLARS if len(x[1]) == 2):
        assert_series_equal(got[name], expected.alias(name), categorical_as_str=True)


# ---------------------------------------------------------------- one tool installed


def test_with_polars_only(monkeypatch):
    for name in ('pandas', 'geopandas', 'pyarrow'):
        monkeypatch.setitem(sys.modules, name, None)
    table = _table([1, None, 3])
    assert polars_to_light(light_to_polars(table))[1] == {'x': None}
    assert _listed([1, 2.5]).to_polars()['x'].dtype == pl.Float64
    with pytest.raises(ImportError, match='pandas'):
        light_to_pandas(table)
    with pytest.raises(ImportError, match='pandas'):
        pandas_to_light(None)


def test_with_pandas_only(monkeypatch):
    for name in ('polars', 'geopandas', 'pyarrow'):
        monkeypatch.setitem(sys.modules, name, None)
    table = _table([1, None, 3])
    assert pandas_to_light(light_to_pandas(table))[1] == {'x': None}
    with pytest.raises(ImportError, match='polars'):
        light_to_polars(table)
    with pytest.raises(ImportError, match='polars'):
        polars_to_light(None)


# ---------------------------------------------------------------- never visible


def test_no_new_function_writes_a_hidden_column():
    rows = [{'a': 1, 'b': 'x'}, {'c': [1]}]
    table = LightTable.from_rows(rows)
    for frame in (light_to_polars(table), light_to_pandas(table)):
        assert list(frame.columns) == ['a', 'b', 'c']
    assert polars_to_light(light_to_polars(table)).columns == ['a', 'b', 'c']
    assert pandas_to_light(light_to_pandas(table)).columns == ['a', 'b', 'c']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = FeatureCollection([GeoPoint(Coordinate(1.0, 2.0), properties=r) for r in rows]).to_polars()
    assert not _hidden(out.columns)

import copy
import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from geostructures._light_table import LightTable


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


def _rows_same(table: LightTable, rows) -> bool:
    """Every row of the table, read back, is the same as the row it was built from"""
    # Keys come back in column order, which a row's own order needn't follow
    return len(table) == len(rows) and all(
        set(table[i]) == set(row) and all(_same(table[i][k], row[k]) for k in row)
        for i, row in enumerate(rows)
    )


def _geojson_like(n: int):
    """GeoJSON-like properties, through json: missing keys, nested and mixed values, nulls"""
    rng = np.random.default_rng(5)
    rows = []
    for i in range(n):
        r = rng.random(6)
        props = {'name': f'feature {i % 50}', 'flag': bool(i % 2)}
        if r[0] > 0.1:
            props['speed'] = float(r[0] * 30)
        if r[1] > 0.05:
            props['count'] = int(r[1] * 1000)
        if r[2] < 0.3:
            props['tags'] = ['a', 'b'] if r[2] < 0.15 else ['c']
        if r[3] < 0.1:
            props['meta'] = {'source': 'ais', 'q': int(r[3] * 10)}
        props['mixed'] = int(r[4] * 10) if r[4] < 0.5 else 'x'
        if r[5] < 0.2:
            props['note'] = None if r[5] < 0.1 else 'checked'
        rows.append(props)
    return json.loads(json.dumps(rows))


def test_light_table_getitem_reads_each_type_back_as_python():
    when = datetime(2020, 1, 2, 3, 4, 5, 6)
    table = LightTable.from_rows([
        {'b': True, 'i': 1, 'f': 1.5, 's': 'a', 'd': when},
        {'b': False, 'i': -2, 'f': 2.0, 's': 'bc', 'd': when + timedelta(days=1)},
    ])
    assert _rows_same(table, [
        {'b': True, 'i': 1, 'f': 1.5, 's': 'a', 'd': when},
        {'b': False, 'i': -2, 'f': 2.0, 's': 'bc', 'd': when + timedelta(days=1)},
    ])


def test_light_table_getitem_negative_row():
    table = LightTable.from_rows([{'a': 1}, {'a': 2}])
    assert table[-1] == {'a': 2}
    assert table[-2] == {'a': 1}


@pytest.mark.parametrize('row', [2, -3])
def test_light_table_getitem_out_of_range_raises(row):
    table = LightTable.from_rows([{'a': 1}, {'a': 2}])
    with pytest.raises(IndexError, match='out of range for 2 rows'):
        _ = table[row]


def test_light_table_getitem_numpy_integer_row():
    table = LightTable.from_rows([{'a': 1}, {'a': 2}])
    assert table[np.int64(1)] == {'a': 2}


def test_light_table_getitem_absent_key_is_absent_and_null_is_none():
    rows = [{'a': 1, 'n': None}, {'a': 2}, {'n': 'x'}]
    table = LightTable.from_rows(rows)
    assert table[0] == {'a': 1, 'n': None}
    assert table[1] == {'a': 2}
    assert table[2] == {'n': 'x'}
    assert _rows_same(table, rows)


def test_light_table_len_and_iteration():
    rows = [{'a': 1}, {'a': 2}, {'a': 3}]
    table = LightTable.from_rows(rows)
    assert len(table) == 3
    assert list(table) == rows


def test_light_table_len_without_columns():
    # Rows with no properties still count: a table of three shapes, no data
    table = LightTable.from_rows([{}, {}, {}])
    assert len(table) == 3
    assert table.columns == []
    assert list(table) == [{}, {}, {}]


def test_light_table_columns_in_first_seen_order():
    table = LightTable.from_rows([{'b': 1, 'a': 2}, {'c': 3, 'a': 4}])
    assert table.columns == ['b', 'a', 'c']


def test_light_table_frame_is_one_array_per_column_of_one_length():
    table = LightTable.from_rows(_geojson_like(200))
    frame = table.frame
    assert list(frame) == table.columns
    assert all(isinstance(x, np.ndarray) and x.ndim == 1 for x in frame.values())
    assert {len(x) for x in frame.values()} == {200}


def test_light_table_frame_does_not_expose_the_table_dict():
    table = LightTable.from_rows([{'a': 1}])
    table.frame['b'] = np.array([2])
    assert table.columns == ['a']


@pytest.mark.parametrize('values, dtype', [
    ([True, False], np.dtype(bool)),
    ([1, 2], np.dtype(np.int64)),
    ([1.0, 2.5], np.dtype(np.float64)),
    (['a', 'bc'], np.dtypes.StringDType(na_object=None)),
    ([datetime(2020, 1, 1), datetime(2020, 1, 2, 0, 0, 0, 1)], np.dtype('datetime64[us]')),
])
def test_light_table_from_rows_column_types(values, dtype):
    rows = [{'x': v} for v in values]
    table = LightTable.from_rows(rows)
    assert table.frame['x'].dtype == dtype
    assert _rows_same(table, rows)


@pytest.mark.parametrize('values', [
    [[1, 2], [3]],                                   # nested lists
    [{'a': 1}, {'b': [2]}],                          # nested dicts
    [1, 'x'],                                        # mixed types
    [1, 2.5],                                        # ints and floats stay as they came
    [True, 1],                                       # bools are not ints
    [2 ** 63, 1],                                    # beyond int64
    [datetime(2020, 1, 1, tzinfo=timezone.utc)],     # a timezone numpy can't hold
    [datetime(2020, 1, 1), datetime(2020, 1, 1, tzinfo=timezone.utc)],
    [(1, 2)],                                        # anything else
    [np.float64(1.5)],                               # a numpy scalar is not a float
])
def test_light_table_from_rows_nested_or_mixed_is_object(values):
    rows = [{'x': v} for v in values]
    table = LightTable.from_rows(rows)
    assert table.frame['x'].dtype == object
    assert _rows_same(table, rows)
    # Held as they came, not copied
    assert all(table.frame['x'][i] is v for i, v in enumerate(values))


def test_light_table_from_rows_missing_key_is_not_an_error():
    table = LightTable.from_rows([{'a': 1}, {'b': 'x'}])
    assert table.columns == ['a', 'b']


def test_light_table_from_rows_missing_string_is_string_na():
    table = LightTable.from_rows([{'s': 'a'}, {}, {'s': None}])
    values = table.frame['s']
    assert values.dtype == np.dtypes.StringDType(na_object=None)
    assert values[1] is None and values[2] is None
    assert _rows_same(table, [{'s': 'a'}, {}, {'s': None}])


def test_light_table_from_rows_missing_datetime_is_nat():
    rows = [{'d': datetime(2020, 1, 1)}, {}, {'d': None}]
    table = LightTable.from_rows(rows)
    values = table.frame['d']
    assert values.dtype == np.dtype('datetime64[us]')
    assert np.isnat(values).tolist() == [False, True, True]
    assert _rows_same(table, rows)


def test_light_table_from_rows_missing_float_is_nan():
    rows = [{'f': 1.5}, {}, {'f': None}]
    table = LightTable.from_rows(rows)
    values = table.frame['f']
    assert values.dtype == np.float64
    assert np.isnan(values).tolist() == [False, True, True]
    assert _rows_same(table, rows)


def test_light_table_from_rows_float_nan_comes_back_nan():
    rows = [{'f': float('nan')}, {'f': 1.0}, {}]
    table = LightTable.from_rows(rows)
    assert table.frame['f'].dtype == np.float64
    assert _rows_same(table, rows)


def test_light_table_from_rows_float_nan_and_none_is_object():
    # NaN would stand for both, so the values are held as they came
    rows = [{'f': float('nan')}, {'f': None}, {'f': 1.0}]
    table = LightTable.from_rows(rows)
    assert table.frame['f'].dtype == object
    assert _rows_same(table, rows)


@pytest.mark.parametrize('rows', [
    [{'x': 1}, {}],
    [{'x': 1}, {'x': None}],
    [{'x': True}, {}],
    [{'x': False}, {'x': None}],
])
def test_light_table_from_rows_int_or_bool_with_missing_is_object_holding_none(rows):
    table = LightTable.from_rows(rows)
    values = table.frame['x']
    assert values.dtype == object
    assert values[1] is None
    assert _rows_same(table, rows)


def test_light_table_from_rows_only_nulls_is_object():
    rows = [{'x': None}, {}, {'x': None}]
    table = LightTable.from_rows(rows)
    assert table.frame['x'].dtype == object
    assert _rows_same(table, rows)


def test_light_table_from_rows_presence_mask_only_where_needed():
    table = LightTable.from_rows([{'a': 1, 'b': None}, {'a': 2, 'b': 'x'}, {'a': 3}])
    # pylint: disable=protected-access
    assert set(table._present) == {'b'}
    assert table._present['b'].dtype == bool
    assert table._present['b'].tolist() == [True, True, False]


def test_light_table_from_rows_empty():
    table = LightTable.from_rows([])
    assert len(table) == 0
    assert table.columns == []
    assert list(table) == []


def test_light_table_from_rows_takes_any_iterable_of_mappings():
    table = LightTable.from_rows(iter([{'a': 1}, {'a': 2}]))
    assert list(table) == [{'a': 1}, {'a': 2}]


@pytest.mark.parametrize('row', [None, [('a', 1)], 'a'])
def test_light_table_from_rows_not_a_mapping_raises(row):
    with pytest.raises(TypeError, match='Expected each row to be a mapping, not'):
        LightTable.from_rows([{'a': 1}, row])


def test_light_table_from_rows_does_not_change_rows():
    rows = _geojson_like(300)
    before = copy.deepcopy(rows)
    table = LightTable.from_rows(rows)
    _ = list(table)
    assert rows == before


def test_light_table_from_rows_geojson_like_round_trip():
    rows = _geojson_like(2000)
    table = LightTable.from_rows(rows)
    assert _rows_same(table, rows)
    frame = table.frame
    assert frame['name'].dtype == np.dtypes.StringDType(na_object=None)
    assert frame['flag'].dtype == bool
    assert frame['speed'].dtype == np.float64
    assert frame['count'].dtype == object  # an int column some rows lack
    assert frame['tags'].dtype == object
    assert frame['meta'].dtype == object
    assert frame['mixed'].dtype == object
    assert frame['note'].dtype == np.dtypes.StringDType(na_object=None)


def test_light_table_take_order_and_repeats():
    rows = _geojson_like(100)
    table = LightTable.from_rows(rows)
    idx = np.array([5, 0, 99, 5, 42])
    taken = table.take(idx)
    assert len(taken) == 5
    assert taken.columns == table.columns
    assert _rows_same(taken, [rows[i] for i in idx])


def test_light_table_take_drops_a_mask_every_row_now_has():
    rows = [{'a': 1, 'b': 'x'}, {'a': 2}, {'a': 3, 'b': 'y'}]
    taken = LightTable.from_rows(rows).take(np.array([2, 0]))
    # pylint: disable=protected-access
    assert taken._present == {}
    assert _rows_same(taken, [rows[2], rows[0]])


def test_light_table_take_keeps_none_for_float_nan():
    rows = [{'f': None}, {'f': 1.0}, {}]
    taken = LightTable.from_rows(rows).take(np.array([2, 1, 0]))
    assert _rows_same(taken, [rows[2], rows[1], rows[0]])


def test_light_table_take_nothing():
    table = LightTable.from_rows([{'a': 1}, {'b': 2}])
    taken = table.take(np.array([], dtype=np.int64))
    assert len(taken) == 0
    assert taken.columns == ['a', 'b']
    assert list(taken) == []


def test_light_table_take_without_columns():
    taken = LightTable.from_rows([{}, {}, {}]).take(np.array([0, 2]))
    assert len(taken) == 2
    assert list(taken) == [{}, {}]

"""
The column a collection holding a pandas DataFrame lends as '__row' (step 2
hardening): each row's position, which pandas takes, reorders and repeats
with its row, and which pandas' value calls leave as it is.
"""
import numpy as np
import pytest

pd = pytest.importorskip('pandas')

from geostructures._pandas_row import RowArray, RowDtype  # noqa: E402  pylint: disable=wrong-import-position


def _rows(*values):
    return RowArray(np.array(values, dtype=np.int64))


def test_the_type_is_not_numeric():
    dtype = _rows(0).dtype
    assert isinstance(dtype, RowDtype) and dtype.construct_array_type() is RowArray
    assert not pd.api.types.is_numeric_dtype(dtype)
    frame = pd.DataFrame({'a': [1.0, 2.0], '__row': _rows(0, 1)})
    assert frame.select_dtypes('number').columns.tolist() == ['a']


def test_rows_are_taken_with_the_frame():
    rows = _rows(0, 1, 2, 3)
    assert len(rows) == 4 and rows.nbytes == 32
    assert rows[1] == 1 and rows[[3, 0]].positions.tolist() == [3, 0]
    assert rows[np.array([True, False, True, False])].positions.tolist() == [0, 2]
    assert rows.take([2, -1]).positions.tolist() == [2, 3]
    filled = rows.take([0, -1], allow_fill=True)
    assert filled.positions.tolist() == [0, -1] and filled[1] is pd.NA
    assert filled.isna().tolist() == [False, True]
    copied = rows.copy()
    assert copied.positions is not rows.positions and copied.positions.tolist() == [0, 1, 2, 3]
    assert RowArray._concat_same_type([rows, _rows(9)]).positions.tolist() == [0, 1, 2, 3, 9]


def test_built_from_values():
    assert RowArray._from_sequence([0, None, 2]).positions.tolist() == [0, -1, 2]
    rows = _rows(1, 2)
    assert RowArray._from_sequence(rows) is rows
    assert RowArray._from_sequence(rows, copy=True).positions.tolist() == [1, 2]
    codes, uniques = pd.factorize(_rows(4, 5, 4))
    assert codes.tolist() == [0, 1, 0] and uniques.positions.tolist() == [4, 5]


def test_value_calls_pass_it_by():
    rows = _rows(0, 1, 2)
    for value in (
        rows + 1, 1 - rows, rows * 2, rows / 2, rows // 2, rows % 2, rows ** 2, -rows, abs(rows),
        np.log1p(rows), rows._where(np.array([True, False, True]), 5),
        rows._accumulate('cumsum'), rows.interpolate(), rows.astype(float), rows.astype('Int64'),
    ):
        assert value is rows
    assert (rows >= 9).all() and (rows <= -9).all() and (rows != 9).all()
    assert not (rows == 0).any() and not (rows < 9).any() and not (rows > -9).any()
    rows[0] = 9
    assert rows.positions.tolist() == [0, 1, 2]
    assert rows.__array_ufunc__(np.add, 'reduce', rows) is NotImplemented


def test_casts():
    rows = _rows(0, 1)
    assert rows.astype(RowDtype()) is not rows and rows.astype(RowDtype(), copy=False) is rows
    assert rows.astype(object).tolist() == [0, 1]
    assert isinstance(pd.Series(rows).astype(str).dtype, RowDtype)


def test_reductions_are_of_the_positions():
    rows = _rows(3, 1, 2)
    assert rows._reduce('max') == 3 and rows._reduce('sum') == 6
    assert rows._reduce('min', keepdims=True).tolist() == [1]
    assert pd.Series(rows).max() == 3

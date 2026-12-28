"""
geostructures' own light table: the data of a collection whose source is not
a frame (GeoJSON, a shapefile, KML, a list of shapes), held as one numpy
array per column rather than one dict per row.

Column types:

- bool, int64, float64, numpy's StringDType, or datetime64[us] (naive
  datetimes), where every value a column holds is of that one Python type
- otherwise an object array holding the values as they came: nested values
  (dicts, lists), mixed types (ints and floats included), ints outside int64,
  timezone-aware datetimes, floats holding both NaN and None, anything else

A key some rows lack, and an explicit None, are a missing value in the
column: StringDType's own (None), NaT, or NaN, while an int or bool column
with a missing value is an object array holding None. A column some rows lack
also keeps a presence mask (one bool a row), so a row read back as a dict
gives exactly the properties it was built from: an absent key is absent, and
an explicit None is None.
"""

__all__ = ['LightTable']

import math
from datetime import datetime
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

_MISSING = object()
_INT64 = np.iinfo(np.int64)
# numpy 2 has it; pylint does not see it
_STRING = np.dtypes.StringDType(na_object=None)  # pylint: disable=no-member


def _column(values: List[Any]) -> Tuple[np.ndarray, Optional[np.ndarray], bool]:
    """
    One column, its presence mask (None if every row has the key), and
    whether NaN in a float column stands for None
    """
    n = len(values)
    present = np.fromiter((x is not _MISSING for x in values), dtype=bool, count=n)
    mask = None if present.all() else present
    kept = [x for x in values if x is not _MISSING and x is not None]
    has_none = mask is not None or len(kept) < n  # a missing key or an explicit None
    explicit_none = len(kept) < int(present.sum())
    kinds = {type(x) for x in kept}

    if len(kinds) == 1:
        kind = kinds.pop()
        # NaN stands for None in a float column, so one holding both is an object column
        if kind is float and not (explicit_none and any(math.isnan(x) for x in kept)):
            filled = (np.nan if x is _MISSING or x is None else x for x in values)
            return np.fromiter(filled, dtype=np.float64, count=n), mask, explicit_none
        if kind is str:
            return np.array([None if x is _MISSING else x for x in values], dtype=_STRING), mask, False
        if kind is datetime and all(x.tzinfo is None for x in kept):
            filled = (None if x is _MISSING else x for x in values)
            return np.array(list(filled), dtype='datetime64[us]'), mask, False
        if not has_none and kind is bool:
            return np.fromiter(values, dtype=bool, count=n), mask, False
        if not has_none and kind is int and all(_INT64.min <= x <= _INT64.max for x in kept):
            return np.fromiter(values, dtype=np.int64, count=n), mask, False

    filled = (None if x is _MISSING else x for x in values)
    return np.fromiter(filled, dtype=object, count=n), mask, False


def _fast_column(values: List[Any]) -> Tuple[np.ndarray, Optional[np.ndarray], bool]:
    """
    As _column, faster: a column of one Python type with no missing value
    (float, str, bool, or int within int64) is made in one numpy call; every
    other column goes to _column
    """
    kinds = set(map(type, values))
    if len(kinds) == 1:
        kind = kinds.pop()
        if kind is float:
            return np.array(values, dtype=np.float64), None, False
        if kind is str:
            return np.array(values, dtype=_STRING), None, False
        if kind is bool:
            return np.array(values, dtype=bool), None, False
        if kind is int:
            try:
                return np.array(values, dtype=np.int64), None, False
            except OverflowError:
                pass
    return _column(values)


class LightTable(Sequence[Dict]):
    """
    The data of a collection held as one numpy array per column (see the
    module docstring for the column types). Row i belongs to shape i; each
    row is built as a dict only when it's asked for.
    """

    def __getitem__(self, row):  # type: ignore[override]
        if not -self._n <= row < self._n:
            raise IndexError(f'Row {row} is out of range for {self._n} rows')
        out = {}
        for name, values in self._columns.items():
            present = self._present.get(name)
            if present is not None and not present[row]:
                continue
            value = values[row]
            kind = values.dtype.kind
            if kind in 'OT':  # object, StringDType: Python objects already
                out[name] = value
            elif kind == 'f' and name in self._nan_is_none and np.isnan(value):
                out[name] = None
            else:
                out[name] = value.item()  # NaT gives None
        return out

    def __init__(
        self,
        columns: Dict[str, np.ndarray],
        present: Dict[str, np.ndarray],
        n: int,
        nan_is_none: FrozenSet[str] = frozenset(),
    ):
        # A table without columns has rows all the same, so the length is kept apart
        self._columns = columns
        self._present = present
        self._n = n
        self._nan_is_none = nan_is_none

    def __len__(self) -> int:
        return self._n

    def _has(self, name: str) -> np.ndarray:
        """Which rows have the key name"""
        present = self._present.get(name)
        return np.full(self._n, name in self._columns) if present is None else present

    def _joined(self, other: 'LightTable', name: str) -> Tuple[np.ndarray, bool]:
        """
        Column name of these rows followed by other's, and whether NaN stands
        for None in it: of the type both have, where that can hold every
        value and the rows without one, and otherwise of objects
        """
        given = [x for x in (self, other) if name in x._columns]
        columns = [x._columns[name] for x in given]
        kind = columns[0].dtype.kind
        nan_is_none = [name in x._nan_is_none for x in given]
        if any(x.dtype != columns[0].dtype for x in columns) or (len(given) == 1 and kind in 'bi') or (
            # NaN is None in one, and a value in the other
            len(set(nan_is_none)) == 2 and any(
                np.isnan(x._columns[name][x._has(name)]).any()
                for x, flag in zip(given, nan_is_none) if not flag
            )
        ):
            return np.concatenate([self._objects(name), other._objects(name)]), False
        if len(given) == 1:
            missing = np.full(
                len(self) + len(other) - len(columns[0]), np.nan if kind == 'f' else None, dtype=columns[0].dtype
            )
            columns.insert(0 if given[0] is other else 1, missing)
        return np.concatenate(columns), any(nan_is_none)

    def _objects(self, name: str) -> np.ndarray:
        """Column name as Python objects, None in the rows without the key"""
        if name not in self._columns:
            return np.full(self._n, None, dtype=object)
        values = self._columns[name]
        out = values.astype(object)
        if name in self._nan_is_none:
            out[np.isnan(values)] = None
        out[~self._has(name)] = None
        return out

    @property
    def columns(self) -> List[str]:
        """The data's column names, in the order their keys were first seen"""
        return list(self._columns)

    @property
    def frame(self) -> Dict[str, np.ndarray]:
        """The data, as a dict of numpy arrays, one per column"""
        return dict(self._columns)

    def concat(self, other: 'LightTable') -> 'LightTable':
        """
        These rows followed by other's, each still the dict it was. A column
        only one table has is absent from the other's rows, and other's new
        columns come last.
        """
        if not len(self) or not len(other):  # pylint: disable=use-implicit-booleaness-not-len
            return self if len(self) else other
        columns, present, nan_is_none = {}, {}, set()
        for name in dict.fromkeys([*self._columns, *other._columns]):
            columns[name], nan_none = self._joined(other, name)
            has = np.concatenate([self._has(name), other._has(name)])
            if not has.all():
                present[name] = has
            if nan_none:
                nan_is_none.add(name)
        return LightTable(columns, present, len(self) + len(other), frozenset(nan_is_none))

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, Any]]) -> 'LightTable':
        """
        Build a light table from one mapping of properties per row. Rows may
        have different keys, and values may be nested or of mixed types.

        Args:
            rows:
                The rows' properties, e.g. each GeoJSON feature's 'properties'

        Returns:
            A LightTable whose row i, read back as a dict, equals rows[i]
        """
        rows = list(rows)
        for row in rows:
            if type(row) is not dict and not isinstance(row, Mapping):  # pylint: disable=unidiomatic-typecheck
                raise TypeError(f'Expected each row to be a mapping, not {type(row).__name__}')

        columns: Dict[str, np.ndarray] = {}
        present: Dict[str, np.ndarray] = {}
        nan_is_none = set()
        missing = _MISSING
        for name in dict.fromkeys(key for row in rows for key in row):
            values, mask, nan_none = _fast_column([row.get(name, missing) for row in rows])
            columns[name] = values
            if mask is not None:
                present[name] = mask
            if nan_none:
                nan_is_none.add(name)
        return cls(columns, present, len(rows), frozenset(nan_is_none))

    def narrowed(self) -> 'LightTable':
        """
        This table with each column of objects made again from its values, of
        the type from_rows gives it: joining tables may have left it wider
        """
        columns, present, nan_is_none = dict(self._columns), dict(self._present), set(self._nan_is_none)
        for name, held in self._columns.items():
            if held.dtype.kind == 'O':
                has = self._has(name).tolist()
                columns[name], _, nan_none = _column([x if y else _MISSING for x, y in zip(held, has)])
                if nan_none:
                    nan_is_none.add(name)
        return LightTable(columns, present, self._n, frozenset(nan_is_none))

    def rows(self, idx: Sequence[int]) -> List[Dict]:
        """
        The rows at the positions idx, as dicts, read column by column: each
        equals the row read alone (table[i])
        """
        positions = np.asarray(idx, dtype=np.intp)
        out: List[Dict] = [{} for _ in range(len(positions))]
        for name, values in self._columns.items():
            taken = values[positions]
            kind = taken.dtype.kind
            # tolist() gives Python values (None for NaT), as .item() does
            listed = list(taken) if kind in 'OT' else taken.tolist()
            if kind == 'f' and name in self._nan_is_none:
                listed = [None if math.isnan(x) else x for x in listed]
            present = self._present.get(name)
            if present is None:
                for row, value in zip(out, listed):
                    row[name] = value
            else:
                for row, value, has in zip(out, listed, present[positions].tolist()):
                    if has:
                        row[name] = value
        return out

    def select(self, names: Sequence[str]) -> 'LightTable':
        """The columns names (each one the table has), in that order, sharing their arrays"""
        return LightTable(
            {name: self._columns[name] for name in names},
            {name: self._present[name] for name in names if name in self._present},
            self._n,
            frozenset(x for x in self._nan_is_none if x in names),
        )

    def take(self, idx: Union[np.ndarray, slice]) -> 'LightTable':
        """The rows idx selects, in its order (for a slice, as views of these)"""
        present = {}
        for name, mask in self._present.items():
            taken = mask[idx]
            if not taken.all():
                present[name] = taken
        return LightTable(
            {name: values[idx] for name, values in self._columns.items()},
            present,
            len(range(self._n)[idx]) if isinstance(idx, slice) else len(idx),
            self._nan_is_none,
        )

    def used(self) -> 'LightTable':
        """This table without the columns no row has; itself where there are none"""
        names = [x for x in self._columns if x not in self._present or self._present[x].any()]
        return self if len(names) == len(self._columns) else self.select(names)

"""
The column a collection holding a pandas DataFrame lends as '__row' for the
length of a frame call (see geostructures._frame_calls): each row's position,
held so that pandas' value calls leave it as it is.

Imported only once pandas is (from geostructures._pandas_io), as it subclasses
pandas' own extension types.
"""

__all__ = ['RowArray', 'RowDtype']

from typing import Any

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionArray, ExtensionDtype, take


def _same(self: Any, other: Any = None) -> Any:  # pylint: disable=unused-argument
    """Arithmetic over the frame (frame * 2, diff, pct_change) passes '__row' by"""
    return self


def _true(self: Any, other: Any) -> np.ndarray:  # pylint: disable=unused-argument
    return np.ones(len(self), dtype=bool)


def _false(self: Any, other: Any) -> np.ndarray:  # pylint: disable=unused-argument
    return np.zeros(len(self), dtype=bool)


class RowDtype(ExtensionDtype):
    """
    The type of '__row': not numeric, so the calls that work on numbers alone
    (round, numeric_only=True, select_dtypes('number')) pass it by
    """

    name = 'gs_row'
    type = int
    na_value = pd.NA

    @property
    def _is_numeric(self) -> bool:
        return False

    @classmethod
    def construct_array_type(cls) -> Any:  # pylint: disable=arguments-differ
        return RowArray


class RowArray(ExtensionArray):  # pylint: disable=abstract-method
    """
    Each row's position (-1 where a call added a row without one, read as
    missing). Rows are taken, reordered and repeated with the frame, as any
    column is; a call that changes values (arithmetic, clip, where, replace,
    fillna, cumsum, a numpy function, astype, a write to every column) gives
    it back as it was, so a row's position changes only by the row moving,
    and the data columns change as on the bare frame.
    """

    _dtype = RowDtype()

    def __init__(self, values: np.ndarray):
        self._data = values

    # Arithmetic passes it by; >= and <= hold, so clip keeps it; ==, < and >
    # do not, so replace, and a mask made by comparing the frame, pass it by
    __abs__ = __add__ = __floordiv__ = __mod__ = __mul__ = __neg__ = __pos__ = _same  # type: ignore[assignment]
    __pow__ = __radd__ = __rfloordiv__ = __rmod__ = __rmul__ = __rpow__ = _same  # type: ignore[assignment]
    __rsub__ = __rtruediv__ = __sub__ = __truediv__ = _same  # type: ignore[assignment]
    __ge__ = __le__ = __ne__ = _true  # type: ignore[assignment]
    __eq__ = __gt__ = __lt__ = _false  # type: ignore[assignment]

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """A numpy function over the frame (np.log1p(frame)) passes it by"""
        if method == '__call__' and ufunc.nout == 1:
            return self
        return NotImplemented

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, (int, np.integer)):
            value = int(self._data[item])
            return pd.NA if value < 0 else value
        item = pd.api.indexers.check_array_indexer(self, item)
        return type(self)(self._data[item])

    def __len__(self) -> int:
        return len(self._data)

    def __setitem__(self, key: Any, value: Any) -> None:
        """A write to every column (loc[k] = 1, where with inplace=True) passes it by"""

    @property
    def dtype(self) -> RowDtype:
        return self._dtype

    @property
    def nbytes(self) -> int:
        return int(self._data.nbytes)

    @property
    def positions(self) -> np.ndarray:
        """Each row's position, -1 where it has none"""
        return self._data

    def _accumulate(self, name: str, *, skipna: bool = True, **kwargs: Any) -> 'RowArray':
        """cumsum and the like over the frame pass it by"""
        return self

    @classmethod
    def _concat_same_type(cls, to_concat: Any) -> 'RowArray':
        return cls(np.concatenate([x.positions for x in to_concat]))

    @classmethod
    def _from_factorized(cls, values: Any, original: Any) -> 'RowArray':
        return cls(np.asarray(values, dtype=np.int64))

    @classmethod
    def _from_sequence(cls, scalars: Any, *, dtype: Any = None, copy: bool = False) -> 'RowArray':
        if isinstance(scalars, RowArray):
            return scalars.copy() if copy else scalars
        return cls(np.array([-1 if pd.isna(x) else int(x) for x in scalars], dtype=np.int64))

    def _reduce(self, name: str, *, skipna: bool = True, keepdims: bool = False, **kwargs: Any) -> Any:
        """A reduction of the positions, so a function given each column (apply) runs on it too"""
        value = getattr(pd.Series(self._data), name)(skipna=skipna, **kwargs)
        return pd.array([value]) if keepdims else value

    def _values_for_factorize(self) -> Any:
        return self._data, -1

    def _where(self, mask: Any, value: Any) -> 'RowArray':  # pylint: disable=unused-argument
        """where, mask, clip and fillna over the frame pass it by"""
        return self

    def astype(self, dtype: Any, copy: bool = True) -> Any:
        """A cast of the whole frame passes it by; a cast to object gives the positions"""
        dtype = pd.api.types.pandas_dtype(dtype)
        if isinstance(dtype, RowDtype):
            return self.copy() if copy else self
        if pd.api.types.is_object_dtype(dtype):
            return np.array(list(self), dtype=object)
        return self

    def copy(self) -> 'RowArray':
        return type(self)(self._data.copy())

    def interpolate(self, *args: Any, **kwargs: Any) -> 'RowArray':  # pylint: disable=unused-argument
        """interpolate over the frame passes it by"""
        return self

    def isna(self) -> np.ndarray:
        return self._data < 0

    def take(self, indices: Any, *, allow_fill: bool = False, fill_value: Any = None) -> 'RowArray':
        positions = take(self._data, indices, allow_fill=allow_fill, fill_value=-1)
        return type(self)(np.asarray(positions))

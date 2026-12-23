"""
Reading a pandas DataFrame of points into a collection
"""

__all__ = [
    'frame_has', 'held_from_frame', 'held_from_light', 'light_from_held', 'shapes_from_pandas',
    'table_to_pandas',
]

import contextlib
from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from geostructures._base import BaseShape
from geostructures._crs import WGS84, is_wgs84, project_xy
from geostructures._frame_calls import _state, naive_columns
from geostructures._light_frames import light_to_pandas, pandas_to_light
from geostructures._light_table import LightTable
from geostructures._shapely_io import LazyPoints
from geostructures._tables_out import (
    WKT_POINT, WKT_POINT_2D, TableColumn, check_geometry_as, geometry_type_error, own_name, wkt_points,
)
from geostructures._tables_out import table as make_table
from geostructures.time import _endpoint, _TimeColumns
from geostructures.utils.conditional_imports import import_optional
from geostructures.utils.functions import default_to_zulu
from geostructures.utils.logging import warn_once


def _box(pd: Any, value: Any) -> Any:
    """
    A frame's value as DataFrame.to_dict('records') gives it: numpy scalars
    as Python ones (datetimes and timedeltas as pandas'), and NA as None
    """
    if isinstance(value, np.generic):
        if isinstance(value, np.datetime64):
            return pd.Timestamp(value)
        if isinstance(value, np.timedelta64):
            return pd.Timedelta(value)
        return value.item()
    return None if value is pd.NA else value


class _PandasRows(Sequence[Dict]):
    """
    The data of a collection held in a pandas DataFrame: the rows, each built
    as a dict only when it's asked for, with the values to_dict('records')
    would give. Row i belongs to point i; the frame's index is kept but not
    read.
    """

    def __init__(self, frame: Any):
        self._frame = frame
        # The Series a lent coordinate column is made from, kept for as long
        # as these rows are (see _PandasFrameCalls.lend)
        self._kept: Dict[int, Tuple[np.ndarray, Any]] = {}

    def __len__(self) -> int:
        return len(self._frame)

    def __getitem__(self, row):  # type: ignore[override]
        import pandas as pd  # pylint: disable=import-outside-toplevel

        frame = self._frame
        return {name: _box(pd, frame.iat[row, j]) for j, name in enumerate(frame.columns)}

    @property
    def columns(self) -> List[str]:
        """The data's column names"""
        return list(self._frame.columns)

    @property
    def frame(self) -> Any:
        """The data, as a pandas.DataFrame"""
        return self._frame

    @property
    def frame_calls(self) -> '_PandasFrameCalls':
        """What frame calls need to know about pandas (see geostructures._frame_calls)"""
        return _PandasFrameCalls(self)

    def kept(self, pd: Any, values: np.ndarray, index: Any) -> Any:
        """
        A Series over values that pandas cannot write to, the same one every
        time these rows lend values. See _PandasFrameCalls.lend
        """
        found = self._kept.get(id(values))
        if found is not None and found[0] is values:
            return found[1]
        view = values.view()
        view.flags.writeable = False
        series = pd.Series(view, index=index, copy=False)
        self._kept[id(values)] = (values, series)
        return series

    def rows(self, idx: Sequence[int]) -> List[Dict]:
        """The rows at the positions idx, as dicts, read column by column: each equals the row read alone"""
        import pandas as pd  # pylint: disable=import-outside-toplevel

        frame = self._frame
        positions = np.asarray(idx, dtype=np.intp)
        out: List[Dict] = [{} for _ in range(len(positions))]
        for j, name in enumerate(frame.columns):
            values = frame.iloc[positions, j]
            for row, value in zip(out, values.tolist() if values.dtype.kind in 'biuf' else list(values)):
                row[name] = _box(pd, value)
        return out

    def take(self, idx: np.ndarray) -> '_PandasRows':
        """The rows idx selects, in its order"""
        return _PandasRows(self._frame.take(idx))


def _major(pd: Any) -> int:
    """pandas' major version"""
    return int(pd.__version__.split('.', maxsplit=1)[0])


def _copy_on_write(pd: Any) -> bool:
    """Whether pandas copies a column before writing to one a frame shares"""
    if _major(pd) >= 3:
        return True
    # pandas 2 has False (its default), True or 'warn'; 'warn' does not copy
    return pd.get_option('mode.copy_on_write') is True


def _no_copy(pd: Any) -> Dict[str, bool]:
    """
    The keyword that keeps pd.concat from copying on pandas 2 without
    copy-on-write; pandas 3 deprecates it (it never copies there)
    """
    return {'copy': False} if _major(pd) < 3 else {}


def _warn_old(pd: Any) -> None:
    """Once per session, on pandas 2: pandas 3 is recommended"""
    if _major(pd) < 3:
        warn_once(
            f'pandas {pd.__version__} is installed. geostructures works with pandas 2, '
            'but pandas 3 is recommended (it needs Python 3.11 or later). '
            '(this warning will not repeat)'
        )


def _names(row: str, value: Any) -> bool:
    """Whether value (a call's arguments) holds the name row, in a string or a container"""
    if isinstance(value, str):
        return re.search(rf'(?<![\w.]){re.escape(row)}(?!\w)', value) is not None
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_names(row, x) for x in value)
    return False


class _PandasFrameCalls:
    """
    The pandas part of frame calls on a collection holding a pandas.DataFrame
    (see geostructures._frame_calls): lending columns, reading '__row' back,
    the methods that summarise a frame rather than give its rows, and the
    calls that change the frame in place.

    '__row' is lent as a column of its own type (see
    geostructures._pandas_row), which pandas' value calls (arithmetic, clip,
    where, replace, round, diff, a numpy function) leave as it is, so they
    change the data as on the bare frame and every row keeps its point; it
    changes only with the rows, and anything that changes it otherwise is
    caught by positions(). Bound to the rows it lends from, which keep the
    Series their lent coordinates are made from.
    """

    tool = 'pandas'
    lazy = False

    # fc[['a', 'b']] is how pandas chooses columns, so it keeps the rows
    column_lists = True

    # Read through a proxy (see _frame_calls.Indexer): what they give is
    # treated as a call's result, and a write through them is a change in place
    indexers = frozenset({'at', 'iat', 'iloc', 'loc'})

    hidden: Tuple[str, ...] = ()

    # Never the collection's rows: they run on the frame without '__row', and
    # what they give back is returned as it is. The first group reduce the
    # frame keeping its column names (so they would give a '__row' of
    # statistics); the next read or compare whole rows, which '__row' would
    # make all different, or draw them, or read columns by name; the last
    # reshape, turning column names into values, so '__row' would become data
    summaries = frozenset({
        'agg', 'aggregate', 'all', 'any', 'corr', 'corrwith', 'count', 'cov', 'describe',
        'idxmax', 'idxmin', 'kurt', 'kurtosis', 'max', 'mean', 'median', 'memory_usage',
        'min', 'mode', 'nunique', 'prod', 'product', 'quantile', 'sem', 'skew', 'std',
        'sum', 'value_counts', 'var',
        'boxplot', 'duplicated', 'equals', 'get', 'hist', 'info', 'items', 'iterrows',
        'itertuples', 'keys', 'transpose',
        'melt', 'pivot', 'pivot_table', 'stack', 'unstack',
        # Groups and windows (step 5 designs grouping)
        'ewm', 'expanding', 'groupby', 'resample', 'rolling',
    })

    # Methods that change the frame they are called on, rather than give a new one
    _in_place = frozenset({'insert', 'pop', 'update'})

    def __init__(self, rows: _PandasRows):
        self._rows = rows

    @staticmethod
    def call(  # pylint: disable=too-many-arguments
        frame: Any, row: str, name: str, args: Tuple, kwargs: Dict[str, Any]
    ) -> Any:
        """
        The frame's method name, called on the lent frame. A call that names
        '__row' (drop, query, eval) or counts the columns (set_axis) is first
        tried on the frame without it and without rows, so that it fails as
        it would were '__row' not there. A function given to pipe may change
        the frame in place, so it gets one of its own, in the safe mode for
        writes: the lent frame stays as it was, to compare the result with
        """
        if name == 'pipe':
            with _PandasFrameCalls.writing():
                return frame.copy(deep=False).pipe(*args, **kwargs)
        if name == 'drop_duplicates' and not args and kwargs.get('subset') is None:
            # Over every column but '__row', which differs on every row
            kwargs = {**kwargs, 'subset': [x for x in frame.columns if x != row]}
        if name in ('drop', 'eval', 'query', 'set_axis'):
            axis = kwargs['axis'] if 'axis' in kwargs else args[1] if len(args) > 1 else 0
            columns = name == 'set_axis' and axis in (1, 'columns')
            if columns or _names(row, (args, kwargs)):
                probe = _PandasFrameCalls.data(frame.iloc[:0], [row])
                getattr(probe, name)(*args, **{**kwargs, **({'inplace': False} if 'inplace' in kwargs else {})})
            if columns:
                labels = [*(args[0] if args else kwargs['labels']), row]
                args, kwargs = (labels, *args[1:]), {k: v for k, v in kwargs.items() if k != 'labels'}
        return getattr(frame, name)(*args, **kwargs)

    @staticmethod
    def columns(frame: Any) -> List[str]:
        """The frame's column names"""
        return list(frame.columns)

    @staticmethod
    def concat(frame: Any, n: int, other: Any, k: int) -> Any:  # pylint: disable=unused-argument
        """
        The rows of frame followed by those of other, matched by column name,
        as pandas.concat gives them: a column one of them lacks is missing in
        its rows, and a column's type widens to hold both (int64 with a
        missing value becomes float64)
        """
        import pandas as pd  # pylint: disable=import-outside-toplevel

        return pd.concat([frame, other])

    @staticmethod
    def data(frame: Any, names: List[str]) -> Any:
        """
        The frame without the columns names, sharing the others' memory. Not
        frame.drop, which copies every column under pandas 2 without
        copy-on-write
        """
        import pandas as pd  # pylint: disable=import-outside-toplevel

        drop = set(names)
        if frame.columns.has_duplicates:
            return frame.loc[:, [x not in drop for x in frame.columns]]
        keep = [x for x in frame.columns if x not in drop]
        if not keep:
            return pd.DataFrame(index=frame.index)
        return pd.DataFrame({x: frame[x] for x in keep}, copy=False)

    @staticmethod
    def described(name: str, empty: Any, n: int) -> Tuple[bool, Any]:
        """
        An attribute read from the names and types alone (empty is the lent
        frame without rows and without '__row'), so that reading it lends nothing
        """
        if name in ('columns', 'dtypes'):
            return True, getattr(empty, name)
        if name == 'shape':
            return True, (n, empty.shape[1])
        return False, None

    def drop(self, frame: Any, names: List[str]) -> Any:
        """A frame handed to the user, without the columns names"""
        return self.data(frame, names)

    @staticmethod
    def dropped_at(frame: Any, at: List[int]) -> Any:
        """A frame handed to the user, without its columns at the places at (others may share their names)"""
        return frame.iloc[:, [i for i in range(frame.shape[1]) if i not in at]]

    @staticmethod
    def dtypes(frame: Any) -> List[Tuple[str, Any]]:
        """Each column's name and type, in order"""
        return list(frame.dtypes.items())

    @staticmethod
    def empty(frame: Any) -> Any:
        """The frame's columns, without rows"""
        return frame.iloc[:0]

    @staticmethod
    def fields(frame: Any) -> Dict[str, List[str]]:  # pylint: disable=unused-argument
        """The struct columns of frame: pandas has none"""
        return {}

    @staticmethod
    def held(frame: Any, n: int) -> _PandasRows:  # pylint: disable=unused-argument
        """The data of a collection of n rows"""
        return _PandasRows(frame)

    def indexer_key(  # pylint: disable=too-many-arguments
        self, indexer: str, key: Any, frame: Any, row: str, write: bool = False
    ) -> Any:
        """
        The key for indexer (loc, iloc, at, iat) on the lent frame, whose
        last column is '__row': a column's position (iloc, iat) counts the
        other columns alone, and choosing every column by position keeps
        '__row', as choosing them by label (loc) does; a column label of
        '__row' (loc, at) raises pandas' own KeyError. A key to write to
        (write) chooses the other columns alone, a whole row among them
        """
        import pandas as pd  # pylint: disable=import-outside-toplevel

        if write and indexer in ('loc', 'iloc') and not isinstance(key, tuple):
            key = (key, slice(None))
        if not isinstance(key, tuple) or len(key) != 2:
            return key
        rows, columns = key
        if indexer in ('loc', 'at'):
            labels = columns if isinstance(columns, list) else [columns]
            if any(isinstance(x, str) and x == row for x in labels):
                getattr(self.data(frame.iloc[:0], [row]), indexer)[key]  # pylint: disable=expression-not-assigned
            if write and indexer == 'loc' and not pd.api.types.is_scalar(columns):
                # The labels chosen from a frame without '__row'
                return rows, list(self.data(frame.iloc[:0], [row]).loc[:, columns].columns)
            return key
        # The columns chosen, by position, from a frame without '__row'
        probe = pd.DataFrame(columns=range(frame.shape[1] - 1))
        chosen = probe.iloc[:, columns]
        if isinstance(chosen, pd.Series):
            return rows, chosen.name
        positions = list(chosen.columns)
        whole = len(positions) == probe.shape[1] and not write
        return rows, (positions + [len(positions)] if whole else positions)

    @staticmethod
    def is_frame(value: Any) -> bool:
        """Whether value is a pandas.DataFrame"""
        import pandas as pd  # pylint: disable=import-outside-toplevel

        return isinstance(value, pd.DataFrame)

    @staticmethod
    def is_missing_mask(key: Any) -> bool:
        """Whether key is a boolean mask with missing values"""
        import pandas as pd  # pylint: disable=import-outside-toplevel

        return (
            isinstance(key, (pd.Series, pd.api.extensions.ExtensionArray))
            and pd.api.types.is_bool_dtype(key.dtype) and bool(key.isna().any())
        )

    @staticmethod
    def item_key(key: Any, frame: Any, row: str) -> Any:  # pylint: disable=unused-argument
        """The key for frame[key]: pandas takes a tuple as one column label"""
        return key

    @staticmethod
    def kept_fields(frame: Any, keep: Dict[str, List[str]]) -> Any:  # pylint: disable=unused-argument
        """frame as it is: pandas has no struct columns"""
        return frame

    def lend(self, frame: Any, columns: List[Any]) -> Any:
        """
        The frame with the lent columns added. The data columns and the
        coordinates are not copied; a time column is (pandas has no public
        way to give an array a zone without a copy).

        A coordinate is lent from a Series that these rows keep and pandas
        cannot write to. pandas does not track an array it was handed, so a
        call that writes to the frame in place (loc, update, fillna with
        inplace=True) would otherwise write into the stored coordinates; with
        the Series kept, pandas copies the column first, and the change is
        discarded with the other lent columns. Should it ever lose track, the
        write raises rather than move a point.
        """
        import pandas as pd  # pylint: disable=import-outside-toplevel
        from geostructures._pandas_row import RowArray  # pylint: disable=import-outside-toplevel

        _warn_old(pd)
        index = frame.index
        lent: Dict[str, Any] = {}
        for column in columns:
            values = column.values
            if column.kind == 'number':
                series = self._rows.kept(pd, values, index)
            elif column.kind == 'time':
                series = pd.Series(values.view('datetime64[us]'), index=index, copy=False)
                if column.zone is not None:
                    series = series.dt.tz_localize('UTC')
                    if column.zone != 'UTC':
                        series = series.dt.tz_convert(column.zone)
                if column.has is not None:
                    # Rows without a time hold 0 in the store; lent as missing
                    series = series.where(column.has)
            else:
                series = pd.Series(RowArray(values), index=index, copy=False)
            lent[column.name] = series

        if frame.columns.has_duplicates:
            return pd.concat([frame, pd.DataFrame(lent)], axis=1)
        return pd.DataFrame({**{x: frame[x] for x in frame.columns}, **lent}, copy=False)

    @staticmethod
    def lent_like(frame: Any) -> List[str]:
        """The columns of frame of '__row's own type"""
        from geostructures._pandas_row import RowDtype  # pylint: disable=import-outside-toplevel

        return [x for x, y in frame.dtypes.items() if isinstance(y, RowDtype)]

    def mutates(self, name: str, kwargs: Dict[str, Any]) -> bool:
        """Whether the method name changes the frame it is called on"""
        return name in self._in_place or kwargs.get('inplace') is True

    @staticmethod
    def named(frame: Any, names: List[str]) -> Any:
        """frame with its columns named names, in order"""
        return frame.set_axis(names, axis=1)

    @staticmethod
    def positions(frame: Any, row: str) -> Tuple[str, Optional[np.ndarray]]:
        """
        The positions '__row' holds: ('ok', positions); ('nulls', None) where
        some are missing; ('changed', None) where '__row' is gone or no longer
        the type it was lent as
        """
        import pandas as pd  # pylint: disable=import-outside-toplevel
        from geostructures._pandas_row import RowDtype  # pylint: disable=import-outside-toplevel

        if row not in frame.columns:
            return 'changed', None
        column = frame[row]
        if not isinstance(column, pd.Series) or not isinstance(column.dtype, RowDtype):
            # More than one column of that name, or of another type
            return 'changed', None
        positions = column.array.positions  # type: ignore[attr-defined]
        if len(positions) and positions.min() < 0:
            return 'nulls', None
        return 'ok', positions

    @staticmethod
    def row_places(frame: Any, lent: Any, row: str) -> List[int]:
        """
        The places in frame of '__row' renamed: found by its own type, among
        the columns the call named anew. A column of a name the frame had is
        never taken for it
        """
        from geostructures._pandas_row import RowDtype  # pylint: disable=import-outside-toplevel

        lent_names = set(lent.columns)
        return [
            i for i, (name, dtype) in enumerate(frame.dtypes.items())
            if name not in lent_names and isinstance(dtype, RowDtype)
        ]

    @staticmethod
    def rows_frame(frame: Any, rows: List[Dict]) -> Any:
        """
        A frame of rows (each a shape's properties) to add to frame, labelled
        after frame's largest label where its index is of integers (from 0
        otherwise)
        """
        import pandas as pd  # pylint: disable=import-outside-toplevel

        _warn_old(pd)
        index = frame.index
        start = 0
        if len(index) and pd.api.types.is_integer_dtype(index.dtype):
            start = int(index.max()) + 1
        return pd.DataFrame(rows, index=pd.RangeIndex(start, start + len(rows)))

    @staticmethod
    def shows_plan(name: str, kwargs: Dict[str, Any]) -> bool:  # pylint: disable=unused-argument
        """Whether the call shows a plan as built: pandas has none"""
        return False

    @staticmethod
    def unchanged(result: Any, lent: Any, row: str) -> bool:
        """
        Whether '__row' in the result is the very memory lent, so no row was
        dropped, added or moved (as after assign), and the rows need not be
        read back. Asked before anything else of the result: False where
        '__row' is gone, held by more than one column or of another type.
        Compared by address, which costs nothing; a copy of the same values
        reads as changed, which only costs taking every row
        """
        import pandas as pd  # pylint: disable=import-outside-toplevel

        if row not in result.columns:
            return False
        column = result[row]
        if not isinstance(column, pd.Series) or column.dtype != lent[row].dtype:
            return False

        def _where(series: Any) -> Tuple[int, Any, int]:
            values = series.array.positions
            return values.__array_interface__['data'][0], values.strides, len(values)

        return _where(column) == _where(lent[row])

    @staticmethod
    def values(frame: Any, name: str, kind: str) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
        """
        The column name of a call's result as a lent column of kind is held:
        float64 or UTC microseconds, and which rows have one (None for all).
        None where it is of another type, or more than one column has the name
        """
        import pandas as pd  # pylint: disable=import-outside-toplevel

        column = frame[name]
        if not isinstance(column, pd.Series):
            return None
        column = column.infer_objects()
        if kind == 'number':
            if not pd.api.types.is_numeric_dtype(column.dtype):
                return None
            return column.to_numpy(dtype=np.float64, na_value=np.nan), None
        if not pd.api.types.is_datetime64_any_dtype(column.dtype):
            return None
        has = column.notna().to_numpy() if column.hasnans else None
        return column.dt.as_unit('us').array.asi8, has

    @staticmethod
    def without(value: Any, row: str) -> Any:
        """
        value, a call's result that is not a frame, without a '__row' entry:
        a row (iloc[0]) or a result per column (apply) is a Series indexed by
        the columns, typed as if '__row' had not been there
        """
        import pandas as pd  # pylint: disable=import-outside-toplevel

        if not isinstance(value, pd.Series) or row not in value.index:
            return value
        value = value.drop(row)
        return value.infer_objects() if value.dtype == object else value

    @staticmethod
    def writing() -> Any:
        """
        The context a call that changes the frame in place runs in. pandas 2
        without copy-on-write writes into memory the frame shares (the
        caller's own frame, the stored points), so the call runs with it on
        """
        import pandas as pd  # pylint: disable=import-outside-toplevel

        if _copy_on_write(pd):
            return contextlib.nullcontext()
        return pd.option_context('mode.copy_on_write', True)


def _data(pd: Any, df: Any, columns: List[str]) -> Any:
    """
    The frame's data columns, sharing their memory with the frame. drop does
    that where pandas copies on write; pandas 2 without copy-on-write would
    copy every column, so the columns are put together without a copy.
    """
    if _copy_on_write(pd):
        return df.drop(columns=[x for x in df.columns if x not in columns])
    if not columns:
        return pd.DataFrame(index=df.index)
    return pd.concat([df[x] for x in columns], axis=1, **_no_copy(pd))


def _coordinates(column: Any) -> Tuple[np.ndarray, Optional[Any]]:
    """
    A coordinate column as float64, and the Series that array is a view of
    (None where it had to be copied: another numeric type, a nullable type)
    """
    values = column.to_numpy(dtype=np.float64, na_value=np.nan)
    if isinstance(column.dtype, np.dtype) and column.dtype == np.float64:
        return values, column
    return values, None


def _time_endpoints(pd: Any, df: Any, field: str):
    """
    Microseconds, presence, and timezone of each row's value for a time
    field, as CollectionBase.from_geopandas reads them, and the Series the
    microseconds are a view of (if they are one). Presence is None when every
    row has a value, and the timezone is one zone for a datetime column (see
    _TimeColumns.from_endpoints).
    """
    n = len(df)
    if field not in df.columns:
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool), None, None

    column = df[field]
    if pd.api.types.is_datetime64_any_dtype(column):
        tz = column.dt.tz
        if tz is None:
            warn_once(
                'Datetime does not contain timezone information; Zulu/UTC time '
                'assumed. (this warning will not repeat)'
            )
            tz = timezone.utc
        if column.dt.unit != 'us':
            column = column.dt.as_unit('us')
        # UTC microseconds for a zoned column, and NaT as a sentinel; never
        # to_numpy(), which gives a zoned column as Timestamp objects
        micros = column.array.asi8
        if column.hasnans:
            present = column.notna().to_numpy()
            return np.where(present, micros, 0), present, tz, None
        return micros, None, tz, column

    # Anything other than a datetime (missing values, strings) is treated as absent
    micros, present = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    tzs = np.full(n, None, dtype=object)
    for i, value in enumerate(column.tolist()):
        if isinstance(value, datetime) and not pd.isnull(value):
            micros[i], tzs[i] = _endpoint(default_to_zulu(value))
            present[i] = True
    return micros, present, tzs, None


def _naive(pd: Any, frame: Any, start: str, end: str) -> Dict[str, bool]:
    """
    Whether each time role's source column is a datetime without a timezone;
    an endpoint without a column of its own takes the other's (see
    _TimeColumns.from_endpoints)
    """
    def _one(field: str) -> Optional[bool]:
        if field not in frame.columns:
            return None
        column = frame[field]
        return bool(pd.api.types.is_datetime64_any_dtype(column) and column.dt.tz is None)

    first, last = _one(start), _one(end)
    return {
        'datetime_start': bool(first if first is not None else last),
        'datetime_end': bool(last if last is not None else first),
    }


def shapes_from_pandas(
    df: Any,
    time_start_field: str = 'datetime_start',
    time_end_field: str = 'datetime_end',
    lon_field: str = 'longitude',
    lat_field: str = 'latitude',
    crs: Optional[str] = None,
) -> Union[List[BaseShape], LazyPoints]:
    """
    Read shapes from a pandas DataFrame. See CollectionBase.from_pandas.

    The points' longitudes, latitudes and times are held as numpy views of the
    frame's own columns wherever the column's type allows; the frame's other
    columns are held as a frame sharing their memory (see _data).

    Args:
        df:
            A pandas.DataFrame

        time_start_field: (Default 'datetime_start')
            The column holding each row's start time

        time_end_field: (Default 'datetime_end')
            The column holding each row's end time

        lon_field: (Default 'longitude')
            The column holding each point's longitude

        lat_field: (Default 'latitude')
            The column holding each point's latitude

        crs: (Optional)
            The CRS of the longitude and latitude columns, projected to WGS84
            as they're read. Not applied to a 'geometry' column of shapes.
            Defaults to None, meaning WGS84.

    Returns:
        The shapes held in a 'geometry' column of shapes, as a list; otherwise
        a LazyPoints with one point per row, holding the frame's other columns
        in a _PandasRows
    """
    wgs84 = is_wgs84(crs)
    import_optional('pandas')
    import pandas as pd

    _warn_old(pd)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f'Expected a pandas DataFrame, not {type(df).__name__}')
    if df.columns.has_duplicates:
        duplicated = df.columns[df.columns.duplicated()].unique().tolist()
        raise ValueError(f'Column names must be unique; repeated {", ".join(map(repr, duplicated))}')

    names = list(df.columns)
    # Each column geostructures writes, where a data column took its name
    # (gs_<name>, see own_name)
    geometry, kind, *z_m_names = (own_name(x, names) for x in ('geometry', 'geometry_type', 'z', 'm'))
    lon_field, lat_field, time_start_field, time_end_field = (
        own_name(x, names) for x in (lon_field, lat_field, time_start_field, time_end_field)
    )
    # geostructures' own form (as to_polars writes it) names each row's shape
    # class, and has Z and M columns where its points did
    typed = kind in names and (
        isinstance(df[kind].dtype, pd.CategoricalDtype) or _is_text(pd, df[kind])
    )
    wkt = False
    if geometry in names:
        column = df[geometry]
        if column.dtype == object:
            shapes = column.tolist()
            if all(isinstance(x, BaseShape) for x in shapes):
                return shapes
        # Text is the points' WKT (as to_pandas writes it) where the frame has
        # no coordinate columns. Beside them, in geostructures' own form it is
        # a property (a list-built collection's 'geometry'); anything else
        # (e.g. text written by another tool) is not a property either
        wkt = _is_text(pd, column) and not (lon_field in names and lat_field in names)
        if wkt or not typed:
            names.remove(geometry)

    # z and m are the points' only after geometry_type: geostructures writes
    # them there, and its data columns always come first
    extra = [
        (role, x) for role, x in zip(('z', 'm'), z_m_names)
        if typed and x in names and names.index(x) > names.index(kind)
    ]
    if typed:
        _check_points(pd, df[kind])
        names.remove(kind)

    coordinate_fields = [] if wkt else [lon_field, lat_field]
    missing = [x for x in coordinate_fields if x not in names]
    if missing:
        raise ValueError(
            f'Expected longitude and latitude columns {lon_field!r} and {lat_field!r} '
            f'(or a geometry column of shapes or WKT points); missing {", ".join(map(repr, missing))}'
        )

    store_fields = list(dict.fromkeys(
        x for x in (*coordinate_fields, *[c for _, c in extra], time_start_field, time_end_field)
        if x in names
    ))

    series: Dict[str, Any] = {}
    z_m: Dict[str, Optional[np.ndarray]] = {'z': None, 'm': None}
    if wkt:
        lons, lats, z_m['z'], z_m['m'] = _wkt_points(pd, df[geometry])
    else:
        lons, lon_series = _coordinates(df[lon_field])
        lats, lat_series = _coordinates(df[lat_field])
        if wgs84:
            series.update({lon_field: lon_series, lat_field: lat_series})
    if not wgs84:
        lons, lats = project_xy(lons, lats, crs, WGS84)
    for role, name in extra:
        z_m[role], series[name] = _coordinates(df[name])
        if np.isnan(z_m[role]).any():  # type: ignore[arg-type]
            raise ValueError(f'The {name!r} column has missing values; a point has {role.upper()} in every row or none')

    start = _time_endpoints(pd, df, time_start_field)
    # One column for both endpoints is read once, so the store holds it once
    end = (
        start if time_end_field == time_start_field
        else _time_endpoints(pd, df, time_end_field)
    )
    series.update({time_start_field: start[3], time_end_field: end[3]})
    times = _TimeColumns.from_endpoints(*start[:3], *end[:3])

    rows = _PandasRows(_data(pd, df, [x for x in names if x not in store_fields]))
    columns = naive_columns(
        {
            'longitude': lon_field, 'latitude': lat_field,
            'datetime_start': time_start_field, 'datetime_end': time_end_field,
            **dict(extra),
        },
        _naive(pd, df, time_start_field, time_end_field),
    )
    return LazyPoints(
        lons, lats, times, rows, columns, {k: v for k, v in series.items() if v is not None},
        None if wgs84 else crs, z_m['z'], z_m['m'],
    )


def _is_text(pd: Any, column: Any) -> bool:
    """Whether a column holds text, missing values aside, whichever type pandas gave it"""
    return pd.api.types.infer_dtype(column, skipna=True) == 'string'


def _check_points(pd: Any, column: Any) -> None:
    """Raise ValueError unless every row of a geometry_type column is 'GeoPoint'"""
    other = (column.astype(object) != 'GeoPoint').to_numpy() | column.isna().to_numpy()
    if other.any():
        row = int(np.flatnonzero(other)[0])
        value = column.iloc[row]
        raise geometry_type_error(column.name, row, None if pd.isna(value) else value)


def _wkt_points(pd: Any, column: Any) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    The points a column of WKT text holds (see wkt_points): read as to_wkt
    writes a point without Z or M where every row is that, else in full
    """
    def _text(row: int) -> Any:
        value = column.iloc[row]
        return None if pd.isna(value) else value

    parts = column.str.extract(WKT_POINT_2D)

    def _number(field: str) -> np.ndarray:
        return pd.to_numeric(parts[field], errors='coerce').to_numpy(dtype=np.float64, na_value=np.nan)

    a, b = _number('a'), _number('b')
    if not (np.isnan(a).any() or np.isnan(b).any()):
        none = np.full(len(a), np.nan)
        return wkt_points(np.full(len(a), '', dtype=object), a, b, none, none, _text)

    parts = column.str.extract(WKT_POINT)
    tag = parts['tag'].fillna('').str.upper().to_numpy(dtype=object)
    return wkt_points(tag, _number('a'), _number('b'), _number('c'), _number('d'), _text)


def _time_series(pd: Any, column: TableColumn, index: Any) -> Any:
    """A time column from its microseconds: in its zone (none for a source without one), NaT where missing"""
    series = pd.Series(column.values.view('datetime64[us]'), index=index, name=column.name)
    if column.zone is not None:
        series = series.dt.tz_localize('UTC')
        if column.zone != 'UTC':
            series = series.dt.tz_convert(column.zone)
    if column.has is not None:
        series = series.where(column.has)
    return series


def _polars_times(pd: Any, column: Any, index: Any) -> Any:
    """A Polars Datetime column as a pandas one, through numpy, in its unit and zone, NaT where missing"""
    unit, zone = column.dtype.time_unit, column.dtype.time_zone
    values = column.to_physical().fill_null(0).to_numpy().view(f'datetime64[{unit}]')
    series = pd.Series(values, index=index, name=column.name)
    if zone is not None:
        series = series.dt.tz_localize('UTC')
        if zone != 'UTC':
            series = series.dt.tz_convert(zone)
    if column.null_count():
        series = series.where(column.is_not_null().to_numpy())
    return series


def _polars_series(pd: Any, column: Any, index: Any) -> Any:
    """
    A Polars Series as a pandas one, through numpy (no pyarrow), with the
    types pyarrow's conversion gives: a datetime in its unit and zone; a date
    in milliseconds; an Enum or Categorical as a category (an Enum's
    categories, ordered, or a Categorical's values in the order first seen); integers
    with a missing value as float64; Null as object holding None. Where
    pyarrow cannot convert (Int128, UInt128) the values are kept as Python ints
    in an object column; a Struct is an object column of dicts; an Array is
    an object column of one numpy array per row, as a List is. Anything else
    as its to_numpy() gives it.
    """
    import polars as pl  # pylint: disable=import-outside-toplevel

    dtype = column.dtype
    if isinstance(dtype, (pl.Enum, pl.Categorical)):
        categories = (
            dtype.categories if isinstance(dtype, pl.Enum)
            else column.drop_nulls().unique(maintain_order=True).cast(pl.String)
        )
        values = pd.Categorical(
            column.cast(pl.String).to_numpy(),
            categories=categories.to_list(),
            ordered=isinstance(dtype, pl.Enum),
        )
        return pd.Series(values, index=index, name=column.name)
    if dtype == pl.Date:
        return pd.Series(column.to_numpy().astype('datetime64[ms]'), index=index, name=column.name)
    if isinstance(dtype, pl.Datetime):
        return _polars_times(pd, column, index)
    if dtype in (pl.Int128, pl.UInt128, pl.Null) or isinstance(dtype, pl.Struct):
        return pd.Series(column.to_list(), index=index, name=column.name, dtype=object)
    if dtype.is_integer() and column.null_count():
        return pd.Series(column.cast(pl.Float64).to_numpy(), index=index, name=column.name)
    values = _array_rows(pl, column) if isinstance(dtype, pl.Array) else column.to_numpy()
    return pd.Series(values, index=index, name=column.name)


def _array_rows(pl: Any, column: Any) -> np.ndarray:
    """
    A Polars Array column as an object array of one numpy array per row (None
    where missing), as pyarrow gives it (the same values; pyarrow may give
    the arrays another dtype, floats for ints beside a null row): cast to a
    List, whose to_numpy()
    gives that, where an Array's gives one array of more dimensions. Polars
    cannot cast a nested Array holding a null, so only the rows present are
    cast.
    """
    present = column.is_not_null()
    rows = np.full(len(column), None, dtype=object)
    rows[present.to_numpy()] = column.filter(present).cast(_list_type(pl, column.dtype)).to_numpy()
    return rows


def _list_type(pl: Any, dtype: Any) -> Any:
    """A Polars Array type as the List type holding the same values"""
    return pl.List(_list_type(pl, dtype.inner)) if isinstance(dtype, pl.Array) else dtype


def _from_polars(pd: Any, frame: Any) -> Any:
    """
    A Polars DataFrame as a pandas one: the tools' own conversion where pyarrow
    is installed, column by column through numpy where it is not
    """
    from geostructures import _polars_io  # pylint: disable=import-outside-toplevel

    if _polars_io._pyarrow():  # pylint: disable=protected-access
        return frame.to_pandas()
    index = pd.RangeIndex(frame.height)
    if not frame.width:
        return pd.DataFrame(index=index)
    return pd.concat([_polars_series(pd, x, index) for x in frame.get_columns()], axis=1)


def frame_has(name: str) -> bool:
    """Whether pandas is installed and its DataFrame has the attribute name"""
    try:
        import pandas as tool  # pylint: disable=import-outside-toplevel
    except ImportError:
        return False
    return hasattr(tool.DataFrame, name)


def held_from_frame(rows: Any) -> _PandasRows:
    """
    as_frame('pandas') from a collection holding another tool's frame
    (a Polars DataFrame): its data, converted by the tools' own conversion
    where pyarrow is installed and column by column through numpy where it
    is not. Copied under pandas 2 without copy-on-write, where a write to the
    new frame could otherwise reach the Polars frame's memory
    """
    import_optional('pandas')
    import pandas as pd

    _warn_old(pd)
    frame = rows.frame
    if not frame.width:
        return _PandasRows(pd.DataFrame(index=pd.RangeIndex(len(rows))))
    converted = _from_polars(pd, frame)
    return _PandasRows(converted if _copy_on_write(pd) else converted.copy(deep=True))


def held_from_light(table: LightTable, converted: Any = None) -> _PandasRows:  # pylint: disable=unused-argument
    """
    as_frame('pandas') from a collection holding no frame: its light table
    into pandas (converted, the columns a list's table keeps for Polars, is
    not used: pandas columns are written to in place, so each frame gets its own)
    """
    import_optional('pandas')
    import pandas as pd

    _warn_old(pd)
    return _PandasRows(light_to_pandas(table))


def light_from_held(rows: _PandasRows) -> LightTable:
    """as_frame('light') from a collection holding a pandas DataFrame (its index is not kept)"""
    return pandas_to_light(rows.frame)


def _joined(pd: Any, columns: List[Any], index: Any) -> Any:
    """Series side by side as a frame, without a copy"""
    if not columns:
        return pd.DataFrame(index=index)
    if _copy_on_write(pd):
        return pd.concat(columns, axis=1)
    return pd.concat(columns, axis=1, **_no_copy(pd))


def table_to_pandas(
    fc: Any,
    include_properties: Optional[List[str]],
    return_geometry: bool,
    geometry_as: str,
    crs: Optional[str],
) -> Any:
    """See CollectionBase.to_pandas"""
    check_geometry_as(geometry_as, ('wkt',), 'to_pandas')
    import_optional('pandas')
    import pandas as pd

    _warn_old(pd)
    source = _state(fc)
    if source is not None and not isinstance(source.properties, _PandasRows):
        # A Polars frame: its own table, then into pandas
        from geostructures._polars_io import table_to_polars  # pylint: disable=import-outside-toplevel

        return _from_polars(
            pd, table_to_polars(fc, include_properties, False, return_geometry, geometry_as, crs, 4)
        )

    table = make_table(fc, include_properties, return_geometry, geometry_as, crs, 3)
    if source is not None:
        held: Any = source.properties
        frame = held.frame
        index = frame.index
        # Shared with the held frame where pandas copies on write; pandas 2
        # without it would write a change to the output through to the
        # frame, so the columns are copied
        share = _copy_on_write(pd)
        data = {
            x: frame[x] if share else frame[x].copy(deep=True)
            for x in table.data if x not in table.missing
        }
    elif table.light is not None:
        # The light table's columns (see _light_frames for their types)
        held = light_to_pandas(table.light)
        index = held.index
        data = {x: held[x] for x in table.light.columns}
    else:
        assert table.rows is not None
        index = pd.RangeIndex(table.n)
        data = {
            x: pd.Series([row.get(x) for row in table.rows], index=index, name=x)
            for x in table.data if x not in table.missing
        }

    columns = [
        pd.Series(None, index=index, name=x, dtype=object) if x in table.missing else data[x]
        for x in table.data
    ]
    for column in table.columns:
        if column.kind == 'time':
            columns.append(_time_series(pd, column, index))
        else:
            columns.append(pd.Series(column.values, index=index, name=column.name))
    return _joined(pd, columns, index)

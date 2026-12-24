"""
Conversion between a sequence of shapes and a Polars frame
"""

__all__ = [
    'collection_to_html', 'frame_has', 'held_from_frame', 'held_from_light', 'light_columns',
    'light_from_held', 'shapes_from_polars', 'shapes_to_polars', 'table_to_polars',
]

import contextlib
import functools
from datetime import datetime, timezone
from functools import partial
import html
import importlib.util
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

import numpy as np

from geostructures._base import BaseShape
from geostructures._crs import WGS84, is_wgs84, project_xy
from geostructures._frame_calls import lent_error, lent_kept, naive_columns
from geostructures._light_frames import light_to_polars, polars_to_light, polars_values
from geostructures._light_table import LightTable
from geostructures._shapely_io import LazyPoints, LazyShapes, stored_coordinates
from geostructures._tables_out import (
    GEOMETRY_AS, GEOMETRY_TYPES, WKT_POINT, WKT_POINT_2D, Table, TableColumn, check_geometry_as,
    geometry_type_error, own_name, wkt_points,
)
from geostructures._tables_out import table as make_table
from geostructures.time import _endpoint, _TimeColumns
from geostructures.utils.conditional_imports import import_optional
from geostructures.utils.functions import default_to_zulu
from geostructures.utils.logging import warn_once


_TIME_KEYS = ('datetime_start', 'datetime_end')

# The hidden names a LazyFrame-held collection's plan keeps the source's own
# longitude and latitude columns under, for the row-order check (see
# _LazyFrameRows), with '_1', '_2'... added where the data has the name;
# never in anything handed to the user
_GUARD = ('__gs_lon', '__gs_lat')

# And of the other columns read from it into the stores: each role's name
_GUARD_OTHERS = {
    'z': '__gs_z', 'm': '__gs_m', 'datetime_start': '__gs_start', 'datetime_end': '__gs_end',
}

# The one field of the struct '__row' is lent as
_FIELD = '__row'

# Collections longer than this show only their first and last _HTML_EDGE shapes
_HTML_MAX_ROWS = 10
_HTML_EDGE = 5


def _column(pl: Any, name: str, values: List[Any]):
    """
    Build one property column. Time columns are converted to UTC; a column
    whose values Polars cannot hold in a single type falls back to pl.Object.
    """
    if name in _TIME_KEYS:
        return pl.Series(
            name,
            [None if x is None else x.astimezone(timezone.utc) for x in values],
            dtype=pl.Datetime('us', 'UTC'),
        )

    try:
        return pl.Series(name, values)
    except TypeError:
        return pl.Series(name, values, dtype=pl.Object)


def _collect(plan: Any, **kwargs: Any) -> Any:
    """Run a plan: every LazyFrame a collection holds is run here, and nowhere else"""
    return plan.collect(**kwargs)


def _default_keys(rows: Sequence[Dict]) -> List[str]:
    """
    The property columns of a frame built without include_properties, given
    each shape's properties: the time columns (if any shape has them), then
    every other key in the order first seen. A property named 'geometry' is
    left out, as the geometry column takes its place.
    """
    seen = list(dict.fromkeys(key for row in rows for key in row))
    keys = [k for k in _TIME_KEYS if k in seen] + [k for k in seen if k not in _TIME_KEYS]
    return [key for key in keys if key != 'geometry']


def _named(frame: Any, names: List[str]) -> Any:
    """A DataFrame or LazyFrame with its columns named names, in order, by place"""
    import polars as pl  # pylint: disable=import-outside-toplevel

    return frame.select([pl.nth(i).alias(name) for i, name in enumerate(names)])


def _picklable(state: Dict[str, Any], plan: Any) -> Dict[str, Any]:
    """
    An object's state for pickle, holding the LazyFrame plan. A plan holding
    a Python function (the lend's, after a frame call) is pickled by Polars
    with cloudpickle; without it, an ImportError naming the extra rather than
    Polars' own error
    """
    try:
        import cloudpickle  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
        import polars as pl  # pylint: disable=import-outside-toplevel

        try:
            plan.serialize()
        except pl.exceptions.ComputeError as exc:
            raise ImportError(
                'Pickling a collection read from a LazyFrame after frame calls needs cloudpickle. '
                'Please execute the following command to continue:\n'
                '    pip install geostructures[polars]\n'
                '(or pip install cloudpickle)'
            ) from exc
    return state


def _taken(pl: Any, stored: Any, has: Any, idx: Any) -> Any:
    """
    The stored values at the positions idx (a batch of '__row'), for a
    LazyFrame's lend: where has is given, missing at the rows it marks False
    (rows without a time hold 0 in the store)
    """
    taken = stored.gather(idx)
    if has is None:
        return taken
    return pl.select(pl.when(has.gather(idx)).then(taken)).to_series()


class _FrameRows(Sequence[Dict]):
    """
    The data of a collection held in a Polars DataFrame: the rows, each built
    as a dict only when it's asked for, so a frame's columns needn't be
    converted to Python objects up front. Row i belongs to point i.
    """

    def __init__(self, frame: Any, n: int):
        # A frame without columns has no rows, so the length is kept apart
        self._frame = frame
        self._n = n

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, row):  # type: ignore[override]
        if not self._frame.width:
            return {}
        return self._frame.row(row, named=True)

    @property
    def columns(self) -> List[str]:
        """The data's column names"""
        return self._frame.columns

    @property
    def frame(self) -> Any:
        """The data, as a polars.DataFrame"""
        return self._frame

    @property
    def frame_calls(self) -> '_PolarsFrameCalls':
        """What frame calls need to know about Polars (see geostructures._frame_calls)"""
        return _FRAME_CALLS

    def rows(self, idx: Sequence[int]) -> List[Dict]:
        """The rows at the positions idx, as dicts, taken together: each equals the row read alone"""
        frame = self._frame
        if not frame.width:
            return [{} for _ in range(len(idx))]
        return frame[np.asarray(idx, dtype=np.intp)].rows(named=True)

    def take(self, idx: np.ndarray) -> '_FrameRows':
        """The rows idx selects, in its order"""
        frame = self._frame
        return _FrameRows(frame[idx] if frame.width else frame, len(idx))


class _PolarsFrameCalls:
    """
    The Polars part of frame calls on a collection holding a polars.DataFrame
    (see geostructures._frame_calls): lending columns, reading '__row' back,
    and the methods that summarise a frame rather than give its rows.

    '__row' is lent as a one-field struct, Struct({'__row': Int64}), so that
    Polars' numeric and integer selectors (cs.numeric(), cs.integer()) pass
    it by; anything that does change it is caught by positions().
    """

    tool = 'Polars'
    lazy = False

    # Polars chooses columns with select; fc[['a', 'b']] gives Polars' frame
    column_lists = False

    # Polars has no indexer properties (pandas' loc and iloc)
    indexers: frozenset = frozenset()

    # Columns the frame holds beside the lent ones, never handed to the user
    hidden: Tuple[str, ...] = ()

    # Never the collection's rows: they run on the frame without '__row', and
    # what they give back is returned as it is. The first group reduce the
    # frame keeping its column names (so they would give a '__row' of
    # statistics); the next read rows or compare whole rows, which '__row'
    # would make all different, or show them; the last reshape, turning
    # column names into values, so '__row' would become data.
    summaries = frozenset({
        'approx_n_unique', 'corr', 'count', 'describe', 'max', 'max_horizontal', 'mean',
        'mean_horizontal', 'median', 'min', 'min_horizontal', 'n_unique', 'null_count',
        'product', 'quantile', 'std', 'sum', 'sum_horizontal', 'var',
        'collect_schema', 'equals', 'estimated_size', 'get_column', 'get_columns', 'glimpse',
        'hash_rows', 'is_duplicated', 'is_unique', 'item', 'iter_columns', 'iter_rows',
        'iter_slices', 'partition_by', 'row', 'rows', 'rows_by_key', 'serialize', 'show',
        'transpose',
        'melt', 'pivot', 'unpivot',
        # Groups (step 5 designs grouping), and a column's place by name
        'get_column_index', 'group_by', 'group_by_dynamic', 'rolling',
    })

    @staticmethod
    def _series(pl: Any, column: Any) -> Any:
        """A lent column as a Series, sharing the store's memory"""
        if column.kind == 'row':
            return pl.Series(_FIELD, column.values).to_frame().to_struct(column.name)
        series = pl.Series(column.name, column.values)
        if column.kind == 'time':
            series = series.cast(pl.Datetime('us', column.zone))
            if column.has is not None:
                # Rows without a time hold 0 in the store; lent as missing,
                # which adds a validity mask and copies nothing else
                series = pl.select(
                    pl.when(pl.Series(column.has)).then(series).alias(column.name)
                ).to_series()
        return series

    @staticmethod
    def columns(frame: Any) -> List[str]:
        """The frame's column names"""
        return frame.columns

    @staticmethod
    def concat(frame: Any, n: int, other: Any, k: int) -> Any:
        """
        The n rows of frame followed by the k rows of other, matched by
        column name; a column one of them lacks is missing in its rows.
        Columns of the same name and different types raise Polars' own error
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        if not frame.width and not other.width:
            return frame

        def _filled(part: Any, height: int, add: Any) -> Any:
            missing = [(x, y) for x, y in add.schema.items() if x not in part.columns]
            nulls = [pl.repeat(None, height, dtype=y, eager=True).alias(x) for x, y in missing]
            return part.hstack(nulls) if part.width else pl.DataFrame(nulls)

        frame, other = _filled(frame, n, other), _filled(other, k, frame)
        return pl.concat([frame, other.select(frame.columns)], how='vertical', rechunk=False)

    @staticmethod
    def call(  # pylint: disable=too-many-arguments
        frame: Any, row: str, name: str, args: Tuple, kwargs: Dict[str, Any]
    ) -> Any:
        """The frame's method name, called on the lent frame"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        if name == 'select':
            # Choosing columns keeps the rows. Not select('__row', ...):
            # Polars broadcasts an aggregate beside it, giving every row the
            # aggregate. A result as tall as the frame is its rows, and gets
            # '__row' back, unless it holds '__row' renamed (a rename of every
            # column, for _frame_calls to name back); any other is the tool's
            # own frame
            result = frame.select(*args, **kwargs)
            renamed = frame.schema[row] in result.dtypes
            if result.height == frame.height and row not in result.columns and not renamed:
                result = result.with_columns(frame.get_column(row))
            return result
        if name in ('extend', 'vstack') and args and isinstance(args[0], pl.DataFrame):
            # Rows from a frame of the user's: it has no '__row' or lent
            # columns, which are added empty for Polars to take it, so the
            # rows have no point or time (refused, as a concat is)
            other = args[0]
            if set(other.columns) < set(frame.columns):
                other = other.with_columns(
                    pl.lit(None, dtype=dtype).alias(x)
                    for x, dtype in frame.schema.items() if x not in other.columns
                ).select(frame.columns)
            args = (other, *args[1:])
        if name == 'unique' and not args and kwargs.get('subset') is None:
            # Unique over every column but '__row', which differs on every row
            kwargs = {**kwargs, 'subset': [x for x in frame.columns if x != row]}
        return getattr(frame, name)(*args, **kwargs)

    @staticmethod
    def data(frame: Any, names: List[str]) -> Any:
        """
        The frame without the columns names. Not frame.drop, which brings
        every column into one chunk where they are chunked differently (as
        after a join)
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        drop = set(names)
        return pl.DataFrame([frame.get_column(x) for x in frame.columns if x not in drop])

    @staticmethod
    def described(name: str, empty: Any, n: int) -> Tuple[bool, Any]:
        """
        An attribute read from the names and types alone (empty is the lent
        frame without rows and without '__row'), so that reading it lends nothing
        """
        if name in ('columns', 'dtypes', 'schema', 'width'):
            return True, getattr(empty, name)
        if name == 'height':
            return True, n
        if name == 'shape':
            return True, (n, empty.width)
        return False, None

    @staticmethod
    def drop(frame: Any, names: List[str]) -> Any:
        """A frame handed to the user, without the columns names"""
        return frame.drop([x for x in names if x in frame.columns])

    @staticmethod
    def dropped_at(frame: Any, at: List[int]) -> Any:
        """A frame handed to the user, without its columns at the places at"""
        return frame.drop([frame.columns[i] for i in at])

    @staticmethod
    def dtypes(frame: Any) -> List[Tuple[str, Any]]:
        """Each column's name and type, in order"""
        return list(frame.schema.items())

    @staticmethod
    def empty(frame: Any) -> Any:
        """The frame's columns, without rows"""
        return frame.clear()

    @staticmethod
    def fields(frame: Any) -> Dict[str, List[str]]:
        """The struct columns of frame, each with its fields' names"""
        return _fields(frame.schema)

    @staticmethod
    def held(frame: Any, n: int) -> _FrameRows:
        """The data of a collection of n rows"""
        return _FrameRows(frame, n)

    @staticmethod
    def is_frame(value: Any) -> bool:
        """Whether value is a polars.DataFrame"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return isinstance(value, pl.DataFrame)

    @staticmethod
    def is_missing_mask(key: Any) -> bool:
        """Whether key is a boolean mask with missing values"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return isinstance(key, pl.Series) and key.dtype == pl.Boolean and key.null_count() > 0

    @staticmethod
    def item_key(key: Any, frame: Any, row: str) -> Any:
        """
        The key frame[rows, columns] takes on the lent frame, whose last
        column is '__row': a column's position counts the other columns
        alone, '__row' is not a column (Polars' own error), and every column
        chosen keeps '__row', so the rows are still a collection's
        """
        if len(key) != 2:
            return key
        rows, columns = key
        chosen = frame.clear().drop(row)[:, columns]
        if not hasattr(chosen, 'columns'):
            return rows, chosen.name
        names = chosen.columns
        return rows, (names + [row] if len(names) == frame.width - 1 else names)

    @staticmethod
    def kept_fields(frame: Any, keep: Dict[str, List[str]]) -> Any:
        """frame with each struct column of keep holding those fields alone"""
        return _kept_fields(frame, keep)

    @staticmethod
    def lazied(plan: Any, columns: List[str], n: int) -> '_LazyFrameRows':
        """
        The data of a collection of n rows held in plan, a LazyFrame made from
        the held frame (whose columns are columns). Its rows are the frame's,
        so there is nothing for the row-order check to compare
        """
        return _LazyFrameRows(plan, n, columns, None, None, None)

    def lend(self, frame: Any, columns: List[Any]) -> Any:
        """
        The frame with the lent columns added, none of them copied. Each is
        cut into the chunks the frame's own columns have: a frame read from
        Parquet comes in many, and Polars would otherwise bring every column
        into one chunk on every call
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        lent = [self._series(pl, x) for x in columns]
        if not frame.width:
            return pl.DataFrame(lent)

        first = frame.get_column(frame.columns[0])
        if first.n_chunks() > 1:
            lengths = [len(x) for x in first.get_chunks()]
            offsets = np.cumsum([0] + lengths[:-1]).tolist()
            lent = [
                pl.concat([x.slice(o, k) for o, k in zip(offsets, lengths)], rechunk=False)
                for x in lent
            ]
        return frame.with_columns(lent)

    @staticmethod
    def lent_like(frame: Any) -> List[str]:
        """The columns of frame of '__row's own type"""
        return _lent_like(frame.schema)

    @staticmethod
    def mutates(name: str, kwargs: Dict[str, Any]) -> bool:  # pylint: disable=unused-argument
        """Whether the method name changes the frame it is called on: no Polars method is treated so"""
        return False

    @staticmethod
    def named(frame: Any, names: List[str]) -> Any:
        """frame with its columns named names, in order, without a copy"""
        return _named(frame, names)

    @staticmethod
    def positions(frame: Any, row: str) -> Tuple[str, Optional[np.ndarray]]:
        """
        The positions '__row' holds: ('ok', positions); ('nulls', None) where
        some are missing; ('changed', None) where '__row' is gone or no longer
        the type it was lent as
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        if row not in frame.columns:
            return 'changed', None
        column = frame.get_column(row)
        if column.dtype != pl.Struct({_FIELD: pl.Int64}):
            return 'changed', None
        field = column.struct.field(_FIELD)
        if column.null_count() or field.null_count():
            return 'nulls', None
        return 'ok', field.to_numpy()

    @staticmethod
    def row_places(frame: Any, lent: Any, row: str) -> List[int]:
        """
        The places in frame of '__row' renamed, found by the type it is lent
        as, which no data column has
        """
        row_type = lent.schema[row]
        return [i for i, dtype in enumerate(frame.dtypes) if dtype == row_type]

    @staticmethod
    def rows_frame(frame: Any, rows: List[Dict]) -> Any:
        """
        A frame of rows (each a shape's properties) to add to frame: its
        columns, each with frame's type, then any key frame lacks. A value a
        column's type cannot hold raises Polars' own error
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        schema = frame.schema
        keys = list(dict.fromkeys([*schema.names(), *(key for row in rows for key in row)]))
        columns = []
        for key in keys:
            values = [row.get(key) for row in rows]
            if key in schema:
                columns.append(pl.Series(key, values, dtype=schema[key], strict=True))
                continue
            try:
                columns.append(pl.Series(key, values))
            except TypeError:
                columns.append(pl.Series(key, values, dtype=pl.Object))
        return pl.DataFrame(columns)

    @staticmethod
    def shows_plan(name: str, kwargs: Dict[str, Any]) -> bool:  # pylint: disable=unused-argument
        """Whether the call shows a plan as built: a DataFrame has none"""
        return False

    @staticmethod
    def unchanged(result: Any, lent: Any, row: str) -> bool:
        """
        Whether '__row' in the result is the very memory lent, so no row was
        dropped, added or moved (as after with_columns), and the rows need not
        be read back. Asked before anything else of the result: False where
        '__row' is gone, of another type or has missing values. Compared by
        chunk lengths, then by each chunk's address, which costs nothing
        however many chunks the frame has; a copy of the same values reads as
        changed, which only costs taking every row
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        if row not in result.columns:
            return False
        column = result.get_column(row)
        if column.dtype != pl.Struct({_FIELD: pl.Int64}) or column.null_count():
            return False
        field = column.struct.field(_FIELD)
        lent_field = lent.get_column(row).struct.field(_FIELD)
        if field.null_count() or field.chunk_lengths() != lent_field.chunk_lengths():
            return False

        def _addresses(chunked: Any) -> List[int]:
            return [
                x.to_numpy(allow_copy=False).__array_interface__['data'][0]
                for x in chunked.get_chunks()
            ]

        try:
            return _addresses(field) == _addresses(lent_field)
        except RuntimeError:  # pragma: no cover
            # Polars could not read a chunk without a copy
            return False

    @staticmethod
    def values(frame: Any, name: str, kind: str) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
        """
        The column name of a call's result as a lent column of kind is held:
        float64 or UTC microseconds, and which rows have one (None for all).
        None where it is of another type
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        column = frame.get_column(name)
        if kind == 'number':
            if not column.dtype.is_numeric():
                return None
            return column.cast(pl.Float64).to_numpy(), None
        if column.dtype == pl.Date:
            column = column.cast(pl.Datetime('us'))
        if not isinstance(column.dtype, pl.Datetime):
            return None
        has = column.is_not_null().to_numpy() if column.null_count() else None
        return column.dt.cast_time_unit('us').to_physical().fill_null(0).to_numpy(), has

    @staticmethod
    def without(value: Any, row: str) -> Any:  # pylint: disable=unused-argument
        """A call's result that is not a frame: Polars gives none indexed by the columns"""
        return value

    @staticmethod
    def writing() -> Any:
        """The context a call that changes the frame in place runs in: none is needed"""
        return contextlib.nullcontext()


_FRAME_CALLS = _PolarsFrameCalls()


def _fields(schema: Any) -> Dict[str, List[str]]:
    """The struct columns of schema, each with its fields' names"""
    import polars as pl  # pylint: disable=import-outside-toplevel

    return {
        x: [field.name for field in y.fields]
        for x, y in schema.items() if isinstance(y, pl.Struct)
    }


def _kept_fields(frame: Any, keep: Dict[str, List[str]]) -> Any:
    """frame (or a plan) with each struct column of keep holding those fields alone"""
    import polars as pl  # pylint: disable=import-outside-toplevel

    return frame.with_columns([
        pl.struct([pl.col(x).struct.field(y) for y in fields]).alias(x)
        for x, fields in keep.items()
    ])


def _lent_like(schema: Any) -> List[str]:
    """The columns of schema of '__row's own type"""
    import polars as pl  # pylint: disable=import-outside-toplevel

    return [x for x, y in schema.items() if y == pl.Struct({_FIELD: pl.Int64})]


class _LazyFrameRows(Sequence[Dict]):  # pylint: disable=too-many-instance-attributes
    """
    The data of a collection held in a Polars LazyFrame. Nothing is collected
    until a row is asked for; a subset adds its rows to the plan (as a
    gather) rather than collecting.

    The plan also yields the source's longitude and latitude columns, and its
    Z, M and time columns where it has them (under hidden names from _GUARD
    and _GUARD_OTHERS, for a plan from_polars made). When it is collected they
    are read as from_polars read them and compared with the stored points (see
    match_points) and the values first read (others): a plan that gives its
    rows back in another order on a later run (unique, group_by or a join
    without maintain_order, for instance) would otherwise attach each row's
    data to another row's point or time, silently. The coordinates alone would
    not show it where points repeat (a device that does not move). A plan made from a DataFrame (lazy() on a
    collection holding one) has no such columns and is not checked.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        plan: Any,
        n: int,
        columns: List[str],
        lon_field: Optional[str],
        lat_field: Optional[str],
        crs: Optional[str],
        given: Optional[Tuple[Any, Dict[str, str]]] = None,
        source: Optional[Tuple[Any, Tuple[Any, ...]]] = None,
        raw: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        others: Optional[Dict[str, np.ndarray]] = None,
    ):
        self._plan = plan
        # The plan's other checked columns (Z, M and times), each with its
        # values as first read (see _other_values)
        self._others = others or {}
        # For a source in another crs, its x and y as the check reads them
        # (before projection), so the check in a lazy output compares them
        # with numpy alone (see raw)
        self._raw = raw
        # The plan the data columns are read from (by their own names) and
        # the expressions giving the checked columns on it (as guard), for an
        # output that checks its rows without the hidden names (see source)
        self._source = source
        self._n = n
        self._columns = columns
        # How from_polars read the points, to read them again for the check
        self._read = lon_field, lat_field, crs
        self._points: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._collected: Optional[Any] = None
        # The LazyFrame from_polars was given (with any subset's rows taken
        # from it too), and the source column of each store it holds exactly:
        # what to_polars(lazy=True) returns, renamed, where it can (see given)
        self._given = given

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, row):  # type: ignore[override]
        if not self._columns:
            return {}
        return self.collect().row(row, named=True)

    def __getstate__(self) -> Dict[str, Any]:
        return _picklable(self.__dict__, self._plan)

    @property
    def columns(self) -> List[str]:
        """The data's column names"""
        return list(self._columns)

    @property
    def crs(self) -> Optional[str]:
        """The CRS the checked columns are in (None for WGS84)"""
        return self._read[2]

    @property
    def frame(self) -> Any:
        """The data, as a polars.LazyFrame"""
        return self._plan.select(self._columns)

    @property
    def frame_calls(self) -> '_LazyPolarsFrameCalls':
        """What frame calls need to know about Polars (see geostructures._frame_calls)"""
        return _LazyPolarsFrameCalls(self.guard, self.expected)

    @property
    def expected(self) -> Optional[Tuple[bool, Tuple[np.ndarray, ...]]]:
        """
        What the row-order check compares the plan's checked columns with,
        worked out on this thread: whether the coordinates are wrapped first
        (a WGS84 source), and the values of each column of guard: the stored
        points, or a source's own x and y in another crs, then the others.
        None where the plan is not checked
        """
        if not self.guard:
            return None
        wrap = is_wgs84(self.crs)
        pair = self._points if wrap else self._raw
        assert pair is not None
        return wrap, (*pair, *self._others.values())

    @property
    def given(self) -> Optional[Tuple[Any, Dict[str, str]]]:
        """
        The plan as from_polars was given it, with this collection's rows,
        and each role ('longitude', 'datetime_start'...) whose store holds
        exactly its source column (cast to float64, or to microseconds),
        mapped to that column; None for a plan made otherwise
        """
        return self._given

    @property
    def others(self) -> Dict[str, np.ndarray]:
        """The plan's checked columns after the coordinates, each with its values as first read"""
        return self._others

    @property
    def source(self) -> Tuple[Any, Optional[Tuple[Any, ...]]]:
        """
        A plan holding the data columns, by their names, and the expressions
        on it giving the source's columns of guard as the row-order check
        reads them (None where the plan is not checked)
        """
        if self._source is not None:
            return self._source
        guard = self.guard
        if not guard:
            return self._plan, None

        import polars as pl  # pylint: disable=import-outside-toplevel

        return self._plan, tuple(pl.col(x) for x in guard)

    @property
    def guard(self) -> Tuple[str, ...]:
        """The plan's columns the row-order check reads (none if it is not checked)"""
        lon_field, lat_field, _ = self._read
        return () if lon_field is None or lat_field is None else (lon_field, lat_field, *self._others)

    @property
    def plan(self) -> Any:
        """The plan: the data columns and the checked columns"""
        return self._plan

    def collect(self) -> Any:
        """
        The data as a polars.DataFrame, collected the first time it's asked
        for. Raises ValueError if the plan's points or times are not the
        stored ones.
        """
        if self._collected is None:
            frame = _collect(self._plan)
            stored = self._points
            if stored is not None:
                check_guard(frame, self.guard, self.crs, *stored, self._others)
            self._collected = frame.select(self._columns)
        return self._collected

    def give(self, plan: Any, roles: Dict[str, str]) -> None:
        """The plan from_polars was given, and the roles it holds exactly (see given)"""
        self._given = plan, roles

    def match_points(self, lons: np.ndarray, lats: np.ndarray) -> None:
        """The stored points the plan's rows must match when collected"""
        self._points = lons, lats

    def take(self, idx: np.ndarray) -> '_LazyFrameRows':
        """The rows idx selects, in its order, added to the plan"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        rows = pl.all().gather(pl.Series(idx, dtype=pl.Int64))
        source = self._source
        if source is not None:
            source = source[0].select(rows), source[1]
        # A subset is not the plan as given: its rows are positions in it,
        # which a later run need not keep, so its output is checked (no given)
        raw = None if self._raw is None else (self._raw[0][idx], self._raw[1][idx])
        return _LazyFrameRows(
            self._plan.select(rows), len(idx), self._columns, *self._read, source=source, raw=raw,
            others={x: values[idx] for x, values in self._others.items()},
        )


class _PendingRows:  # pylint: disable=too-few-public-methods
    """
    The data of a collection made by a frame call on a LazyFrame, before its
    rows are known: the call's plan, holding the data columns, '__row' (each
    row's position in the points the chain of calls started from) and the
    row-order check's columns. See geostructures._frame_calls.resolve.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        plan: Any,
        row: str,
        columns: List[str],
        guard: Tuple[str, ...],
        crs: Optional[str],
        others: Dict[str, np.ndarray],
    ):
        self.plan = plan
        self.row = row
        self.columns = columns
        self.guard = guard
        self.crs = crs
        # The other checked columns' values (see _LazyFrameRows.others), of the
        # points the chain started from: '__row' says which is each row's
        self.others = others
        # The checked coordinates as resolve read them, before projection (see
        # _LazyFrameRows.raw)
        self.raw: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def __getstate__(self) -> Dict[str, Any]:
        return _picklable(self.__dict__, self.plan)

    @property
    def frame(self) -> Any:
        """The data, as a polars.LazyFrame"""
        return self.plan.select(self.columns)

    @property
    def frame_calls(self) -> '_LazyPolarsFrameCalls':
        """What frame calls need to know about Polars (see geostructures._frame_calls)"""
        return _LazyPolarsFrameCalls(self.guard)


class _LazyPolarsFrameCalls:
    """
    The Polars part of frame calls on a collection holding a polars.LazyFrame
    (see geostructures._frame_calls). A call adds to the plan and runs
    nothing. '__row' is numbered on the plan as it stands, and before every
    call the lent columns are taken from the points by it, inside the plan,
    so a change a call makes to one is not seen by the next, as with a
    DataFrame. The collection a call gives knows its rows only once its plan
    has been run for '__row' (resolve).
    """

    tool = 'Polars'
    lazy = True

    column_lists = False

    indexers: frozenset = frozenset()

    # As for a DataFrame: reducers keeping the column names, the methods that
    # run the plan or describe it, which would show '__row', and the reshapes
    summaries = frozenset({
        'approx_n_unique', 'count', 'describe', 'max', 'mean', 'median', 'min',
        'null_count', 'quantile', 'std', 'sum', 'var',
        'collect_async', 'collect_batches', 'collect_schema', 'execute', 'explain', 'fetch',
        'inspect', 'profile', 'serialize', 'show', 'show_graph',
        'melt', 'pivot', 'unpivot',
        'group_by', 'group_by_dynamic', 'rolling',
    })

    def __init__(
        self,
        guard: Tuple[str, ...],
        expected: Optional[Tuple[bool, Tuple[np.ndarray, ...]]] = None,
    ):
        # The row-order check's columns the plan keeps, under hidden names
        # (see check_guard)
        self.hidden = guard
        # What lend checks '__row' against (see _LazyFrameRows.expected):
        # given for a plan '__row' is numbered on, None for a chain's plan,
        # whose '__row' was checked where it was numbered
        self.expected = expected

    def call(  # pylint: disable=too-many-arguments
        self, frame: Any, row: str, name: str, args: Tuple, kwargs: Dict[str, Any]
    ) -> Any:
        """The plan's method name, called on the lent plan"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        names = frame.collect_schema().names()
        if name in ('select', 'select_seq'):
            # Choosing columns keeps the rows, as with a DataFrame. A plan's
            # height is not known before it runs, so the call is tried on no
            # rows: an aggregate gives a row there, and the call is then run
            # as written (no '__row': the tool's own frame)
            chosen = getattr(pl.LazyFrame(schema=frame.collect_schema()), name)(*args, **kwargs)
            renamed = frame.collect_schema()[row] in chosen.collect_schema().dtypes()
            if chosen.collect().height or renamed:
                # (Holding '__row' renamed, it is a rename of every column, for
                # _frame_calls to name back)
                return getattr(frame, name)(*args, **kwargs)
            kept = chosen.collect_schema().names()
            keep = [x for x in (row, *self.hidden) if x in names and x not in kept]
            return getattr(frame, name)(*keep, *args, **kwargs)
        if name == 'unique' and not args and kwargs.get('subset') is None:
            # Unique over every column but '__row' and the hidden ones
            hidden = {row, *self.hidden}
            kwargs = {**kwargs, 'subset': [x for x in names if x not in hidden]}
        return getattr(frame, name)(*args, **kwargs)

    @staticmethod
    def check_guard(
        rows: Any, frame: Any, lons: np.ndarray, lats: np.ndarray, idx: Optional[np.ndarray]
    ) -> None:
        """
        Raise ValueError unless frame's checked columns are the points lons,
        lats, and the other values at idx (None for all, in order)
        """
        others = rows.others if idx is None else {x: y[idx] for x, y in rows.others.items()}
        check_guard(frame, rows.guard, rows.crs, lons, lats, others)

    @staticmethod
    def collected(plan: Any, kwargs: Dict[str, Any]) -> Any:
        """The plan run, as collect(**kwargs) would run it"""
        return _collect(plan, **kwargs)

    @staticmethod
    def columns(frame: Any) -> List[str]:
        """The plan's column names"""
        return frame.collect_schema().names()

    @staticmethod
    def described(name: str, empty: Any, n: int) -> Tuple[bool, Any]:  # pylint: disable=unused-argument
        """
        An attribute read from the names and types alone (empty is the lent
        plan without rows and without '__row'), so that reading it runs
        nothing. Every attribute of a LazyFrame that is not a method
        (columns, dtypes, schema, width) is one of those
        """
        return True, getattr(empty, name)

    def drop(self, frame: Any, names: List[str]) -> Any:
        """A plan handed to the user, without the columns names or the hidden ones"""
        present = frame.collect_schema().names()
        return frame.drop([x for x in (*names, *self.hidden) if x in present])

    @staticmethod
    def dropped_at(frame: Any, at: List[int]) -> Any:
        """A plan handed to the user, without its columns at the places at"""
        present = frame.collect_schema().names()
        return frame.drop([present[i] for i in at])

    @staticmethod
    def dtypes(frame: Any) -> List[Tuple[str, Any]]:
        """Each of the plan's columns' name and type, in order"""
        return list(frame.collect_schema().items())

    @staticmethod
    def eager(frame: Any, columns: List[str], n: int) -> _FrameRows:
        """The data of a collection of n rows, the columns of a collected plan"""
        return _FrameRows(frame.select(columns), n)

    @staticmethod
    def empty(frame: Any) -> Any:
        """The plan's columns, without rows"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return pl.LazyFrame(schema=frame.collect_schema())

    @staticmethod
    def fields(frame: Any) -> Dict[str, List[str]]:
        """The struct columns of frame's plan, each with its fields' names"""
        return _fields(frame.collect_schema())

    @staticmethod
    def is_frame(value: Any) -> bool:
        """Whether value is a polars.LazyFrame"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return isinstance(value, pl.LazyFrame)

    @staticmethod
    def is_missing_mask(key: Any) -> bool:
        """A LazyFrame takes no mask: see _PolarsFrameCalls.is_missing_mask"""
        return _PolarsFrameCalls.is_missing_mask(key)

    @staticmethod
    def item_key(key: Any, frame: Any, row: str) -> Any:  # pylint: disable=unused-argument
        """A LazyFrame takes no key but a slice (its own TypeError)"""
        return key

    @staticmethod
    def kept_fields(frame: Any, keep: Dict[str, List[str]]) -> Any:
        """The plan with each struct column of keep holding those fields alone"""
        return _kept_fields(frame, keep)

    def lend(self, frame: Any, row: str, columns: List[Any]) -> Any:
        """
        The plan with the lent columns added, each taken from the points by
        '__row' inside the plan; nothing is copied or run. Each is taken in
        an elementwise map_batches, which Polars places after the plan's
        filters, so only the rows a chain keeps are taken (and a streaming
        run takes each batch's own). '__row' numbers the source's rows as it
        gives them on each run, so where it is numbered it is first checked
        against the plan's own coordinates (see _row_checked): everything
        taken by it, by any call or output, raises rather than pairing a
        row with another row's point
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        if self.expected is not None and columns:
            frame = frame.with_columns(_row_check(pl, row, self.hidden, self.expected))
        lent = []
        for column in columns:
            stored = pl.Series(column.values)
            dtype = stored.dtype
            if column.kind == 'time':
                dtype = pl.Datetime('us', column.zone)
                stored = stored.cast(dtype)
            has = None if column.has is None else pl.Series(column.has)
            lent.append(
                pl.col(row).struct.field(_FIELD).map_batches(
                    partial(_taken, pl, stored, has), return_dtype=dtype, is_elementwise=True
                ).alias(column.name)
            )
        return frame.with_columns(lent)

    @staticmethod
    def lent_checked(frame: Any, row: Optional[str], columns: Dict[str, Any]) -> Any:
        """
        A plan a function given to pipe gave back, whose '__row' (its column
        row) is checked inside the plan: everything taken by it raises where
        columns, each of the plan's columns that should hold a lent one, no
        longer do (see _lent_checked). As it is where it has no '__row'
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        if not columns or row is None or frame.collect_schema()[row] != pl.Struct({_FIELD: pl.Int64}):
            return frame
        checked = functools.partial(_lent_checked, row=row, columns=columns)
        return frame.with_columns(pl.struct(row, *columns).map_batches(
            checked, return_dtype=pl.Struct({_FIELD: pl.Int64}), is_elementwise=True
        ).alias(row))

    @staticmethod
    def lent_in_order(rows: Any, columns: List[Any]) -> Any:
        """
        The data's plan with the lent columns added as they are, for a plan
        whose rows are the points' in order: no '__row' is needed to take
        them, and they are added inside the plan after the same check the
        collection's own collect() makes (see _stores_checked)
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        series = [_PolarsFrameCalls._series(pl, x) for x in columns]
        return _stores_checked(pl, rows, series, rows.columns)

    @staticmethod
    def lent_like(frame: Any) -> List[str]:
        """The columns of frame's plan of '__row's own type"""
        return _lent_like(frame.collect_schema())

    @staticmethod
    def mutates(name: str, kwargs: Dict[str, Any]) -> bool:  # pylint: disable=unused-argument
        """Whether the method name changes the plan it is called on: none does"""
        return False

    @staticmethod
    def named(frame: Any, names: List[str]) -> Any:
        """The plan with its columns named names, in order"""
        return _named(frame, names)

    @staticmethod
    def numbered(rows: Any, row: str) -> Any:
        """The data's plan with '__row': numbered here on the plan as it stands
        (after any subset's gather), unless a call has already numbered it"""
        if isinstance(rows, _PendingRows):
            return rows.plan

        import polars as pl  # pylint: disable=import-outside-toplevel

        return rows.plan.with_row_index(row).with_columns(
            pl.struct(pl.col(row).cast(pl.Int64).alias(_FIELD)).alias(row)
        )

    def pending(self, result: Any, row: str, lent: List[str], rows: Any) -> Optional[_PendingRows]:
        """
        The data of the collection a call gave, from its plan: without the
        lent columns lent, keeping '__row' and the checked columns. None
        where the plan no longer holds '__row' as it was lent (rows is the
        data the call was made on)
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        schema = result.collect_schema()
        if schema.get(row) != pl.Struct({_FIELD: pl.Int64}):
            return None
        names = schema.names()
        drop = [x for x in lent if x in names]
        guard = rows.guard if all(x in names for x in rows.guard) else ()
        hidden = {row, *drop, *self.hidden}
        return _PendingRows(
            result.drop(drop), row, [x for x in names if x not in hidden], guard, rows.crs,
            rows.others if guard else {},
        )

    def row_places(self, frame: Any, lent: Any, row: str) -> List[int]:
        """The places in the plan of '__row' renamed, and of the hidden columns: by their types"""
        row_type = lent.collect_schema()[row]
        return [
            i for i, (name, dtype) in enumerate(frame.collect_schema().items())
            if dtype == row_type or name in self.hidden
        ]

    @staticmethod
    def positions(frame: Any, row: str) -> Tuple[str, Optional[np.ndarray]]:
        """'__row' in a collected plan: see _PolarsFrameCalls.positions"""
        return _PolarsFrameCalls.positions(frame, row)

    @staticmethod
    def resolve(rows: _PendingRows) -> Any:
        """
        The plan run for '__row' and the checked columns alone (kept, before
        projection, for a source in another crs)
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        frame = _collect(rows.plan.select(rows.row, *rows.guard))
        if rows.guard and rows.crs is not None:
            x, y = (_coordinates(pl, frame.get_column(x))[0] for x in rows.guard[:2])
            rows.raw = x, y
        return frame

    @staticmethod
    def resolved(rows: _PendingRows, n: int, idx: Optional[np.ndarray]) -> _LazyFrameRows:
        """
        The data of the collection rows becomes once it has n known rows, at
        idx in the points the chain started from (None for all, in order)
        """
        lon_field, lat_field = rows.guard[:2] or (None, None)
        others = rows.others if idx is None else {x: y[idx] for x, y in rows.others.items()}
        return _LazyFrameRows(
            rows.plan.drop(rows.row), n, rows.columns, lon_field, lat_field, rows.crs, raw=rows.raw,
            others=others,
        )

    @staticmethod
    def shows_plan(name: str, kwargs: Dict[str, Any]) -> bool:
        """
        Whether the call shows the plan as built, which names the row numbers
        and the row-order check's columns a chain keeps in it: serialize(),
        and explain() unoptimized (optimized, Polars leaves them out)
        """
        return name == 'serialize' or (name == 'explain' and kwargs.get('optimized') is False)


def check_guard(  # pylint: disable=too-many-arguments
    frame: Any, guard: Tuple[str, ...], crs: Optional[str], lons: np.ndarray, lats: np.ndarray,
    others: Dict[str, np.ndarray],
) -> None:
    """
    Raise ValueError unless frame's columns guard (the source's own longitude
    and latitude, in crs, then the others), read as from_polars read them,
    are lons and lats and the values others gives each
    """
    if guard:
        if not all(_same_values(_other_values(frame.get_column(x)), y) for x, y in others.items()):
            raise _order_error()
        check_points(frame.get_column(guard[0]), frame.get_column(guard[1]), crs, lons, lats)


def check_points(
    lon: Any, lat: Any, crs: Optional[str], lons: np.ndarray, lats: np.ndarray
) -> None:
    """
    Raise ValueError unless the Series lon and lat (the source's own
    longitude and latitude, in crs), read as from_polars read them, are lons
    and lats
    """
    import polars as pl  # pylint: disable=import-outside-toplevel

    same = len(lon) == len(lons)
    if same:
        x, y = _points(pl, lon, lat, crs)
        same = (
            bool(np.isfinite(x).all() and np.isfinite(y).all())
            and _same_points(x, y, lons, lats)
        )
    if not same:
        raise _order_error()


def _order_error() -> ValueError:
    """The error for a plan whose rows are not the stored points, in order"""
    return ValueError(
        'The LazyFrame gave back different points or times, or the same ones in '
        'another order, from when the collection was read, so its rows '
        'can no longer be matched to the points. A plan can return rows '
        'in a different order on each run (unique, group_by or a join '
        'without maintain_order, for instance) or its source may have '
        'changed. Collect the frame, or keep its order, before reading it.'
    )


def _other_values(column: Any) -> np.ndarray:
    """
    A checked column other than the coordinates (a float64 Z or M, or a time's
    microseconds) as an array, a missing value as one no row's own can be
    """
    if column.null_count():
        column = column.fill_null(np.nan if column.dtype.is_float() else np.iinfo(np.int64).min)
    return column.to_numpy()


def _same_values(values: np.ndarray, expected: np.ndarray) -> bool:
    """Whether two columns' values (see _other_values) are the same, NaN equal to NaN"""
    return np.array_equal(values, expected, equal_nan=values.dtype.kind == 'f')


def _same_points(lons: np.ndarray, lats: np.ndarray, *stored: np.ndarray) -> bool:
    """Whether wrapped (as Coordinate would) lons and lats equal the stored pair"""
    lons, lats, _ = stored_coordinates(lons, lats)
    return bool(np.array_equal(lons, stored[0]) and np.array_equal(lats, stored[1]))


def _names_and_properties(shapes: Sequence[BaseShape]) -> Tuple[List[str], List[Dict]]:
    """
    Each shape's class name and properties. Shapes a LazyShapes hasn't created
    yet are read from its source data and stay uncreated.
    """
    if not isinstance(shapes, LazyShapes):
        return [type(shape).__name__ for shape in shapes], [shape.properties for shape in shapes]

    created = shapes.created()
    return shapes.type_names(), [
        shapes[i].properties if created[i] else shapes.properties_at(i)
        for i in range(len(shapes))
    ]


def _plural(count: int, noun: str) -> str:
    return f'{count:,} {noun}' + ('' if count == 1 else 's')


def collection_to_html(class_name: str, shapes: Sequence[BaseShape]) -> str:
    """
    Render a collection for notebook display: a header line naming the
    collection, its size and its shape types, then its table. Collections of
    more than ten shapes show only the first five and last five, and only
    those are converted.

    Args:
        class_name:
            The collection's class name, e.g. 'FeatureCollection'

        shapes:
            The collection's shapes

    Returns:
        An HTML string
    """
    import_optional('polars')
    import polars as pl

    names, rows = _names_and_properties(shapes)
    keys = _default_keys(rows)
    shape_types = sorted(set(names))

    header = f'{class_name}: {_plural(len(shapes), "shape")} x {_plural(len(keys), "field")}'
    if shape_types:
        header += f' ({", ".join(shape_types)})'

    sample = shapes
    if len(shapes) > _HTML_MAX_ROWS:
        edges = list(range(_HTML_EDGE)) + list(range(len(shapes) - _HTML_EDGE, len(shapes)))
        if isinstance(shapes, LazyShapes):
            sample = shapes.take(np.array(edges))
        else:
            sample = [shapes[i] for i in edges]
        header += f'; showing the first {_HTML_EDGE} and last {_HTML_EDGE}'

    frame = shapes_to_polars(sample, include_properties=keys)
    with pl.Config(tbl_rows=_HTML_MAX_ROWS):
        table = frame._repr_html_()  # pylint: disable=protected-access

    return f'<p>{html.escape(header)}</p>\n{table}'


def _one_chunk(column: Any) -> Any:
    """A column in one chunk, so numpy can read it without a copy where its type allows"""
    return column.rechunk() if column.n_chunks() > 1 else column


def _coordinates(pl: Any, column: Any) -> Tuple[np.ndarray, Optional[Any]]:
    """
    A coordinate column as float64, and the Series that array is a view of
    (None where it had to be copied: missing values, another numeric type)
    """
    column = _one_chunk(column.cast(pl.Float64))
    if column.null_count():
        # Missing values become NaN, which LazyPoints rejects
        return column.to_numpy(), None
    return column.to_numpy(allow_copy=False), column


def _points(pl: Any, lon: Any, lat: Any, crs: Optional[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude columns as float64 arrays, projected to WGS84 from crs"""
    lons, _ = _coordinates(pl, lon)
    lats, _ = _coordinates(pl, lat)
    if not is_wgs84(crs):
        lons, lats = project_xy(lons, lats, crs, WGS84)
    return lons, lats


def _time_endpoints(pl: Any, frame: Any, field: str):
    """
    Microseconds, presence, and timezone of each row's value for a time
    field, as CollectionBase.from_geopandas reads them, and the Series the
    microseconds are a view of (if they are one). Presence is None when every
    row has a value, and the timezone is one zone for a datetime column (see
    _TimeColumns.from_endpoints).
    """
    n = len(frame)
    if field not in frame.columns:
        return np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool), None, None

    column = frame.get_column(field)
    if isinstance(column.dtype, pl.Datetime):
        tz_name = column.dtype.time_zone
        if tz_name is None:
            warn_once(
                'Datetime does not contain timezone information; Zulu/UTC time '
                'assumed. (this warning will not repeat)'
            )
        # Polars stores zoned datetimes as UTC microseconds (once cast to
        # microseconds), and gives them back with a ZoneInfo
        tz = ZoneInfo(tz_name) if tz_name is not None else timezone.utc
        column = _one_chunk(column.dt.cast_time_unit('us'))
        if column.null_count():
            present = column.is_not_null().to_numpy()
            return column.to_physical().fill_null(0).to_numpy(), present, tz, None
        return column.to_physical().to_numpy(allow_copy=False), None, tz, column

    # Anything other than a datetime (missing values, strings) is treated as absent
    micros, present = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    tzs = np.full(n, None, dtype=object)
    for i, value in enumerate(column.to_list()):
        if isinstance(value, datetime):
            micros[i], tzs[i] = _endpoint(default_to_zulu(value))
            present[i] = True
    return micros, present, tzs, None


def _naive(pl: Any, frame: Any, start: str, end: str) -> Dict[str, bool]:
    """
    Whether each time role's source column is a datetime without a timezone;
    an endpoint without a column of its own takes the other's (see
    _TimeColumns.from_endpoints)
    """
    schema = frame.schema

    def _one(field: str) -> Optional[bool]:
        if field not in schema:
            return None
        dtype = schema[field]
        return isinstance(dtype, pl.Datetime) and dtype.time_zone is None

    first, last = _one(start), _one(end)
    return {
        'datetime_start': bool(first if first is not None else last),
        'datetime_end': bool(last if last is not None else first),
    }


def _free(name: str, taken: List[str]) -> str:
    """name, or name with '_1', '_2'... added, whichever is not in taken"""
    free, k = name, 0
    while free in taken:
        k += 1
        free = f'{name}_{k}'
    return free


def shapes_from_polars(
    df: Any,
    time_start_field: str = 'datetime_start',
    time_end_field: str = 'datetime_end',
    lon_field: str = 'longitude',
    lat_field: str = 'latitude',
    crs: Optional[str] = None,
) -> Union[List[BaseShape], LazyPoints]:
    """
    Read shapes from a Polars frame. See CollectionBase.from_polars.

    The points' longitudes, latitudes and times are held as numpy views of the
    frame's own columns (each brought into one chunk first) wherever the
    column's type allows; the frame's other columns are kept as they are.
    A LazyFrame is run only for the longitude, latitude and time columns; the
    other columns stay in its plan until a row's properties are asked for
    (see _LazyFrameRows).

    Args:
        df:
            A polars.DataFrame or polars.LazyFrame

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
        in a _FrameRows (a DataFrame) or a _LazyFrameRows (a LazyFrame)
    """
    wgs84 = is_wgs84(crs)
    import_optional('polars')
    import polars as pl

    lazy = isinstance(df, pl.LazyFrame)
    if not lazy and not isinstance(df, pl.DataFrame):
        raise TypeError(f'Expected a polars DataFrame or LazyFrame, not {type(df).__name__}')

    schema = df.collect_schema()
    original = df
    names = schema.names()
    # Each column geostructures writes, where a data column took its name
    # (gs_<name>, see own_name)
    geometry, kind, *z_m_names = (own_name(x, names) for x in ('geometry', 'geometry_type', 'z', 'm'))
    lon_field, lat_field, time_start_field, time_end_field = (
        own_name(x, names) for x in (lon_field, lat_field, time_start_field, time_end_field)
    )
    # geostructures' own form (to_polars(geometry_as='geostructures')) names
    # each row's shape class, and has Z and M columns where its points did
    typed = kind in names and _is_label(pl, schema[kind])
    wkt = False
    if geometry in names:
        if schema[geometry] == pl.Object:
            if lazy:
                # Only the values tell whether the column holds shapes
                df, lazy = df.collect(), False
                original = df
            shapes = df.get_column(geometry).to_list()
            if all(isinstance(x, BaseShape) for x in shapes):
                return shapes
        # Text is the points' WKT (as to_polars(geometry_as='wkt') writes it)
        # where the frame has no coordinate columns. Beside them, in
        # geostructures' own form it is a property (a list-built collection's
        # 'geometry'); anything else (e.g. the labels the notebook display
        # shows) is not a property either
        wkt = schema[geometry] == pl.String and not (lon_field in schema and lat_field in schema)
        if wkt or not typed:
            df = df.drop(geometry)
            names = [x for x in names if x != geometry]

    # z and m are the points' only after geometry_type: geostructures writes
    # them there, and its data columns always come first
    extra = [
        (role, x) for role, x in zip(('z', 'm'), z_m_names)
        if typed and x in names and names.index(x) > names.index(kind)
    ]
    if typed:
        names.remove(kind)
        df = df.drop(kind)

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
    read_fields = store_fields + ([geometry] if wkt else []) + ([kind] if typed else [])
    # A LazyFrame's plan is run here for the columns the stores hold, and
    # nothing else; the rest of its data stays in the plan
    stores = _collect(original.select(read_fields)) if lazy else original
    if typed:
        _check_points(pl, stores.get_column(kind))

    series: Dict[str, Any] = {}
    z_m: Dict[str, Optional[np.ndarray]] = {'z': None, 'm': None}
    pattern = WKT_POINT
    if wkt:
        lons, lats, z_m['z'], z_m['m'], pattern = _wkt_points(pl, stores.get_column(geometry))
    else:
        lons, lon_series = _coordinates(pl, stores.get_column(lon_field))
        lats, lat_series = _coordinates(pl, stores.get_column(lat_field))
        if wgs84:
            series.update({lon_field: lon_series, lat_field: lat_series})
    raw = None
    if not wgs84:
        raw = lons, lats
        lons, lats = project_xy(lons, lats, crs, WGS84)
    for role, name in extra:
        z_m[role], series[name] = _coordinates(pl, stores.get_column(name))
        if series[name] is None and np.isnan(z_m[role]).any():  # type: ignore[arg-type]
            raise ValueError(f'The {name!r} column has missing values; a point has {role.upper()} in every row or none')

    start = _time_endpoints(pl, stores, time_start_field)
    # One column for both endpoints is read once, so the store holds it once
    end = (
        start if time_end_field == time_start_field
        else _time_endpoints(pl, stores, time_end_field)
    )
    series.update({time_start_field: start[3], time_end_field: end[3]})
    times = _TimeColumns.from_endpoints(*start[:3], *end[:3])

    n = len(stores)
    data_columns = [x for x in names if x not in store_fields]
    rows: Union[_FrameRows, _LazyFrameRows]
    if lazy:
        # The plan keeps the coordinate columns (as read from WKT, for that
        # form), under hidden names, for the row-order check
        guard_lon, guard_lat = (_free(x, data_columns) for x in _GUARD)
        if wkt:
            parts = pl.col(geometry).str.extract_groups(pattern).struct
            guards = [parts.field(x).cast(pl.Float64, strict=False) for x in ('a', 'b')]
        else:
            guards = [pl.col(lon_field), pl.col(lat_field)]
        # And the other columns the stores were read from, with their values
        checked = _guard_others(pl, stores, dict(extra), time_start_field, time_end_field)
        if wkt and (z_m['z'] is not None or z_m['m'] is not None):
            # A WKT point's third and fourth numbers (Z or M, by its tag)
            checked.update(
                (role, parts.field(x).cast(pl.Float64, strict=False)) for role, x in (('z', 'c'), ('m', 'd'))
            )
        names_of = {role: _free(_GUARD_OTHERS[role], data_columns) for role in checked}
        others = stores.select(expr.alias(names_of[role]) for role, expr in checked.items())
        guards.extend(checked.values())
        plan = original.select(*data_columns, *[
            x.alias(name) for x, name in zip(guards, (guard_lon, guard_lat, *names_of.values()))
        ])
        rows = _LazyFrameRows(
            plan, n, data_columns, guard_lon, guard_lat, crs,
            source=(original, tuple(guards)), raw=raw,
            others={x: _other_values(others.get_column(x)) for x in others.columns},
        )
    else:
        rows = _FrameRows(df.drop(store_fields), n)

    roles = {
        'longitude': lon_field, 'latitude': lat_field,
        'datetime_start': time_start_field, 'datetime_end': time_end_field,
        **dict(extra),
    }
    columns = naive_columns(roles, _naive(pl, stores, time_start_field, time_end_field))
    points = LazyPoints(
        lons, lats, times, rows, columns, {k: v for k, v in series.items() if v is not None},
        None if wgs84 else crs, z_m['z'], z_m['m'],
    )
    if isinstance(rows, _LazyFrameRows) and not wkt:
        # The roles whose store holds its source column exactly (a coordinate
        # not wrapped, a time with no missing value), for to_polars(lazy=True)
        held = points._source.series or {}  # pylint: disable=protected-access
        rows.give(original, {
            role: column for role, column in roles.items() if held.get(column) is not None
        })
    return points


def _guard_others(pl: Any, frame: Any, extra: Dict[str, str], start: str, end: str) -> Dict[str, Any]:
    """
    The expressions the row-order check reads frame's columns other than the
    coordinates with, by role: Z and M (extra's columns) as float64, and the
    time columns as microseconds (one column for both endpoints once). A time
    column whose dtype is not pl.Datetime is not checked: one of strings or
    dates gives no times, but one held as pl.Object is still read as times
    """
    checked = {role: pl.col(name).cast(pl.Float64) for role, name in extra.items()}
    for role, name in {'datetime_start': start, 'datetime_end': end}.items():
        if isinstance(frame.schema.get(name), pl.Datetime) and not (role == 'datetime_end' and start == end):
            checked[role] = pl.col(name).dt.cast_time_unit('us').to_physical()
    return checked


def frame_has(name: str) -> bool:
    """Whether polars is installed and its DataFrame has the attribute name"""
    try:
        import polars as tool  # pylint: disable=import-outside-toplevel
    except ImportError:
        return False
    return hasattr(tool.DataFrame, name)


def held_from_frame(rows: Any) -> _FrameRows:
    """
    as_frame('polars') from a collection holding another tool's frame
    (pandas): its data, converted by the tools' own conversion where pyarrow
    is installed and column by column through numpy where it is not
    """
    import_optional('polars')
    import polars as pl

    frame = rows.frame
    names = list(frame.columns)
    series = _from_pandas(pl, frame, names)
    return _FrameRows(pl.DataFrame([series[x] for x in names]), len(rows))


def held_from_light(table: LightTable, converted: Optional[Dict[str, Dict[str, Any]]] = None) -> _FrameRows:
    """
    as_frame('polars') from a collection holding no frame: its light table
    into Polars (reusing and keeping the columns in converted, a list's table's)
    """
    import_optional('polars')
    import polars as pl

    columns = light_columns(table, converted)
    frame = pl.DataFrame(list(columns.values())) if columns else pl.DataFrame()
    return _FrameRows(frame, len(table))


def light_columns(table: LightTable, converted: Optional[Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    """
    Each column of a light table as a Polars Series (see _light_frames), in
    its order. Where converted is given (a list's table's, ListTable.converted),
    the columns it already holds are reused and the others kept in it, so a
    second output converts nothing; a Series is never changed in place.
    """
    if converted is None:
        frame = light_to_polars(table)
        return {x: frame.get_column(x) for x in table.columns}
    done = converted.setdefault('polars', {})
    missing = [x for x in table.columns if x not in done]
    if missing:
        frame = light_to_polars(table.select(missing))
        done.update((x, frame.get_column(x)) for x in missing)
    return {x: done[x] for x in table.columns}


def light_from_held(rows: _FrameRows) -> LightTable:
    """as_frame('light') from a collection holding a Polars DataFrame"""
    frame = rows.frame
    if not frame.width:
        return LightTable({}, {}, len(rows))
    return polars_to_light(frame)


def _is_label(pl: Any, dtype: Any) -> bool:
    """Whether a geometry_type column's type can name shape classes: Enum, Categorical or String"""
    return isinstance(dtype, (pl.Enum, pl.Categorical)) or dtype == pl.String


def _check_points(pl: Any, column: Any) -> None:
    """Raise ValueError unless every row of a geometry_type column is 'GeoPoint'"""
    other = (column.cast(pl.String) != 'GeoPoint').fill_null(True)
    if other.any():
        row = int(other.arg_true()[0])
        raise geometry_type_error(column.name, row, column[row])


def _wkt_points(
    pl: Any, column: Any
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], str]:
    """
    The points a column of WKT text holds (see wkt_points), and the pattern
    they were read with: as to_wkt writes a point without Z or M where every
    row is that, else in full
    """
    parts = column.str.extract_groups(WKT_POINT_2D)

    def _number(field: str) -> np.ndarray:
        return parts.struct.field(field).cast(pl.Float64, strict=False).to_numpy()

    a, b = _number('a'), _number('b')
    if not (np.isnan(a).any() or np.isnan(b).any()):
        none = np.full(len(a), np.nan)
        tags = np.full(len(a), '', dtype=object)
        return (*wkt_points(tags, a, b, none, none, column.__getitem__), WKT_POINT_2D)

    parts = column.str.extract_groups(WKT_POINT)
    tag = parts.struct.field('tag').str.to_uppercase().fill_null('').to_numpy()
    return (
        *wkt_points(tag, _number('a'), _number('b'), _number('c'), _number('d'), column.__getitem__),
        WKT_POINT,
    )


def shapes_to_polars(
    shapes: Sequence[BaseShape],
    include_properties: Optional[List[str]] = None,
    lazy: bool = False,
):
    """
    The table the notebook display shows (see collection_to_html): one row
    per shape, in the order given, a `geometry` column labelling each shape's
    class, then the time columns and the properties. Not to_polars' output.

    Args:
        shapes:
            The shapes to convert

        include_properties: (Optional)
            The property keys to include as columns, in this order. Defaults
            to the time columns (if any shape has them), then every other
            property key in the order first seen.

        lazy: (Default False)
            Return a polars.LazyFrame instead of a polars.DataFrame

    Returns:
        polars.DataFrame, or polars.LazyFrame if lazy is True
    """
    import_optional('polars')
    import polars as pl

    names, rows = _names_and_properties(shapes)
    labels = [f'<{name}>' for name in names]
    geom = pl.Series('geometry', labels, dtype=pl.Enum(sorted(set(labels))))

    if include_properties is None:
        keys = _default_keys(rows)
    else:
        # The geometry column takes precedence over a property of the same name
        keys = [key for key in include_properties if key != 'geometry']

    frame = pl.DataFrame(
        [geom] + [_column(pl, key, [row.get(key) for row in rows]) for key in keys]
    )
    return frame.lazy() if lazy else frame


def _enum(pl: Any) -> Any:
    """geometry_type's type: an Enum over every shape class name"""
    return pl.Enum(list(GEOMETRY_TYPES))


def _with_missing(pl: Any, series: Any, has: Optional[np.ndarray]) -> Any:
    """series, missing where has is False (adds a validity mask, copies nothing else)"""
    if has is None:
        return series
    return pl.select(pl.when(pl.Series(has)).then(series).alias(series.name)).to_series()


def _table_series(pl: Any, column: TableColumn, n: int) -> Any:
    """One column geostructures writes, as a Series sharing the store's memory where it can"""
    if column.kind == 'type':
        return pl.repeat(column.values, n, dtype=_enum(pl), eager=True).alias(column.name)
    if column.kind == 'text':
        return pl.Series(column.name, column.values, dtype=pl.String)
    if column.kind == 'time':
        return _PolarsFrameCalls._series(pl, column)  # pylint: disable=protected-access
    return _with_missing(pl, pl.Series(column.name, column.values), column.has)


def _data_column(pl: Any, name: str, values: List[Any]) -> Any:
    """A property column; values Polars cannot hold in one type become pl.Object"""
    try:
        return pl.Series(name, values)
    except (TypeError, ValueError, OverflowError):
        return pl.Series(name, values, dtype=pl.Object)


def _pandas_times(pl: Any, name: str, column: Any) -> Any:
    """
    A pandas datetime or timedelta column as a Polars Series, through numpy,
    in its unit (seconds become milliseconds, as pyarrow makes them)
    """
    if column.dt.unit == 's':
        column = column.dt.as_unit('ms')
    unit = column.dt.unit
    if str(column.dtype).startswith('timedelta64'):
        dtype = pl.Duration(unit)
    else:
        tz = column.dt.tz
        dtype = pl.Datetime(unit, None if tz is None else str(tz))
    series = pl.Series(name, column.array.asi8).cast(dtype)
    return _with_missing(pl, series, column.notna().to_numpy() if column.hasnans else None)


def _pandas_objects(pl: Any, name: str, values: List[Any]) -> Any:
    """
    An object column's values (None where missing) as a Polars Series, typed as
    pyarrow types them where it can: only missing values as String, ints with
    floats as Float64 (where every int is exact as a float), dicts as one
    Struct holding every key (pl.Object where Polars would change a value)
    """
    kinds = {type(x) for x in values}
    kinds.discard(type(None))
    if not kinds:
        return pl.Series(name, values, dtype=pl.String)
    exact = kinds == {int, float} and all(abs(x) <= 2 ** 53 for x in values if isinstance(x, int))
    if exact:
        return pl.Series(name, values, dtype=pl.Float64, strict=False)
    if kinds == {dict}:
        keys = dict.fromkeys(key for x in values if x is not None for key in x)
        padded = [None if x is None else {key: x.get(key) for key in keys} for x in values]
        with contextlib.suppress(Exception):
            series = pl.Series(name, padded)
            if series.to_list() == padded:
                return series
        return pl.Series(name, values, dtype=pl.Object)
    return _data_column(pl, name, values)


def _pandas_column(pl: Any, name: str, column: Any) -> Any:
    """
    A pandas column as a Polars Series, through numpy (no pyarrow), with the
    types pyarrow's conversion gives: numbers and booleans as their arrays (a
    float NaN missing; a nullable number in its own width), datetimes and
    timedeltas in their unit, a category of strings as Categorical, anything
    else from its values, missing ones as None. Where it differs from pyarrow:
    a category of other values, or of none, is converted from its values; a
    period or interval column is pl.Object of its values (pyarrow: the
    period's integers; a Struct of the interval's ends); a Decimal column is
    Decimal with Polars' default precision (pyarrow infers it from the
    values); nested dicts of different shapes are pl.Object; a column pyarrow
    refuses (ints and strings, ints too large) keeps every value
    """
    dtype = column.dtype
    if str(dtype).startswith(('datetime64', 'timedelta64')):
        return _pandas_times(pl, name, column)
    if isinstance(dtype, np.dtype) and dtype.kind in 'biuf':
        return pl.Series(name, column.to_numpy(), nan_to_null=True)
    width = getattr(dtype, 'numpy_dtype', None)
    if isinstance(width, np.dtype) and width.kind in 'biuf':
        # A nullable number (Int8, UInt32, Float32, boolean): its own width, null where missing
        values = column.to_numpy(dtype=width, na_value=width.type(0))
        missing = column.isna().to_numpy()
        return _with_missing(pl, pl.Series(name, values, nan_to_null=True), ~missing if missing.any() else None)
    if str(dtype) == 'category' and len(dtype.categories) and all(isinstance(x, str) for x in dtype.categories):
        # The categories, then each row's by its code (-1 where missing)
        codes = column.cat.codes.to_numpy()
        categories = pl.Series(name, list(dtype.categories), dtype=pl.Categorical)
        has = codes >= 0
        return _with_missing(pl, categories.gather(np.where(has, codes, 0)), None if has.all() else has)
    values = column.tolist()
    for i in np.flatnonzero(column.isna().to_numpy()).tolist():
        values[i] = None
    return _pandas_objects(pl, name, values)


def _pyarrow() -> bool:
    """Whether pyarrow can be imported, for the tools' own conversions"""
    return importlib.util.find_spec('pyarrow') is not None


def _from_pandas(pl: Any, frame: Any, names: List[str]) -> Dict[str, Any]:
    """
    The columns names of a pandas frame as Polars Series: the tools' own
    conversion where pyarrow is installed, column by column through numpy
    where it is not
    """
    if not _pyarrow():
        return {x: _pandas_column(pl, x, frame[x]) for x in names}
    try:
        converted = pl.from_pandas(frame[names]) if names else pl.DataFrame()
        return {x: converted.get_column(x) for x in names}
    except (TypeError, ValueError):
        # A column pyarrow cannot convert (an object column of mixed types,
        # for instance) goes through numpy, as without pyarrow
        return {x: _from_pandas_column(pl, x, frame[x]) for x in names}


def _from_pandas_column(pl: Any, name: str, column: Any) -> Any:
    """One pandas column as a Polars Series: the tools' own conversion, else through numpy"""
    try:
        return pl.from_pandas(column.to_frame(name)).get_column(name)
    except (TypeError, ValueError):
        return _pandas_column(pl, name, column)


def _sliced(pl: Any, first: Any, columns: List[Any]) -> List[Any]:
    """columns cut into the chunks first has, so Polars need not bring the frame into one chunk"""
    if first is None or first.n_chunks() < 2:
        return columns
    lengths = [len(x) for x in first.get_chunks()]
    offsets = np.cumsum([0] + lengths[:-1]).tolist()
    return [
        pl.concat([x.slice(o, k) for o, k in zip(offsets, lengths)], rechunk=False)
        for x in columns
    ]


def _eager_table(pl: Any, table: Table, data: Dict[str, Any], n: int) -> Any:
    """The table as a DataFrame: data's Series (as they are), then geostructures' columns"""
    columns = [
        pl.repeat(None, n, eager=True).alias(x) if x in table.missing else data[x]
        for x in table.data
    ]
    added = [_table_series(pl, x, n) for x in table.columns]
    first = next((x for x in columns if x.name not in table.missing), None)
    return pl.DataFrame(columns + _sliced(pl, first, added))


def _plan_columns(pl: Any, table: Table, given: Optional[Dict[str, str]] = None) -> List[Any]:
    """
    The output's columns as expressions on a plan holding the data and the
    columns geostructures writes (by their names, or by the source's own
    columns given maps each role to)
    """
    exprs = [pl.lit(None).alias(x) if x in table.missing else pl.col(x) for x in table.data]
    for column in table.columns:
        if column.kind == 'type':
            exprs.append(pl.lit(column.values, dtype=_enum(pl)).alias(column.name))
            continue
        if given is None:
            exprs.append(pl.col(column.name))
            continue
        expr = pl.col(given[table.role[column.name]])
        if column.kind == 'time':
            expr = expr.dt.cast_time_unit('us')
            if column.zone is not None:
                expr = expr.dt.convert_time_zone(column.zone)
        else:
            expr = expr.cast(pl.Float64)
        exprs.append(expr.alias(column.name))
    return exprs


def _checked(  # pylint: disable=unused-argument
    parts: List[Any], expected: Tuple[np.ndarray, ...], wrap: bool, stored: Any,
    return_dtype: Any = None,
) -> Any:
    """
    stored (the stores, as one struct Series), once the plan's checked columns
    parts are checked to be expected: the stored points, after wrapping the
    parts as from_polars does (wrap), or a source's own x and y in another
    crs, as they are, then the others (Z, M and times). Polars runs this on its own threads, so it
    uses numpy alone (no pyproj); return_dtype is the keyword Polars passes
    """
    import polars as pl  # pylint: disable=import-outside-toplevel

    x, y = (_coordinates(pl, part)[0] for part in parts[:2])
    if not (
        len(x) == len(expected[0]) and _matching(x, y, expected[0], expected[1], wrap)
        and all(_same_values(_other_values(part), y) for part, y in zip(parts[2:], expected[2:]))
    ):
        raise _order_error()
    return stored


def _matching(x: np.ndarray, y: np.ndarray, ex: np.ndarray, ey: np.ndarray, wrap: bool) -> bool:
    """
    Whether the coordinates x, y are the points ex, ey: as they are, or
    (wrap) once wrapped as from_polars wraps them. Only the pairs that differ
    are wrapped, so coordinates in range cost one comparison. numpy alone
    """
    same = (x == ex) & (y == ey)
    if same.all():
        return True
    if not wrap:
        return False
    differ = ~same
    x, y = x[differ], y[differ]
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return False
    return _same_points(x, y, ex[differ], ey[differ])


def _row_checked(  # pylint: disable=unused-argument
    batch: Any, row: str, expected: Tuple[np.ndarray, ...], wrap: bool,
    return_dtype: Any = None,
) -> Any:
    """
    A batch's '__row' (of a struct of '__row' and the plan's checked
    columns), once each row's coordinates are checked to be expected's at its
    '__row': the stored points, after wrapping as from_polars does (wrap), or
    a source's own x and y in another crs, as they are, then the others (Z, M
    and times). Elementwise, and numpy alone (Polars runs it on its own
    threads; see _checked)
    """
    import polars as pl  # pylint: disable=import-outside-toplevel

    parts = batch.struct.unnest()
    rows = parts.get_column(row)
    idx = rows.struct.field(_FIELD).to_numpy()
    x, y = (_coordinates(pl, parts.to_series(i))[0] for i in (1, 2))
    if len(idx) and (idx.min() < 0 or idx.max() >= len(expected[0])):
        raise _order_error()
    if not _matching(x, y, expected[0][idx], expected[1][idx], wrap):
        raise _order_error()
    for i, values in enumerate(expected[2:], 3):
        if not _same_values(_other_values(parts.to_series(i)), values[idx]):
            raise _order_error()
    return rows


def _lent_checked(  # pylint: disable=unused-argument
    batch: Any, row: str, columns: Dict[str, Any], return_dtype: Any = None
) -> Any:
    """
    A batch's '__row' (of a struct of it, named row, and columns), once each
    of columns is checked to hold the values that were lent, at each row's
    '__row'. A row whose '__row' is missing or out of range is left for
    resolve to report. Elementwise, and numpy alone (see _row_checked)
    """
    parts = batch.struct.unnest()
    rows = parts.get_column(row)
    position = rows.struct.field(_FIELD)
    n = min(len(x.values) for x in columns.values())
    known = position.is_between(0, n - 1).fill_null(False)
    if not known.all():
        parts, position = parts.filter(known), position.filter(known)
    idx = position.to_numpy()
    changed = [
        lent.name for name, lent in columns.items()
        if not lent_kept(_PolarsFrameCalls.values(parts, name, lent.kind), lent._replace(
            values=lent.values[idx], has=None if lent.has is None else lent.has[idx]
        ))
    ]
    if changed:
        raise lent_error(changed)
    return rows


def _row_check(
    pl: Any, row: str, guard: Tuple[str, ...], expected: Tuple[bool, Tuple[np.ndarray, ...]]
) -> Any:
    """
    '__row', checked against the plan's checked columns guard inside the
    plan (see _row_checked); expected worked out on this thread
    """
    checked = functools.partial(_row_checked, row=row, expected=expected[1], wrap=expected[0])
    return pl.struct(row, *guard).map_batches(
        checked, return_dtype=pl.Struct({_FIELD: pl.Int64}), is_elementwise=True
    ).alias(row)


def _stores_checked(pl: Any, rows: '_LazyFrameRows', series: List[Any], present: List[str]) -> Any:
    """
    The data's plan (its columns present) with series (the stores, as the
    points' rows in order) added inside it, by a function that first checks
    the plan's points, as from_polars read them, are the stored ones in
    order: a plan that gives its rows back in another order on this run
    raises ValueError (as collecting the collection would) rather than
    pairing a row with another row's point. Everything the check needs is
    worked out here, on this thread (see _LazyFrameRows.expected). A plan
    with nothing to check (made from a DataFrame) has them added beside it
    """
    base, guard = rows.source
    expected = rows.expected
    if guard is None or expected is None or not series:
        return rows.frame.with_columns(series)
    stored = pl.DataFrame(series).to_struct(series[0].name)
    checked = functools.partial(_checked, expected=expected[1], wrap=expected[0], stored=stored)
    added = pl.map_batches(list(guard), checked, return_dtype=stored.dtype).alias(stored.name)
    return base.select(*present, added).unnest(stored.name)


def _lazy_table(pl: Any, table: Table, wgs84: bool) -> Any:
    """
    The table as a LazyFrame, from a collection holding one: the plan as
    from_polars was given it, renamed, where every column geostructures
    writes is a source column as it was (no crs, no WKT, nothing converted
    on the way in, and no subset); after frame calls whose rows are not yet
    known, their plan with the columns taken by '__row' inside it; otherwise
    the data's plan with the stores added inside it, by a function that
    checks the plan's rows are the stored points in order first (one with
    nothing to check, made from a DataFrame, has them added beside it)
    """
    source = table.source
    assert source is not None
    rows: Any = source.properties
    written = [x for x in table.columns if x.kind != 'type']
    if table.pending:
        # '__row' was checked where the chain numbered it (see lend)
        plan = rows.frame_calls.lend(rows.plan, rows.row, written)
        return plan.select(_plan_columns(pl, table))

    given = rows.given
    if wgs84 and given is not None and all(table.role[x.name] in given[1] for x in written):
        return given[0].select(_plan_columns(pl, table, given[1]))
    n = len(source.geometries)
    series = [_table_series(pl, x, n) for x in written]
    present = [x for x in table.data if x not in table.missing]
    return _stores_checked(pl, rows, series, present).select(_plan_columns(pl, table))


def table_to_polars(  # pylint: disable=too-many-arguments
    fc: Any,
    include_properties: Optional[List[str]],
    lazy: bool,
    return_geometry: bool,
    geometry_as: str,
    crs: Optional[str],
    stacklevel: int = 3,
) -> Any:
    """See CollectionBase.to_polars. stacklevel counts the frames to the user's call from here"""
    import_optional('polars')
    import polars as pl

    check_geometry_as(geometry_as, GEOMETRY_AS, 'to_polars')
    table = make_table(fc, include_properties, return_geometry, geometry_as, crs, stacklevel)
    source = table.source
    if source is None:
        assert table.n is not None
        if table.light is not None:
            # The light table's columns (see _light_frames for their types)
            data = light_columns(table.light, table.converted)
        else:
            assert table.rows is not None
            # A typed column only where every value stays equal in that type
            data = {
                x: polars_values(pl, x, [row.get(x) for row in table.rows])
                for x in table.data if x not in table.missing
            }
        frame = _eager_table(pl, table, data, table.n)
        return frame.lazy() if lazy else frame

    rows: Any = source.properties
    present = [x for x in table.data if x not in table.missing]
    if isinstance(rows, (_LazyFrameRows, _PendingRows)):
        if lazy or table.pending:
            plan = _lazy_table(pl, table, is_wgs84(crs))
            return plan if lazy else _collect(plan)
        held = rows.collect()  # type: ignore[union-attr]
        data = {x: held.get_column(x) for x in present}
    elif isinstance(rows, _FrameRows):
        held = rows.frame
        data = {x: held.get_column(x) for x in present}
    else:
        # Another tool's frame (pandas)
        data = _from_pandas(pl, rows.frame, present)
    assert table.n is not None
    frame = _eager_table(pl, table, data, table.n)
    return frame.lazy() if lazy else frame

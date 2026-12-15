"""
Conversion between a sequence of shapes and a Polars frame
"""

__all__ = ['collection_to_html', 'shapes_from_polars', 'shapes_to_polars']

import contextlib
from datetime import datetime, timezone
import html
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

import numpy as np

from geostructures._base import BaseShape
from geostructures._crs import WGS84, is_wgs84, project_xy
from geostructures._frame_calls import naive_columns
from geostructures._shapely_io import LazyPoints, LazyShapes, stored_coordinates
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


class _LazyFrameRows(Sequence[Dict]):
    """
    The data of a collection held in a Polars LazyFrame. Nothing is collected
    until a row is asked for; a subset adds its rows to the plan (as a
    gather) rather than collecting.

    The plan also yields the source's longitude and latitude columns (under
    hidden names from _GUARD, for a plan from_polars made). When it is
    collected they are read as from_polars read them and compared with the
    stored points (see match_points): a plan that gives its rows back in
    another order on a later run (unique, group_by or a join without
    maintain_order, for instance) would otherwise attach each row's data to
    another row's point, silently. A plan made from a DataFrame (lazy() on a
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
    ):
        self._plan = plan
        self._n = n
        self._columns = columns
        # How from_polars read the points, to read them again for the check
        self._read = lon_field, lat_field, crs
        self._points: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._collected: Optional[Any] = None

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, row):  # type: ignore[override]
        if not self._columns:
            return {}
        return self.collect().row(row, named=True)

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
        return _LazyPolarsFrameCalls(self.guard)

    @property
    def guard(self) -> Tuple[str, ...]:
        """The plan's columns the row-order check reads (none if it is not checked)"""
        lon_field, lat_field, _ = self._read
        return () if lon_field is None or lat_field is None else (lon_field, lat_field)

    @property
    def plan(self) -> Any:
        """The plan: the data columns and the checked columns"""
        return self._plan

    def collect(self) -> Any:
        """
        The data as a polars.DataFrame, collected the first time it's asked
        for. Raises ValueError if the plan's points are not the stored ones.
        """
        if self._collected is None:
            frame = _collect(self._plan)
            stored = self._points
            if stored is not None:
                check_guard(frame, self.guard, self.crs, *stored)
            self._collected = frame.select(self._columns)
        return self._collected

    def match_points(self, lons: np.ndarray, lats: np.ndarray) -> None:
        """The stored points the plan's rows must match when collected"""
        self._points = lons, lats

    def take(self, idx: np.ndarray) -> '_LazyFrameRows':
        """The rows idx selects, in its order, added to the plan"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        plan = self._plan.select(pl.all().gather(pl.Series(idx, dtype=pl.Int64)))
        return _LazyFrameRows(plan, len(idx), self._columns, *self._read)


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
    ):
        self.plan = plan
        self.row = row
        self.columns = columns
        self.guard = guard
        self.crs = crs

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

    def __init__(self, guard: Tuple[str, ...]):
        # The row-order check's columns the plan keeps, under hidden names
        # (see check_guard)
        self.hidden = guard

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
        rows: Any, frame: Any, lons: np.ndarray, lats: np.ndarray
    ) -> None:
        """Raise ValueError unless frame's checked columns are the points lons, lats"""
        check_guard(frame, rows.guard, rows.crs, lons, lats)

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

    @staticmethod
    def lend(frame: Any, row: str, columns: List[Any]) -> Any:
        """
        The plan with the lent columns added, each taken from the points by
        '__row' inside the plan; nothing is copied or run
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        idx = pl.col(row).struct.field(_FIELD)

        def _taken(values: np.ndarray) -> Any:
            return pl.lit(pl.Series(values)).gather(idx)

        lent = []
        for column in columns:
            expr = _taken(column.values)
            if column.kind == 'time':
                expr = expr.cast(pl.Datetime('us', column.zone))
                if column.has is not None:
                    # Rows without a time hold 0 in the store; lent as missing
                    expr = pl.when(_taken(column.has)).then(expr)
            lent.append(expr.alias(column.name))
        return frame.with_columns(lent)

    @staticmethod
    def lent_in_order(frame: Any, columns: List[Any]) -> Any:
        """
        The plan with the lent columns added beside it as they are, for a plan
        whose rows are the points' in order: no '__row' is needed to take them
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        return frame.with_columns([_PolarsFrameCalls._series(pl, x) for x in columns])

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
            result.drop(drop), row, [x for x in names if x not in hidden], guard, rows.crs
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
        """The plan run for '__row' and the checked columns alone"""
        return _collect(rows.plan.select(rows.row, *rows.guard))

    @staticmethod
    def resolved(rows: _PendingRows, n: int) -> _LazyFrameRows:
        """The data of the collection rows becomes once it has n known rows"""
        lon_field, lat_field = rows.guard or (None, None)
        return _LazyFrameRows(
            rows.plan.drop(rows.row), n, rows.columns, lon_field, lat_field, rows.crs
        )

    @staticmethod
    def shows_plan(name: str, kwargs: Dict[str, Any]) -> bool:
        """
        Whether the call shows the plan as built, which names the row numbers
        and the row-order check's columns a chain keeps in it: serialize(),
        and explain() unoptimized (optimized, Polars leaves them out)
        """
        return name == 'serialize' or (name == 'explain' and kwargs.get('optimized') is False)


def check_guard(
    frame: Any, guard: Tuple[str, ...], crs: Optional[str], lons: np.ndarray, lats: np.ndarray
) -> None:
    """
    Raise ValueError unless frame's columns guard (the source's own longitude
    and latitude, in crs), read as from_polars read them, are lons and lats
    """
    if not guard:
        return

    import polars as pl  # pylint: disable=import-outside-toplevel

    same = len(frame) == len(lons)
    if same:
        x, y = _points(pl, frame.get_column(guard[0]), frame.get_column(guard[1]), crs)
        same = (
            bool(np.isfinite(x).all() and np.isfinite(y).all())
            and _same_points(x, y, lons, lats)
        )
    if not same:
        raise ValueError(
            'The LazyFrame gave back different points, or the same points in '
            'another order, from when the collection was read, so its rows '
            'can no longer be matched to the points. A plan can return rows '
            'in a different order on each run (unique, group_by or a join '
            'without maintain_order, for instance) or its source may have '
            'changed. Collect the frame, or keep its order, before reading it.'
        )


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
    if 'geometry' in schema:
        if schema['geometry'] == pl.Object:
            if lazy:
                # Only the values tell whether the column holds shapes
                df, lazy = df.collect(), False
            shapes = df.get_column('geometry').to_list()
            if all(isinstance(x, BaseShape) for x in shapes):
                return shapes
        # Not shapes (e.g. the labels to_polars writes by default), so not a property either
        df = df.drop('geometry')
    names = [x for x in schema.names() if x != 'geometry']

    missing = [x for x in (lon_field, lat_field) if x not in names]
    if missing:
        raise ValueError(
            f'Expected longitude and latitude columns {lon_field!r} and {lat_field!r} '
            f'(or a geometry column of shapes); missing {", ".join(map(repr, missing))}'
        )

    store_fields = list(dict.fromkeys(
        x for x in (lon_field, lat_field, time_start_field, time_end_field) if x in names
    ))
    # A LazyFrame's plan is run here for the columns the stores hold, and
    # nothing else; the rest of its data stays in the plan
    stores = _collect(df.select(store_fields)) if lazy else df

    series: Dict[str, Any] = {}
    lons, lon_series = _coordinates(pl, stores.get_column(lon_field))
    lats, lat_series = _coordinates(pl, stores.get_column(lat_field))
    if not wgs84:
        lons, lats = project_xy(lons, lats, crs, WGS84)
    else:
        series.update({lon_field: lon_series, lat_field: lat_series})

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
        # The plan keeps the coordinate columns, under hidden names, for the
        # row-order check
        guard_lon, guard_lat = (_free(x, data_columns) for x in _GUARD)
        plan = df.select(
            *data_columns,
            pl.col(lon_field).alias(guard_lon),
            pl.col(lat_field).alias(guard_lat),
        )
        rows = _LazyFrameRows(plan, n, data_columns, guard_lon, guard_lat, crs)
    else:
        rows = _FrameRows(df.drop(store_fields), n)

    columns = naive_columns(
        {
            'longitude': lon_field, 'latitude': lat_field,
            'datetime_start': time_start_field, 'datetime_end': time_end_field,
        },
        _naive(pl, stores, time_start_field, time_end_field),
    )
    return LazyPoints(
        lons, lats, times, rows, columns, {k: v for k, v in series.items() if v is not None},
        None if wgs84 else crs,
    )


def shapes_to_polars(
    shapes: Sequence[BaseShape],
    include_properties: Optional[List[str]] = None,
    lazy: bool = False,
    geometry: str = 'label',
):
    """
    Convert shapes to a Polars frame with one row per shape, in the order
    given. See CollectionBase.to_polars.

    Args:
        shapes:
            The shapes to convert

        include_properties: (Optional)
            The property keys to include as columns, in this order. Defaults
            to the time columns (if any shape has them), then every other
            property key in the order first seen.

        lazy: (Default False)
            Return a polars.LazyFrame instead of a polars.DataFrame

        geometry: (Default 'label')
            'label' for a pl.Enum column reading e.g. '<GeoPoint>', or
            'shape' for a pl.Object column holding the shapes themselves

    Returns:
        polars.DataFrame, or polars.LazyFrame if lazy is True
    """
    import_optional('polars')
    import polars as pl

    names, rows = _names_and_properties(shapes)
    if geometry == 'label':
        labels = [f'<{name}>' for name in names]
        geom = pl.Series('geometry', labels, dtype=pl.Enum(sorted(set(labels))))
    elif geometry == 'shape':
        # The one case that needs the shapes themselves
        geom = pl.Series('geometry', list(shapes), dtype=pl.Object)
    else:
        raise ValueError(f"geometry must be 'label' or 'shape', not {geometry!r}")

    if include_properties is None:
        keys = _default_keys(rows)
    else:
        # As in to_geopandas, the geometry column takes precedence over a property of the same name
        keys = [key for key in include_properties if key != 'geometry']

    frame = pl.DataFrame(
        [geom] + [_column(pl, key, [row.get(key) for row in rows]) for key in keys]
    )
    return frame.lazy() if lazy else frame

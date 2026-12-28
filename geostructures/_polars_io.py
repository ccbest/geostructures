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
import html
import importlib.util
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

import numpy as np

from geostructures._base import BaseShape
from geostructures._crs import WGS84, is_wgs84, project_xy
from geostructures._frame_calls import absent_columns, naive_columns
from geostructures._light_frames import light_to_polars, polars_to_light, polars_values
from geostructures._light_table import LightTable
from geostructures._pipe import Handed, handed_plan, is_track, plan_collected, points_of, same_chunks
from geostructures._shapely_io import LazyPoints, LazyShapes, checked_coordinates, stored_coordinates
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


def _picklable(state: Dict[str, Any], plan: Any) -> Dict[str, Any]:
    """
    An object's state for pickle, holding the LazyFrame plan. A plan holding
    a Python function (the user's own, or a row-order check) is pickled by Polars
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
                'Pickling a collection read from a LazyFrame after pipe needs cloudpickle. '
                'Please execute the following command to continue:\n'
                '    pip install geostructures[polars]\n'
                '(or pip install cloudpickle)'
            ) from exc
    return state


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
        """What pipe needs to know about Polars (see geostructures._pipe)"""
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
    The Polars part of pipe on a collection holding a polars.DataFrame (see
    geostructures._pipe): the frame a function is handed, and reading a column
    of the one it returns
    """

    tool = 'Polars'
    lazy = False

    # The collection's own table output, for a message
    output = 'to_polars'

    # What collect() and lazy() can change the frame to (see _frame_calls.frame_kind)
    kinds = ('lazy',)

    @staticmethod
    def columns(frame: Any) -> List[str]:
        """The frame's column names"""
        return frame.columns

    @staticmethod
    def coordinate(
        frame: Any, name: str, stored: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Optional[int], bool]:
        """
        The column name as float64 (stored itself where it holds the same
        values), the first row it has no value in (None for none), and whether
        the array holds the column exactly
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        column = frame.get_column(name)
        if stored is not None and column.dtype == pl.Float64 and _unchanged(column, stored):
            return stored, None, True
        values, held = _coordinates(pl, column)
        missing = int(column.is_null().arg_true()[0]) if column.null_count() else None
        return values, missing, held is not None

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
    def endpoint(frame: Any, name: str, stored: Optional[np.ndarray]) -> Tuple[Any, Any, Any, Optional[str]]:
        """
        The time column name as _time_endpoints reads it: its microseconds
        (stored itself where they are the same), presence and zone; and the
        zone's name (None for a column without one)
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        column = frame.get_column(name)
        zone_name = getattr(column.dtype, 'time_zone', None)
        if stored is not None and column.dtype == pl.Datetime('us', zone_name) and _unchanged(
            column.to_physical(), stored
        ):
            return stored, None, timezone.utc if zone_name is None else ZoneInfo(zone_name), zone_name
        micros, present, zone = _time_endpoints(pl, frame, name)[:3]
        return micros, present, zone, zone_name

    @staticmethod
    def exact_time(frame: Any, name: str) -> bool:
        """Whether the times read from the column name are its own, with none missing"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return name in frame.columns and isinstance(frame.schema[name], pl.Datetime) and not frame[name].null_count()

    @staticmethod
    def frame(table: Table) -> Any:
        """The frame a function given to pipe is handed: the table, copying no column"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        assert table.source is not None
        rows: Any = table.source.properties
        return _eager_table(pl, table, {x: rows.frame.get_column(x) for x in table.data}, table.n)

    @staticmethod
    def frame_class() -> Any:
        """The tool's class of frame"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return pl.DataFrame

    @staticmethod
    def height(frame: Any) -> int:
        """The number of rows"""
        return frame.height

    @staticmethod
    def held(frame: Any, n: int) -> _FrameRows:
        """The data of a collection of n rows"""
        return _FrameRows(frame, n)

    @staticmethod
    def index_names(frame: Any) -> List[str]:  # pylint: disable=unused-argument
        """The names of the frame's index: Polars has none"""
        return []

    @staticmethod
    def is_frame(value: Any) -> bool:
        """Whether value is a polars.DataFrame"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return isinstance(value, pl.DataFrame)

    @staticmethod
    def lazied(plan: Any, columns: List[str], n: int) -> '_LazyFrameRows':
        """
        The data of a collection of n rows held in plan, a LazyFrame made from
        the held frame (whose columns are columns). Its rows are the frame's,
        so there is nothing for the row-order check to compare
        """
        return _LazyFrameRows(plan, n, columns, None, None, None)

    @staticmethod
    def naive(frame: Any, start: str, end: str) -> Dict[str, bool]:
        """See _naive"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return _naive(pl, frame, start, end)

    @staticmethod
    def not_point(frame: Any, name: str) -> Optional[Tuple[int, Any]]:
        """The first row a geometry_type column does not call a GeoPoint, and what it says"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return _not_point(pl, frame.get_column(name))

    @staticmethod
    def not_numbers(frame: Any, name: str) -> Optional[str]:
        """The type of the column name where it cannot hold numbers; None where it can"""
        return _not_numbers(frame.schema[name])

    @staticmethod
    def not_times(frame: Any, name: str) -> Optional[str]:
        """The type of the column name where it cannot hold times; None where it can"""
        return _not_times(frame.schema[name])

    @staticmethod
    def pipe(frame: Any, function: Any, args: Tuple, kwargs: Dict[str, Any]) -> Any:
        """
        function called on the frame. A few Polars methods change the frame
        they are called on (extend, insert_column, item assignment); it was
        made for this call, so the collection's own is never the one changed
        """
        return frame.pipe(function, *args, **kwargs)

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

    def rows_of(self, frame: Any, columns: List[str]) -> _FrameRows:
        """The data of a collection read from frame: its columns named columns"""
        keep = set(columns)
        return _FrameRows(self.data(frame, [x for x in frame.columns if x not in keep]), frame.height)


_FRAME_CALLS = _PolarsFrameCalls()


def _not_numbers(dtype: Any) -> Optional[str]:
    """A type that cannot hold numbers, as text; None for one that can (or only missing values)"""
    import polars as pl  # pylint: disable=import-outside-toplevel

    return None if dtype.is_numeric() or dtype == pl.Null else str(dtype)


def _not_times(dtype: Any) -> Optional[str]:
    """A type that cannot hold times, as text; None for one that can (a datetime, or only missing values)"""
    import polars as pl  # pylint: disable=import-outside-toplevel

    return None if isinstance(dtype, pl.Datetime) or dtype == pl.Null else str(dtype)


def _unchanged(column: Any, stored: np.ndarray) -> bool:
    """Whether a column (float64, or a datetime's integers) with nothing missing holds the values of stored"""
    if column.null_count():
        return False
    return same_chunks([x.to_numpy(allow_copy=False) for x in column.get_chunks()], stored)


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
        """What pipe needs to know about Polars (see geostructures._pipe)"""
        return _LAZY_FRAME_CALLS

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
    def source(self) -> Tuple[Any, Optional[Tuple[Any, ...]]]:
        """
        A plan holding the data columns, by their names, and the expressions
        on it giving the source's columns of guard as the row-order check
        reads them (None where the plan is not checked)
        """
        return (self._plan, None) if self._source is None else self._source

    @property
    def guard(self) -> Tuple[str, ...]:
        """The plan's columns the row-order check reads (none if it is not checked)"""
        lon_field, lat_field, _ = self._read
        return () if lon_field is None or lat_field is None else (lon_field, lat_field, *self._others)

    def collect(self, **kwargs: Any) -> Any:
        """
        The data as a polars.DataFrame, collected (as collect(**kwargs) does)
        the first time it's asked for. Raises ValueError if the plan's points
        or times are not the stored ones.
        """
        if self._collected is None:
            frame = _collect(self._plan, **kwargs)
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
    The data of a collection made by pipe on a LazyFrame, before its points
    are read: the plan the function returned, the data's columns in it, and
    where its points and times are (see geostructures._pipe.resolve)
    """

    def __init__(self, plan: Any, columns: List[str], given: Handed):
        self.plan = plan
        self.columns = columns
        self.given = given

    def __getstate__(self) -> Dict[str, Any]:
        return _picklable(self.__dict__, self.plan)

    @property
    def frame_calls(self) -> '_LazyPolarsFrameCalls':
        """What pipe needs to know about Polars (see geostructures._pipe)"""
        return _LAZY_FRAME_CALLS

    def collect(self, kwargs: Dict[str, Any]) -> Any:
        """The whole plan run, as collect(**kwargs) runs it"""
        return _collect(self.plan, **kwargs)


class _LazyPolarsFrameCalls:
    """
    The Polars part of pipe on a collection holding a polars.LazyFrame (see
    geostructures._pipe). A pipe runs nothing: the plan its function returns
    is held as it is, and handed to the next pipe
    """

    tool = 'Polars'
    lazy = True
    output = 'to_polars'
    kinds = ('collect', 'lazy')

    # Reads the plan's columns once they are collected
    eager = _FRAME_CALLS

    @staticmethod
    def arranged(plan: Any, data: List[str], present: Dict[str, str], names: Dict[str, str], ordered: bool) -> Any:
        """
        A plan a function returned, as the next is handed it: the data
        columns, then each role's (in the column present gives) under its
        name in names, typed as the stores hold it, a longitude past 180
        wrapped and an endpoint missing in a row filled from the other.
        ordered puts the rows in order of their starts
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        schema = plan.collect_schema()
        exprs = [pl.col(x) for x in data]
        for role, name in names.items():
            column = present[role]
            expr = pl.col(column)
            if role == 'geometry_type':
                expr = expr.cast(_enum(pl), strict=False) if column in schema else pl.lit('GeoPoint', dtype=_enum(pl))
            elif role in _TIME_KEYS:
                # In microseconds before one fills the other, so none loses digits to the other's unit
                zone = 'UTC' if schema[column] == pl.Null else schema[column].time_zone
                other = present.get(_TIME_KEYS[role == _TIME_KEYS[0]], column)
                expr = pl.coalesce([
                    _in_zone(pl, x, schema[x], zone) for x in dict.fromkeys((column, other))
                ])
            else:
                expr = _wrapped(pl, column) if role == 'longitude' else expr.cast(pl.Float64)
            exprs.append(expr.alias(name))
        plan = plan.select(exprs)
        start = names.get(_TIME_KEYS[0], names.get(_TIME_KEYS[1]))
        return plan.sort(start, maintain_order=True) if ordered else plan

    @staticmethod
    def columns(frame: Any) -> List[str]:
        """The plan's column names"""
        return frame.collect_schema().names()

    @staticmethod
    def frame(table: Table) -> Any:
        """The plan a function given to pipe is handed: what to_polars(lazy=True) gives"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return _lazy_table(pl, table, True)

    @staticmethod
    def frame_class() -> Any:
        """The tool's class of frame"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return pl.LazyFrame

    @staticmethod
    def index_names(frame: Any) -> List[str]:  # pylint: disable=unused-argument
        """The names of the frame's index: Polars has none"""
        return []

    @staticmethod
    def is_frame(value: Any) -> bool:
        """Whether value is a polars.LazyFrame"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return isinstance(value, pl.LazyFrame)

    @staticmethod
    def not_numbers(frame: Any, name: str) -> Optional[str]:
        """See _PolarsFrameCalls.not_numbers"""
        return _not_numbers(frame.collect_schema()[name])

    @staticmethod
    def not_times(frame: Any, name: str) -> Optional[str]:
        """See _PolarsFrameCalls.not_times"""
        return _not_times(frame.collect_schema()[name])

    @staticmethod
    def pending(plan: Any, columns: List[str], given: Handed) -> _PendingRows:
        """The data of the collection a function's plan makes"""
        return _PendingRows(plan, columns, given)

    @staticmethod
    def pipe(frame: Any, function: Any, args: Tuple, kwargs: Dict[str, Any]) -> Any:
        """function called on the plan"""
        return frame.pipe(function, *args, **kwargs)

    @staticmethod
    def present(plan: Any, names: Dict[str, str], track: bool) -> Dict[str, str]:
        """
        The roles of names whose column the plan has (a time's, where it may
        hold any, or is the only one of a Track, whose rows may not lack one)
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        schema = plan.collect_schema()
        found = {role: name for role, name in names.items() if name in schema}
        untimed = [x for x in _TIME_KEYS if x in found and schema[found[x]] == pl.Null]
        if track and all(x in untimed for x in _TIME_KEYS if x in found):
            return found
        return {role: name for role, name in found.items() if role not in untimed}

    def resolved(self, rows: _PendingRows, source: Any, track: bool) -> LazyPoints:
        """
        The points of the collection rows belongs to (a Track's, for track): the plan run for the
        columns they are in and no other, and the data left in it, beside the
        same columns for the row-order check (see _LazyFrameRows)
        """
        import polars as pl  # pylint: disable=import-outside-toplevel

        plan, given = rows.plan, rows.given
        present = plan.collect_schema()
        stores = _collect(plan.select([x for x in dict.fromkeys(given.names.values()) if x in present]))
        guard = [_free(x, rows.columns) for x in _GUARD]
        names = given.names
        checked = _guard_others(
            pl, stores, {x: names[x] for x in ('z', 'm') if names.get(x) in present},
            names.get('datetime_start', ''), names.get('datetime_end', ''),
        )
        others = {_free(_GUARD_OTHERS[role], rows.columns): expr for role, expr in checked.items()}
        read = [*(pl.col(names[x]) for x in ('longitude', 'latitude')), *others.values()]
        first = stores.select(expr.alias(name) for name, expr in others.items())
        held = _LazyFrameRows(
            plan.select(*rows.columns, *(x.alias(name) for x, name in zip(read, (*guard, *others)))),
            stores.height, rows.columns, guard[0], guard[1], None, source=(plan, tuple(read)),
            others={x: _other_values(first.get_column(x)) for x in others},
        )
        points, exact = points_of(self.eager, stores, given, source, held, track)
        held.give(plan, {role: given.names[role] for role in exact})
        return points

    @staticmethod
    def zones(
        plan: Any, names: Dict[str, str], zones: Dict[str, Tuple[Optional[str], Any]]
    ) -> Dict[str, Tuple[Optional[str], Any]]:
        """Handed.zones for a plan with its times under names, whose zones the pipe before was handed"""
        schema = plan.collect_schema()
        out: Dict[str, Tuple[Optional[str], Any]] = {}
        for role in _TIME_KEYS:
            if role in names:
                name = schema[names[role]].time_zone
                before = zones.get(role)
                if before is None or before[0] != name:
                    before = name, timezone.utc if name is None else ZoneInfo(name)
                out[role] = before
        return out


_LAZY_FRAME_CALLS = _LazyPolarsFrameCalls()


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
    columns = absent_columns(naive_columns(roles, _naive(pl, stores, time_start_field, time_end_field)), names)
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
    other = _not_point(pl, column)
    if other is not None:
        raise geometry_type_error(column.name, *other)


def _not_point(pl: Any, column: Any) -> Optional[Tuple[int, Any]]:
    """The first row of a geometry_type column that is not 'GeoPoint', and its value; None where every row is"""
    # (geostructures' own type is compared as it is, with no text made)
    text = column if column.dtype == _enum(pl) else column.cast(pl.String)
    other = (text != 'GeoPoint').fill_null(True)
    if not other.any():
        return None
    row = int(other.arg_true()[0])
    return row, column[row]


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
        # Rows without a time hold 0 in the store, and are missing here
        times = pl.Series(column.name, column.values).cast(pl.Datetime('us', column.zone))
        return _with_missing(pl, times, column.has)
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
    on the way in, and no subset); otherwise the data's plan with the stores added inside it, by a function that
    checks the plan's rows are the stored points in order first (one with
    nothing to check, made from a DataFrame, has them added beside it)
    """
    source = table.source
    assert source is not None
    rows: Any = source.properties
    written = [x for x in table.columns if x.kind != 'type']
    given = rows.given
    if wgs84 and given is not None and all(table.role[x.name] in given[1] for x in written):
        return given[0].select(_plan_columns(pl, table, given[1]))
    n = len(source.geometries)
    series = [_table_series(pl, x, n) for x in written]
    present = [x for x in table.data if x not in table.missing]
    return _stores_checked(pl, rows, series, present).select(_plan_columns(pl, table))


def _in_zone(pl: Any, name: str, dtype: Any, zone: Optional[str]) -> Any:
    """
    The time column name, of type dtype, in microseconds and in zone (None for
    none): the same instants, a column without a zone being in UTC
    """
    if dtype == pl.Null:
        return pl.col(name).cast(pl.Datetime('us', zone))
    column = pl.col(name).dt.cast_time_unit('us')
    if dtype.time_zone == zone:
        return column
    column = column.dt.replace_time_zone('UTC') if dtype.time_zone is None else column.dt.convert_time_zone('UTC')
    return column.dt.replace_time_zone(None) if zone is None else column.dt.convert_time_zone(zone)


def _wrapped(pl: Any, name: str) -> Any:
    """
    The column name's longitudes, as float64, with those out of range wrapped as
    reading them wraps them, bit for bit, so that a lazy pipe hands on what an
    eager one would. An expression of Polars' own, so the plan stays one
    Polars can optimise and pickle. The turns are taken off exactly while 360
    times them is a whole float64, so one past 1e15 is left for the reader
    """
    x = pl.col(name).cast(pl.Float64)
    size = x.abs()
    x = x - pl.when((size >= 540) & (size < 1e15)).then(((x + 180) / 360).floor() * 360).otherwise(0.0)
    return pl.when(x >= 180).then(x - 360).when(x < -180).then(x + 360).otherwise(x)


def _extra_read(series: Any, name: str, role: str) -> Any:
    """
    A batch of a plan's Z, M or geometry_type (role) as pipe reads it, once
    checked: no Z or M is missing, and every shape is a GeoPoint
    """
    if role == 'geometry_type':
        bad = series.null_count() or not (series == 'GeoPoint').all()
        rule = "a row that is not 'GeoPoint', and only points are read in this version"
    else:
        bad = series.null_count()
        rule = f'no value in a row, and a point has {role.upper()} in every row or none'
    if bad:
        raise ValueError(f'The frame returned to pipe cannot be read as points: {name!r} has {rule}.')
    return series


def _coordinate_read(series: Any, name: str, latitude: bool) -> Any:
    """
    A batch of a plan's longitudes (or latitudes) as pipe reads them: checked,
    and longitudes out of range wrapped. numpy alone, as Polars runs it on its
    own threads
    """
    import polars as pl  # pylint: disable=import-outside-toplevel

    values = _coordinates(pl, series)[0]
    other = np.zeros(len(values))
    lons, lats = (other, values) if latitude else (values, other)
    try:
        checked_coordinates(lons, lats, strict=True)
    except ValueError:
        rule = 'finite latitude, from -90 to 90' if latitude else 'finite longitude'
        raise ValueError(
            f'The frame returned to pipe cannot be read as points: {name!r} holds a value that is not a {rule}.'
        ) from None
    return series if latitude else pl.Series(series.name, stored_coordinates(lons, lats)[0])


def _times_read(series: Any, names: Tuple[str, str], track: bool) -> Any:
    """
    A batch of a plan's start and end times (a struct of both) as pipe reads
    them, checked: the starts. No end is before its start, and none is missing in a Track
    """
    starts, ends = (series.struct.field(x) for x in names)
    problem = None
    if track and starts.null_count():
        problem = f'a row has no {names[0]!r}, and every row of a Track needs a time'
    elif (ends.to_physical() < starts.to_physical()).any():
        problem = f'a row has its end time before its start (the times are in {" and ".join(map(repr, names))})'
    if problem is not None:
        raise ValueError(f'The frame returned to pipe cannot be read as points: {problem}.')
    return starts


def _pending_table(pl: Any, fc: Any, track: bool) -> Any:
    """
    to_polars(lazy=True) on a collection whose points are still in its plan:
    the plan as the next pipe would be handed it (with both time columns, as
    to_polars writes them), its coordinates and times checked inside it when it runs
    """
    plan, given = handed_plan(fc, True)
    start = given.names.get('datetime_start')
    end = given.names.get('datetime_end', start)
    if start is not None and end is not None and (track or start != end):
        plan = plan.with_columns(
            pl.struct(list(dict.fromkeys((start, end)))).map_batches(
                functools.partial(_times_read, names=(start, end), track=track),
                return_dtype=plan.collect_schema()[start], is_elementwise=True,
            ).alias(start)
        )
    return plan.with_columns([
        pl.col(given.names[role]).cast(pl.Float64).map_batches(
            functools.partial(_coordinate_read, name=given.names[role], latitude=role == 'latitude'),
            return_dtype=pl.Float64, is_elementwise=True,
        )
        for role in ('longitude', 'latitude')
    ] + [
        pl.col(given.names[role]).map_batches(
            functools.partial(_extra_read, name=given.names[role], role=role),
            return_dtype=_enum(pl) if role == 'geometry_type' else pl.Float64, is_elementwise=True,
        )
        for role in ('geometry_type', 'z', 'm') if role in given.names
    ])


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
    if '_pending' in fc.__dict__:
        if lazy and include_properties is None and return_geometry and geometry_as == 'geostructures' and is_wgs84(crs):
            return _pending_table(pl, fc, is_track(fc))
        if not lazy:
            # Every column is written, so the plan is run once for them all
            fc = plan_collected(fc, {})
        else:
            _ = fc._shapes  # pylint: disable=protected-access
    table = make_table(fc, include_properties, return_geometry, geometry_as, crs, stacklevel)
    source = table.source
    if source is None:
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
    if isinstance(rows, _LazyFrameRows):
        if lazy:
            return _lazy_table(pl, table, is_wgs84(crs))
        held = rows.collect()
        data = {x: held.get_column(x) for x in present}
    elif isinstance(rows, _FrameRows):
        held = rows.frame
        data = {x: held.get_column(x) for x in present}
    else:
        # Another tool's frame (pandas)
        data = _from_pandas(pl, rows.frame, present)
    frame = _eager_table(pl, table, data, table.n)
    return frame.lazy() if lazy else frame

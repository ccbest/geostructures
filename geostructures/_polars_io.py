"""
Conversion between a sequence of shapes and a Polars frame
"""

__all__ = ['collection_to_html', 'shapes_from_polars', 'shapes_to_polars']

from datetime import datetime, timezone
import html
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

import numpy as np

from geostructures._base import BaseShape
from geostructures._crs import WGS84, is_wgs84, project_xy
from geostructures._shapely_io import LazyPoints, LazyShapes, stored_coordinates
from geostructures.time import _endpoint, _TimeColumns
from geostructures.utils.conditional_imports import import_optional
from geostructures.utils.functions import default_to_zulu
from geostructures.utils.logging import warn_once


_TIME_KEYS = ('datetime_start', 'datetime_end')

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

    '__row' is lent as a one-field struct, Struct({'i': Int64}), so that
    Polars' numeric and integer selectors (cs.numeric(), cs.integer()) pass
    it by; anything that does change it is caught by positions().
    """

    tool = 'Polars'

    # Never the collection's rows: they run on the frame without '__row', and
    # what they give back is returned as it is. The first group reduce the
    # frame keeping its column names (so they would give a '__row' of
    # statistics); the rest read rows or compare whole rows, which '__row'
    # would make all different.
    summaries = frozenset({
        'approx_n_unique', 'corr', 'count', 'describe', 'max', 'max_horizontal', 'mean',
        'mean_horizontal', 'median', 'min', 'min_horizontal', 'n_unique', 'null_count',
        'product', 'quantile', 'std', 'sum', 'sum_horizontal', 'var',
        'equals', 'estimated_size', 'get_columns', 'glimpse', 'hash_rows', 'is_duplicated',
        'is_unique', 'item', 'iter_columns', 'iter_rows', 'iter_slices', 'lazy',
        'partition_by', 'row', 'rows', 'rows_by_key', 'serialize', 'transpose',
    })

    @staticmethod
    def _series(pl: Any, column: Any) -> Any:
        """A lent column as a Series, sharing the store's memory"""
        if column.kind == 'row':
            return pl.Series('i', column.values).to_frame().to_struct(column.name)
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
    def call(  # pylint: disable=too-many-arguments
        frame: Any, row: str, name: str, args: Tuple, kwargs: Dict[str, Any]
    ) -> Any:
        """The frame's method name, called on the lent frame"""
        if name == 'select':
            # Choosing columns keeps the rows. Not select('__row', ...):
            # Polars broadcasts an aggregate beside it, giving every row the
            # aggregate. A result as tall as the frame is its rows, and gets
            # '__row' back; any other is the tool's own frame
            result = frame.select(*args, **kwargs)
            if result.height == frame.height and row not in result.columns:
                result = result.with_columns(frame.get_column(row))
            return result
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
    def empty(frame: Any) -> Any:
        """The frame's columns, without rows"""
        return frame.clear()

    @staticmethod
    def held(frame: Any, n: int) -> _FrameRows:
        """The data of a collection of n rows"""
        return _FrameRows(frame, n)

    @staticmethod
    def is_frame(value: Any) -> bool:
        """Whether value is a polars.DataFrame"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        return isinstance(value, pl.DataFrame)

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
        if column.dtype != pl.Struct({'i': pl.Int64}):
            return 'changed', None
        field = column.struct.field('i')
        if column.null_count() or field.null_count():
            return 'nulls', None
        return 'ok', field.to_numpy()

    @staticmethod
    def unchanged(result: Any, lent: Any, row: str) -> bool:
        """
        Whether '__row' in the result is the very memory lent, so no row was
        dropped, added or moved (as after with_columns). Compared by address,
        which costs nothing; a copy of the same values reads as changed,
        which only costs taking every row
        """
        def _chunks(frame: Any) -> List[Tuple[int, int]]:
            field = frame.get_column(row).struct.field('i')
            return [
                (x.to_numpy(allow_copy=False).__array_interface__['data'][0], len(x))
                for x in field.get_chunks()
            ]

        try:
            return _chunks(result) == _chunks(lent)
        except RuntimeError:  # pragma: no cover
            # Polars could not read a chunk without a copy
            return False


_FRAME_CALLS = _PolarsFrameCalls()


class _LazyFrameRows(Sequence[Dict]):
    """
    The data of a collection held in a Polars LazyFrame. Nothing is collected
    until a row is asked for; a subset adds its rows to the plan (as a
    gather) rather than collecting.

    The plan also yields the source's longitude and latitude columns. When it
    is collected they are read as from_polars read them and compared with the
    stored points (see match_points): a plan that gives its rows back in
    another order on a later run (unique, group_by or a join without
    maintain_order, for instance) would otherwise attach each row's data to
    another row's point, silently.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        plan: Any,
        n: int,
        columns: List[str],
        lon_field: str,
        lat_field: str,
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
    def frame(self) -> Any:
        """The data, as a polars.LazyFrame"""
        return self._plan.select(self._columns)

    def collect(self) -> Any:
        """
        The data as a polars.DataFrame, collected the first time it's asked
        for. Raises ValueError if the plan's points are not the stored ones.
        """
        if self._collected is None:
            import polars as pl  # pylint: disable=import-outside-toplevel

            frame = self._plan.collect()
            self._check(pl, frame)
            self._collected = frame.select(self._columns)
        return self._collected

    def _check(self, pl: Any, frame: Any) -> None:
        stored = self._points
        if stored is None:  # pragma: no cover
            return
        same = len(frame) == self._n
        if same:
            lon_field, lat_field, crs = self._read
            lons, lats = _points(pl, frame.get_column(lon_field), frame.get_column(lat_field), crs)
            same = (
                bool(np.isfinite(lons).all() and np.isfinite(lats).all())
                and _same_points(lons, lats, *stored)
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

    def match_points(self, lons: np.ndarray, lats: np.ndarray) -> None:
        """The stored points the plan's rows must match when collected"""
        self._points = lons, lats

    def take(self, idx: np.ndarray) -> '_LazyFrameRows':
        """The rows idx selects, in its order, added to the plan"""
        import polars as pl  # pylint: disable=import-outside-toplevel

        plan = self._plan.select(pl.all().gather(pl.Series(idx, dtype=pl.Int64)))
        return _LazyFrameRows(plan, len(idx), self._columns, *self._read)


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
    stores = df.select(store_fields).collect() if lazy else df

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
        # The plan keeps the coordinate columns, for the row-order check
        plan = df.select(list(dict.fromkeys([lon_field, lat_field, *data_columns])))
        rows = _LazyFrameRows(plan, n, data_columns, lon_field, lat_field, crs)
    else:
        rows = _FrameRows(df.drop(store_fields), n)

    columns = {
        'longitude': lon_field, 'latitude': lat_field,
        'datetime_start': time_start_field, 'datetime_end': time_end_field,
    }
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

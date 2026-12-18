"""
Module for sequences of GeoShapes
"""

__all__ = ['FeatureCollection', 'CollectionBase', 'Track']

from collections import defaultdict, Counter
from datetime import date, datetime, time, timezone
from functools import cached_property
from pathlib import Path
import tempfile
from typing import (
    Callable, cast, Any, List, Dict, Iterable, Optional, Union, Sequence, Tuple, Type,
    TypedDict, TypeVar
)
import warnings
from zipfile import ZipFile

import numpy as np
from pydantic import validate_call

from geostructures import Coordinate, LOGGER
from geostructures._base import (
    PolygonLikeMixin, PointLikeMixin, LineLikeMixin, MultiShapeBase, BaseShape,
    _cached_property_names
)
from geostructures._as_frame import check_tool
from geostructures._list_table import ListTable, list_table
from geostructures._as_frame import as_frame as frame_holder
from geostructures._crs import WGS84, is_wgs84, project_geometries
from geostructures._columnar import ShapeColumns, points_in_shape, shape_envelope
from geostructures._frame_calls import (
    frame_assign, frame_attribute, frame_call, frame_item, frame_names, is_tool_frame,
    refuse_in_place, takes_frame_calls,
)
from geostructures._frame_in_place import (
    frame_added, frame_clear, frame_delete, frame_extend, frame_insert, frame_pop, frame_set,
)
from geostructures._geojson_io import points_to_geojson, read_geojson
from geostructures._geometry import convex_hull
from geostructures._geopandas_io import data_to_geopandas, points_from_geopandas, points_from_shapely
from geostructures._pandas_io import shapes_from_pandas, table_to_pandas
from geostructures._polars_io import collection_to_html, shapes_from_polars, table_to_polars
from geostructures._shapely_io import LazyPoints, LazyShapes, as_geometry_array, shapes_to_shapely
from geostructures.geodesic import distance_meters
from geostructures.multistructures import MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon
from geostructures.structures import GeoLineString, GeoPoint, GeoPolygon
from geostructures.time import TimeInterval, _endpoint, _TimeColumns
from geostructures.utils.functions import default_to_zulu
from geostructures.utils.logging import warn_once
from geostructures.utils.conditional_imports import import_optional


_COL_TYPE = TypeVar('_COL_TYPE', bound='CollectionBase')


def _intersects_time_rule(columns: ShapeColumns, dt: TimeInterval) -> np.ndarray:
    """
    The time condition x.intersects(shape) applies when both carry time: the
    times must overlap, and a GeoPoint's must lie within shape's (it is tested
    via shape.contains, or for a GeoPoint query, equality - which compares dt)
    """
    return columns.time_intersects(dt) & (~columns.is_point | columns.time_within(dt))


# No argument given (see _single_argument)
_MISSING = object()


def _single_argument(args: Tuple, kwargs: Dict[str, Any], keyword: str) -> Any:
    """The one argument given, by position or as keyword; _MISSING otherwise"""
    if len(args) == 1 and not kwargs:
        return args[0]
    if not args and list(kwargs) == [keyword]:
        return kwargs[keyword]
    return _MISSING


def _property_keys(rows: List[Dict]) -> List[str]:
    """
    Every key of the rows' properties, in the order first seen, with the
    times (datetime_start, datetime_end) after the others
    """
    keys = list(dict.fromkeys(key for row in rows for key in row))
    times = [x for x in ('datetime_start', 'datetime_end') if x in keys]
    return [x for x in keys if x not in times] + times


def _check_shapes(shapes: Sequence[Any]) -> None:
    for shape in shapes:
        if not isinstance(shape, BaseShape):
            raise TypeError(f'Collections may only contain shapes, not {type(shape).__name__}')


class CollectionBase:

    """
    Collections are mutable sequences of (immutable) shapes. Values derived
    from the shapes - bounds, the convex hull, and the arrays used to filter
    quickly - are cached, and discarded whenever the collection is modified;
    the filtering arrays are rebuilt from values cached on each shape.

    Collections read from shapely geometries (from_shapely, from_geopandas)
    or from Polars longitude and latitude columns (from_polars) create each
    shape only when it is first accessed. Indexing, iterating, filtering and
    exporting create only the shapes they need; accessing `geoshapes`, or
    modifying the collection, creates them all.

    A collection built from a list of shapes keeps that list, and builds a
    table of their properties, times and points the first time to_polars,
    to_pandas or as_frame needs it (dropped when the collection is changed
    in place). as_frame='polars' or 'pandas' (the last keyword of
    FeatureCollection(...) and Track(...)) holds the data in that tool's
    frame from the start, as FeatureCollection(shapes).as_frame(...) does;
    the default, 'light', keeps the list.
    """

    _shapes: Union[List[BaseShape], LazyShapes]

    @validate_call(config={'arbitrary_types_allowed': True})
    def __init__(self, geoshapes: List[BaseShape], as_frame: str = 'light'):
        super().__init__()
        check_tool(as_frame)
        self._shapes = list(geoshapes)
        if as_frame != 'light':
            # As FeatureCollection(shapes).as_frame(as_frame) holds them
            self._shapes = frame_holder(self, as_frame)._shapes
            for name in _cached_property_names(type(self)):  # type: ignore[arg-type]
                self.__dict__.pop(name, None)

    def __getstate__(self) -> Dict[str, Any]:
        # A list's table is rebuilt when next needed, so pickles stay the size
        # of the shapes alone. A list of shapes is copied, so copy.copy gives
        # a collection whose in-place changes leave this one (and the table
        # it keeps) as it is
        state = self.__dict__.copy()
        state.pop('_list_table', None)
        if isinstance(state.get('_shapes'), list):
            state['_shapes'] = list(state['_shapes'])
        return state

    @classmethod
    def _from_shapes(
        cls: Type[_COL_TYPE],
        shapes: Union[List[BaseShape], LazyShapes],
        columns: Optional[ShapeColumns] = None,
    ) -> _COL_TYPE:
        """Creates a collection from shapes known to be valid for it, skipping __init__"""
        new = cls.__new__(cls)
        new._shapes = shapes
        if columns is not None:
            new.__dict__['_columns'] = columns
        return new

    @classmethod
    def _from_lazy(cls: Type[_COL_TYPE], shapes: LazyShapes) -> _COL_TYPE:
        """Creates a collection from shapes created on demand"""
        return cls._from_shapes(shapes)

    @cached_property
    def _shape_tuple(self) -> Tuple[BaseShape, ...]:
        return tuple(self._shapes)

    @property
    def geoshapes(self) -> Tuple[BaseShape, ...]:
        """
        The collection's shapes, as a tuple; modify the collection itself to
        change them.
        """
        return self._shape_tuple

    @geoshapes.setter
    def geoshapes(self, value: Sequence[BaseShape]):
        self[:] = value

    def _modify(self) -> List[BaseShape]:
        """
        The shapes as a list to modify in place, discarding values cached from
        the current contents. Creates any shapes not yet created. Refused
        (TypeError) on a collection holding a lazy frame.
        """
        refuse_in_place(self)
        shapes = self._shapes
        if isinstance(shapes, LazyShapes):
            shapes = list(shapes)
            self._shapes = shapes
        for name in _cached_property_names(type(self)):  # type: ignore[arg-type]
            self.__dict__.pop(name, None)
        return shapes

    def _concat_columns(self, shapes: Sequence[BaseShape], other: Sequence[BaseShape]) -> Optional[ShapeColumns]:
        """Arrays for self's shapes followed by other's, reusing self's if already derived"""
        if '_columns' not in self.__dict__:
            return None
        other_columns = other._columns if isinstance(other, CollectionBase) else ShapeColumns(other)
        return self._columns.concat(other_columns, shapes)

    def __setitem__(self, index: Union[int, slice], value):
        raise NotImplementedError  # pragma: no cover

    def __delitem__(self, index: Union[int, slice]):
        if frame_delete(self, index):
            return
        del self._modify()[index]

    def extend(self, shapes: Iterable[BaseShape]):
        """Add shapes to the collection"""
        raise NotImplementedError  # pragma: no cover

    def pop(self, index: int = -1) -> BaseShape:
        """
        Remove and return the shape at index (default last).

        On a collection holding a frame (see __getattr__), anything other
        than a position is the frame's own pop: fc.pop('speed') on pandas
        """
        if not isinstance(index, (int, np.integer)) and takes_frame_calls(self):
            return frame_call(self, 'pop', (index,), {})
        shape = frame_pop(self, index)
        if shape is not None:
            return shape
        return self._modify().pop(index)

    def remove(self, *args: Any, **kwargs: Any):
        """
        Remove the first occurrence of shape; raises ValueError if absent.

        On a collection holding a frame (see __getattr__), anything other than
        a shape is the frame's own remove: fc.remove(pl.col('speed') > 40)
        """
        shape = _single_argument(args, kwargs, 'shape')
        if not isinstance(shape, BaseShape) and takes_frame_calls(self):
            return frame_call(self, 'remove', args, kwargs)
        if shape is _MISSING:
            raise TypeError('remove() takes one argument, the shape to remove')
        refuse_in_place(self)
        del self[self._shapes.index(shape)]
        return None

    def clear(self):
        """Remove every shape"""
        if frame_clear(self):
            return
        self._modify().clear()

    def index(self, shape: BaseShape) -> int:
        """The position of the first occurrence of shape; raises ValueError if absent"""
        return self.geoshapes.index(shape)

    def count(self, *args: Any, **kwargs: Any) -> Any:
        """
        The number of occurrences of shape.

        On a collection holding a frame (see __getattr__), anything other
        than a shape is the frame's own count: fc.count()
        """
        shape = _single_argument(args, kwargs, 'shape')
        if not isinstance(shape, BaseShape) and takes_frame_calls(self):
            return frame_call(self, 'count', args, kwargs)
        if shape is _MISSING:
            raise TypeError('count() takes one argument, the shape to count')
        return self.geoshapes.count(shape)

    def __iadd__(self, other):
        self.extend([other] if isinstance(other, BaseShape) else other)
        return self

    def __bool__(self):
        return len(self._shapes) > 0

    def __contains__(self, item):
        return item in self._shapes

    def __iter__(self):
        """Iterate through the shapes"""
        return iter(self._shapes)

    def __len__(self):
        """The number of shapes"""
        return len(self._shapes)

    def __dir__(self):
        """The collection's own names, and the held frame's public names (see __getattr__)"""
        return sorted(set(super().__dir__()) | set(frame_names(self)))

    def __getattr__(self, name: str):
        """
        Frame calls. A collection read by from_polars (from a DataFrame or a
        LazyFrame) or from_pandas hands a name it does not have to the frame
        it holds, so the frame tool's own methods can be called on it in the
        tool's own syntax:

            fc.filter(pl.col('speed') > 5).sort('datetime_start')
            fc.query('speed > 5').sort_values('datetime_start')

        For the length of each call the frame also holds each point's
        longitude and latitude and its start and end times, under the names
        the source gave them (a source read with a crs lends 'longitude' and
        'latitude', in WGS84), so they can be used in the call; a change made
        to one of them is not kept. The result is a collection again when it
        is the collection's rows (filtered, reordered or repeated), with each
        row's point and time kept with it. Anything else is the tool's own
        result: a Series, a summary such as describe(), or a frame that no
        longer has the collection's rows (with a warning).

        Exports (to_..., write_...) and summaries run on the frame with the
        lent columns. A collection built from shapes takes no frame calls.

        Each call also lends '__row', each row's position, which is how the
        rows are followed through the call. Expressions over every column
        (pl.all().cast(pl.String), pandas astype(str)) reach it, and the
        result is then the tool's own frame, with a NotACollectionWarning;
        name the columns instead. A call that gives rows with no point or
        time (a full join, shift) is refused with a RowsRefusedWarning, and
        the collection is returned unchanged. A call on a Track whose rows
        are no longer in time order gives a FeatureCollection, with a
        TrackOrderWarning. A data column with a lent name keeps it, and the
        lent column is named gs_<name>.

        Names the collection has itself are its own: filter, count and
        remove are the frame's unless given a function or a shape; pop,
        insert and item assignment unless given a position, a shape or a
        slice; extend when given a frame; copy, clear, index, first and last
        are always the collection's. See the README, "Frame calls on a collection".

        On a LazyFrame a call adds to the plan and runs nothing; the rows are
        worked out (the plan run for them alone) the first time something
        needs them, such as len(), a shape or geostructures' own methods, and
        the data stays in the plan. collect() and lazy() give a collection
        holding the collected or the lazy frame. A collection holding a
        LazyFrame cannot be changed in place.

        On pandas, a call that changes the frame in place (inplace=True, pop,
        insert, update, fc['knots'] = ..., a write through loc or iloc) changes
        the collection's frame and returns what pandas returns; the frame
        given to from_pandas is never changed. loc, iloc, at and iat give a
        collection for rows and the tool's own result otherwise.
        """
        return frame_attribute(self, name)

    @cached_property
    def bounds(self) -> Tuple[float, float, float, float]:
        return self._columns.bounds()

    @property
    def centroid(self):
        # Slice to lon/lat; to_float() may also carry Z/M values
        lon, lat = tuple(
            map(np.average, zip(*[shape.centroid.to_float()[:2] for shape in self.geoshapes]))
        )
        return Coordinate(lon, lat)

    @cached_property
    def convex_hull(self):
        """Creates a convex hull around the pings"""
        def _get_vertices(shapes):
            vertices = []
            for shape in shapes:
                if isinstance(shape, MultiShapeBase):
                    vertices += [
                        vertex
                        for _shape in shape.geoshapes
                        for vertex in _get_vertices([_shape])
                    ]
                elif isinstance(shape, PointLikeMixin):
                    vertices.append(shape.centroid)
                elif isinstance(shape, LineLikeMixin):
                    vertices += shape.vertices
                elif isinstance(shape, PolygonLikeMixin):
                    vertices += shape.bounding_coords()
            return vertices

        return GeoPolygon(convex_hull(_get_vertices(self.geoshapes)))

    @cached_property
    def _columns(self) -> ShapeColumns:
        """Arrays derived from the shapes, used to filter the whole collection at once"""
        return ShapeColumns(self._shapes)

    @cached_property
    def _list_table(self) -> ListTable:
        """
        The table of a collection built from a list of shapes (its shapes'
        properties, times and points), built the first time to_polars,
        to_pandas or as_frame needs it, and dropped, as every value cached
        here is, when the collection is changed in place
        """
        return list_table(self._shapes)

    def _repr_html_(self) -> Optional[str]:
        """Notebook display: a header and the table. None (so repr is used) without Polars"""
        try:
            import_optional('polars')
        except ImportError:
            return None
        return collection_to_html(type(self).__name__, self._shapes)

    def _row_properties(self) -> List[Dict]:
        """Each shape's properties, without creating shapes that don't exist yet"""
        shapes = self._shapes
        if not isinstance(shapes, LazyShapes):
            return [x.properties for x in shapes]

        created = shapes.created()
        return [
            shapes[i].properties if created[i] else shapes.properties_at(i)
            for i in range(len(shapes))
        ]

    def _rows_with_m(self) -> List[int]:
        """Rows whose shapes carry M values"""
        shapes = self._shapes
        if not isinstance(shapes, LazyShapes):
            return [i for i, x in enumerate(shapes) if x.has_m]
        if isinstance(shapes, LazyPoints):
            # Shapely points built from the store carry no M; the store says
            return list(range(len(shapes))) if shapes.points.has_m else []

        import_optional('shapely')
        import shapely

        if not hasattr(shapely, 'has_m'):  # pragma: no cover
            # M support arrived in shapely 2.1
            return []
        return np.flatnonzero(shapely.has_m(shapes.geometries)).tolist()

    def _subset(self: _COL_TYPE, selection: Union[np.ndarray, Sequence[bool], Sequence[int]]) -> _COL_TYPE:
        """
        Creates a collection of the same type from a boolean mask or ascending
        row indices, carrying over any arrays already derived for this one.
        """
        idx = np.asarray(selection)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        else:
            idx = idx.astype(np.intp, copy=False)

        shapes: Union[List[BaseShape], LazyShapes]
        if isinstance(self._shapes, LazyShapes):
            shapes = self._shapes.take(idx)
        else:
            shapes = [self._shapes[i] for i in idx.tolist()]

        # A subset is valid for any collection type (Track ordering is
        # preserved), so skip re-validating it in __init__
        columns = None
        if '_columns' in self.__dict__:
            columns = self._columns.take(idx, shapes)
        return self._from_shapes(shapes, columns)

    def _spatial_mask(
        self,
        shape: BaseShape,
        time_rule: Callable[[ShapeColumns, TimeInterval], np.ndarray],
        predicate: Callable[[BaseShape], bool],
        points_resolvable: bool,
        any_only: bool = False,
    ) -> np.ndarray:
        """
        Evaluates a spatial predicate against every shape in the collection.

        Candidates are first narrowed on arrays: their envelopes must overlap the
        query shape's, and when both carry time, time_rule must hold (a condition
        the predicate itself applies). GeoPoints are then resolved with a
        vectorized point-in-shape test where the query shape supports one, and
        everything else with predicate, one shape at a time.

        Args:
            shape:
                The query shape

            time_rule:
                The time condition the predicate applies to shapes that carry
                time, when the query shape does too

            predicate:
                The exact per-shape test

            points_resolvable:
                Whether, for a GeoPoint, the predicate is equivalent to
                `shape.contains_coordinate(point)` plus time_rule

            any_only:
                Stop at the first match; only whether the mask is all False is
                meaningful

        Returns:
            A boolean mask, aligned with self.geoshapes
        """
        columns = self._columns
        mask = columns.envelope_overlaps(shape_envelope(shape))
        if shape.dt is not None:
            mask &= ~columns.has_dt | time_rule(columns, shape.dt)

        resolved = np.zeros(len(mask), dtype=bool)
        if points_resolvable:
            point_idx = np.flatnonzero(mask & columns.is_point)
            if len(point_idx):
                inside = points_in_shape(
                    shape, columns.point_lons[point_idx], columns.point_lats[point_idx]
                )
                if inside is not None:
                    mask[point_idx] = inside
                    resolved[point_idx] = True
                    if any_only and inside.any():
                        return mask

        for i in np.flatnonzero(mask & ~resolved):
            mask[i] = predicate(self._shapes[int(i)])
            if any_only and mask[i]:
                break

        return mask

    def as_frame(self: _COL_TYPE, tool: str) -> _COL_TYPE:
        """
        A collection of the same class with its data held by tool: 'light'
        (geostructures' own light table), 'polars' or 'pandas'. Only the data
        changes holder; every point and time stays as it is, and so does the
        collection (a Track stays a Track, in its order). A collection already
        held by tool is returned itself.

            fc.as_frame('polars').filter(pl.col('speed') > 5)

        Held by Polars or pandas, the collection takes frame calls (see
        __getattr__), and a shape it hands out carries its row's properties as
        the frame has them then: a column added by a frame call shows in
        fc[i].properties. Held in the light table, or as a list of shapes, it
        takes none. A collection holding a LazyFrame is collected first (with
        the check that its rows are still its points, in order) for 'light'
        or 'pandas'; for 'polars' it is itself.

        Frames hold points only in this version: a collection holding any
        other shape raises ValueError for 'polars' or 'pandas' (to_polars()
        and to_pandas() give a table of it), and gives itself for 'light'.

        The data of a collection built from shapes is their properties, as
        to_polars writes them. A property some shapes lack is a missing value
        in a frame, so taken back into the light table those shapes have it,
        as None.

        Args:
            tool:
                'light', 'polars' or 'pandas'. Any other value raises
                ValueError; a tool that is not installed raises ImportError
                naming the extra to install (geostructures[polars],
                geostructures[pandas]).

        Returns:
            A collection of this one's class
        """
        return frame_holder(self, tool)

    def filter(self, *args: Any, **kwargs: Any):
        """
        Filter the collection to the shapes for which a function returns True.
        Deprecated in this form: use filter_by_predicate.

        On a collection holding a frame (see __getattr__), anything other
        than one function is the frame's own filter:
        fc.filter(pl.col('speed') > 5)

        Args:
            predicate:
                A function accepting a shape and returning a bool

        Returns:
            A shape collection of the same type as the original
        """
        predicate = _single_argument(args, kwargs, 'predicate')
        if not callable(predicate) and takes_frame_calls(self):
            return frame_call(self, 'filter', args, kwargs)
        warnings.warn(
            'filter(function) is deprecated; use filter_by_predicate(function)',
            DeprecationWarning,
            stacklevel=2,
        )
        return self.filter_by_predicate(*args, **kwargs)

    def filter_by_predicate(
        self: _COL_TYPE, predicate: Callable[[BaseShape], bool]
    ) -> _COL_TYPE:
        """
        Filter the collection to the shapes for which predicate returns True.
        Creates every shape.

        Args:
            predicate:
                A function accepting a shape and returning a bool

        Returns:
            A shape collection of the same type as the original
        """
        return self._subset([bool(predicate(x)) for x in self])

    def filter_by_dt(self: _COL_TYPE, dt: Union[datetime, TimeInterval]) -> _COL_TYPE:
        """
        Subsets the tracks pings according to the date object provided.

        Args:
            dt:
                A date object from geostructures.time

        Returns:
            Track
        """
        # Has to be checked before date - datetimes are dates, but dates are not datetimes
        if isinstance(dt, datetime):
            # Treat a bare datetime as a zero-length interval, consistent
            # with how shapes are time-bounded
            dt = default_to_zulu(dt)
            dt = TimeInterval(dt, dt)

        if isinstance(dt, TimeInterval):
            return self._subset(self._columns.time_intersects(dt))

        raise ValueError(f"Unexpected dt object: {dt}")

    def filter_by_intersection(self: _COL_TYPE, shape: BaseShape) -> _COL_TYPE:
        """
        Filter the shape collection using an intersecting geoshape, which is optionally
        time-bounded.

        Args:
            shape:
                A geoshape

        Returns:
            A shape collection of the same type as the original
        """
        return self._subset(self._spatial_mask(
            shape,
            _intersects_time_rule,
            lambda x: x.intersects(shape),
            points_resolvable=True,
        ))

    def filter_contained_by(self: _COL_TYPE, shape: BaseShape) -> _COL_TYPE:
        """
        Filter the shape collection using a containing geoshape, which is optionally
        time-bounded.

        Args:
            shape:
                A geoshape

        Returns:
            A shape collection of the same type as the original
        """
        return self._subset(self._spatial_mask(
            shape,
            ShapeColumns.time_within,
            shape.contains,
            points_resolvable=True,
        ))

    def filter_contains(self: _COL_TYPE, shape: BaseShape) -> _COL_TYPE:
        """
        Filter the shape collection using a geoshape each shape must contain,
        which is optionally time-bounded.

        Args:
            shape:
                A geoshape

        Returns:
            A shape collection of the same type as the original
        """
        return self._subset(self._spatial_mask(
            shape,
            ShapeColumns.time_contains,
            lambda x: x.contains(shape),
            points_resolvable=False,
        ))

    def filter_by_property(  # pylint: disable=redefined-builtin
        self: _COL_TYPE, property: str, func: Callable[[Any], bool]
    ) -> _COL_TYPE:
        """
        Filter based on property and the given function.
        Args:
            property: The property to filter by.
            func: The function to apply to the property value. e.g.
            lambda x: x == 'red'
        Returns:
            A shape collection of the same type as the original
        """
        filtered_shapes = []
        for shape in self.geoshapes:
            if property not in shape.properties:
                raise KeyError(f"Property '{property}' not found in shape properties")
            if func(shape.properties[property]):
                filtered_shapes.append(shape)
        return type(self)(filtered_shapes)

    @classmethod
    def from_fastkml_folder(cls, folder):
        """
        Construct a FeatureCollection from a FastKML Folder. Placemarks in
        the folder will be parsed into their corresponding geostructures.
        """
        from geostructures.parsers import _parse_fastkml

        return cls(_parse_fastkml(folder))

    @classmethod
    def from_geojson(  # pylint: disable=too-many-arguments
        cls,
        gjson: Dict[str, Any],
        time_start_property: str = 'datetime_start',
        time_end_property: str = 'datetime_end',
        time_format: Optional[str] = None,
        as_frame: str = 'light',
        crs: Optional[str] = None,
    ):
        """
        Creates a Track or FeatureCollection from a GeoJSON FeatureCollection.

        A file whose every feature is a Point is read into the collection's
        point, time and data stores without building any shape; each point
        is built when it is first asked for. Any other file is read shape by
        shape, and a shape's own warnings (a ring closed, a ring flipped)
        appear as it is built. Either way the read raises for a geometry type
        it does not support, missing coordinates, a longitude or latitude
        that is not a number, NaN or infinite, a time that does not parse and
        an end before its start. The dict given is not changed.

        Args:
            gjson:
                A geojson object (dictionary)

            time_start_property:
                The name of the property describing the start time (if available)

            time_end_property:
                The name of the property describing the end time (if available)

            time_format: (Optional)
                The format of the timestamps in the above time fields.

            as_frame: (Optional)
                Which holds the data: 'light' (the default; geostructures'
                own light table), 'polars' or 'pandas' (see as_frame). A frame
                holds points only, so 'polars' and 'pandas' raise ValueError
                for a file holding any other shape.

            crs: (Optional)
                The CRS of the file's coordinates, e.g. 'EPSG:3857'; they are
                projected to WGS84 as they are read. A CRS named in the file's
                own (legacy) 'crs' member wins. Defaults to None, meaning WGS84.

        Returns:
            Track or FeatureCollection
        """
        return read_geojson(
            cls, gjson, time_start_property, time_end_property, time_format, as_frame, crs
        )

    @classmethod
    def from_geopandas(
        cls,
        df,
        time_start_field: str = 'datetime_start',
        time_end_field: str = 'datetime_end',
        crs: Optional[str] = None,
    ):
        """
        Creates a Track or FeatureCollection from a geopandas dataframe.
        Associates start and end times to the shape, if present, and
        stores the remaining columns as shape properties.

        Shapes are created from the dataframe's geometries as they're accessed;
        see CollectionBase. A dataframe whose every geometry is a point is
        held as from_pandas holds a frame: the attribute columns (other than
        the times) as a pandas DataFrame, the points' coordinates and the
        times as arrays, so the collection takes pandas' own methods (see
        __getattr__). The attribute columns share the dataframe's memory
        where pandas copies on write, and are copied where it does not
        (pandas 2 by default), so a later change to either leaves the other
        as it was. Any other dataframe keeps one dict of properties per row.

        Args:
            df:
                A GeoPandas dataframe
            time_start_field:
                The field name for the start time
            time_end_field:
                The field name for the end time. If a start time is present
                but an end time is not, this value will default to the
                start time.
            crs: (Optional)
                The CRS of the dataframe's geometries, used only when the
                dataframe has no CRS of its own (a dataframe's own CRS takes
                precedence), e.g. 'EPSG:3857'. The geometries are projected
                to WGS84 as they are read. Defaults to None, meaning WGS84.

        Returns:
            An object of this class's type
        """
        wgs84 = is_wgs84(crs)
        import_optional('geopandas')
        import geopandas as gpd
        import_optional('pandas')
        import pandas as pd

        if df.crs is not None and not df.crs.equals('EPSG:4326'):
            # Returns a new frame; the caller's frame is left as it was
            df = df.to_crs('EPSG:4326')

        df = cast(gpd.GeoDataFrame, df)
        geometries = as_geometry_array(df.geometry.values)
        if df.crs is None and not wgs84:
            geometries = project_geometries(geometries, crs, WGS84)
        points = points_from_geopandas(df, geometries, time_start_field, time_end_field)
        if points is not None:
            return cls._from_lazy(points)

        attributes = pd.DataFrame(df.drop(columns=df.geometry.name))
        n = len(df)

        def _endpoints(field: str):
            """Microseconds, presence, and timezone of each row's value for a time field"""
            micros, present = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
            tzs = np.full(n, None, dtype=object)
            if field not in attributes.columns:
                return micros, present, tzs

            column = attributes[field]
            if pd.api.types.is_datetime64_any_dtype(column):
                tz = column.dt.tz
                if tz is None:
                    warn_once(
                        'Datetime does not contain timezone information; Zulu/UTC time '
                        'assumed. (this warning will not repeat)'
                    )
                else:
                    column = column.dt.tz_convert(None)
                present = column.notna().to_numpy()
                values = column.to_numpy().astype('datetime64[us]').view(np.int64)
                micros[present] = values[present]
                tzs[:] = tz or timezone.utc
                return micros, present, tzs

            # Anything other than a datetime (missing values, strings) is treated as absent
            for i, value in enumerate(column.tolist()):
                if isinstance(value, datetime) and not pd.isnull(value):
                    micros[i], tzs[i] = _endpoint(default_to_zulu(value))
                    present[i] = True
            return micros, present, tzs

        times = _TimeColumns.from_endpoints(
            *_endpoints(time_start_field), *_endpoints(time_end_field)
        )
        properties = attributes.drop(
            columns=[x for x in (time_start_field, time_end_field) if x in attributes.columns]
        ).to_dict('records')
        if not properties:
            # to_dict returns no records at all for a frame without columns
            properties = [{} for _ in range(n)]
        return cls._from_lazy(LazyShapes(geometries, times, properties))

    @classmethod
    def from_pandas(
        cls,
        df,
        time_start_field: str = 'datetime_start',
        time_end_field: str = 'datetime_end',
        lon_field: str = 'longitude',
        lat_field: str = 'latitude',
        crs: Optional[str] = None,
    ):
        """
        Creates a Track or FeatureCollection from a pandas DataFrame. Each row
        is a GeoPoint at its longitude and latitude, with start and end times
        read from their columns and every other column stored as a property
        (the frame's index is not read). A 'geometry' column holding shapes
        gives those shapes, as they are; any other 'geometry' column is a
        property beside a geometry_type column, and dropped otherwise. The
        points are created as they're accessed (see CollectionBase); neither
        geopandas nor Shapely is needed to read them. A collection of points
        read this way takes pandas' own methods (see __getattr__).

        It reads back what to_pandas (or to_polars, converted) writes. A geometry_type column (as
        geostructures writes it: Enum, Categorical or text, every row
        'GeoPoint' in this version) is not a property, and z and m columns
        after it are the points' Z and M (before it they are data); a text geometry_type column of the
        frame's own raises ValueError, so rename or drop it to keep it as
        data. A 'geometry' column of WKT points, where the frame has no
        longitude and latitude columns, gives the points. A gs_<name> column
        beside a column <name> (a column geostructures wrote under another
        name because a data column had its own) is read as geostructures'
        <name>.

        The longitude, latitude and time columns are held without a copy
        where their type allows (float64 coordinates, microsecond datetimes
        with no missing values), and the other columns share the frame's
        memory. Under pandas 2 without copy-on-write (its default), a later
        in-place write to the frame given (df.loc[...] = ...) is therefore
        also seen in the collection's properties, as it is in any pandas view
        of that frame; copy the frame first to avoid that. Under pandas 3, or
        with copy-on-write on, the two stay independent.

        Args:
            df:
                A pandas.DataFrame, with unique column names
            time_start_field:
                The field name for the start time
            time_end_field:
                The field name for the end time. If a start time is present
                but an end time is not, this value will default to the
                start time.
            lon_field:
                The field name for each point's longitude
            lat_field:
                The field name for each point's latitude
            crs: (Optional)
                The CRS of the longitude and latitude columns, which then
                hold each point's x and y in that CRS (for a projected CRS,
                easting and northing), e.g. 'EPSG:3857'. They are projected
                to WGS84 as they are read. Shapes in a 'geometry' column are
                already WGS84 and are not projected. Defaults to None,
                meaning WGS84.

        Returns:
            An object of this class's type
        """
        shapes = shapes_from_pandas(
            df, time_start_field, time_end_field, lon_field, lat_field, crs
        )
        if isinstance(shapes, LazyShapes):
            return cls._from_lazy(shapes)
        return cls(shapes)

    @classmethod
    def from_polars(
        cls,
        df,
        time_start_field: str = 'datetime_start',
        time_end_field: str = 'datetime_end',
        lon_field: str = 'longitude',
        lat_field: str = 'latitude',
        crs: Optional[str] = None,
    ):
        """
        Creates a Track or FeatureCollection from a Polars frame. A 'geometry'
        column holding shapes (a pl.Object column of geostructures shapes)
        gives those shapes, as they are; any other 'geometry' column is a
        property beside a geometry_type column, and dropped otherwise.
        Otherwise each row is a GeoPoint at its longitude and latitude, with
        start and end times read from their columns and every other column
        stored as a property; the points are created as they're accessed
        (see CollectionBase), and Shapely is not needed until they are
        exported to it. A collection of points read this way takes Polars'
        own methods (see __getattr__).

        It reads back what to_polars (either geometry_as) writes. A geometry_type column (as
        geostructures writes it: Enum, Categorical or text, every row
        'GeoPoint' in this version) is not a property, and z and m columns
        after it are the points' Z and M (before it they are data); a text geometry_type column of the
        frame's own raises ValueError, so rename or drop it to keep it as
        data. A 'geometry' column of WKT points, where the frame has no
        longitude and latitude columns, gives the points. A gs_<name> column
        beside a column <name> (a column geostructures wrote under another
        name because a data column had its own) is read as geostructures'
        <name>.

        Args:
            df:
                A polars.DataFrame or polars.LazyFrame
            time_start_field:
                The field name for the start time
            time_end_field:
                The field name for the end time. If a start time is present
                but an end time is not, this value will default to the
                start time.
            lon_field:
                The field name for each point's longitude
            lat_field:
                The field name for each point's latitude
            crs: (Optional)
                The CRS of the longitude and latitude columns, which then
                hold each point's x and y in that CRS (for a projected CRS,
                easting and northing), e.g. 'EPSG:3857'. They are projected
                to WGS84 as they are read. Shapes in a 'geometry' column are
                already WGS84 and are not projected. Defaults to None,
                meaning WGS84.

        Returns:
            An object of this class's type
        """
        shapes = shapes_from_polars(
            df, time_start_field, time_end_field, lon_field, lat_field, crs
        )
        if isinstance(shapes, LazyShapes):
            return cls._from_lazy(shapes)
        return cls(shapes)

    @classmethod
    def from_ragged_array(cls, geometry_type, coords, offsets=None, crs: Optional[str] = None):
        """
        Creates a collection from geometries in the GeoArrow-compatible
        ("ragged array") layout used by shapely.from_ragged_array: a single
        geometry type, an array of coordinates, and offset arrays delimiting
        the parts of each geometry. Points are held as coordinate arrays, as
        from_shapely holds them.

        Args:
            geometry_type:
                A shapely.GeometryType

            coords:
                A (N, 2) or (N, 3) array of coordinates

            offsets: (Optional)
                The offset arrays; see shapely.from_ragged_array

            crs: (Optional)
                The CRS of the coordinates, e.g. 'EPSG:3857'. They are
                projected to WGS84 as they are read. Defaults to None,
                meaning WGS84.

        Returns:
            An object of this class's type
        """
        import_optional('shapely')
        import shapely

        return cls.from_shapely(shapely.from_ragged_array(geometry_type, coords, offsets), crs=crs)

    @classmethod
    def from_shapefile(
        cls,
        zip_fpath: Union[str, Path],
        time_start_field: str = 'datetime_s',
        time_end_field: str = 'datetime_e',
        read_layers: Optional[List[str]] = None
    ):
        import_optional('shapefile')
        import shapefile

        def _get_dt(rec):
            """Grabs datetime data and returns appropriate struct"""
            # Convert empty strings to None
            dt_start = rec.get(time_start_field) or None
            dt_end = rec.get(time_end_field) or None
            if dt_start is None and dt_end is None:
                return None

            if dt_start:
                dt_start = datetime.fromisoformat(dt_start)

            if dt_end:
                dt_end = datetime.fromisoformat(dt_end)

            if not (dt_start and dt_end) or dt_start == dt_end:
                return dt_start or dt_end

            return TimeInterval(dt_start, dt_end)

        conv_map = {
            'Point': GeoPoint,
            'LineString': GeoLineString,
            'Polygon': GeoPolygon,
            'MultiPoint': MultiGeoPoint,
            'MultiLineString': MultiGeoLineString,
            'MultiPolygon': MultiGeoPolygon,
        }

        shapes = []
        with ZipFile(zip_fpath, 'r') as z:
            files_in_zip = z.namelist()

        for file_name in files_in_zip:
            if read_layers and file_name.split('.')[0] not in read_layers:
                continue

            if not file_name.endswith('.shp'):
                continue

            reader = shapefile.Reader(Path(zip_fpath) / file_name)
            if not reader.shapes():  # pragma: no cover
                # Layer is empty
                continue

            for shape, record in zip(reader.shapes(), reader.records()):
                arc_type = shape.__geo_interface__.get('type')
                if arc_type not in conv_map:  # pragma: no cover
                    raise ValueError(
                        f'Shapefile contains unsupported shape type: {reader.shapeTypeName}'
                    )

                geostructs_type = conv_map[arc_type]

                props = record.as_dict()
                dt = _get_dt(props)
                props = {
                    k: v for k, v in props.items() if k not in (time_start_field, time_end_field)
                }

                shapes.append(
                    geostructs_type.from_pyshp(shape, dt=dt, properties=props)  # type: ignore
                )

        return cls(shapes)

    @classmethod
    def from_shapely(cls, geometry_collection, crs: Optional[str] = None):
        """
        Creates a collection from shapely geometries. Shapes are created from
        the geometries as they're accessed; see CollectionBase. Where every
        geometry is a point (all with Z, or all without), only their
        coordinates are kept, as arrays, and the collection holds no data, so
        as_frame('polars') or as_frame('pandas') moves it into a frame.

        Args:
            geometry_collection:
                A shapely GeometryCollection, or any sequence (e.g. a numpy
                array or GeoSeries) of shapely geometries
            crs: (Optional)
                The CRS of the geometries' coordinates, e.g. 'EPSG:3857'.
                They are projected to WGS84 as they are read. Defaults to
                None, meaning WGS84.

        Returns:
            An object of this class's type
        """
        wgs84 = is_wgs84(crs)
        geometries = as_geometry_array(geometry_collection)
        if not wgs84:
            geometries = project_geometries(geometries, crs, WGS84)
        return cls._from_lazy(points_from_shapely(geometries) or LazyShapes(geometries))

    @cached_property
    def geospan(self) -> float:
        """
        A summary statistic equal to the width of self.bounds in degrees
        plus the height of self.bounds in degrees. Can be used as a quick
        way to sort larger (in extent) FeatureCollections from smaller ones.
        """
        bounds = self.bounds
        return bounds[2] - bounds[0] + bounds[3] - bounds[1]

    def intersects(self, shape: BaseShape):
        """
        Boolean determination of whether any pings from the track exist inside the provided
        geostructure.

        Args:
            shape:
                A geostructure from geostructure.geostructures

        Returns:
            bool
        """
        # Time only constrains shapes that carry time information; un-timed
        # shapes are tested spatially, matching single-shape semantics
        return bool(self._spatial_mask(
            shape,
            _intersects_time_rule,
            lambda x: x.intersects(shape),
            points_resolvable=True,
            any_only=True,
        ).any())

    def to_fastkml_folder(self, folder_name: str):
        import_optional('fastkml')
        from fastkml import Folder

        return Folder(
            name=folder_name,
            features=[x.to_fastkml_placemark() for x in self.geoshapes]
        )

    def to_geojson(self, properties: Optional[Dict] = None, **kwargs):
        shapes = self._shapes
        if isinstance(shapes, LazyPoints):
            # Points held in the stores write from them, building no shape
            return points_to_geojson(shapes, properties, kwargs)
        return {
            'type': 'FeatureCollection',
            'features': [
                x.to_geojson(
                    properties=properties,
                    # Default the id to idx unless specified in kwargs
                    **{'id': idx, **kwargs}
                ) for idx, x in enumerate(self.geoshapes)
            ]
        }

    def to_geopandas(
        self, include_properties: Optional[List[str]] = None, crs: Optional[str] = None
    ):
        """
        Convert the collection to a geopandas GeoDataFrame, with shape
        properties included as columns, in this order: the data columns, the
        start and end times (datetime_start and datetime_end, when any shape
        has one), then the geometry. A collection of points held in a frame
        or a light table gives its data column by column, with the types and
        values the shapes' properties give.

        Args:
            include_properties: (Optional)
                The property keys to include as columns. Defaults to all
                properties present on any shape.
            crs: (Optional)
                The CRS to project the geometries to, which becomes the
                dataframe's CRS, e.g. 'EPSG:3857'. Defaults to None, meaning
                WGS84 (EPSG:4326).

        Returns:
            geopandas.GeoDataFrame
        """
        wgs84 = is_wgs84(crs)
        import_optional('pandas')
        import pandas as pd
        import_optional('geopandas')
        import geopandas as gpd
        import_optional('shapely')
        import shapely

        data = data_to_geopandas(self, include_properties)
        if data is None:
            all_properties = self._row_properties()
            keys = include_properties or _property_keys(all_properties)
            data = pd.DataFrame(
                [
                    {
                       key: props.get(key) for key in keys
                    } for props in all_properties
                ]
            )

        geometries = self.to_shapely()
        # Shapely geometries can't carry M values; keep them by going via WKT
        for i in self._rows_with_m():
            geometries[i] = shapely.from_wkt(self._shapes[i].to_wkt())
        if not wgs84:
            geometries = project_geometries(geometries, WGS84, crs)

        return gpd.GeoDataFrame(
            data=data,
            geometry=gpd.GeoSeries(geometries),
            crs='EPSG:4326' if wgs84 else crs,
        )

    def to_pandas(
        self,
        include_properties: Optional[List[str]] = None,
        return_geometry: bool = True,
        geometry_as: str = 'wkt',
        crs: Optional[str] = None,
    ):
        """
        Convert the collection to a pandas DataFrame, one row per shape, with
        columns in this order: the data columns; the start and end times, when
        any shape has one; a 'geometry' column of each shape's to_wkt() text.
        Needs only pandas (geostructures[pandas]).

        Columns are named as to_polars names them. A collection read from a
        pandas frame gives that frame's own data columns back, sharing their
        memory (copied under pandas 2 without copy-on-write, where a change
        to the output would otherwise change the frame), with its index.

        Args:
            include_properties: (Optional)
                The data columns to include, in order. Defaults to all of
                them. A name the collection has no column for is written as
                missing values.

            return_geometry: (Default True)
                Whether to write the geometry column

            geometry_as: (Default 'wkt')
                'wkt', the only form pandas gets: geostructures' own form
                writes each shape's coordinates as columns, which pandas
                cannot hold for lines and polygons.

            crs: (Optional)
                The CRS to project the WKT to, e.g. 'EPSG:3857'. Defaults to
                None, meaning WGS84.

        Returns:
            pandas.DataFrame
        """
        return table_to_pandas(self, include_properties, return_geometry, geometry_as, crs)

    def to_polars(
        self,
        include_properties: Optional[List[str]] = None,
        lazy: bool = False,
        return_geometry: bool = True,
        geometry_as: str = 'geostructures',
        crs: Optional[str] = None,
    ):
        """
        Convert the collection to a Polars frame, one row per shape, with
        columns in this order: the data columns; the start and end times, when
        any shape has one; the geometry.

        The time columns take the names the source gave them (one column,
        written once, where one source column held both), or datetime_start
        and datetime_end. A collection read from a Polars frame gives that
        frame's own data columns back, not rebuilt, so that
        from_polars(df).to_polars().select(df.columns) equals df.

        Args:
            include_properties: (Optional)
                The data columns to include, in order. Defaults to all of
                them. A name the collection has no column for is written as
                missing values.

            lazy: (Default False)
                Return a polars.LazyFrame instead of a polars.DataFrame. For
                a collection holding a LazyFrame nothing is run. Where the
                plan is not the source's own, the stored points are added
                inside it after a check that its rows are the collection's,
                in order: a plan that gives its rows back in another order
                on a later run raises ValueError when collected.

            return_geometry: (Default True)
                Whether to write the geometry columns

            geometry_as: (Default 'geostructures')
                'geostructures' for geostructures' own columns: geometry_type
                (a pl.Enum naming each shape's class), then the coordinates,
                longitude and latitude under the source's names (z and m
                where the points have them). Points only in this version: a
                collection holding other shapes raises ValueError. 'wkt' for
                one 'geometry' column of each shape's to_wkt() text.

            crs: (Optional)
                The CRS to project the coordinates (or the WKT) to, e.g.
                'EPSG:3857'. Defaults to None, meaning WGS84.

        A column geostructures writes whose name a data column already has is
        written as gs_<name>, with a ColumnRenamedWarning. from_polars reads
        either geometry form back.

        Returns:
            polars.DataFrame, or polars.LazyFrame if lazy is True
        """
        return table_to_polars(self, include_properties, lazy, return_geometry, geometry_as, crs)

    def to_ragged_array(self, include_z: Optional[bool] = None, crs: Optional[str] = None):
        """
        Converts the collection to the GeoArrow-compatible ("ragged array")
        layout produced by shapely.to_ragged_array. Every shape must convert
        to the same shapely geometry type.

        Args:
            include_z: (Optional)
                Whether to include Z values; see shapely.to_ragged_array

            crs: (Optional)
                The CRS to project the coordinates to, e.g. 'EPSG:3857'.
                Defaults to None, meaning WGS84.

        Returns:
            A tuple of (shapely.GeometryType, coordinates, offsets)
        """
        import_optional('shapely')
        import shapely

        return shapely.to_ragged_array(self.to_shapely(crs=crs), include_z=include_z)

    def to_shapefile(
        self,
        zip_file: ZipFile,
        include_properties: Optional[List[str]] = None,
    ) -> None:
        """
        Write the collection to a zip-archived ESRI shapefile set.

        Each geometry family (points, multipoints, lines, polygons) is **further
        split** by its dimensionality (XY / XYM / XYZ) so that every writer
        receives only *one* shape type – required by pyshp.
        """
        import_optional('shapefile')
        import shapefile

        # 1. Split the collection into geometry families
        def _iter_coords(geom) -> Iterable["Coordinate"]:
            """Yield every Coordinate contained in *geom* (recursively)."""
            if isinstance(geom, GeoPoint):
                yield geom.centroid

            elif isinstance(geom, MultiGeoPoint):
                for pt in geom.geoshapes:
                    yield pt.centroid

            elif isinstance(geom, GeoLineString):
                yield from geom.vertices

            elif isinstance(geom, MultiGeoLineString):
                for line in geom.geoshapes:
                    yield from line.vertices


            elif isinstance(geom, PolygonLikeMixin):
                for ring in geom.linear_rings():
                    yield from ring

            # Unrecognized shape types yield nothing

        def _dimensionality(geom) -> str:
            """Return 'XYZ' (has Z), 'XYM' (has M, no Z) or 'XY'."""
            has_z = has_m = False
            for c in _iter_coords(geom):
                has_z |= getattr(c, "z", None) is not None
                has_m |= getattr(c, "m", None) is not None
                if has_z:  # once True the result cannot change
                    break
            if has_z:
                return "XYZ"
            if has_m:
                return "XYM"
            return "XY"

        def _convert_dt(val: Any) -> Any:
            """Convert date / datetime to ISO strings so dBASE does not choke."""
            return val.isoformat() if isinstance(val, (date, datetime)) else val

        class Families(TypedDict):
            points: list[GeoPoint]
            multipoints: list[MultiGeoPoint]
            lines: list[LineLikeMixin]
            shapes: list[PolygonLikeMixin]

        families: Families = {
            "points": [],
            "multipoints": [],
            "lines": [],
            "shapes": [],
        }
        for g in self.geoshapes:
            if isinstance(g, GeoPoint):
                families["points"].append(g)
            elif isinstance(g, MultiGeoPoint):
                families["multipoints"].append(g)
            elif isinstance(g, LineLikeMixin):
                families["lines"].append(g)
            elif isinstance(g, PolygonLikeMixin):
                families["shapes"].append(g)
            else:
                raise ValueError(f"Unrecognised geometry type: {type(g)}")

        # 2. Work in a temp directory so we can zip afterwards
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)

            for fam_name, geoms in families.items():
                # 2a. Further split by dimensionality
                dims = defaultdict(list)  # key: 'XY' / 'XYM' / 'XYZ'
                for g in cast(Sequence, geoms):
                    dims[_dimensionality(g)].append(g)

                for dim_key, sublist in dims.items():
                    # 2b. Create writer for this (family, dimensionality)
                    base = tmpdir_path / f"{fam_name}_{dim_key.lower()}"
                    with shapefile.Writer(base) as w:
                        # Collect properties & declare dBASE fields
                        dtype_pairs = {
                            (k, type(v))
                            for geom in sublist
                            for k, v in geom.properties.items()
                            if include_properties is None or k in include_properties
                        }
                        dtype_map = dict(dtype_pairs)

                        for field, dtype in dtype_map.items():
                            if issubclass(dtype, bool):
                                w.field(field, "L")
                            elif issubclass(dtype, (int, float)) and not issubclass(dtype, datetime):
                                w.field(field, "N")
                            else:
                                w.field(field, "C")
                        w.field("ID", "N")

                        # Warn about inconsistent property types
                        if dtype_pairs:
                            mc = Counter(k for k, _ in dtype_pairs).most_common(1)[0]
                            if mc[1] > 1:
                                LOGGER.warning(
                                    "Conflicting data types found in properties; "
                                    "your shapefile may not be written correctly."
                                )

                        # Write features
                        for idx, geom in enumerate(sublist):
                            props = geom.properties
                            w.record(*[_convert_dt(props.get(k)) for k in dtype_map], idx)
                            geom.to_pyshp(w)

                    # 2c. Add the four components to the zip
                    for ext in (".shp", ".shx", ".dbf"):
                        comp_path = f"{base}{ext}"
                        zip_file.write(comp_path, f"{base.name}{ext}")

                    prj = tmpdir_path / f"{base.name}.prj"
                    prj.write_text(
                        'GEOGCS["WGS 84",'
                        'DATUM["WGS_1984",'
                        'SPHEROID["WGS 84",6378137,298.257223563]],'
                        'PRIMEM["Greenwich",0],'
                        'UNIT["degree",0.0174532925199433]]'
                    )
                    zip_file.write(prj, prj.name)

    def to_shapely(self, crs: Optional[str] = None) -> np.ndarray:
        """
        Converts the collection to an array of shapely geometries, each the
        equivalent of the shape's to_shapely(), building each geometry type in
        a single vectorized call.

        Args:
            crs: (Optional)
                The CRS to project the geometries to, e.g. 'EPSG:3857'.
                Defaults to None, meaning WGS84.

        Returns:
            A numpy object array of shapely geometries
        """
        if is_wgs84(crs):
            return shapes_to_shapely(self._shapes)
        return project_geometries(shapes_to_shapely(self._shapes), WGS84, crs)


class FeatureCollection(CollectionBase):

    """
    A collection of GeoShapes, in no particular order
    """

    def __add__(self, other):
        if isinstance(other, BaseShape):
            other = [other]
        elif not isinstance(other, FeatureCollection):
            raise ValueError(
                'You can only combine a FeatureCollection with another FeatureCollection '
                'or a shape'
            )

        new = frame_added(self, other)
        if new is not None:
            return new
        shapes = [*self.geoshapes, *other]
        return self._from_shapes(shapes, self._concat_columns(shapes, other))

    def __setitem__(self, index: Union[int, slice], value):
        """
        Replace shapes. On a collection holding a frame (see __getattr__), any
        other key is the frame's own item assignment: fc['knots'] = ... on pandas
        """
        if not isinstance(index, (int, np.integer, slice)) and takes_frame_calls(self):
            frame_assign(self, index, value)
            return
        if isinstance(index, slice):
            value = list(value)
            _check_shapes(value)
        else:
            _check_shapes([value])
        if frame_set(self, index, value):
            return
        self._modify()[index] = value

    def append(self, shape: BaseShape):
        """Add a shape to the end of the collection"""
        _check_shapes([shape])
        if frame_extend(self, [shape]):
            return
        self._modify().append(shape)

    def extend(self, shapes: Iterable[BaseShape]):
        """
        Add shapes to the end of the collection. On a collection holding a
        frame (see __getattr__), a frame is the frame's own extend.
        """
        if is_tool_frame(self, shapes):
            return frame_call(self, 'extend', (shapes,), {})
        if isinstance(shapes, CollectionBase) and frame_extend(self, shapes):
            return None
        shapes = list(shapes)
        _check_shapes(shapes)
        if frame_extend(self, shapes):
            return None
        self._modify().extend(shapes)
        return None

    def insert(self, index: int, shape: BaseShape, *args: Any, **kwargs: Any):
        """
        Insert a shape before index. On a collection holding a frame (see
        __getattr__), anything other than a shape is the frame's own insert:
        fc.insert(0, 'knots', values) on pandas
        """
        if not isinstance(shape, BaseShape) and takes_frame_calls(self):
            return frame_call(self, 'insert', (index, shape, *args), kwargs)
        _check_shapes([shape])
        if frame_insert(self, index, shape):
            return None
        self._modify().insert(index, shape)
        return None

    def __eq__(self, other):
        """Test equality"""
        if not isinstance(other, FeatureCollection):
            return False

        if not self.geoshapes == other.geoshapes:
            return False

        return True

    def __getitem__(self, item):
        """
        Indexing returns a shape; slicing returns a FeatureCollection. On a
        collection holding a frame (see __getattr__), a column name gives the
        column, a boolean mask the rows where it is True, and any other key
        goes to the frame's own [].
        """
        if isinstance(item, slice):
            return self._subset(np.arange(len(self))[item])
        if not isinstance(item, (int, np.integer)) and takes_frame_calls(self):
            return frame_item(self, item)
        return self._shapes[item]

    def __repr__(self):
        """REPL representation"""
        if not self:
            return '<Empty FeatureCollection>'

        return f'<FeatureCollection with {len(self)} shapes>'

    def copy(self):
        """Returns a shallow copy of self"""
        return self._subset(np.arange(len(self)))


def _start_micros(shape: BaseShape) -> int:
    return shape.dt._start  # type: ignore[union-attr]  # pylint: disable=protected-access


def _insertion_point(shapes: List[BaseShape], shape: BaseShape) -> int:
    """Index after every shape starting at or before shape (bisect_right by start time)"""
    key = _start_micros(shape)
    lo, hi = 0, len(shapes)
    while lo < hi:
        mid = (lo + hi) // 2
        if key < _start_micros(shapes[mid]):
            hi = mid
        else:
            lo = mid + 1
    return lo


class Track(CollectionBase):

    """
    A sequence of chronologically-ordered (by start time) GeoShapes
    """

    @validate_call(config={'arbitrary_types_allowed': True})
    def __init__(self, geoshapes: List[BaseShape], as_frame: str = 'light'):
        self._check_timed(geoshapes)
        super().__init__(sorted(geoshapes, key=_start_micros), as_frame)

    @staticmethod
    def _check_timed(shapes: Sequence[Any]) -> None:
        if not all(x.dt for x in shapes):
            raise ValueError('All track geoshapes must have an associated time value.')

    @classmethod
    def _from_lazy(cls, shapes: LazyShapes) -> 'Track':
        # Validate and order by start time from the arrays, as __init__ does
        # from the shapes
        columns = ShapeColumns(shapes)
        if not columns.has_dt.all():
            raise ValueError('All track geoshapes must have an associated time value.')

        starts = columns.starts
        if len(starts) < 2 or bool((starts[1:] >= starts[:-1]).all()):
            # Already in order, so the stable sort below would change nothing
            return cls._from_shapes(shapes, columns)

        order = columns.start_order()
        ordered = shapes.take(order)
        return cls._from_shapes(ordered, columns.take(order, ordered))

    def __add__(self, other):
        if isinstance(other, BaseShape):
            self._check_timed([other])
            other = [other]
        elif not isinstance(other, Track):
            raise ValueError('You can only combine a Track with another Track or a shape')

        new = frame_added(self, other)
        if new is not None:
            return new
        shapes = [*self.geoshapes, *other]
        columns = self._concat_columns(shapes, other) or ShapeColumns(shapes)
        # Stable, so shapes starting at the same time keep self's first
        order = columns.start_order()
        ordered = [shapes[i] for i in order.tolist()]
        return self._from_shapes(ordered, columns.take(order, ordered))

    def __setitem__(self, index: Union[int, slice], value):
        """
        Replace shapes; the track is then re-ordered by start time. On a track
        holding a frame (see CollectionBase.__getattr__), any other key is the
        frame's own item assignment
        """
        if not isinstance(index, (int, np.integer, slice)) and takes_frame_calls(self):
            frame_assign(self, index, value)
            return
        value = list(value) if isinstance(index, slice) else [value]
        _check_shapes(value)
        self._check_timed(value)
        if frame_set(self, index, value if isinstance(index, slice) else value[0]):
            return
        shapes = self._modify()
        if isinstance(index, slice):
            shapes[index] = value
            shapes.sort(key=_start_micros)
        else:
            del shapes[index]
            shapes.insert(_insertion_point(shapes, value[0]), value[0])

    def append(self, shape: BaseShape):
        """Add a shape, placed after any shapes starting at or before it"""
        _check_shapes([shape])
        self._check_timed([shape])
        if frame_extend(self, [shape]):
            return
        shapes = self._modify()
        shapes.insert(_insertion_point(shapes, shape), shape)

    def extend(self, shapes: Iterable[BaseShape]):
        """
        Add shapes, keeping the track ordered by start time. On a track
        holding a frame (see __getattr__), a frame is the frame's own extend.
        """
        if is_tool_frame(self, shapes):
            return frame_call(self, 'extend', (shapes,), {})
        shapes = list(shapes)
        _check_shapes(shapes)
        self._check_timed(shapes)
        if frame_extend(self, shapes):
            return None
        current = self._modify()
        current.extend(shapes)
        # Stable, as Track(old + new) would order them
        current.sort(key=_start_micros)
        return None

    def __eq__(self, other):
        """Test equality"""
        if not isinstance(other, Track):
            return False

        if not self.geoshapes == other.geoshapes:
            return False

        return True

    def __getitem__(self, val: Union[int, datetime, slice]):
        """
        Permits track indexing by position, and slicing by datetime.

        Args:
            val:
                An integer index, a slice of datetimes (or integers), or
                a datetime

        Examples:
            ```python
            # Returns all points from 1 JAN 2020 00:00 (inclusive) through
            # 2 JAN 2020 00:00 (not inclusive)
            track[datetime(2020, 1, 1):datetime(2020, 1, 2)]

            # Returns all points whose time bounds contain the instant
            track[datetime(2020, 1, 1, 12)]

            # Returns the first ping
            track[0]
            ```

        On a track holding a frame (see CollectionBase.__getattr__), a
        column name gives the column, a boolean mask the rows where it is
        True, and any other key goes to the frame's own [].

        Returns:
            Track, or a single geoshape when indexed by integer
        """
        if isinstance(val, int):
            return self._shapes[val]

        if isinstance(val, datetime):
            instant = TimeInterval(default_to_zulu(val), default_to_zulu(val))
            return self._subset(self._columns.time_intersects(instant))

        if isinstance(val, slice):
            if isinstance(val.start, int) or isinstance(val.stop, int):
                return self._subset(np.arange(len(self))[val])

            if not self:
                return Track([])

            columns = self._columns
            mask = columns.has_dt.copy()
            if val.start:
                mask &= columns.starts_at_or_after(default_to_zulu(val.start))
            if val.stop:
                mask &= columns.ends_before(default_to_zulu(val.stop))
            return self._subset(mask)

        if not isinstance(val, np.integer) and takes_frame_calls(self):
            return frame_item(self, val)

        raise TypeError(f'Tracks cannot be indexed by {type(val)}')

    def __repr__(self):
        """REPL representation"""
        if not self:
            return '<Empty Track>'

        return f'<Track with {len(self)} shapes ' \
               f'from {self._shapes[0].start.isoformat()} - ' \
               f'{self._shapes[-1].end.isoformat()}>'

    @cached_property
    def centroid_distances(self):
        """Provides an array of the distances (in meters) between chronologically-ordered
        pings. The length of the returned array will always be len(self) - 1"""
        if len(self.geoshapes) < 2:
            raise ValueError('Cannot compute distances between fewer than two pings.')

        return np.array([
            distance_meters(x.centroid, y.centroid)
            for x, y in zip(self.geoshapes, self.geoshapes[1:])
        ])

    @property
    def end(self):
        """The timestamp of the final ping"""
        if not self:
            raise ValueError('Cannot compute finish time of an empty track.')

        return self._shapes[-1].end

    @property
    def first(self):
        """The first ping"""
        if not self:
            raise ValueError('Track has no pings.')

        return self._shapes[0]

    @cached_property
    def has_duplicate_timestamps(self):
        """Determine if there are different pings with the same timestamp in the data"""
        _ts = set()
        for point in self.geoshapes:
            if point.dt in _ts:
                return True
            _ts.add(point.dt)
        return False

    @property
    def last(self):
        """The last ping"""
        if not self:
            raise ValueError('Track has no pings.')

        return self._shapes[-1]

    @property
    def speed_diffs(self):
        """
        Provides speed differences (meters per second) between pings in a track

        Returns:
            np.Array
        """
        return self.centroid_distances / [x.total_seconds() for x in self.time_start_diffs]

    @property
    def start(self):
        """The timestamp of the first ping"""
        if not self:
            raise ValueError('Cannot compute start time of an empty track.')

        return self._shapes[0].start

    @cached_property
    def time_start_diffs(self):
        """Provides an array of the time differences between chronologically-ordered
        pings. The length of the returned array will always be len(self) - 1"""
        if len(self.geoshapes) < 2:
            raise ValueError('Cannot compute time diffs between fewer than two shapes.')

        return np.array([
            (y.start - x.start)
            for x, y in zip(self.geoshapes, self.geoshapes[1:])
        ])

    def copy(self):
        """Returns a shallow copy of self"""
        return self._subset(np.arange(len(self)))

    def convolve_duplicate_timestamps(self):
        """Convolves pings with duplicate timestamps and returns a new track"""
        if not self.has_duplicate_timestamps:
            return self.copy()

        # group by timestamp (in future, add a grouping window mechanism)
        _timestamp_grouping = defaultdict(list)
        for point in self.geoshapes:
            _timestamp_grouping[point.dt].append(point)

        # Currently only points are supported, so just average the lon/lats
        new_pings = []
        for _ts, ping_group in _timestamp_grouping.items():
            if len(ping_group) == 1:
                new_pings.append(ping_group[0])
                continue

            _lons, _lats = list(zip(*[x.centroid.to_float()[:2] for x in ping_group]))
            new_pings.append(
                GeoPoint(
                    Coordinate(sum(_lons)/len(_lons), sum(_lats)/len(_lats)),
                    _ts,
                    properties={
                        k: v for shape in ping_group
                        for k, v in shape._properties.items()
                    }
                )
            )

        return Track(new_pings)

    def filter_by_time(self, start_time: time, end_time: time) -> 'Track':
        """Filters the track by time of day"""
        return Track(
            [
                shape for shape in self.geoshapes
                if start_time <= shape.end.time() <= end_time
                or start_time <= shape.start.time() <= end_time
                or shape.start.time() <= start_time <= end_time <= shape.end.time()
            ]
        )

    def filter_impossible_journeys(self, max_speed: float) -> 'Track':
        """
        Filters out impossible journeys in the track based on speed thresholds.

        Args:
            max_speed (float): The maximum allowable speed (meters per second).

        Returns:
            Track: A new Track instance with only valid geoshapes, removing impossible journeys.
        """
        if not self.geoshapes:
            return Track([])

        # Track shapes are guaranteed to have .start
        times = [shape.start for shape in self.geoshapes]
        coords = [pt.centroid for pt in self.geoshapes]
        i = 0
        valid_geoshapes = [self.geoshapes[i]]  # Keep the first point as valid

        for j in range(1, len(self.geoshapes)):
            dx = distance_meters(coords[i], coords[j])
            dt = (times[j] - times[i]).total_seconds()  # Time difference in seconds
            if dt == 0:
                warn_once(
                    'Duplicate timestamps detected; filtering all but the first. '
                    'This warning will not repeat.'
                )
                continue

            speed = 0 if dx == 0 else dx / dt

            if np.isnan(speed):  # Handle NaN speeds
                i = j  # Move starting point to the current point
            elif speed <= max_speed:
                valid_geoshapes.append(self.geoshapes[j])  # Add valid point to the list
                i = j  # Move starting point to current point

        # Create a new Track with only valid geoshapes
        return Track(valid_geoshapes)

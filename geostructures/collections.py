"""
Module for sequences of GeoShapes
"""

__all__ = ['FeatureCollection', 'CollectionBase', 'Track']

from collections import defaultdict
from datetime import datetime, time, timezone
from functools import cached_property
from pathlib import Path
from typing import (
    Callable, cast, Any, List, Dict, Iterable, Optional, Union, Sequence, Tuple, Type,
    TypeVar
)
import warnings
from zipfile import ZipFile

import numpy as np
from pydantic import validate_call

from geostructures import Coordinate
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
    frame_attribute, frame_kind, holds_frame, key_error, refuse_in_place,
)
from geostructures._frame_in_place import (
    frame_added, frame_clear, frame_delete, frame_extend, frame_insert, frame_pop, frame_set,
)
from geostructures._geojson_io import points_to_geojson, read_geojson
from geostructures._geometry import convex_hull
from geostructures._geopandas_io import data_to_geopandas, points_from_geopandas, points_from_shapely
from geostructures._pandas_io import shapes_from_pandas, table_to_pandas
from geostructures._pipe import frame_column, frame_pipe
from geostructures._polars_io import collection_to_html, shapes_from_polars, table_to_polars
from geostructures._ragged_io import stored_from_ragged, stored_to_ragged
from geostructures._shapely_io import LazyPoints, LazyShapes, as_geometry_array, shapes_to_shapely
from geostructures._shapely_stores import stored_from_shapely
from geostructures._stored_in_place import followed, stored_shapes
from geostructures._stored_shapes import LazyStored
from geostructures.geodesic import distance_meters
from geostructures.structures import GeoPoint, GeoPolygon
from geostructures.time import TimeInterval, _endpoint, _TimeColumns
from geostructures.utils.functions import default_to_zulu
from geostructures.utils.logging import warn_once
from geostructures.utils.conditional_imports import import_optional


_COL_TYPE = TypeVar('_COL_TYPE', bound='CollectionBase')


# What the deprecated filters say to use instead
_PIPE_FILTER = "fc.pipe(lambda d: d.filter(pl.col('speed') > 5)), or d[d['speed'] > 5] on pandas"
_AS_FRAME_FIRST = "call fc.as_frame('polars') or fc.as_frame('pandas') first if it holds no frame"


def _intersects_time_rule(columns: ShapeColumns, dt: TimeInterval) -> np.ndarray:
    """
    The time condition x.intersects(shape) applies when both carry time: the
    times must overlap, and a GeoPoint's must lie within shape's (it is tested
    via shape.contains, or for a GeoPoint query, equality - which compares dt)
    """
    return columns.time_intersects(dt) & (~columns.is_point | columns.time_within(dt))


class _bounds_property(cached_property):  # pylint: disable=too-few-public-methods
    """
    A cached_property for bounds and what is worked out from them, except for
    shapes held in stores whose bounds depend on the geodesic algorithm
    (curved ones): the collection keeps no value for those, so none is handed back
    once the algorithm has changed. (Its columns do, with the algorithm)
    """

    def __get__(self, instance, owner=None):
        shapes = getattr(instance, '_shapes', None)
        if isinstance(shapes, LazyStored) and shapes.geometry.bounds_follow_algorithm:
            return self.func(instance)
        return super().__get__(instance, owner)


def _property_keys(rows: List[Dict]) -> List[str]:
    """
    Every key of the rows' properties, in the order first seen, with the
    times (datetime_start, datetime_end) after the others
    """
    keys = list(dict.fromkeys(key for row in rows for key in row))
    times = [x for x in ('datetime_start', 'datetime_end') if x in keys]
    return [x for x in keys if x not in times] + times


def _check_argument(fc: 'CollectionBase', name: str, shape: Any) -> None:
    """TypeError for fc.name(shape) on a collection holding a frame, where shape is not a shape"""
    if not isinstance(shape, BaseShape) and holds_frame(fc):
        raise TypeError(
            f"{name}() takes a shape, not {type(shape).__name__}. The frame's own methods run "
            'through pipe: fc.pipe(function), whose function is given the frame'
        )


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

    Collections read by from_geojson, from_shapefile, from_geopandas,
    from_shapely, from_ragged_array, from_polars and from_pandas create each
    shape only when it is first accessed (for the first two, when every
    feature is a point). What holds the data afterwards:

        from_geojson, from_shapefile   the light table (or as_frame's tool)
        from_fastkml_folder            the shapes, as FeatureCollection(shapes)
        from_geopandas, from_pandas    a pandas DataFrame (points)
        from_polars                    the Polars DataFrame or LazyFrame
        from_shapely, from_ragged_array  no data; every shape as arrays

    as_frame moves the data between the light table, Polars and pandas.

    Shapes held as arrays keep their own form: a line or polygon its
    vertices, a box its corners, a curved shape its centre and sizes. A shape
    an array would not give back exactly (a subclass, or one with a NaN Z,
    say) is held as itself beside them. A subset shares the coordinates of the
    collection it was taken from, except that one of only points copies those
    it keeps; copy, pickles and every to_ method carry only the collection's
    own shapes. to_fastkml_folder, centroid and convex_hull create every
    shape, and so do to_geojson, to_pandas, to_polars(geometry_as='wkt') and
    to_shapefile for shapes other than points; the collection keeps them (but
    not those of to_pandas and to_polars where it holds a LazyFrame).

    Indexing, iterating, filtering and exporting create only the shapes they
    need, and so does modifying the collection, unless it holds geometries of
    from_geopandas that are not all points, when it creates them all, as
    accessing `geoshapes` does.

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
        the current contents. For a collection holding no frame and no stores,
        which are changed as they are (see _frame_in_place): of a list, or of
        shapes read from shapely, any of which not yet created are. Refused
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
        """Remove and return the shape at index (default last)"""
        if not isinstance(index, (int, np.integer)) and holds_frame(self):
            raise TypeError(
                f'pop() takes a position, not {type(index).__name__}. Drop a column with pipe, '
                'as in fc.pipe(lambda d: d.drop(...))'
            )
        shape = frame_pop(self, index)
        if shape is not None:
            return shape
        return self._modify().pop(index)

    def remove(self, shape: BaseShape):
        """Remove the first occurrence of shape; raises ValueError if absent"""
        _check_argument(self, 'remove', shape)
        refuse_in_place(self)
        del self[self._shapes.index(shape)]

    def clear(self):
        """Remove every shape"""
        if frame_clear(self):
            return
        self._modify().clear()

    def index(self, shape: BaseShape) -> int:
        """The position of the first occurrence of shape; raises ValueError if absent"""
        return self.geoshapes.index(shape)

    def count(self, shape: BaseShape) -> int:
        """The number of occurrences of shape"""
        _check_argument(self, 'count', shape)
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

    def __getattr__(self, name: str):
        """
        Reached for a name the collection does not have, which raises
        AttributeError. Where the collection holds a frame that has the name,
        the message says to use pipe: no name is handed to the frame.
        """
        return frame_attribute(self, name)

    @_bounds_property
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
        return ShapeColumns(followed(self))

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
        shapes = followed(self)
        if not isinstance(shapes, LazyShapes):
            return [i for i, x in enumerate(shapes) if x.has_m]
        if isinstance(shapes, LazyPoints):
            # Shapely points built from the store carry no M; the store says
            return list(range(len(shapes))) if shapes.points.has_m else []
        if isinstance(shapes, LazyStored):
            return np.flatnonzero(shapes.has_m()).tolist()

        import_optional('shapely')
        import shapely

        if not hasattr(shapely, 'has_m'):  # pragma: no cover
            # M support arrived in shapely 2.1
            return []
        return np.flatnonzero(shapely.has_m(shapes.geometries)).tolist()

    def _subset(
        self: _COL_TYPE,
        selection: Union[np.ndarray, Sequence[bool], Sequence[int]],
        compact: bool = False,
    ) -> _COL_TYPE:
        """
        Creates a collection of the same type from a boolean mask or ascending
        row indices, carrying over any arrays already derived for this one.
        With compact, coordinates held in stores this collection shares with
        a larger one are copied, so the new one keeps only its own rows'.
        """
        idx = np.asarray(selection)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        else:
            idx = idx.astype(np.intp, copy=False)

        shapes: Union[List[BaseShape], LazyShapes]
        if isinstance(self._shapes, LazyShapes):
            shapes = self._shapes.take(idx)
            if compact and isinstance(shapes, LazyStored):
                shapes = shapes.compacted()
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
        changes holder; every shape and time stays as it is, and so does the
        collection (a Track stays a Track, in its order). A collection already
        held by tool is returned itself.

            fc.as_frame('polars').pipe(lambda d: d.filter(pl.col('speed') > 5))

        Any shapes are held, in any mix, and none is created: they stay in
        arrays beside the frame (see the class docstring). A shape handed out
        carries its row's properties as the frame has them then; one held as
        itself keeps its own.

        Points alone, all with Z (and M) or none, held by Polars or pandas take
        pipe, and a column added in a pipe shows in fc[i].properties. In this
        version pipe raises ValueError for any others, and adding a shape
        beside them leaves a list of shapes and no frame, with a
        FrameDroppedWarning. Held in the light table, as a list of shapes or as
        arrays alone, no collection takes pipe. A collection holding a
        LazyFrame is collected first (with the check that its rows are still
        the collection's, in order) for 'light' or 'pandas'; for 'polars' it is
        itself.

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

    def collect(self: _COL_TYPE, **kwargs: Any) -> _COL_TYPE:
        """
        On a collection holding a Polars LazyFrame, a collection of the same
        class holding the collected DataFrame, with the same rows. The plan is
        run once, with the check that its rows are still the collection's.
        Any other collection raises TypeError, or AttributeError where it
        holds no frame.

        Args:
            **kwargs:
                Passed to Polars' own collect (engine='streaming', say)

        Returns:
            A collection of this one's class
        """
        return frame_kind(self, 'collect', kwargs)

    def filter(self, *args: Any, **kwargs: Any):
        """
        Filter the collection to the shapes for which a function returns True.
        Deprecated: use pipe for frame code, or filter_by_predicate for a
        function that tests each shape.

        Args:
            predicate:
                A function accepting a shape and returning a bool. Anything
                else raises TypeError

        Returns:
            A shape collection of the same type as the original
        """
        given = [*args, *kwargs.values()]
        if len(given) != 1 or not callable(given[0]) or (kwargs and 'predicate' not in kwargs):
            raise TypeError(
                'filter() takes one function, which is given each shape. Filter on the data '
                f'with pipe: {_PIPE_FILTER} ({_AS_FRAME_FIRST})'
            )
        warnings.warn(
            f'filter(function) is deprecated. Filter on the data with pipe: {_PIPE_FILTER} '
            f'({_AS_FRAME_FIRST}). To test each shape, use filter_by_predicate(function).',
            DeprecationWarning,
            stacklevel=2,
        )
        return self.filter_by_predicate(given[0])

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
        Deprecated: use pipe, which filters on the held frame's columns, or
        filter_by_predicate for a function that tests each shape.

        Args:
            property: The property to filter by.
            func: The function to apply to the property value. e.g.
            lambda x: x == 'red'
        Returns:
            A shape collection of the same type as the original
        """
        warnings.warn(
            f'filter_by_property is deprecated. Filter on the data with pipe: {_PIPE_FILTER} '
            f'({_AS_FRAME_FIRST}). To test each shape, use filter_by_predicate(function).',
            DeprecationWarning,
            stacklevel=2,
        )
        filtered_shapes = []
        for shape in self.geoshapes:
            if property not in shape.properties:
                raise KeyError(f"Property '{property}' not found in shape properties")
            if func(shape.properties[property]):
                filtered_shapes.append(shape)
        return type(self)(filtered_shapes)

    @classmethod
    def from_fastkml_folder(cls, folder, as_frame: str = 'light'):
        """
        Construct a FeatureCollection from a FastKML Folder. Placemarks in
        the folder will be parsed into their corresponding geostructures.

        Args:
            folder:
                A fastkml Folder

            as_frame: (Default 'light')
                Where the collection holds its data: 'light' keeps the
                shapes, as FeatureCollection(shapes) does; 'polars' or
                'pandas' holds it in that tool's frame, as
                as_frame(...) does
        """
        from geostructures.parsers import _parse_fastkml

        return cls(_parse_fastkml(folder), as_frame=as_frame)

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
                own light table, or for a file holding any shape but
                points, the list of shapes), 'polars' or 'pandas' (see
                as_frame).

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
        times as arrays, so pipe runs pandas code on the collection. The
        attribute columns share the dataframe's memory where pandas copies on
        write, and are copied where it does not (pandas 2 by default), so a
        later change to either leaves the other as it was. Any other dataframe
        keeps one dict of properties per row.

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
        read this way takes pandas code through pipe.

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
        own syntax through pipe.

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
        the parts of each geometry. Shapely is not needed. Points are held as
        coordinate arrays, as from_shapely holds them.

        Lines (LINESTRING), polygons (POLYGON) and the three multi-shapes are
        held as the arrays themselves, but for any with a NaN Z value, which
        is created at once and held as itself. The arrays are copied, so
        changing them later leaves the collection as it is; read-only arrays
        (float64 coordinates, int64 offsets) are shared instead, unless the
        rings of (multi)polygons need changing: as GeoPolygon does, open rings are closed, and clockwise
        ones reversed. Holes are held counter-clockwise too, and
        to_ragged_array gives them clockwise.

        Args:
            geometry_type:
                A shapely.GeometryType, or its number (0 for POINT, 1 for LINESTRING, 3
                for POLYGON, 4 for MULTIPOINT, 5 for MULTILINESTRING, 6 for
                MULTIPOLYGON)

            coords:
                A (N, 2) or (N, 3) array of coordinates

            offsets: (Optional)
                The offset arrays, innermost first; see
                shapely.from_ragged_array

            crs: (Optional)
                The CRS of the coordinates, e.g. 'EPSG:3857'. They are
                projected to WGS84 as they are read. Defaults to None,
                meaning WGS84.

        Returns:
            An object of this class's type
        """
        return cls._from_lazy(stored_from_ragged(geometry_type, coords, offsets, crs))

    @classmethod
    def from_shapefile(  # pylint: disable=too-many-arguments
        cls,
        zip_fpath: Union[str, Path],
        time_start_field: str = 'datetime_s',
        time_end_field: str = 'datetime_e',
        read_layers: Optional[List[str]] = None,
        as_frame: str = 'light',
        crs: Optional[str] = None,
    ):
        """
        Read a zip-archived ESRI shapefile set. Each layer's times are read
        from its time fields as ISO strings (an empty value is no time), and
        every other field becomes a property.

        An archive whose layers hold only points (Point, PointZ or PointM)
        is read without building a shape: the points and times go into the
        collection's point and time stores and every other field into its
        light table (or the frame as_frame names), and each point is built
        when first asked for. Any other archive is read shape by shape.

        A layer's .prj is read, and coordinates in any CRS other than WGS84
        are projected to WGS84 (reading a non-WGS84 .prj needs pyproj).

        Args:
            zip_fpath:
                The path to the zip archive

            time_start_field: (Default 'datetime_s')
                The field holding each shape's start time

            time_end_field: (Default 'datetime_e')
                The field holding each shape's end time

            read_layers: (Optional)
                The layers to read, by name; by default every layer

            as_frame: (Default 'light')
                Where the collection holds its data: 'light' (geostructures'
                own table, or for an archive holding any shape but
                points, the list of shapes), 'polars' or 'pandas', as
                as_frame(...) does

            crs: (Optional)
                The CRS of a layer whose .prj is missing or can't be read,
                e.g. 'EPSG:32633'; by default WGS84. A .prj that can be read
                wins over it.

        Returns:
            A collection of this class

        Raises:
            ValueError: a layer's CRS is not known (no .prj that can be read,
                and no crs) and a coordinate cannot be degrees: a latitude
                beyond ±90 or a longitude beyond ±360
        """
        from geostructures._shapefile_io import read_shapefile

        return read_shapefile(
            cls, zip_fpath, time_start_field, time_end_field, read_layers, as_frame, crs
        )

    @classmethod
    def from_shapely(cls, geometry_collection, crs: Optional[str] = None):
        """
        Creates a collection from shapely geometries, of any mix of types.
        Their coordinates are copied into arrays, and the geometries are not
        kept or changed, so the read takes longer than keeping them would,
        but bounds, filters and in-place changes then create no shape they do
        not need. A shape is created when it's accessed; see CollectionBase.

        Clockwise rings are reversed as they are read, as GeoPolygon does but
        without its warning. A geometry an array would not give back exactly
        (one with a NaN Z or M value, an empty part, or a ring of two distinct
        vertices) is made into its shape at once, with any warning that gives,
        and held as that beside the others. M values are read with shapely 2.1
        and later. An SRID set on a geometry is not kept.

        Where one cannot be made into a shape (a multipolygon with an empty
        part, a polygon with an empty hole), the geometries are kept instead,
        and shapes made when they're needed. That one, and whatever needs
        every shape (bounds, a spatial filter, an in-place change), raises an
        IndexError; a slice without it can be used, but has no arrays.

        as_frame('polars') or as_frame('pandas') moves the collection into a
        frame.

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
        return cls._from_lazy(points_from_shapely(geometries) or stored_from_shapely(geometries))

    @_bounds_property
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

    def lazy(self: _COL_TYPE) -> _COL_TYPE:
        """
        On a collection holding a Polars frame, a collection of the same class
        holding a LazyFrame, with the same rows; pipe then adds to its plan
        and runs nothing until the rows are needed. A collection holding a
        pandas frame raises TypeError, and one holding no frame AttributeError.

        Returns:
            A collection of this one's class
        """
        return frame_kind(self, 'lazy')

    def pipe(self: _COL_TYPE, function: Callable[..., Any], *args: Any, **kwargs: Any) -> _COL_TYPE:
        """
        Run function on the frame the collection holds, and read the frame it
        returns as the new collection. This is how Polars or pandas code runs
        on a collection's rows:

            fc.pipe(lambda d: d.filter(pl.col('speed') > 5).sort('t'))
            fc.pipe(lambda d: d.query('speed > 5').sort_values('t'))

        A collection that holds no frame needs as_frame('polars') or
        as_frame('pandas') first, and raises AttributeError. One holding shapes
        other than points, or points of which only some have Z or M, raises
        ValueError in this version.

        The function is given a frame of the held kind (a Polars DataFrame or
        LazyFrame, or a pandas DataFrame) with the data columns, then the
        times, then each point's longitude and latitude, and Z and M where the
        points have them, under the names the source gave them (WGS84 degrees
        named 'longitude' and 'latitude' for a source read with a crs). A data
        column that has one of these names keeps it, and the other is named
        gs_<name>. Polars has geometry_type too, as to_polars writes it. The
        collection and the frame it was read from are never changed.

        Every row returned is a spatial observation: its point and its times
        are what these columns hold, in any order, whatever the function did
        to them. Every other column is data. So:

        - The rows and values may change freely, and geostructures cannot tell
          a point the function made from one that was observed. An aggregation
          that combines the geometry columns independently, such as
          group_by('vessel').max(), can create artificial observations.
        - The longitude and latitude, and the times if the collection had any,
          must still be there: a summary, or a selection of other columns,
          raises ValueError. Use to_polars() or to_pandas() for those.
        - Every row needs a finite longitude and latitude, with no latitude
          past 90 degrees, and no end before its start (ValueError). A
          longitude past 180 is wrapped, as a reader wraps it. A row may have
          no time, except in a Track.
        - Z or M dropped gives points without it.
        - Anything but a frame of the kind given (None, a Series, a number, a
          DataFrame for a LazyFrame) raises TypeError.

        A Track gives a Track, whose rows are put in order of their start
        times: a sort inside the function has no effect on that order.

        On a LazyFrame nothing is run: the points and times are read from the
        plan, and checked, the first time something needs them, such as len(),
        a shape or geostructures' own methods. Pipes that follow each other
        before that are one plan. Missing columns raise at once.

        Args:
            function:
                A function given the frame, which returns the changed one. For
                pandas, also a tuple of a function and the name of the
                keyword that takes the frame, as pandas' own pipe

            *args, **kwargs:
                Passed to function after the frame

        Returns:
            A collection of this one's class
        """
        return frame_pipe(self, function, args, kwargs)

    def to_fastkml_folder(self, folder_name: str):
        """
        Convert the collection to a fastkml Folder of one Placemark per shape,
        with each shape's properties as its ExtendedData. Takes no crs: KML
        is WGS84 by definition.

        Args:
            folder_name:
                The name of the folder

        Returns:
            fastkml.Folder
        """
        import_optional('fastkml')
        from fastkml import Folder

        return Folder(
            name=folder_name,
            features=[x.to_fastkml_placemark() for x in self.geoshapes]
        )

    def to_geojson(self, properties: Optional[Dict] = None, **kwargs):
        """
        Convert the collection to a GeoJSON FeatureCollection (a dict), one
        Feature per shape, each with its shape's properties and times. A
        collection of points held as arrays (as every from_ reader but
        from_fastkml_folder holds a source of only points, and as
        as_frame('polars') and as_frame('pandas') hold them) is written from
        them without building a shape; the output is the same.
        Takes no crs: GeoJSON is WGS84 by definition (RFC 7946).

        Args:
            properties: (Optional)
                Properties to add to every Feature

            kwargs:
                Passed to each shape's to_geojson; 'id' defaults to the
                shape's position

        Returns:
            dict
        """
        shapes = followed(self)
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
                a collection holding a LazyFrame nothing is run (except, on
                what pipe gave, for the points, where geometry_as,
                include_properties, return_geometry or crs is set). Where the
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

        Lines, polygons and multi-shapes read by from_ragged_array or
        from_shapely are written from the arrays the collection holds, without
        Shapely (unless one has a NaN Z value). Their coordinates are
        read-only and may be the collection's own; copy them to change them.
        Those of a subset are the subset's alone.

        Args:
            include_z: (Optional)
                Whether to include Z values; see shapely.to_ragged_array

            crs: (Optional)
                The CRS to project the coordinates to, e.g. 'EPSG:3857'.
                Defaults to None, meaning WGS84.

        Returns:
            A tuple of (shapely.GeometryType, coordinates, offsets)
        """
        stored = stored_to_ragged(followed(self), include_z, crs)
        if stored is not None:
            return stored

        import_optional('shapely')
        import shapely

        return shapely.to_ragged_array(self.to_shapely(crs=crs), include_z=include_z)

    def to_shapefile(
        self,
        zip_file: ZipFile,
        include_properties: Optional[List[str]] = None,
        crs: Optional[str] = None,
    ) -> None:
        """
        Write the collection to a zip-archived ESRI shapefile set.

        Each geometry family (points, multipoints, lines, polygons) is **further
        split** by its dimensionality (XY / XYM / XYZ) so that every writer
        receives only *one* shape type – required by pyshp.

        Args:
            zip_file:
                The open ZipFile to write the layers into

            include_properties: (Optional)
                The properties to write; by default all of them

            crs: (Optional)
                The CRS to project the coordinates to, e.g. 'EPSG:32633';
                its .prj is written as Esri WKT. Defaults to None, meaning
                WGS84, whose .prj is written as always.
        """
        from geostructures._shapefile_io import write_shapefile

        write_shapefile(self, zip_file, include_properties, crs)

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
            return shapes_to_shapely(followed(self))
        return project_geometries(shapes_to_shapely(followed(self)), WGS84, crs)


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
        """Replace shapes"""
        if not isinstance(index, (int, np.integer, slice)) and holds_frame(self):
            raise key_error(self, index, assigned=True)
        if isinstance(index, slice):
            value = list(value)
            _check_shapes(value)
        else:
            _check_shapes([value])
        if frame_set(self, index, value):
            return
        self._modify()[index] = value

    def append(self, shape: BaseShape):
        """Add a shape to the end of the collection (for many, use extend)"""
        _check_shapes([shape])
        if frame_extend(self, [shape]):
            return
        self._modify().append(shape)

    def extend(self, shapes: Iterable[BaseShape]):
        """
        Add shapes to the end of the collection. Where it is held as arrays or
        a frame, each call copies some of them, so add many shapes in one call
        """
        if isinstance(shapes, CollectionBase) and frame_extend(self, shapes):
            return
        shapes = list(shapes)
        _check_shapes(shapes)
        if frame_extend(self, shapes):
            return
        self._modify().extend(shapes)

    def insert(self, index: int, shape: BaseShape):
        """Insert a shape before index"""
        _check_shapes([shape])
        if frame_insert(self, index, shape):
            return
        self._modify().insert(index, shape)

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
        collection holding a frame, a column's name gives the column, as the
        frame tool's own Series (the points and times too, by the names the
        source gave them).
        """
        if isinstance(item, slice):
            return self._subset(np.arange(len(self))[item])
        if isinstance(item, str) and holds_frame(self):
            return frame_column(self, item)
        if not isinstance(item, (int, np.integer)) and holds_frame(self):
            raise key_error(self, item)
        return self._shapes[item]

    def __repr__(self):
        """REPL representation"""
        if not self:
            return '<Empty FeatureCollection>'

        return f'<FeatureCollection with {len(self)} shapes>'

    def copy(self):
        """
        Returns a shallow copy of self. Where self is a subset holding arrays
        it shares with a larger collection, the copy holds only its own rows'
        """
        return self._subset(np.arange(len(self)), compact=True)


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
    def _check_timed(shapes: Iterable[Any]) -> None:
        held = stored_shapes(shapes)
        if not (all(x.dt for x in shapes) if held is None else held.time_columns().has_dt.all()):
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
        """Replace shapes; the track is then re-ordered by start time"""
        if not isinstance(index, (int, np.integer, slice)) and holds_frame(self):
            raise key_error(self, index, assigned=True)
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
        """Add shapes, keeping the track ordered by start time"""
        if stored_shapes(shapes) is not None:
            self._check_timed(shapes)
            if frame_extend(self, shapes):
                return
        shapes = list(shapes)
        _check_shapes(shapes)
        self._check_timed(shapes)
        if frame_extend(self, shapes):
            return
        current = self._modify()
        current.extend(shapes)
        # Stable, as Track(old + new) would order them
        current.sort(key=_start_micros)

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

        On a track holding a frame, a column's name gives the column, as the
        frame tool's own Series.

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

        if isinstance(val, str) and holds_frame(self):
            return frame_column(self, val)
        if not isinstance(val, np.integer) and holds_frame(self):
            raise key_error(self, val)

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
        """
        Returns a shallow copy of self. Where self is a subset holding arrays
        it shares with a larger collection, the copy holds only its own rows'
        """
        return self._subset(np.arange(len(self)), compact=True)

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

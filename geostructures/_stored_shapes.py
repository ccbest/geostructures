"""
Collections of shapes held as arrays: a sequence of shapes whose geometry
part is one or more stores (see _point_store, _line_store, _polygon_store,
_multi_stores and _parameter_stores), each holding shapes of one type and
layout, with a store and a position in it for each row. One collection may
hold shapes of every type. One made of points alone is a LazyPoints instead
(see _shapely_io), unless only some of them have Z (or M).

from_ragged_array makes one of lines, polygons or multi-shapes (see _ragged_io).
LazyStored.from_lines, from_polygons, from_parameters and from_shapes are for
geostructures' own use, given to a collection's _from_lazy.
"""

__all__ = ['LazyStored', 'StoredGeometry']

from typing import (
    Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Type, Union, cast
)

import numpy as np

from geostructures._base import BaseShape, MultiShapeBase, in_place_changes
from geostructures._light_table import LightTable
from geostructures._line_store import LineStore
from geostructures._multi_stores import MultiLineStore, MultiPointStore, MultiPolygonStore
from geostructures._parameter_stores import (
    BoxStore, CircleStore, EllipseStore, ParameterStore, RingStore
)
from geostructures._point_store import PointStore
from geostructures._polygon_store import PolygonStore
from geostructures._shapely_io import LazyPoints, LazyShapes, _carried_shapes, _Source
from geostructures._vertex_storage import layout_of, ring_is_counter_clockwise, value_rows
from geostructures.coordinates import Coordinate
from geostructures.multistructures import MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon
from geostructures.structures import (
    GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPoint, GeoPolygon, GeoRing
)
from geostructures.time import GEOTIME_TYPE, _TimeColumns

_STORE = Union[
    PointStore, LineStore, PolygonStore, MultiPointStore, MultiLineStore, MultiPolygonStore, ParameterStore
]
_MULTI_SHAPE = Union[MultiGeoPoint, MultiGeoLineString, MultiGeoPolygon]

# A shape's layout, the rows of its coordinates (an array for each line, ring
# or multipoint; one row of its values for a box or curved shape) and, for each
# further level of its store's offsets, innermost first, how many of the level
# below each thing in it has
_ROWS = Tuple[str, List[np.ndarray], List[List[int]]]


class StoredGeometry:
    """
    The geometry of each row of a collection: the stores, which store each
    row is in, and its position there. A subset (take) takes from those two
    arrays only, sharing the stores.

    Args:
        stores:
            The stores, each of one type of shape and one layout

        which: (Optional)
            The number of each row's store (int8). None where every row is
            in the first

        positions: (Optional)
            Each row's position in its store. None where the rows are the
            first store's, in order
    """

    __slots__ = ('stores', '_which', '_positions')

    def __init__(
        self,
        stores: Tuple[_STORE, ...],
        which: Optional[np.ndarray] = None,
        positions: Optional[np.ndarray] = None,
    ):
        self.stores = stores
        self._which = which
        self._positions = positions

    def __len__(self) -> int:
        return len(self.stores[0]) if self._positions is None else len(self._positions)

    def _gather(self, values: Callable[[_STORE, Optional[np.ndarray]], np.ndarray]) -> np.ndarray:
        """An (n, 4) array of each row's values, given a store's at some positions (None for all)"""
        if self._which is None:
            return values(self.stores[0], self._positions)
        assert self._positions is not None
        out = np.empty((len(self), 4))
        for store, rows, positions in self._groups():
            out[rows] = values(store, positions)
        return out

    def _groups(self) -> Iterator[Tuple[_STORE, Any, Optional[np.ndarray]]]:
        """
        Each store that holds any of the rows, which rows those are, and their
        positions in it (None for every one, in order)
        """
        if self._which is None:
            yield self.stores[0], slice(None), self._positions
            return
        assert self._positions is not None
        for k, store in enumerate(self.stores):
            rows = np.flatnonzero(self._which == k)
            if len(rows):
                yield store, rows, self._positions[rows]

    def _store(self, row: int) -> _STORE:
        """The store row is in"""
        return self.stores[0 if self._which is None else self._which[row]]

    @property
    def bounds_follow_algorithm(self) -> bool:
        """
        Whether any row's bounds may depend on the geodesic algorithm (of a
        subset, any row of the collection it was taken from)
        """
        return any(isinstance(x, ParameterStore) and x.bounds_follow_algorithm for x in self.stores)

    def bounds(self) -> np.ndarray:
        """Each row's bounds, as its shape.bounds gives, in an (n, 4) array"""
        return self._gather(lambda store, positions: store.bounds(positions))

    def envelopes(self) -> np.ndarray:
        """Each row's envelope, as shape_envelope(shape, pad=False) gives, in an (n, 4) array"""
        return self._gather(lambda store, positions: store.envelopes(positions))

    def compacted(self) -> 'StoredGeometry':
        """
        The same rows in stores that hold them alone, in order; itself where
        they already do. What leaves a collection is made from this, so it
        never carries the rows of the collection a subset was taken from.
        """
        if self._positions is None:
            return self
        numbers = range(1) if self._which is None else np.unique(self._which).tolist()
        # Without rows, one empty store is kept
        numbers = numbers or range(1)
        stores: List[_STORE] = []
        which = None if len(numbers) == 1 else np.empty(len(self), dtype=np.int8)
        positions = None if which is None else np.empty(len(self), dtype=np.intp)
        unchanged = len(numbers) == len(self.stores)
        for new, k in enumerate(numbers):
            store = self.stores[k]
            rows = slice(None) if self._which is None else np.flatnonzero(self._which == k)
            taken = self._positions[rows]
            if not np.array_equal(taken, np.arange(len(store))):
                store, unchanged = store.take(taken), False
            stores.append(store)
            if which is not None and positions is not None:
                which[rows], positions[rows] = new, np.arange(len(store))
        # (One store in order is made again, without the positions it needs no more)
        if unchanged and which is not None:
            return self
        return StoredGeometry(tuple(stores), which, positions)

    def geometries(self) -> np.ndarray:
        """Each row as a Shapely geometry, as its shape.to_shapely() gives, in one call for each store"""
        held = self.compacted()
        if held._which is None:
            return held.stores[0].geometries()
        out = np.empty(len(held), dtype=object)
        for k, store in enumerate(held.stores):
            # Compacted, each store's rows are in its order
            out[held._which == k] = store.geometries()
        return out

    def has_m(self) -> np.ndarray:
        """Whether each row's shape has M values"""
        flags = np.array([store.has_m for store in self.stores])
        return np.full(len(self), flags[0]) if self._which is None else flags[self._which]

    def point_columns(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Whether each row is a point, and their longitudes and latitudes (NaN for other rows)"""
        is_point = np.zeros(len(self), dtype=bool)
        lons, lats = np.full(len(self), np.nan), np.full(len(self), np.nan)
        if any(isinstance(store, PointStore) for store in self.stores):
            for store, rows, positions in self._groups():
                if isinstance(store, PointStore):
                    taken = slice(None) if positions is None else positions
                    is_point[rows] = True
                    lons[rows], lats[rows] = store.longitudes[taken], store.latitudes[taken]
        return is_point, lons, lats

    def ragged(self, include_z: Optional[bool] = None) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        """
        The rows' positions (never M) as one coordinate array, row after row,
        and their offsets, innermost first, as ragged arrays have them. The
        arrays are the store's own where it holds these rows alone, as they
        are.

        Rows of two types are given as one where one is the multi-shape of
        the other, as shapely.to_ragged_array gives them: a line among
        multilinestrings as one of a single line. No other types can be.

        Args:
            include_z: (Optional)
                Whether to give Z, NaN for rows without; by default, where
                any row has it
        """
        held = self.compacted()
        parts = [store.ragged() for store in held.stores]
        if include_z is None:
            # (A curve is drawn without its centre's, but for one of radius 0 under Vincenty)
            include_z = any(coords.shape[1] == 3 for coords, _ in parts)
        width = 3 if include_z else 2
        if held._which is None:
            coords, offsets = parts[0]
            return _of_width(coords, width), offsets

        # A shape among its multi-shapes is one of a single part
        levels = max(len(offsets) for _, offsets in parts)
        parts = [
            (coords, offsets + (np.arange(len(store) + 1),) * (levels - len(offsets)))
            for store, (coords, offsets) in zip(held.stores, parts)
        ]
        # Which store each row is in, then each of its parts, level by level
        # (a polygon's rings, say), then each vertex; compacted, a store's are in order
        which, joined = held._which, []
        for level in reversed(range(levels)):
            lengths = np.empty(len(which), dtype=np.int64)
            for k, (_, offsets) in enumerate(parts):
                lengths[which == k] = np.diff(offsets[level])
            joined.append(np.concatenate([[0], np.cumsum(lengths)]))
            which = np.repeat(which, lengths)
        coords = np.empty((len(which), width))
        for k, (positions, _) in enumerate(parts):
            coords[which == k] = _of_width(positions, width)
        return coords, tuple(reversed(joined))

    def shape(self, row: int, dt: Optional[GEOTIME_TYPE], properties: Optional[Dict]) -> BaseShape:
        """The shape of row"""
        position = row if self._positions is None else int(self._positions[row])
        return self._store(row).shape(position, dt, properties)

    def take(self, idx: np.ndarray) -> 'StoredGeometry':
        """The rows idx selects (positions, which may repeat), sharing the stores"""
        return StoredGeometry(
            self.stores,
            None if self._which is None else self._which[idx],
            idx if self._positions is None else self._positions[idx],
        )

    def type_names(self) -> List[str]:
        """The class name of each row's shape"""
        names = [store.shape_type.__name__ for store in self.stores]
        if self._which is None:
            return names[:1] * len(self)
        return [names[k] for k in self._which.tolist()]

    def types(self) -> List[type]:
        """The class of each store that holds any of the rows"""
        if self._which is None:
            return [type(self.stores[0])]
        counts = np.bincount(self._which, minlength=len(self.stores))
        return [type(store) for store, count in zip(self.stores, counts.tolist()) if count]


class LazyStored(LazyShapes):
    """
    A sequence of shapes, of one type or several, created on demand from
    stores of their coordinates. Behaves as LazyShapes does, but its bounds and envelopes come from the
    arrays, and Shapely is needed only to export.

    Its three parts (properties, geometry and times) are matched by position,
    as LazyPoints' are: row i of each belongs to shape i, and a subset (take)
    takes its rows from all three. The geometry's rows point into stores a
    subset shares with its parent, so no coordinates are copied; the stores
    are read-only.

    Args:
        geometry:
            The geometry of each shape

        times: (Optional)
            The time each shape is constructed with

        properties: (Optional)
            The properties to construct each shape with, indexed by row, as
            for LazyPoints
    """

    def __init__(  # pylint: disable=super-init-not-called
        self,
        geometry: StoredGeometry,
        times: Optional[_TimeColumns] = None,
        properties: Optional[Sequence[Optional[Dict]]] = None,
    ):
        n = len(geometry)
        times = _TimeColumns.untimed(n) if times is None else times
        properties = LightTable({}, {}, n) if properties is None else properties
        if len(times) != n or len(properties) != n:
            raise ValueError('Stored shapes must have one time and one set of properties each')
        self._source, self._rows, self._n = _Source(geometry, times, properties), None, n
        # Rows whose shape was changed in place, and in_place_changes() when
        # they were looked for; None to look the next time they are needed
        self._changed: List[int] = []
        self._looked: Optional[int] = in_place_changes()

    def __getstate__(self) -> Dict[str, Any]:
        # Only this collection's rows, not the whole of stores it shares
        held = self.compacted()
        return {'source': held._source, 'changed': self.changed()}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self._source, self._rows = state['source'], None
        self._n = len(self.geometry)
        # The count is this process's own. Shapes are unpickled without their
        # arrays, so would all look changed
        self._changed, self._looked = state['changed'], in_place_changes()

    @property
    def geometries(self) -> np.ndarray:
        """Shapely geometries of the stored coordinates, made each time they're asked for"""
        return self.geometry.geometries()

    @property
    def geometry(self) -> StoredGeometry:
        """The stores, and each row's place in them"""
        return self._source.geometries

    def _shape(self, row: int) -> BaseShape:
        source = self._source
        shape = source.shapes.get(row)
        if shape is None:
            shape = source.geometries.shape(row, source.times.interval(row), source.properties[row])
            source.shapes[row] = shape
        return shape

    def changed(self) -> List[int]:
        """
        The rows whose shape has been given other coordinates in place (which
        is deprecated), so the stores no longer say what it holds
        """
        count = in_place_changes()
        if self._looked != count:
            self._changed = [row for row, shape in self._source.shapes.items() if self._differs(row, shape)]
            self._looked = count
        return self._changed

    def _differs(self, row: int, shape: BaseShape) -> bool:
        """Whether shape, created for row, has been given other coordinates since"""
        if isinstance(shape, MultiShapeBase):
            # Its parts can be replaced by others that hold arrays, and points
            # hold none, so the coordinates themselves are compared
            stored = cast(MultiShapeBase, self.geometry.shape(row, None, None))
            return not _same_parts(stored.geoshapes, shape.geoshapes)
        if isinstance(shape, GeoPoint):
            # Nor does a point
            return not _same_parts([self.geometry.shape(row, None, None)], [shape])
        if isinstance(shape, tuple(_PARAMETERS)):
            # These hold no array either
            return bool(getattr(shape, 'holes')) or _values(shape) != _values(self.geometry.shape(row, None, None))
        # A shape drops the array it was created with when that is replaced,
        # and a polygon also when its holes are
        return any('_coords' not in x.__dict__ for x in (shape, *getattr(shape, 'holes', ())))

    def compacted(self) -> 'LazyStored':
        """
        These shapes with their coordinates in stores that hold them alone
        (see StoredGeometry.compacted); itself where they already are
        """
        geometry = self.geometry.compacted()
        if geometry is self.geometry:
            return self
        source = self._source
        new = type(self)(geometry, source.times, source.properties)
        # The rows are the same, so the shapes created so far are shared
        new._source.shapes = source.shapes
        # So what is known of them holds too. (Looking again would take shapes
        # that were unpickled, which hold no array, for changed ones)
        new._changed, new._looked = self._changed, self._looked
        return new

    @classmethod
    def from_lines(  # pylint: disable=too-many-arguments
        cls,
        coords: Any,
        offsets: Any,
        layout: str = 'xy',
        times: Optional[_TimeColumns] = None,
        properties: Optional[Sequence[Optional[Dict]]] = None,
    ) -> 'LazyStored':
        """
        The lines of a ragged array (see LineStore.from_arrays), with the
        time and properties of each
        """
        return cls(StoredGeometry((LineStore.from_arrays(coords, offsets, layout),)), times, properties)

    @classmethod
    def from_parameters(  # pylint: disable=too-many-arguments
        cls,
        store_type: Type[ParameterStore],
        columns: Sequence[Any],
        layout: str = 'xy',
        times: Optional[_TimeColumns] = None,
        properties: Optional[Sequence[Optional[Dict]]] = None,
    ) -> 'LazyStored':
        """
        The boxes (BoxStore), circles (CircleStore), ellipses (EllipseStore)
        or rings (RingStore) that arrays of their values define (see
        ParameterStore.from_arrays), with the time and properties of each
        """
        return cls(StoredGeometry((store_type.from_arrays(*columns, layout=layout),)), times, properties)

    @classmethod
    def from_polygons(  # pylint: disable=too-many-arguments
        cls,
        coords: Any,
        ring_offsets: Any,
        offsets: Any,
        layout: str = 'xy',
        times: Optional[_TimeColumns] = None,
        properties: Optional[Sequence[Optional[Dict]]] = None,
    ) -> 'LazyStored':
        """
        The polygons of a ragged array (see PolygonStore.from_arrays), with
        the time and properties of each
        """
        store = PolygonStore.from_arrays(coords, ring_offsets, offsets, layout)
        return cls(StoredGeometry((store,)), times, properties)

    @classmethod
    def from_shapes(cls, shapes: Sequence[BaseShape]) -> Union['LazyStored', LazyPoints]:
        """
        The same shapes, of any mix of types, with their coordinates copied
        into stores (one for each type and layout), their times and their
        properties. The shapes themselves are not kept. Points alone, all of
        one layout, are a LazyPoints, as every reader holds them.

        Raises:
            ValueError: for a shape no store holds yet (any but a GeoPoint, a
                GeoLineString, a GeoPolygon whose holes are GeoPolygons, a
                multi-shape of such parts, or a GeoBox, GeoCircle, GeoEllipse
                or GeoRing without holes), or one its store could not hold
                exactly: with no vertices or no parts, a NaN Z or M, an
                infinite radius or angle, or Z (or M) on only some of its
                vertices; or a polygon or part with the like (see
                _polygon_rows, _multi_rows and _parameter_rows)
        """
        # The rows of the shapes of each type and layout, in the order first
        # seen, and each shape's place: the number of its group, and its
        # position there
        groups: Dict[Tuple[type, str], Tuple[int, List[_ROWS]]] = {}
        which, positions = [], []
        for shape in shapes:
            kind = type(shape)
            if kind not in _KINDS:
                raise ValueError(f'No store holds a {kind.__name__}')
            rows = _KINDS[kind][0](shape)
            number, group = groups.setdefault((kind, rows[0]), (len(groups), []))
            which.append(number)
            positions.append(len(group))
            group.append(rows)

        stores: Tuple[_STORE, ...] = tuple(
            _store_of(group, _KINDS[kind][1]) for (kind, _), (_, group) in groups.items()
        ) or (LineStore(np.empty((0, 2)), np.zeros(1, dtype=np.int64)),)
        times = _TimeColumns.from_intervals([x.dt for x in shapes]) if shapes else _TimeColumns.untimed(0)
        properties = LightTable.from_rows([x._properties for x in shapes])  # pylint: disable=protected-access
        if len(stores) > 1:
            geometry = StoredGeometry(
                stores, np.array(which, dtype=np.int8), np.array(positions, dtype=np.intp)
            )
        elif isinstance(stores[0], PointStore):
            return LazyPoints._from_stores(  # pylint: disable=protected-access
                stores[0], times, properties, None, None
            )
        else:
            geometry = StoredGeometry(stores)
        return cls(geometry, times, properties)

    def point_columns(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        is_point, lons, lats = self.geometry.point_columns()
        for row in self.changed():
            shape = self[row]
            if isinstance(shape, GeoPoint):
                lons[row], lats[row] = shape.coordinate.longitude, shape.coordinate.latitude
        return is_point, lons, lats

    def take(self, idx: np.ndarray) -> 'LazyStored':
        """
        A subset of these shapes: the rows idx selects, in its order, taken
        from the properties, the geometry and the times alike. Shapes already
        created for those rows are carried over.
        """
        idx = np.arange(self._n)[np.asarray(idx)]
        source = self._source
        take = getattr(source.properties, 'take', None)
        new = type(self)(
            source.geometries.take(idx),
            source.times.take(idx),
            take(idx) if take is not None else [source.properties[i] for i in idx.tolist()],
        )
        new._source.shapes = _carried_shapes(source.shapes, idx)
        if self.changed():
            new._looked = None
        return new

    def type_names(self) -> List[str]:
        return self.geometry.type_names()

    def unchanged_geometries(self) -> np.ndarray:
        # The stored coordinates are the shapes' own, unless changed in place
        unchanged = np.ones(len(self), dtype=bool)
        unchanged[self.changed()] = False
        return unchanged


def _of_width(coords: np.ndarray, width: int) -> np.ndarray:
    """Positions with (3) or without (2) Z, NaN where they have none; C-contiguous"""
    if coords.shape[1] < width:
        return np.column_stack([coords, np.full(len(coords), np.nan)])
    return np.ascontiguousarray(coords[:, :width])


def _vertex_values(vertices: Iterable[Coordinate]) -> List[Tuple]:
    """The values of each Coordinate, as value_rows gives them"""
    return [(x.longitude, x.latitude, x.z, x.m) for x in vertices]


def _same_parts(stored: Sequence[BaseShape], parts: Sequence[BaseShape]) -> bool:
    """
    Whether parts are of the same types, with the same coordinates in the same
    order, as those a store gives (stored). Times and properties are not
    compared, and no array is made into Coordinates to be kept.
    """
    # pylint: disable=protected-access
    if [type(x) for x in stored] != [type(x) for x in parts]:
        return False
    for mine, theirs in zip(stored, parts):
        if isinstance(mine, GeoPoint):
            points = mine.coordinate, cast(GeoPoint, theirs).coordinate
            if _vertex_values(points[:1]) != _vertex_values(points[1:]):
                return False
            continue
        if not _same_parts(getattr(mine, 'holes', ()), getattr(theirs, 'holes', ())):
            return False
        line = cast(Union[GeoLineString, GeoPolygon], theirs)
        array, layout = cast(Tuple[np.ndarray, str], cast(GeoLineString, mine)._stored_array())
        held = line._stored_array()
        if held is not None:
            same = held[1] == layout and np.array_equal(held[0], array)
        else:
            same = _vertex_values(getattr(line, line._coordinate_attr)) == value_rows(array, layout)
        if not same:
            return False
    return True


def _coordinate_rows(vertices: Sequence[Coordinate]) -> Tuple[str, np.ndarray]:
    """The layout of some Coordinates, and an array of them"""
    kinds = {(x.z is not None, x.m is not None) for x in vertices}
    if len(kinds) != 1:
        raise ValueError('A stored line must have a vertex, and Z (or M) on every vertex or none')
    return layout_of(*kinds.pop()), np.array([x.to_float() for x in vertices], dtype=np.float64)


def _line_rows(shape: BaseShape) -> _ROWS:
    """The rows of a line, or of a polygon's outline"""
    # pylint: disable=protected-access
    line = cast(Union[GeoLineString, GeoPolygon], shape)
    stored = line._stored_array()
    if stored is not None:
        return stored[1], [stored[0]], []
    layout, array = _coordinate_rows(getattr(line, line._coordinate_attr))
    return layout, [array], []


def _polygon_rows(shape: BaseShape) -> _ROWS:
    """
    The rows of a polygon, its rings, outline first. Raises ValueError for one
    its store would not give back as it is: with a hole that is not a
    GeoPolygon, has a time or properties, or another layout; or a ring that is
    clockwise, or has fewer than four vertices.
    """
    # pylint: disable=protected-access,unidiomatic-typecheck
    polygon = cast(GeoPolygon, shape)
    layout, rings, _ = _line_rows(polygon)
    for hole in polygon.holes:
        if type(hole) is not GeoPolygon or hole.dt is not None or hole._properties:
            raise ValueError('No store holds a hole that is not a GeoPolygon, or has a time or properties')
        hole_layout, ring, _ = _line_rows(hole)
        if hole_layout != layout:
            raise ValueError("A stored polygon's holes must have Z (or M) where its outline does")
        rings += ring
    if any(len(ring) < 4 or not ring_is_counter_clockwise(ring) for ring in rings):
        raise ValueError("A stored polygon's rings must be counter-clockwise, of four vertices or more")
    return layout, rings, [[len(rings)]]


def _together(rows: List[_ROWS]) -> Tuple[List[np.ndarray], List[List[int]]]:
    """The arrays, and the counts of each level, of several shapes, one shape's after another's"""
    return (
        [array for x in rows for array in x[1]],
        [[n for counts in level for n in counts] for level in zip(*(x[2] for x in rows))],
    )


def _point_rows(shape: BaseShape) -> _ROWS:
    """The one row of a point"""
    layout, array = _coordinate_rows([cast(GeoPoint, shape).coordinate])
    return layout, [array], []


# The type of a multi-shape's parts where a store holds it, and their rows
_PARTS: Dict[type, Tuple[type, Callable[[BaseShape], _ROWS]]] = {
    MultiGeoPoint: (GeoPoint, _point_rows),
    MultiGeoLineString: (GeoLineString, _line_rows),
    MultiGeoPolygon: (GeoPolygon, _polygon_rows),
}


def _multi_rows(shape: BaseShape) -> _ROWS:
    """
    The rows of a multi-shape: its parts', one after another. Raises
    ValueError for one its store would not give back as it is: with no parts,
    parts of another type (a circle in a multipolygon), with a time or
    properties, or of more than one layout, or a part no store holds.
    """
    # pylint: disable=protected-access,unidiomatic-typecheck
    parts = cast(_MULTI_SHAPE, shape).geoshapes
    part_type, rows_of = _PARTS[type(shape)]
    if any(type(x) is not part_type or x.dt is not None or x._properties for x in parts):
        raise ValueError(
            f'No store holds a {type(shape).__name__} with a part that is not a {part_type.__name__}, '
            'or has a time or properties'
        )
    rows = [rows_of(x) for x in parts]
    if len({x[0] for x in rows}) != 1:
        raise ValueError('A stored multi-shape must have a part, and Z (or M) on every part or none')
    arrays, counts = _together(rows)
    if isinstance(shape, MultiGeoPoint):
        # Held as one line of points is
        return rows[0][0], [np.concatenate(arrays)], []
    return rows[0][0], arrays, [*counts, [len(parts)]]


# What defines each shape a ParameterStore holds: its coordinates, and then its sizes
_PARAMETERS: Dict[type, Tuple[str, ...]] = {
    GeoBox: ('nw_bound', 'se_bound'),
    GeoCircle: ('center', 'radius'),
    GeoEllipse: ('center', 'semi_major', 'semi_minor', 'rotation'),
    GeoRing: ('center', 'inner_radius', 'outer_radius', 'angle_min', 'angle_max'),
}


def _values(shape: BaseShape) -> Tuple[Any, ...]:
    """What defines a box or a curved shape, in its store's order"""
    return tuple(getattr(shape, name) for name in _PARAMETERS[type(shape)])


def _parameter_rows(shape: BaseShape) -> _ROWS:
    """
    The one row of a box or a curved shape: its values, in its store's order. Raises
    ValueError for one with holes, or a box with Z (or M) on one corner only.
    """
    if getattr(shape, 'holes'):
        raise ValueError(f'No store holds a {type(shape).__name__} with holes')
    values: List[float] = []
    kinds = set()
    for value in _values(shape):
        if isinstance(value, Coordinate):
            kinds.add((value.z is not None, value.m is not None))
            values += value.to_float()
        else:
            values.append(value)
    if len(kinds) != 1:
        raise ValueError("A stored box must have Z (or M) on both corners or neither")
    return layout_of(*kinds.pop()), [np.array([values], dtype=np.float64)], []


# The shapes stores hold: a shape's rows, and its store
_KINDS: Dict[type, Tuple[Callable[[BaseShape], _ROWS], Any]] = {
    GeoPoint: (_point_rows, PointStore),
    GeoLineString: (_line_rows, LineStore),
    GeoPolygon: (_polygon_rows, PolygonStore),
    MultiGeoPoint: (_multi_rows, MultiPointStore),
    MultiGeoLineString: (_multi_rows, MultiLineStore),
    MultiGeoPolygon: (_multi_rows, MultiPolygonStore),
    GeoBox: (_parameter_rows, BoxStore),
    GeoCircle: (_parameter_rows, CircleStore),
    GeoEllipse: (_parameter_rows, EllipseStore),
    GeoRing: (_parameter_rows, RingStore),
}


def _store_of(group: List[_ROWS], store_type: Any) -> _STORE:
    """A store of the shapes, all of one layout, whose rows are given"""
    arrays, counts = _together(group)
    if store_type is PointStore:
        return PointStore.from_arrays(np.concatenate(arrays), group[0][0])
    if issubclass(store_type, ParameterStore):
        columns = np.concatenate(arrays).T.copy()
        columns.flags.writeable = False
        return store_type.from_arrays(*columns, layout=group[0][0])
    return store_type.from_arrays(
        np.concatenate(arrays),
        *(np.cumsum([0, *x]) for x in (map(len, arrays), *counts)),
        layout=group[0][0],
    )

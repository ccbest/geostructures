"""
Collections of shapes held as arrays: a sequence of shapes whose geometry
part is one or more stores (see _point_store, _line_store, _polygon_store,
_multi_stores and _parameter_stores), each holding shapes of one type and
layout, with a store and a position in it for each row. One collection may
hold shapes of every type; those that no array holds exactly are kept as they
are in one more store (see _object_store). One made of points alone is a
LazyPoints instead (see _shapely_io), unless only some of them have Z (or M).

from_ragged_array makes one of lines, polygons or multi-shapes (see
_ragged_io), and from_shapely one of any mix (see _shapely_stores).
LazyStored.from_lines, from_polygons, from_parameters and from_shapes are for
geostructures' own use, given to a collection's _from_lazy.
"""

__all__ = ['LazyStored', 'StoredGeometry', 'geometry_of']

from functools import reduce
import math
from typing import (
    Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple, Type, Union, cast
)

import numpy as np

from geostructures._base import BaseShape, in_place_changes
from geostructures._light_table import LightTable
from geostructures._line_store import LineStore
from geostructures._list_table import point_store
from geostructures._multi_stores import (
    MixedMultiPolygonStore, MultiLineStore, MultiPointStore, MultiPolygonStore
)
from geostructures._object_store import ObjectStore
from geostructures._parameter_stores import (
    BoxStore, CircleStore, CurvedStore, EllipseStore, ParameterStore, RingStore
)
from geostructures._point_store import PointStore
from geostructures._polygon_store import PolygonStore
from geostructures._shape_table import ShapeTable
from geostructures._shapely_io import (
    LazyPoints, LazyShapes, _carried_shapes, _Source, in_batches, index_among, times_followed
)
from geostructures._vertex_storage import layout_of, ring_is_counter_clockwise, value_rows
from geostructures.coordinates import Coordinate
from geostructures.multistructures import MultiGeoLineString, MultiGeoPoint, MultiGeoPolygon
from geostructures.structures import (
    GeoBox, GeoCircle, GeoEllipse, GeoLineString, GeoPoint, GeoPolygon, GeoRing
)
from geostructures.time import GEOTIME_TYPE, _TimeColumns

_STORE = Union[
    PointStore, LineStore, PolygonStore, MultiPointStore, MultiLineStore, MultiPolygonStore,
    MixedMultiPolygonStore, ParameterStore, ObjectStore
]
_MULTI_SHAPE = Union[MultiGeoPoint, MultiGeoLineString, MultiGeoPolygon]


# A store of no more rows than this takes the rows added to a collection;
# a larger one is left as it is (see StoredGeometry.joined)
_SMALL = 1024

# More stores than this are made into one for each type and layout. (There
# are fewer than 45 of those, and a row's store is numbered by an int8)
_MANY = 80


class _Rows(NamedTuple):
    """
    What a store is given of a shape: the store's type, the shape's layout, the
    rows of its coordinates (an array for each line, ring or multipoint; one
    row of its values for a box or curved shape; the shape itself for an
    ObjectStore) and, for each further level of its store's offsets, innermost
    first, how many of the level below each thing in it has. Then the holes,
    or parts, that are in stores of their own.
    """

    store: Any
    layout: str
    arrays: List[Any]
    counts: Sequence[List[int]] = ()
    shapes: Sequence['_Rows'] = ()


class _Inexact(Exception):
    """No array gives back a shape as it is, so it is to be held as itself"""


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

    def _places(self) -> Tuple[np.ndarray, np.ndarray]:
        """The number of each row's store, and its position there"""
        return (
            np.zeros(len(self), dtype=np.int8) if self._which is None else self._which,
            np.arange(len(self)) if self._positions is None else self._positions,
        )

    def _store(self, row: int) -> _STORE:
        """The store row is in"""
        return self.stores[0 if self._which is None else self._which[row]]

    @property
    def bounds_follow_algorithm(self) -> bool:
        """
        Whether any row's bounds may depend on the geodesic algorithm (of a
        subset, any row of the collection it was taken from)
        """
        return any(getattr(x, 'bounds_follow_algorithm', False) for x in self.stores)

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

    def candidates(self, shape: BaseShape) -> np.ndarray:
        """
        Which rows may equal shape (one that arrays hold): those of its type
        at its place, and every one held as itself, to be compared as they are
        """
        out = np.zeros(len(self), dtype=bool)
        for store, rows, positions in self._groups():
            if isinstance(store, ObjectStore):
                out[rows] = True
            elif type(shape) is store.shape_type:  # pylint: disable=unidiomatic-typecheck
                out[rows] = _at_place(store, positions, shape)
        return out

    def concat(self, other: 'StoredGeometry') -> 'StoredGeometry':
        """
        These rows followed by other's, in stores that hold them alone. Rows
        of one type and layout are in one store.
        """
        held, added = self.compacted(), other.compacted()
        stores, numbers, shifts = list(held.stores), [], []
        for store in added.stores:
            number = next(
                (k for k, x in enumerate(stores) if type(x) is type(store) and x.layout == store.layout),
                len(stores),
            )
            if number == len(stores):
                shifts.append(0)
                stores.append(store)
            else:
                shifts.append(len(stores[number]))
                stores[number] = stores[number].concat(store)  # type: ignore[arg-type]
            numbers.append(number)
        if len(stores) == 1:
            return StoredGeometry(tuple(stores))
        (first, places), (second, new_places) = held._places(), added._places()
        return StoredGeometry(
            tuple(stores),
            np.concatenate([first, np.array(numbers, dtype=np.int8)[second]]),
            np.concatenate([places, new_places + np.array(shifts, dtype=np.intp)[second]]),
        )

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
        out = np.empty(len(self), dtype=bool)
        for store, rows, positions in self._groups():
            # One value for all, but for stores of shapes that differ
            flags = np.broadcast_to(store.has_m, len(store))
            out[rows] = flags if positions is None else flags[positions]
        return out

    def holds(self, row: int, shape: BaseShape) -> bool:
        """
        Whether row holds shape as it is now: its type, coordinates, sizes,
        holes and parts, compared with the arrays where they are. (Of a shape
        held as itself, always)
        """
        return _holds(self._store(row), row if self._positions is None else int(self._positions[row]), shape)

    def joined(self, other: 'StoredGeometry') -> 'StoredGeometry':
        """
        These rows followed by other's, as concat gives them, but without
        copying this one's stores: other's rows go into the last store of
        their type and layout while that is small, and otherwise stay in one
        of their own. So adding a few rows costs little more than the two
        arrays a row, however many vertices are held (see tidied).
        """
        if not len(self) or not len(other):  # pylint: disable=use-implicit-booleaness-not-len
            return self if len(self) else other
        added, stores, numbers, shifts = other.compacted(), list(self.stores), [], []
        small = max(_SMALL, len(self) // 8)
        for store in added.stores:
            number = max((k for k, x in enumerate(self.stores) if _kind(x) == _kind(store)), default=None)
            if number is None or len(stores[number]) > small:
                number = len(stores)
                stores.append(store)
                shifts.append(0)
            else:
                shifts.append(len(stores[number]))
                stores[number] = stores[number].concat(store)  # type: ignore[arg-type]
            numbers.append(number)
        (first, places), (second, new_places) = self._places(), added._places()
        return StoredGeometry(
            tuple(stores),
            np.concatenate([first, np.array(numbers, dtype=np.int8)[second]]),
            np.concatenate([places, new_places + np.array(shifts, dtype=np.intp)[second]]),
        )

    def objects(self) -> np.ndarray:
        """Whether each row is a shape held as itself"""
        out = np.zeros(len(self), dtype=bool)
        if any(isinstance(store, ObjectStore) for store in self.stores):
            for store, rows, _ in self._groups():
                out[rows] = isinstance(store, ObjectStore)
        return out

    def point_columns(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Whether each row is a point, and their longitudes and latitudes (NaN for other rows)"""
        is_point = np.zeros(len(self), dtype=bool)
        lons, lats = np.full(len(self), np.nan), np.full(len(self), np.nan)
        if any(isinstance(store, (PointStore, ObjectStore)) for store in self.stores):
            for store, rows, positions in self._groups():
                if isinstance(store, PointStore):
                    taken = slice(None) if positions is None else positions
                    is_point[rows] = True
                    lons[rows], lats[rows] = store.longitudes[taken], store.latitudes[taken]
                elif isinstance(store, ObjectStore):
                    is_point[rows], lons[rows], lats[rows] = store.point_columns(positions)
        return is_point, lons, lats

    def point_store(self) -> Optional[PointStore]:
        """
        The rows as one store of points, those held as themselves included;
        None unless every one is a GeoPoint, all with Z (and M) or none. The
        store of no rows is an empty one.
        """
        if not set(self.types()) <= {PointStore, ObjectStore} and len(self):
            return None
        parts: List[PointStore] = []
        order = []
        for store, rows, positions in self._groups() if len(self) else ():
            part = (
                point_store(store._at(positions)) if isinstance(store, ObjectStore)  # pylint: disable=protected-access
                else store if positions is None else cast(PointStore, store).take(positions)
            )
            if part is None or (parts and part.layout != parts[0].layout):
                return None
            parts.append(cast(PointStore, part))
            order.append(np.arange(len(self))[rows])
        if not parts:
            return point_store([])
        joined = reduce(lambda first, second: first.concat(second), parts)
        return joined if len(parts) == 1 else joined.take(np.argsort(np.concatenate(order)))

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
        # (One of objects has none, and is not asked: see stored_to_ragged)
        parts = [cast(Any, store).ragged() for store in held.stores]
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

    def replaced(self, rows: Sequence[int], shapes: Sequence[BaseShape]) -> 'StoredGeometry':
        """These rows, with shapes in place of those at rows (positions)"""
        if not len(rows):  # pylint: disable=use-implicit-booleaness-not-len
            return self
        order = np.arange(len(self))
        order[rows] = len(self) + np.arange(len(rows))
        return self.joined(geometry_of(shapes)).take(order)

    def shape(self, row: int, dt: Optional[GEOTIME_TYPE], properties: Optional[Dict]) -> BaseShape:
        """The shape of row, given the time and properties of one that is not held as itself"""
        position = row if self._positions is None else int(self._positions[row])
        return self._store(row).shape(position, dt, properties)

    def take(self, idx: Union[np.ndarray, slice]) -> 'StoredGeometry':
        """The rows idx selects (positions, which may repeat, or a slice), sharing the stores"""
        if self._positions is None and isinstance(idx, slice):
            idx = np.arange(len(self))[idx]
        return StoredGeometry(
            self.stores,
            None if self._which is None else self._which[idx],
            idx if self._positions is None else self._positions[idx],  # type: ignore[arg-type]
        )

    def tidied(self) -> 'StoredGeometry':
        """
        The same rows in one store for each type and layout, holding them
        alone, where the stores have come to hold more than twice as many or
        to be many (as rows are added and removed); otherwise itself. So
        changing a collection over and over does not keep what it lost, and
        costs little a time.
        """
        if len(self.stores) <= _MANY and sum(map(len, self.stores)) <= 2 * len(self):
            return self
        held = self.compacted()
        which, positions = held._places()
        kinds = list(dict.fromkeys(map(_kind, held.stores)))
        if len(kinds) == len(held.stores):
            return held
        stores: List[Any] = [None] * len(kinds)
        numbers = np.array([kinds.index(_kind(x)) for x in held.stores], dtype=np.int8)
        shifts = np.zeros(len(held.stores), dtype=np.intp)
        for number in range(len(kinds)):
            own = np.flatnonzero(numbers == number).tolist()
            shifts[own] = np.cumsum([0, *(len(held.stores[k]) for k in own[:-1])])
            # (From the last, as the later ones are the small ones)
            stores[number] = reduce(
                lambda after, before: before.concat(after), [cast(Any, held.stores[k]) for k in reversed(own)]
            )
        return StoredGeometry(tuple(stores), numbers[which], positions + shifts[which])

    def type_names(self) -> List[str]:
        """The class name of each row's shape"""
        # (Those of objects, one each, are put in after)
        names = [
            '' if isinstance(store, ObjectStore) else store.shape_type.__name__ for store in self.stores
        ]
        out = names[:1] * len(self) if self._which is None else [names[k] for k in self._which.tolist()]
        if '' in names:
            for i in np.flatnonzero(self.objects()).tolist():
                out[i] = type(self.shape(i, None, None)).__name__
        return out

    def types(self) -> List[type]:
        """The class of each store that holds any of the rows"""
        if self._which is None:
            return [type(self.stores[0])]
        counts = np.bincount(self._which, minlength=len(self.stores))
        return [type(store) for store, count in zip(self.stores, counts.tolist()) if count]


class LazyStored(LazyShapes):
    """
    A sequence of shapes, of one type or several, created on demand from
    stores of their coordinates. Behaves as LazyShapes does, but its bounds and
    envelopes come from the arrays, and Shapely is needed only to export. A
    shape that no array holds exactly is there from the start instead.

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
        changed = self.changed()
        # Only this collection's rows, not the whole of stores it shares
        return {'source': self.compacted()._source, 'changed': changed}

    def __iter__(self) -> Iterator[BaseShape]:
        properties: Any = self._source.properties
        # A frame gives many rows at once far sooner than one at a time (a
        # plan's are collected, and read, one at a time)
        if hasattr(properties, 'frame_calls') and hasattr(properties, 'rows'):
            return in_batches(self, properties.rows)
        return super().__iter__()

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

    def _create(self, rows: List[int], properties: List[Dict]) -> None:
        """Creates the shapes of rows, with their properties"""
        source = self._source
        for row, props in zip(rows, properties):
            source.shapes[row] = source.geometries.shape(row, source.times.interval(row), props)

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
        is deprecated), so the stores no longer say what it holds. The times
        held are made those of the shapes, where one was given another.
        """
        count = in_place_changes()
        if self._looked != count:
            self._changed = [row for row, shape in self._source.shapes.items() if self._differs(row, shape)]
            self._follow_times()
            self._looked = count
        return self._changed

    def _differs(self, row: int, shape: BaseShape) -> bool:
        """Whether shape, created for row, has been given other coordinates since"""
        store = self.geometry._store(row)  # pylint: disable=protected-access
        if type(store) in (LineStore, PolygonStore) and getattr(store, 'holes', None) is None and all(
            '_coords' in x.__dict__ for x in (shape, *getattr(shape, 'holes', ()))
        ):
            # A line drops its array when that is replaced, and a polygon
            # also when its holes are, so one that has it is as it was
            return False
        return not self.geometry.holds(row, shape)

    def _follow_times(self) -> None:
        """
        Make the times held those of the shapes created, and of those held as
        themselves, where one was given another in place
        """
        held = {row: self.geometry.shape(row, None, None) for row in np.flatnonzero(self.geometry.objects()).tolist()}
        self._source.times = times_followed(self._source.times, {**self._source.shapes, **held})

    def _held_in(self, geometry: StoredGeometry) -> 'LazyStored':
        """These shapes with their coordinates in geometry, the same rows in other stores; itself for its own"""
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

    def bare(self) -> 'LazyStored':
        """
        These shapes without their times and properties, so that reading a
        coordinate does not run the plan of a lazy frame that holds those
        """
        new = type(self)(self.geometry)
        new._source.shapes = dict(self._source.shapes)
        return new

    def compacted(self) -> 'LazyStored':
        """
        These shapes with their coordinates in stores that hold them alone
        (see StoredGeometry.compacted); itself where they already are
        """
        return self._held_in(self.geometry.compacted())

    def created(self) -> np.ndarray:
        """Whether each shape has been created yet, as those held as themselves are from the start"""
        return super().created() | self.geometry.objects()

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
        properties. The shapes themselves are not kept, but for any that no
        array gives back exactly, which are held as they are: those of another
        type than geostructures' own (a subclass), with a NaN Z or M, with no
        vertices or no parts, an infinite radius or angle, Z (or M) on only
        some of its vertices, or a hole or part that is one of these or has a
        time or properties; or a polygon whose rings its store would change
        (see _polygon_rows). Points alone, all of one layout, are a
        LazyPoints, as every reader holds them.
        """
        geometry = geometry_of(shapes)
        times = _TimeColumns.from_intervals([x.dt for x in shapes]) if shapes else _TimeColumns.untimed(0)
        properties = LightTable.from_rows([x._properties for x in shapes])  # pylint: disable=protected-access
        if len(geometry.stores) == 1 and isinstance(geometry.stores[0], PointStore):
            return LazyPoints._from_stores(  # pylint: disable=protected-access
                geometry.stores[0], times, properties, None, None
            )
        return cls(geometry, times, properties)

    def has_m(self) -> np.ndarray:
        """Whether each shape has M values"""
        out = self.geometry.has_m()
        for row in self.changed():
            out[row] = self[row].has_m
        return out

    def index(self, value: Any, start: int = 0, stop: Optional[int] = None) -> int:
        """As a list's index, creating only the shapes of value's type at its place"""
        if _shape_rows(value).store is ObjectStore:
            return super().index(value, start, stop)  # type: ignore[arg-type]
        maybe = self.geometry.candidates(value)
        maybe[self.changed()] = True
        return index_among(self, value, maybe, start, stop)

    def point_columns(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        is_point, lons, lats = self.geometry.point_columns()
        for row in self.changed():
            shape = self[row]
            if isinstance(shape, GeoPoint):
                lons[row], lats[row] = shape.coordinate.longitude, shape.coordinate.latitude
        return is_point, lons, lats

    def settled(self) -> 'LazyStored':
        """
        These shapes with the row of any changed in place (which is
        deprecated) as the shape is now; itself where there are none
        """
        changed = self.changed()
        if not changed:
            return self
        source = self._source
        new = type(self)(
            source.geometries.replaced(changed, [self[row] for row in changed]), source.times, source.properties
        )
        new._source.shapes = source.shapes
        return new

    def take(self, idx: np.ndarray) -> Union['LazyStored', LazyPoints]:  # type: ignore[override]
        """
        A subset of these shapes: the rows idx selects, in its order, taken
        from the properties, the geometry and the times alike. Shapes already
        created for those rows are carried over. Beside a frame, points alone
        (or no rows) are a LazyPoints, as a frame's points always are.
        """
        idx = np.arange(self._n)[np.asarray(idx)]
        changed, source = self.changed(), self._source
        take = getattr(source.properties, 'take', None)
        new = type(self)(
            source.geometries.take(idx),
            source.times.take(idx),
            take(idx) if take is not None else [source.properties[i] for i in idx.tolist()],
        )
        new._source.shapes = _carried_shapes(source.shapes, idx)
        if changed:
            new._changed, new._looked = np.flatnonzero(np.isin(idx, changed)).tolist(), self._looked
        if hasattr(source.properties, 'frame_calls'):
            points = new.settled().geometry.point_store()
            if points is not None:
                held = LazyPoints._from_stores(points, new._source.times, new._source.properties, None, None)
                held._source.shapes = new._source.shapes
                return held
        return new

    def tidied(self) -> 'LazyStored':
        """These shapes in fewer or smaller stores where that is worth it (see StoredGeometry.tidied)"""
        return self._held_in(self.geometry.tidied())

    def time_columns(self) -> _TimeColumns:
        self.changed()
        return self._source.times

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


def _kind(store: _STORE) -> Tuple[type, str]:
    """What the shapes of one store have in common: its type and their layout"""
    return type(store), store.layout


def _at_place(store: Any, positions: Optional[np.ndarray], shape: BaseShape) -> Any:
    """
    Which of a store's rows (or of those at positions) may equal shape, of
    its type: those with its bounds, or its centre where the bounds depend on
    the geodesic algorithm (every one, for multipolygons with such parts)
    """
    if isinstance(store, CurvedStore):
        center = cast(GeoCircle, shape).center
        given, values = store.columns[:2], (center.longitude, center.latitude)
    elif getattr(store, 'bounds_follow_algorithm', False):
        return True
    else:
        return (store.bounds(positions) == np.array(shape.bounds)).all(axis=1)
    lons, lats = given if positions is None else (x[positions] for x in given)
    return (lons == values[0]) & (lats == values[1])


def _same_vertices(line: Any, rows: np.ndarray, layout: str) -> bool:
    """Whether a line, or a polygon's outline, has these vertices. No array is made into Coordinates to be kept"""
    held = line._stored_array()  # pylint: disable=protected-access
    if held is not None:
        # (Bytes are quicker to compare for few vertices; a zero of the other sign has others)
        return held[1] == layout and (held[0].tobytes() == rows.tobytes() or np.array_equal(held[0], rows))
    return _vertex_values(getattr(line, line._coordinate_attr)) == value_rows(rows, layout)


def _table_holds(table: Optional[ShapeTable], i: int, shapes: Sequence[BaseShape]) -> bool:
    """Whether the shapes of row i of a table (None where no row has any) are these"""
    if table is None:
        return not shapes
    start, end = table.offsets[i:i + 2].tolist()
    return end - start == len(shapes) and all(table.shapes.holds(start + k, x) for k, x in enumerate(shapes))


def _line_holds(store: Any, i: int, shape: Any) -> bool:
    """_holds for a line, a multipoint, and a multi-shape whose parts are in one store"""
    start, end = store.offsets[i:i + 2].tolist()
    if isinstance(store, MultiPointStore):
        points = shape.geoshapes
        return all(type(x) is GeoPoint for x in points) and (  # pylint: disable=unidiomatic-typecheck
            _vertex_values(x.coordinate for x in points) == value_rows(store.coords[start:end], store.layout)
        )
    if isinstance(store, LineStore):
        return _same_vertices(shape, store.coords[start:end], store.layout)
    return len(shape.geoshapes) == end - start and all(
        _holds(store._parts, start + k, x)  # pylint: disable=protected-access
        for k, x in enumerate(shape.geoshapes)
    )


def _parameters_hold(store: ParameterStore, i: int, shape: Any) -> bool:
    """_holds for a box or a curved shape: its coordinates, sizes and holes"""
    values = [
        y for x in _values(shape) for y in (x.to_float() if isinstance(x, Coordinate) else (x,))
    ]
    return (
        _coordinate_layouts(shape) == {store.layout}
        and values == [float(x[i]) for x in store.columns]
        and _table_holds(store.holes, i, shape.holes)
    )


def _polygon_holds(store: PolygonStore, i: int, polygon: GeoPolygon) -> bool:
    """_holds for a polygon: its outline, the holes that are rings beside it, and the rest"""
    first, last = store.offsets[i:i + 2].tolist()
    rings, holes = [polygon, *polygon.holes[:last - first - 1]], polygon.holes[last - first - 1:]
    offsets = store.ring_offsets[first:last + 1].tolist()
    return (
        len(rings) == last - first
        and all(type(x) is GeoPolygon and not x.holes for x in rings[1:])  # pylint: disable=unidiomatic-typecheck
        and all(
            _same_vertices(x, store.coords[start:end], store.layout)
            for x, start, end in zip(rings, offsets, offsets[1:])
        )
        and _table_holds(store.holes, i, holes)
    )


def _holds(store: Any, i: int, shape: Any) -> bool:
    """
    Whether a store holds shape at position i (see StoredGeometry.holds).
    Times and properties are not compared.
    """
    if isinstance(store, ObjectStore) or type(shape) is not store.shape_type:  # pylint: disable=unidiomatic-typecheck
        return isinstance(store, ObjectStore)
    if isinstance(store, PointStore):
        # (One with a NaN is not equal, so the shape is asked instead, which is as right)
        return shape.coordinate == store.coordinate(i)
    if isinstance(store, ParameterStore):
        return _parameters_hold(store, i, shape)
    if isinstance(store, PolygonStore):
        return _polygon_holds(store, i, shape)
    if isinstance(store, MixedMultiPolygonStore):
        return _table_holds(store.parts, i, shape.geoshapes)
    return _line_holds(store, i, shape)


def _coordinate_layouts(shape: BaseShape) -> Set[str]:
    """The layout of each coordinate that defines a box or a curved shape"""
    return {layout_of(x.z is not None, x.m is not None) for x in _values(shape) if isinstance(x, Coordinate)}


def _coordinate_rows(vertices: Sequence[Coordinate]) -> Tuple[str, np.ndarray]:
    """The layout of some Coordinates, and an array of them"""
    kinds = {(x.z is not None, x.m is not None) for x in vertices}
    if len(kinds) != 1:
        # No vertex, or Z (or M) on only some
        raise _Inexact
    layout, array = layout_of(*kinds.pop()), np.array([x.to_float() for x in vertices], dtype=np.float64)
    if layout != 'xy' and math.isnan(array.min()):
        raise _Inexact
    return layout, array


def _line_rows(shape: BaseShape) -> _Rows:
    """The rows of a line"""
    layout, array = _vertex_rows(shape)
    return _Rows(LineStore, layout, [array])


def _vertex_rows(shape: BaseShape) -> Tuple[str, np.ndarray]:
    """The layout and vertices of a line, or of a polygon's outline"""
    # pylint: disable=protected-access
    line = cast(Union[GeoLineString, GeoPolygon], shape)
    stored = line._stored_array()
    if stored is not None:
        # (Which has no NaN)
        return stored[1], stored[0]
    return _coordinate_rows(getattr(line, line._coordinate_attr))


def _polygon_rows(shape: BaseShape) -> _Rows:
    """
    The rows of a polygon, its rings, outline first. Holes that are
    GeoPolygons of its layout are among them, up to the first that is not one;
    that and any after it are in stores of their own, so the holes keep their
    order. Raises _Inexact for one its store would not give back as it is:
    with a ring that is clockwise, open, or of fewer than four vertices, or a
    hole that is the like (see _part_rows).
    """
    polygon = cast(GeoPolygon, shape)
    layout, ring = _vertex_rows(polygon)
    if len(ring) < 4 or ring[0].tolist() != ring[-1].tolist() or not ring_is_counter_clockwise(ring):
        raise _Inexact
    rings, others = [ring], cast(List[_Rows], [])
    for rows in _hole_rows(polygon):
        if rows.store is PolygonStore and rows.layout == layout and not others:
            rings += rows.arrays
        else:
            others.append(rows)
    return _Rows(PolygonStore, layout, rings, [[len(rings)]], others)


def _point_rows(shape: BaseShape) -> _Rows:
    """The one row of a point"""
    layout, array = _coordinate_rows([cast(GeoPoint, shape).coordinate])
    return _Rows(PointStore, layout, [array])


def _part_rows(part: BaseShape, types: Tuple[type, ...]) -> _Rows:
    """
    The rows of a hole or a part. Raises _Inexact where its store would not
    give it back as it is: for one not of these types (a subclass of them,
    say), with a time or properties, or that its own rows raise it for.
    """
    if type(part) not in types or part.dt is not None or part._properties:  # pylint: disable=protected-access
        raise _Inexact
    return _KINDS[type(part)](part)


def _hole_rows(shape: BaseShape) -> List[_Rows]:
    """The rows of each hole of a polygon, box or curved shape. Raises _Inexact as _part_rows, or for holes in one"""
    holes = getattr(shape, 'holes')
    if any(getattr(x, 'holes', ()) for x in holes):
        raise _Inexact
    return [_part_rows(x, _POLYGON_LIKE) for x in holes]


def _together(rows: Sequence[_Rows]) -> Tuple[List[Any], List[List[int]]]:
    """The arrays, and the counts of each level, of several shapes, one shape's after another's"""
    return (
        [array for x in rows for array in x.arrays],
        [[n for counts in level for n in counts] for level in zip(*(x.counts for x in rows))],
    )


def _multi_rows(shape: BaseShape) -> _Rows:
    """
    The rows of a multi-shape: its parts', one after another. A multipolygon
    with a part that a MultiPolygonStore does not hold beside the others (a
    circle, one of another layout, or with a hole that is not among its rings)
    has every part in stores of their own. Raises _Inexact for one its store
    would not give back as it is: with no parts, lines or points of more than
    one layout, or a part that is the like (see _part_rows).
    """
    parts = cast(_MULTI_SHAPE, shape).geoshapes
    store, types = _MULTI_STORES[type(shape)]
    rows = [_part_rows(x, types) for x in parts]
    if not rows:
        raise _Inexact
    # (Lines and points have no shapes in stores of their own)
    if any(x[:2] != rows[0][:2] or x.shapes for x in rows) or type(parts[0]) in _PARAMETERS:
        if store is not MultiPolygonStore:
            raise _Inexact
        return _Rows(MixedMultiPolygonStore, '', [], (), rows)
    arrays, counts = _together(rows)
    if store is MultiPointStore:
        # Held as one line of points is
        return _Rows(store, rows[0].layout, [np.concatenate(arrays)])
    return _Rows(store, rows[0].layout, arrays, [*counts, [len(parts)]])


# What defines each shape a ParameterStore holds: its coordinates, and then its sizes
_PARAMETERS: Dict[type, Tuple[str, ...]] = {
    GeoBox: ('nw_bound', 'se_bound'),
    GeoCircle: ('center', 'radius'),
    GeoEllipse: ('center', 'semi_major', 'semi_minor', 'rotation'),
    GeoRing: ('center', 'inner_radius', 'outer_radius', 'angle_min', 'angle_max'),
}
_PARAMETER_STORES: Dict[type, Type[ParameterStore]] = {
    GeoBox: BoxStore, GeoCircle: CircleStore, GeoEllipse: EllipseStore, GeoRing: RingStore,
}

# The types of hole and part (of a multipolygon) that stores hold
_POLYGON_LIKE = (GeoPolygon, *_PARAMETERS)

# The store of each multi-shape, and the types of its parts
_MULTI_STORES: Dict[type, Tuple[type, Tuple[type, ...]]] = {
    MultiGeoPoint: (MultiPointStore, (GeoPoint,)),
    MultiGeoLineString: (MultiLineStore, (GeoLineString,)),
    MultiGeoPolygon: (MultiPolygonStore, _POLYGON_LIKE),
}


def _values(shape: BaseShape) -> Tuple[Any, ...]:
    """What defines a box or a curved shape, in its store's order"""
    return tuple(getattr(shape, name) for name in _PARAMETERS[type(shape)])


def _parameter_rows(shape: BaseShape) -> _Rows:
    """
    The one row of a box or a curved shape: its values, in its store's order.
    Raises _Inexact for a box with Z (or M) on one corner only, or given
    corners in place that GeoBox refuses, a value that is NaN or infinite, or a hole that is the like (see _part_rows).
    """
    values: List[float] = []
    kinds = set()
    for value in _values(shape):
        if isinstance(value, Coordinate):
            kinds.add((value.z is not None, value.m is not None))
            values += value.to_float()
        else:
            values.append(value)
    if len(kinds) != 1 or not all(map(math.isfinite, values)):
        raise _Inexact
    if isinstance(shape, GeoBox) and (
        shape.nw_bound.longitude > shape.se_bound.longitude or shape.nw_bound.latitude < shape.se_bound.latitude
    ):
        raise _Inexact
    return _Rows(
        _PARAMETER_STORES[type(shape)], layout_of(*kinds.pop()), [np.array([values], dtype=np.float64)], (),
        _hole_rows(shape),
    )


# The rows of each type of shape that arrays hold
_KINDS: Dict[type, Callable[[BaseShape], _Rows]] = {
    GeoPoint: _point_rows,
    GeoLineString: _line_rows,
    GeoPolygon: _polygon_rows,
    **dict.fromkeys(_MULTI_STORES, _multi_rows),
    **dict.fromkeys(_PARAMETERS, _parameter_rows),
}


def _shape_rows(shape: BaseShape) -> _Rows:
    """The rows of any shape, itself where no array gives it back as it is"""
    rows_of = _KINDS.get(type(shape))
    if rows_of is not None:
        try:
            return rows_of(shape)
        except _Inexact:
            pass
    return _Rows(ObjectStore, '', [shape])


def geometry_of(shapes: Sequence[BaseShape]) -> StoredGeometry:
    """
    The coordinates of shapes copied into stores, one for each type and
    layout; those no array gives back exactly are held as they are (see
    LazyStored.from_shapes)
    """
    return _geometry_of([_shape_rows(x) for x in shapes])


def _geometry_of(rows: Sequence[_Rows]) -> StoredGeometry:
    """
    Stores, one for each type and layout in the order first seen, of the
    shapes whose rows are given; one of no lines where there are none
    """
    groups: Dict[Tuple[Any, str], Tuple[int, List[_Rows]]] = {}
    which, positions = [], []
    for x in rows:
        number, group = groups.setdefault(x[:2], (len(groups), []))
        which.append(number)
        positions.append(len(group))
        group.append(x)
    if not groups:
        return StoredGeometry((LineStore(np.empty((0, 2)), np.zeros(1, dtype=np.int64)),))
    stores = tuple(_store_of(group) for _, group in groups.values())
    if len(stores) == 1:
        return StoredGeometry(stores)
    return StoredGeometry(stores, np.array(which, dtype=np.int8), np.array(positions, dtype=np.intp))


def _table_of(group: List[_Rows]) -> Optional[ShapeTable]:
    """The holes, or parts, in stores of their own of the shapes whose rows are given; None where they have none"""
    offsets = np.cumsum([0, *(len(x.shapes) for x in group)], dtype=np.int64)
    if offsets[-1] == 0:
        return None
    return ShapeTable(offsets, _geometry_of([part for x in group for part in x.shapes]))


def _store_of(group: List[_Rows]) -> _STORE:
    """A store of the shapes, all of one type and layout, whose rows are given"""
    store_type, layout = group[0][:2]
    arrays, counts = _together(group)
    if store_type is ObjectStore:
        return ObjectStore(arrays)
    if store_type is PointStore:
        return PointStore.from_arrays(np.concatenate(arrays), layout)
    table = _table_of(group)
    if store_type is MixedMultiPolygonStore:
        return MixedMultiPolygonStore(cast(ShapeTable, table))
    holes = {} if table is None else {'holes': table}
    if issubclass(store_type, ParameterStore):
        columns = np.concatenate(arrays).T.copy()
        columns.flags.writeable = False
        return store_type.from_arrays(*columns, layout=layout, **holes)
    coords, offsets = np.concatenate(arrays), [np.cumsum([0, *x]) for x in (map(len, arrays), *counts)]
    for array in (coords, *offsets):
        # Not only the store's views of them, so no view can be made writable
        array.flags.writeable = False
    return store_type.from_arrays(coords, *offsets, layout=layout, **holes)

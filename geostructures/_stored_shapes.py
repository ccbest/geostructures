"""
Collections of shapes held as arrays: a sequence of shapes whose geometry
part is one or more stores (see _line_store), each holding shapes of one type
and layout, with a store and a position in it for each row.

Nothing public makes one yet: LazyStored.from_lines and from_shapes are for
geostructures' own use, given to a collection's _from_lazy.
"""

__all__ = ['LazyStored', 'StoredGeometry']

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from geostructures._base import BaseShape
from geostructures._light_table import LightTable
from geostructures._line_store import LineStore
from geostructures._shapely_io import LazyShapes, _carried_shapes, _Source, shapes_to_shapely
from geostructures._vertex_storage import layout_of
from geostructures.structures import GeoLineString
from geostructures.time import GEOTIME_TYPE, _TimeColumns


class StoredGeometry:
    """
    The geometry of each row of a collection: the stores, which store each
    row is in, and its position there. A subset (take) takes from those two
    arrays only, sharing the stores.

    Args:
        stores:
            The stores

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
        stores: Tuple[LineStore, ...],
        which: Optional[np.ndarray] = None,
        positions: Optional[np.ndarray] = None,
    ):
        self.stores = stores
        self._which = which
        self._positions = positions

    def __len__(self) -> int:
        return len(self.stores[0]) if self._positions is None else len(self._positions)

    def _gather(self, values: Callable[[LineStore, Optional[np.ndarray]], np.ndarray]) -> np.ndarray:
        """An (n, 4) array of each row's values, given a store's at some positions (None for all)"""
        if self._which is None:
            return values(self.stores[0], self._positions)
        assert self._positions is not None
        out = np.empty((len(self), 4))
        for k, store in enumerate(self.stores):
            rows = np.flatnonzero(self._which == k)
            if len(rows):
                out[rows] = values(store, self._positions[rows])
        return out

    def _store(self, row: int) -> LineStore:
        """The store row is in"""
        return self.stores[0 if self._which is None else self._which[row]]

    def bounds(self) -> np.ndarray:
        """Each row's bounds, as its shape.bounds gives, in an (n, 4) array"""
        return self._gather(lambda store, positions: store.bounds(positions))

    def envelopes(self) -> np.ndarray:
        """Each row's envelope, as shape_envelope(shape, pad=False) gives, in an (n, 4) array"""
        return self._gather(lambda store, positions: store.envelopes(positions))

    def has_m(self) -> np.ndarray:
        """Whether each row's shape has M values"""
        flags = np.array([store.has_m for store in self.stores])
        return np.full(len(self), flags[0]) if self._which is None else flags[self._which]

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


class LazyStored(LazyShapes):
    """
    A sequence of shapes created on demand from stores of their coordinates.
    Behaves as LazyShapes does, but its bounds and envelopes come from the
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

    @property
    def geometries(self) -> np.ndarray:
        """Shapely geometries, each its shape's to_shapely(); creates every shape"""
        return shapes_to_shapely(list(self))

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
    def from_shapes(cls, shapes: Sequence[BaseShape]) -> 'LazyStored':
        """
        The same shapes, with their coordinates copied into stores (one for
        each layout), their times and their properties. The shapes themselves
        are not kept.

        Raises:
            ValueError: for a shape no store holds yet (any but a
                GeoLineString), or a line its store could not hold exactly:
                one with no vertices, a NaN Z or M, or Z (or M) on only some
                of its vertices
        """
        lines: Dict[str, List[np.ndarray]] = {}
        # Each row's layout, and its position among the lines of that layout
        places: List[Tuple[str, int]] = []
        for shape in shapes:
            if type(shape) is not GeoLineString:  # pylint: disable=unidiomatic-typecheck
                raise ValueError(f'No store holds a {type(shape).__name__}')
            layout, array = _line_rows(shape)
            held = lines.setdefault(layout, [])
            places.append((layout, len(held)))
            held.append(array)

        stores = tuple(
            LineStore.from_arrays(
                np.concatenate(arrays), np.cumsum([0, *map(len, arrays)]), layout
            )
            for layout, arrays in lines.items()
        ) or (LineStore(np.empty((0, 2)), np.zeros(1, dtype=np.int64)),)
        if len(stores) == 1:
            geometry = StoredGeometry(stores)
        else:
            number = {layout: k for k, layout in enumerate(lines)}
            geometry = StoredGeometry(
                stores,
                np.array([number[layout] for layout, _ in places], dtype=np.int8),
                np.array([position for _, position in places], dtype=np.intp),
            )
        return cls(
            geometry,
            _TimeColumns.from_intervals([x.dt for x in shapes]) if shapes else None,
            LightTable.from_rows([x._properties for x in shapes]),  # pylint: disable=protected-access
        )

    def point_columns(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # No store holds points
        nothing = np.full(len(self), np.nan)
        return np.zeros(len(self), dtype=bool), nothing, nothing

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
        return new

    def type_names(self) -> List[str]:
        return self.geometry.type_names()

    def unchanged_geometries(self) -> np.ndarray:
        # geometries are the shapes' own
        return np.ones(len(self), dtype=bool)


def _line_rows(line: GeoLineString) -> Tuple[str, np.ndarray]:
    """A line's layout, and its vertices as an array of it"""
    # pylint: disable=protected-access
    stored = line._stored_array()
    if stored is not None:
        return stored[1], stored[0]
    vertices = line.vertices
    kinds = {(x.z is not None, x.m is not None) for x in vertices}
    if len(kinds) != 1:
        raise ValueError('A stored line must have a vertex, and Z (or M) on every vertex or none')
    return layout_of(*kinds.pop()), np.array([x.to_float() for x in vertices], dtype=np.float64)

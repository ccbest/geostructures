"""
The shape table: for each row of a store, the shapes that belong to it and are
held in stores of their own. The holes of polygons, boxes and curved shapes
are held this way (but for a GeoPolygon's own GeoPolygon holes, which are more
of its rings), and so are the parts of a multipolygon that are not all
GeoPolygons.
"""

__all__ = ['ShapeTable', 'joined_holes', 'polygon_geometries', 'taken_holes']

from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import numpy as np

from geostructures._line_store import _joined_bounds, _rows_of
from geostructures._point_store import _read_only
from geostructures._shapely_io import _shapely

if TYPE_CHECKING:  # pragma: no cover
    from geostructures._stored_shapes import StoredGeometry

_OFFSETS = Tuple[np.ndarray, np.ndarray]


def _unpickled(offsets: np.ndarray, shapes: 'StoredGeometry') -> 'ShapeTable':
    """A table made again from its pickled parts, which nothing else holds"""
    offsets.flags.writeable = False
    return ShapeTable(offsets, shapes)


class ShapeTable:
    """
    A list of shapes (holes, or parts), and where each row's start and end in
    it: row i has shapes offsets[i] to offsets[i + 1], and an empty range
    where it has none. The shapes are in a second, smaller set of the stores
    a collection has, with a store and a position in it for each.

        circles     centre_lon  centre_lat  radius   offsets
        row 0          10.0        50.0      500        0      no holes
        row 1          11.0        51.0      800        0      holes 0 and 1
        row 2          12.0        52.0      300        2      no holes
                                                        2
        shapes      store      position
        hole 0      box           0
        hole 1      circle        0

    Args:
        offsets:
            One more int64 than there are rows, from 0 to len(shapes)

        shapes:
            The shapes, one row's after another's, in stores that hold them
            alone
    """

    __slots__ = ('_offsets', '_shapes')

    def __init__(self, offsets: np.ndarray, shapes: 'StoredGeometry'):
        self._offsets = _read_only(offsets)
        self._shapes = shapes

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def __reduce__(self):
        # As LineStore's
        return _unpickled, (self._offsets, self._shapes)

    @property
    def offsets(self) -> np.ndarray:
        """Each row's first shape, and the last one's end (read-only)"""
        return self._offsets

    @property
    def shapes(self) -> 'StoredGeometry':
        """Every shape, one row's after another's"""
        return self._shapes

    def _of_rows(self, positions: Optional[np.ndarray]) -> Tuple[np.ndarray, 'StoredGeometry']:
        """The offsets and the shapes of the rows at positions (None for all), sharing the stores"""
        if positions is None:
            return self._offsets, self._shapes
        rows, offsets = _rows_of(self._offsets, positions)
        return offsets, self._shapes.take(rows)

    def _outlines(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Every hole's outline as a clockwise ring, as linear_rings gives it,
        one after another, and their offsets. Raises ValueError for one that
        rounding at a pole leaves without a position.
        """
        coords, (rings, polygons) = self._shapes.ragged()
        starts, ends = rings[polygons[:-1]], rings[polygons[:-1] + 1]
        # (A full GeoRing's second ring, its inner circle, is no part of the hole's outline)
        offsets = np.concatenate([[0], np.cumsum(ends - starts)])
        coords = coords[np.repeat(ends - 1 + offsets[:-1], ends - starts) - np.arange(offsets[-1])]
        if np.isnan(coords[:, :2]).any():
            raise ValueError('The outline of a hole cannot be drawn: rounding at a pole leaves it without a position')
        return coords, offsets

    def bounds(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """The bounds of each row's shapes together, or of those at positions, where every row has a shape"""
        offsets, shapes = self._of_rows(positions)
        return _joined_bounds(shapes.bounds(), offsets)

    def concat(self, other: 'ShapeTable') -> 'ShapeTable':
        """This table's rows followed by other's"""
        return ShapeTable(
            np.concatenate([self._offsets, other._offsets[1:] + self._offsets[-1]]),
            self._shapes.concat(other._shapes),
        )

    def envelopes(self, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """As bounds, of their envelopes"""
        offsets, shapes = self._of_rows(positions)
        return _joined_bounds(shapes.envelopes(), offsets)

    def of_row(self, i: int) -> List[Any]:
        """The shapes of row i, in order"""
        start, end = self._offsets[i:i + 2].tolist()
        return [self._shapes.shape(k, None, None) for k in range(start, end)]

    def take(self, idx: np.ndarray) -> 'ShapeTable':
        """
        The rows idx selects (whole positions, which may repeat, none
        negative), in a table whose stores hold a copy of their shapes alone
        """
        offsets, shapes = self._of_rows(idx)
        offsets.flags.writeable = False
        return ShapeTable(offsets, shapes.compacted())

    def widened(self, envelopes: np.ndarray, positions: Optional[np.ndarray] = None) -> np.ndarray:
        """
        The envelopes of the rows (or of those at positions), given what they
        are without their holes: joined with those of each hole
        """
        offsets, shapes = self._of_rows(positions)
        rows = np.flatnonzero(offsets[1:] > offsets[:-1])
        if len(rows) == 0:
            return envelopes
        holes = _joined_bounds(shapes.envelopes(), np.append(offsets[rows], offsets[-1]))
        envelopes = envelopes.copy()
        envelopes[rows, :2] = np.minimum(envelopes[rows, :2], holes[:, :2])
        envelopes[rows, 2:] = np.maximum(envelopes[rows, 2:], holes[:, 2:])
        return envelopes

    def with_outlines(self, coords: np.ndarray, offsets: _OFFSETS) -> Tuple[np.ndarray, _OFFSETS]:
        """
        The rings of the rows' polygons, given without these holes, with each
        hole's outline (clockwise) after its polygon's own rings, and their
        offsets. Where some rings have Z and others none, those have NaN.
        """
        rings, polygons = offsets
        holes, hole_rings = self._outlines()
        own, others = np.diff(polygons), np.diff(self._offsets)
        # Whether each ring of the result is one of these holes. The polygons'
        # own rings stay in their order, and so do the holes
        is_hole = np.repeat(
            np.tile([False, True], len(self)), np.column_stack([own, others]).ravel()
        )
        lengths = np.empty(len(is_hole), dtype=np.int64)
        lengths[~is_hole], lengths[is_hole] = np.diff(rings), np.diff(hole_rings)
        in_hole = np.repeat(is_hole, lengths)
        out = np.full((len(in_hole), max(coords.shape[1], holes.shape[1])), np.nan)
        for rows, given in ((~in_hole, coords), (in_hole, holes)):
            for column in range(given.shape[1]):
                out[rows, column] = given[:, column]
        return out, (np.concatenate([[0], np.cumsum(lengths)]), polygons + self._offsets)


def joined_holes(
    first: Optional[ShapeTable], n_first: int, second: Optional[ShapeTable], n_second: int
) -> Optional[ShapeTable]:
    """The holes of one store's rows followed by another's, given how many rows each has"""
    if first is None and second is None:
        return None
    if first is None:
        assert second is not None
        return ShapeTable(np.concatenate([np.zeros(n_first, dtype=np.int64), second.offsets]), second.shapes)
    if second is None:
        return ShapeTable(np.concatenate([first.offsets, np.repeat(first.offsets[-1:], n_second)]), first.shapes)
    return first.concat(second)


def taken_holes(table: Optional[ShapeTable], idx: np.ndarray) -> Optional[ShapeTable]:
    """
    The holes of the rows idx selects (which may be negative) of a store with
    this table; None where they have none, as no table is held then
    """
    if table is None:
        return None
    taken = table.take(np.arange(len(table))[idx])
    return taken if len(taken.shapes) else None


def polygon_geometries(coords: np.ndarray, offsets: Tuple[np.ndarray, ...]) -> np.ndarray:
    """
    Shapely Polygons of ragged arrays, some of whose rings may have no Z,
    given as NaN (a hole without, in a polygon with; a circle drawn without,
    among others)
    """
    shapely = _shapely()
    rings, polygons = offsets
    flat = np.isnan(coords[rings[:-1], 2]) if coords.shape[1] == 3 else np.empty(0, dtype=bool)
    if not flat.any():
        return shapely.from_ragged_array(shapely.GeometryType.POLYGON, coords, (rings, polygons))
    # Polygons without Z are 2D
    with_z = np.logical_or.reduceat(~flat, polygons[:-1])
    out = np.empty(len(with_z), dtype=object)
    for rows, width in ((with_z, 3), (~with_z, 2)):
        of_rings = np.repeat(rows, np.diff(polygons))
        of_positions = np.repeat(of_rings, np.diff(rings))
        out[rows] = shapely.from_ragged_array(
            shapely.GeometryType.POLYGON,
            np.ascontiguousarray(coords[of_positions, :width]),
            tuple(
                np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
                for counts in (np.diff(rings)[of_rings], np.diff(polygons)[rows])
            ),
        )
    # A ring of a polygon with Z may have none itself. NaN in its place
    # would have Shapely take that ring for an open one
    for row in np.flatnonzero(with_z & np.logical_or.reduceat(flat, polygons[:-1])).tolist():
        shell, *holes = [
            shapely.linearrings(coords[rings[i]:rings[i + 1], :2 if flat[i] else 3])
            for i in range(polygons[row], polygons[row + 1])
        ]
        out[row] = shapely.polygons(shell, holes=holes)
    return out

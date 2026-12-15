"""
The table of a collection built from a list of shapes: the shapes'
properties as a light table, their times, and their points in a point store
where every shape is a GeoPoint. A collection keeps it once built (see
CollectionBase._list_table) until it is changed in place; to_polars,
to_pandas and as_frame read it.

The table is built again when a shape is changed in place through its own
methods (the deprecated inplace ones) or attribute assignment, which count
the change (see in_place_changes). A shape's _properties dict changed
directly is not counted, so shapes' _properties must not be changed in place.
"""

__all__ = ['ListTable', 'list_table', 'table_of']

from typing import Any, Dict, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from geostructures._base import BaseShape, in_place_changes
from geostructures._light_table import LightTable
from geostructures._point_store import PointStore
from geostructures.structures import GeoPoint
from geostructures.time import _TimeColumns


def _point_store(shapes: Sequence[BaseShape]) -> Tuple[Optional[PointStore], bool]:
    """
    The points of shapes as a store, and whether every shape is a GeoPoint;
    no store where one is not, or where some points have Z (or M) and others not
    """
    if not all(type(x) is GeoPoint for x in shapes):  # pylint: disable=unidiomatic-typecheck
        return None, False
    # Each Coordinate read once: (longitude, latitude, z, m)
    read = [
        (x.longitude, x.latitude, x.z, x.m)
        for x in (shape.coordinate for shape in shapes)  # type: ignore[attr-defined]
    ]
    columns = list(zip(*read)) if read else [(), (), (), ()]
    extra = []
    for values in columns[2:]:
        with_value = len(values) - values.count(None)
        if with_value not in (0, len(values)):
            return None, True
        extra.append(np.array(values, dtype=np.float64) if with_value else None)
    return PointStore(
        np.array(columns[0], dtype=np.float64),
        np.array(columns[1], dtype=np.float64),
        *extra,
    ), True


def list_table(shapes: Sequence[BaseShape]) -> 'ListTable':
    """
    The table of a collection built from shapes: a light table of each
    shape's own properties (without the times its properties carry), the
    times, and the point store where every shape is a GeoPoint
    """
    changes = in_place_changes()
    data = LightTable.from_rows([x._properties for x in shapes])  # pylint: disable=protected-access
    times = (
        _TimeColumns.from_intervals([x.dt for x in shapes]) if shapes
        else _TimeColumns.untimed(0)
    )
    store, points = _point_store(shapes)
    return ListTable(data, times, store, points, changes, {})


def table_of(fc: Any) -> 'ListTable':
    """
    The table of fc, a collection built from a list of shapes: the one it
    keeps (fc._list_table), built again where a shape has been changed in
    place since it was built (a deprecated inplace method, which the shapes
    still allow), so it always holds what the shapes hold
    """
    table = fc._list_table  # pylint: disable=protected-access
    if table.changes != in_place_changes():
        del fc.__dict__['_list_table']
        table = fc._list_table  # pylint: disable=protected-access
    return table


class ListTable(NamedTuple):
    """
    The table of a collection built from a list of shapes: its shapes'
    properties as a light table, their times, and their points where every
    shape is a GeoPoint (all with Z or none, and the same for M; None
    otherwise, with points telling which)
    """

    data: LightTable
    times: _TimeColumns
    store: Optional[PointStore]
    # Whether every shape is a GeoPoint
    points: bool
    # in_place_changes() when it was built
    changes: int
    # Columns already converted for a frame tool, by tool and column name,
    # kept so a second output reuses them (see _polars_io.light_columns)
    converted: Dict[str, Dict[str, Any]]

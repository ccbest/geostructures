"""
as_frame: a collection with its data moved to another holder, and the table
of a collection built from a list of shapes.

A collection's data is held in one of three ways: geostructures' own light
table (or, for a collection built from a list of shapes, the shapes'
properties), a Polars frame (eager or lazy) or a pandas frame. as_frame gives
a collection of the same class with the data in the holder asked for
(STEP-3.md section 4.5):

    from                light       polars                  pandas
    a list, or light    itself      the table into Polars   the table into pandas
    Polars              light table itself                  converted
    Polars lazy         collected,  itself                  collected, then
                        then light                          converted
    pandas              light table converted               itself

Only the data changes holder: the shapes and the time columns are held as the
collection had them, so every shape and time is unchanged. What holds the
shapes beside a frame depends on what they are:

    points alone, all with Z (and M) or none    one point store (LazyPoints)
    anything else, in any mix                   the array stores (LazyStored)

A list's are made from its shapes, and those of a collection holding Shapely
geometries from these, creating no shape. A shape no array gives back exactly (a
user's subclass, one with a NaN Z) is held as itself, with its own properties.
A collection of the first kind moved into Polars or pandas takes pipe; one of the
second does not in this version, nor does one held in the light table.
"""

__all__ = ['FRAME_TOOLS', 'NoFrameError', 'as_frame', 'check_tool', 'no_frame_hint']

from typing import Any, Dict, Optional, Tuple

import numpy as np

from geostructures import _pandas_io, _polars_io
from geostructures._frame_calls import _calls, _state, collected, holding, not_piped
from geostructures._light_table import LightTable
from geostructures._list_table import table_of
from geostructures._shapely_io import LazyPoints, LazyShapes, _same_values, _Source, times_followed
from geostructures._shapely_stores import stored_from_shapely
from geostructures._stored_in_place import followed
from geostructures._stored_shapes import LazyStored, StoredGeometry, geometry_of
from geostructures._tables_out import _data_rows
from geostructures.time import _TimeColumns
from geostructures.utils.conditional_imports import import_optional

# The holders as_frame takes, by name
FRAME_TOOLS = ('light', 'polars', 'pandas')

# The collection's methods that change a Polars frame's kind
_LAZY_NAMES = ('collect', 'lazy')

# Each frame tool's adapter: held_from_light, held_from_frame, light_from_held
_ADAPTERS: Dict[str, Any] = {'polars': _polars_io, 'pandas': _pandas_io}


def check_tool(tool: str) -> None:
    """Raise ValueError unless tool is one of FRAME_TOOLS"""
    if tool not in FRAME_TOOLS:
        raise ValueError(
            f"as_frame takes {', '.join(map(repr, FRAME_TOOLS[:-1]))} or {FRAME_TOOLS[-1]!r}, "
            f'not {tool!r}'
        )


def no_frame_hint(fc: Any, name: str) -> Optional[str]:
    """
    For the error fc.name gives where fc holds no frame: what to do instead,
    as_frame, unless that is for pipe and pipe does not take its shapes. None
    where no installed tool's frame has the name (a typo, say)
    """
    if name in _LAZY_NAMES:
        tools = ['polars']
    else:
        tools = [x for x in ('polars', 'pandas') if _ADAPTERS[x].frame_has(name)]
    if not tools:
        return 'install geostructures[polars] or geostructures[pandas] to use one' if name == 'pipe' else None
    hint = 'use ' + ' or '.join(f'fc.as_frame({x!r})' for x in tools) + ' first'
    if name in _LAZY_NAMES:
        return hint
    refused = not_piped(fc._shapes)  # pylint: disable=protected-access
    if refused is not None:
        return refused
    return hint if name == 'pipe' else f"{hint}, and run the frame's methods through pipe"


class NoFrameError(AttributeError):
    """
    The error for what needs a frame, on a collection holding none: pipe,
    collect and lazy, and (as the AttributeError it is) a name the collection
    does not have. Where a frame tool's DataFrame has the name, the message
    says what to do instead (no_frame_hint), worked out only when it is read,
    so a hasattr() probe costs nothing more
    """

    def __init__(self, fc: Any, name: str):
        super().__init__(f'{type(fc).__name__!r} object has no attribute {name!r}', name=name, obj=fc)

    def __str__(self) -> str:
        hint = no_frame_hint(self.obj, self.name)  # type: ignore[arg-type]
        if self.name == 'pipe' or self.name in _LAZY_NAMES:
            return f'{self.name}() needs a frame, and this {type(self.obj).__name__} holds none; {hint}'
        message = super().__str__()
        if hint is None:
            return message
        return f'{message} (it holds no frame; {hint})'


def _geometry(shapes: LazyShapes) -> Tuple[StoredGeometry, _TimeColumns]:
    """
    The coordinates of shapes, held in stores or as Shapely geometries, in
    stores, and their times: of a shape created and changed in place since
    (which is deprecated), as it is now
    """
    if isinstance(shapes, LazyStored):
        return shapes.settled().geometry, shapes.time_columns()
    stored = stored_from_shapely(shapes.geometries)
    if not isinstance(stored, LazyStored):
        # One of them cannot be made into a shape: the error says why
        return geometry_of(list(shapes)), shapes.time_columns()
    created = {row: shapes[row] for row in np.flatnonzero(shapes.created()).tolist()}
    objects = stored.geometry.objects()
    changed = [row for row, x in created.items() if objects[row] or not stored.geometry.holds(row, x)]
    return (
        stored.geometry.replaced(changed, [created[row] for row in changed]),
        times_followed(shapes.time_columns(), created),
    )


def _stored_data(shapes: LazyShapes) -> LightTable:
    """The properties of shapes, held in stores or as Shapely geometries, as the light table a list of them has"""
    source = shapes._source  # pylint: disable=protected-access
    held = source.properties
    if isinstance(shapes, LazyStored) and isinstance(held, LightTable) and all(
        _same_values(x._properties, held[row]) for row, x in source.shapes.items()  # pylint: disable=protected-access
    ):
        return held.used().narrowed()
    return LightTable.from_rows(_data_rows(shapes)[0])


def _no_frame_parts(fc: Any) -> Tuple[LightTable, _Source, Optional[Dict[str, Dict[str, Any]]]]:
    """
    The data of a collection holding no frame, as a light table, a source
    holding its shapes and times (the source's names and crs, for a
    collection of points taken out of a frame into the light table), and for a
    list, its table's converted columns (ListTable.converted)
    """
    shapes = followed(fc)
    if isinstance(shapes, LazyPoints):
        source = shapes._source  # pylint: disable=protected-access
        data = source.properties
        if not isinstance(data, LightTable):
            data = LightTable.from_rows([x or {} for x in data])
        return data, source, None

    held: Optional[StoredGeometry]
    if isinstance(shapes, LazyShapes):
        held, times = _geometry(shapes)
        data, converted = _stored_data(shapes), None
        points = held.point_store()
    else:
        table = table_of(fc)
        data, times, converted, points = table.data, table.times, table.converted, table.store
        held = geometry_of(shapes) if points is None else None
    return data, _Source(held if points is None else points, times, data), converted


def as_frame(fc: Any, tool: str) -> Any:
    """See CollectionBase.as_frame"""
    check_tool(tool)
    if tool != 'light':
        import_optional(tool)

    cls: Any = type(fc)
    source = _state(fc)
    if source is None:
        if tool == 'light':
            return fc
        data, source, converted = _no_frame_parts(fc)
        return cls._from_shapes(holding(source, _ADAPTERS[tool].held_from_light(data, converted)))

    calls = _calls(source)
    held = calls.tool.lower()
    if held == tool:
        return fc
    if calls.lazy:
        fc = collected(fc)
        source = _state(fc)
        assert source is not None
    rows = source.properties
    data = _ADAPTERS[held].light_from_held(rows) if tool == 'light' else _ADAPTERS[tool].held_from_frame(rows)
    return cls._from_shapes(holding(source, data))

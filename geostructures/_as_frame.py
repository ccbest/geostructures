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

Only the data changes holder: the point store and the time columns are the
ones the collection had (a list's are built from its shapes, see
list_table), so every point and time is unchanged. A collection moved into
Polars or pandas takes pipe; one held in the light table does not.
Frames hold points only in this version, so a collection holding other
shapes stays a list.
"""

__all__ = ['FRAME_TOOLS', 'NoFrameError', 'as_frame', 'check_tool', 'no_frame_hint']

from typing import Any, Dict, Optional, Tuple

from geostructures import _pandas_io, _polars_io
from geostructures._frame_calls import _calls, _state, collected
from geostructures._light_table import LightTable
from geostructures._list_table import list_table, table_of
from geostructures._shapely_io import LazyPoints, LazyShapes, _Source
from geostructures._stored_in_place import followed
from geostructures.structures import GeoPoint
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
    as_frame where fc holds only points. None where no installed tool's
    frame has the name (a typo, say)
    """
    if name in _LAZY_NAMES:
        tools = ['polars']
    else:
        tools = [x for x in ('polars', 'pandas') if _ADAPTERS[x].frame_has(name)]
    if not tools:
        return 'install geostructures[polars] or geostructures[pandas] to use one' if name == 'pipe' else None
    shapes = fc._shapes  # pylint: disable=protected-access
    if isinstance(shapes, LazyPoints):
        points = True
    elif isinstance(shapes, LazyShapes):
        points = all(x == 'GeoPoint' for x in shapes.type_names())
    else:
        points = all(type(x) is GeoPoint for x in shapes)  # pylint: disable=unidiomatic-typecheck
    if points:
        return 'use ' + ' or '.join(f'fc.as_frame({x!r})' for x in tools) + ' first'
    if name == 'pipe':
        return (
            'pipe takes points only in this version, and it holds other shapes (lines, polygons '
            'and the rest are to follow); use to_polars() or to_pandas() for a table of it'
        )
    return (
        'frames hold points only in this version, and it holds other shapes; '
        'use to_polars() or to_pandas() for a table of it'
    )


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
        return f"{message} (it holds no frame; {hint}, and run the frame's methods through pipe)"


def _not_points(fc: Any, tool: str) -> ValueError:
    """The error for as_frame(tool) on a collection that is not all points"""
    return ValueError(
        f"as_frame({tool!r}): frames hold points only in this version, and this "
        f'{type(fc).__name__} holds other shapes. Use to_polars() or to_pandas() '
        'for a table of it.'
    )


def _unstored(fc: Any, tool: str) -> ValueError:
    """The error for as_frame(tool) on points that do not all have Z (or M), nor all lack it"""
    return ValueError(
        f'as_frame({tool!r}): some of the points have Z (or M) values and others do '
        'not; a frame holds points that all have them or all lack them.'
    )


def _no_frame_parts(fc: Any, tool: str) -> Tuple[LightTable, _Source, Optional[Dict[str, Dict[str, Any]]]]:
    """
    The data of a collection holding no frame, as a light table, a source
    holding its points and times (the source's names and crs, for a
    collection taken out of a frame into the light table), and for a list,
    its table's converted columns (ListTable.converted)
    """
    shapes = followed(fc)
    if isinstance(shapes, LazyPoints):
        source = shapes._source  # pylint: disable=protected-access
        data = source.properties
        if not isinstance(data, LightTable):
            data = LightTable.from_rows([x or {} for x in data])
        return data, source, None

    if isinstance(shapes, LazyShapes):
        if any(x != 'GeoPoint' for x in shapes.type_names()):
            raise _not_points(fc, tool)
        table = list_table(list(shapes))
    else:
        table = table_of(fc)
    if table.store is None:
        raise _unstored(fc, tool) if table.points else _not_points(fc, tool)
    return table.data, _Source(table.store, table.times, table.data), table.converted


def _holding(fc: Any, source: _Source, data: Any) -> Any:
    """A collection of fc's class holding source's points, times, names and crs, with data"""
    points = LazyPoints._from_stores(  # pylint: disable=protected-access
        source.geometries, source.times, data, source.columns, source.crs
    )
    points._source.series = source.series  # pylint: disable=protected-access
    return type(fc)._from_shapes(points)  # pylint: disable=protected-access


def as_frame(fc: Any, tool: str) -> Any:
    """See CollectionBase.as_frame"""
    check_tool(tool)
    if tool != 'light':
        import_optional(tool)

    source = _state(fc)
    if source is None:
        if tool == 'light':
            return fc
        data, source, converted = _no_frame_parts(fc, tool)
        return _holding(fc, source, _ADAPTERS[tool].held_from_light(data, converted))

    calls = _calls(source)
    held = calls.tool.lower()
    if held == tool:
        return fc
    if calls.lazy:
        fc = collected(fc)
        source = _state(fc)
        assert source is not None
    rows = source.properties
    if tool == 'light':
        return _holding(fc, source, _ADAPTERS[held].light_from_held(rows))
    return _holding(fc, source, _ADAPTERS[tool].held_from_frame(rows))

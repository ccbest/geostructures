"""
The warning classes geostructures gives, so that they can be filtered by
class, as pandas has pandas.errors:

    import warnings
    from geostructures.errors import FrameDroppedWarning

    warnings.simplefilter('error', FrameDroppedWarning)

Errors are Python's own types (ValueError, TypeError, AttributeError), each
with a message saying what to do instead.
"""

__all__ = [
    'ColumnRenamedWarning', 'FrameDroppedWarning',
]


class ColumnRenamedWarning(UserWarning):
    """
    A column geostructures writes to a table (to_polars, to_pandas: a time,
    a coordinate, geometry_type or geometry) has the name of one of the
    collection's data columns. The data column keeps its name, and
    geostructures' own is written as gs_<name>. Given once a session.
    """


class FrameDroppedWarning(UserWarning):
    """
    A shape was added to a collection holding a frame that cannot take it (its
    points cannot hold it, or it holds other shapes than points), so the
    collection no longer holds a frame: it builds every shape, holds a list of
    shapes from then on, and pipe does not run on it
    """

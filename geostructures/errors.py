"""
The warning classes geostructures gives, so that they can be filtered by
class, as pandas has pandas.errors:

    import warnings
    from geostructures.errors import TrackOrderWarning

    warnings.simplefilter('error', TrackOrderWarning)

Errors are Python's own types (ValueError, TypeError, AttributeError), each
with a message saying what to do instead.
"""

__all__ = [
    'ColumnRenamedWarning', 'FrameDroppedWarning', 'NotACollectionWarning',
    'RowsRefusedWarning', 'TrackOrderWarning',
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
    A shape the frame's points cannot hold was added to a collection holding a
    frame, so the collection no longer holds a frame: it builds every shape,
    holds a list of shapes from then on, and takes no frame calls
    """


class NotACollectionWarning(UserWarning):
    """
    A frame call gave back a frame that is not the collection's rows: its
    '__row' column is gone or was changed (an aggregating select,
    pl.all().cast(...)). The tool's own frame is returned, without '__row',
    in place of a collection. Given too, with the call not applied, by a
    pandas call that changes the frame in place in the same way.
    """


class RowsRefusedWarning(UserWarning):
    """
    A frame call gave rows that have no point or time (a full or outer join,
    a shift), and was refused: the collection is returned, or left,
    unchanged. A lazy chain cannot be refused when it is called, and raises
    ValueError when its rows are first needed instead.
    """


class TrackOrderWarning(UserWarning):
    """
    A frame call on a Track gave rows that are not in time order (or rows
    without a time), so the result is a FeatureCollection, not a Track; the
    original track is unchanged. A call that changes a Track in place cannot
    change its class, so one that would leave it out of order is not
    applied, with this warning.
    """

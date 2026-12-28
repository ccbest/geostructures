"""
pipe hands a function the collection's data, times and points, and nothing
else: no name of geostructures' own is in the frame it sees, in the plan it
sees, or in anything a collection made by pipe shows or writes. On an eager
Polars, a lazy Polars and a pandas-held collection.
"""
# pylint: disable=protected-access
from datetime import datetime, timedelta, timezone
import re
import warnings

import numpy as np
import pytest

from geostructures import FeatureCollection, GeoPoint, Track
from tests.functions import handed_names

pl = pytest.importorskip('polars')
pd = pytest.importorskip('pandas')

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
KW = dict(lon_field='lon', lat_field='lat', time_start_field='t', time_end_field='t')
KINDS = ('eager', 'lazy', 'pandas')

# '__row', '__gs_lon', 'gs_row'...: any name with a leading double underscore or a gs_ prefix
_OURS = re.compile(r'__(?:row|gs)|\bgs_')


def _collection(kind, cls=FeatureCollection):
    ids = np.arange(5)
    data = {
        'id': ids, 'lon': ids * 1.5, 'lat': ids * 0.5,
        't': [T0 + timedelta(hours=int(i)) for i in ids], 'name': [f'p{i}' for i in ids],
    }
    if kind == 'pandas':
        return cls.from_pandas(pd.DataFrame(data), **KW)
    frame = pl.DataFrame(data).with_columns(pl.col('t').dt.replace_time_zone('UTC'))
    return cls.from_polars(frame.lazy() if kind == 'lazy' else frame, **KW)


def _shown(frame):
    """Everything a frame shows: its names, its text, its rows, and a plan's own text"""
    parts = [repr(frame)]
    if isinstance(frame, pl.LazyFrame):
        parts += [frame.explain(), frame.explain(optimized=False)]
        frame = frame.collect()
    parts += [str(frame), frame._repr_html_()]
    parts.append(repr(frame.to_dict('list') if isinstance(frame, pd.DataFrame) else frame.to_dict(as_series=False)))
    return '\n'.join(parts)


def _visible(fc):
    """Everything a user can see of a collection: what it shows, its shapes' data, and each output it writes"""
    parts = [repr(fc), fc._repr_html_(), repr(dir(fc)), repr(fc[:3].geoshapes), repr([x.properties for x in fc])]
    parts += [_shown(x) for x in (fc.to_polars(), fc.to_polars(lazy=True), fc.to_pandas())]
    return '\n'.join([*parts, repr(fc.to_geojson())])


_CALLS = {
    'unchanged': (lambda d: d, lambda d: d),
    'filtered and sorted': (
        lambda d: d.filter(pl.col('id') > 0).sort('name', descending=True),
        lambda d: d.query('id > 0').sort_values('name', ascending=False),
    ),
    'a new column': (lambda d: d.with_columns(x=1), lambda d: d.assign(x=1)),
    'a select': (lambda d: d.select('id', 'lon', 'lat', 't'), lambda d: d[['id', 'lon', 'lat', 't']]),
    'every column copied': (
        lambda d: d.with_columns(pl.all().name.suffix('_x')), lambda d: d.assign(**{f'{x}_x': d[x] for x in d}),
    ),
}


@pytest.mark.parametrize('cls', [FeatureCollection, Track])
@pytest.mark.parametrize('name', list(_CALLS))
@pytest.mark.parametrize('kind', KINDS)
def test_no_name_of_ours_in_anything_a_user_sees(kind, name, cls):
    seen = []

    def _function(d):
        seen.append(_shown(d))
        return _CALLS[name][kind == 'pandas'](d)

    fc = _collection(kind, cls)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        once = fc.pipe(_function)
        # On a chain still in its plan, and on one whose points are read
        twice = once.pipe(_function)
        pending = _shown(twice.to_polars(lazy=True)) if kind == 'lazy' else ''
        len(twice)
        third = twice.pipe(_function)
    for text in (*seen, pending, *map(_visible, (once, twice, third))):
        assert not _OURS.search(text), _OURS.search(text)
    assert len(seen) == 3


@pytest.mark.parametrize('kind', KINDS)
def test_the_function_is_handed_only_the_data_the_times_and_the_points(kind):
    ours = ['t', 'lon', 'lat'] if kind == 'pandas' else ['t', 'geometry_type', 'lon', 'lat']
    fc = _collection(kind)
    assert handed_names(fc) == ['id', 'name', *ours]
    if kind != 'pandas':
        assert handed_names(fc) == fc.to_polars().columns


@pytest.mark.parametrize('kind', ['eager', 'pandas'])
def test_a_shape_put_back_adds_no_columns(kind):
    # A shape's properties carry its time as datetime_start and datetime_end,
    # and may carry a point column's name; neither becomes a data column
    fc = _collection(kind)
    columns = handed_names(fc)
    fc[0] = fc[0]
    shape = fc[1]
    fc[1] = GeoPoint(shape.coordinate, dt=shape.dt, properties={**shape.properties, 'lon': 99.0})
    fc.append(GeoPoint(shape.coordinate, dt=shape.dt, properties=shape.properties))
    assert handed_names(fc) == columns
    assert fc[1].coordinate == shape.coordinate and fc[-1].properties == shape.properties

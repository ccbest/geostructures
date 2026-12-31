
# Geostructures

[![CI](https://github.com/ccbest/geostructures/actions/workflows/ci.yml/badge.svg)](https://github.com/ccbest/geostructures/actions/workflows/ci.yml)

A lightweight implementation of shapes drawn across a geo-temporal plane.

Geostructures makes it easy to:
* Define a variety of common shapes used for geospatial analysis
* Perform common geospatial and geometric calculations
* Convert to/from a variety of geospatial formats
* Temporally bound data by instant or interval
* Convert shapes and coordinates to/from geohashes

<img src="./static/display_img.PNG" alt="plotting" width="800" height="300"/>

### Installation

Geostructures is available on PYPI
```
$ pip install geostructures
```

#### Requirements

Geostructures aims to have as low overhead as possible, thus only requiring `numpy` for core 
functionality. 

Many optional features (listed below) will require additional packages. If you call any features
without the requirements installed, geostructures will raise an `ImportError` and give you 
the installation command needed to proceed.

#### Optional Requirements

We try to keep pace with all optional dependencies' most recent major versions, however
installing these dependencies using the below commands will ensure the correct version is used.

* `pip install geostructures[all]`
  * Install every optional dependency below

* `pip install geostructures[df]`
  * Add dataframe support for geopandas and pandas

* `pip install geostructures[pandas]`
  * Add support for reading pandas DataFrames into collections and writing them back (`from_pandas`, `to_pandas`), and running pandas code on them with `pipe` (pandas only, without geopandas)

* `pip install geostructures[polars]`
  * Add support for reading Polars DataFrames and LazyFrames into collections (`from_polars`, `to_polars`), and running Polars code on them with `pipe`

* `pip install geostructures[karney]`
  * Add support for Karney geodesic measures 

* `pip install geostructures[kml]`
  * Add KML read/write support using FastKML

* `pip install geostructures[h3]`
  * Add support for geohashing using Uber's H3 algorithm

* `pip install geostructures[mgrs]`
  * Add support for converting coordinates using the Military Grid Reference System (MGRS)  

* `pip install geostructures[proj]`
  * Add support for coordinate projection conversion

* `pip install geostructures[shapefile]`
  * Add support to reading/writing ESRI shapefiles

* `pip install geostructures[shapely]`
  * Add support for converting geostructures to/from shapely objects

### Overview

Geostructures provides a python interface for functionally defining various shapes drawn on a map. Unlike other 
libraries such as Shapely, these shapes retain their mathematical definitions rather than being simplified into N-sided polygons.

The shapes currently supported are:
* Boxes
* Circles
* Ellipses
* LineStrings
* Points
* Polygons
* Rings/Wedges

All shapes may optionally be temporally-bound using a specific datetime or a datetime interval.

Additionally, geostructures provides convenience objects for representing chronologically-ordered (`Track`) and unordered (`FeatureCollection`) collections of the above shapes.

## Quick Start

For an interactive introduction, please review our collection of [Jupyter notebooks](./notebooks).

#### Working with Coordinates
Geostructures uses WGS84 (EPSG4326) for all operations, but supports conversion to and from 
a variety of coordinate formats. Z and M values are supported and will be preserved when converting
to formats that support them (e.g. ESRI shapefile).

**Note**: Geostructures represents coordinates in (longitude, latitude) order.
```python
from geostructures import *

coord = Coordinate(
  longitude=-0.154092,
  latitude=51.539865
)

coord.to_float()    # (-0.154092, 51.539865)
coord.to_str()      # ('-0.154092', '51.539865')

# Degrees, Minutes, Seconds
coord.to_dms()
coord.from_dms((0, 9, 14.7312, 'W'), (51, 32, 23.514, 'N'))

# Quadrant, Degrees, Minutes, Seconds
coord.to_qdms()
coord.from_qdms('W000091473', 'N51322351')

# Non-WGS84 Projection
coord.to_projection('EPSG:27700')
coord.from_projection(-16.01032599998871, -6.869540999992751, 'EPSG:27700')

# Military Grid Reference System (MGRS) (requires geostructures[mgrs])
coord.to_mgrs()
coord.from_mgrs('30UXC9735113702')

# Add Z and M values
coord = Coordinate(
  longitude=-0.154092,
  latitude=51.539865,
  z=100,
  m=200
)
```

#### Creating GeoShapes
```python
from geostructures import *

box = GeoBox(
    Coordinate(-0.154092, 51.539865),   # Northwest corner
    Coordinate(-0.140592, 51.505665),   # Southeast corner
)

circle = GeoCircle(
    Coordinate(-0.131092, 51.509865),   # centerpoint
    radius=500, 
)

ellipse = GeoEllipse(
    Coordinate(-0.093092, 51.529865),   # centerpoint
    semi_major=1_000,                   # The distance between the centerpoint and the furthest point along the circumference
    semi_minor=250,                     # The distance between the centerpoint and the closest point along the circumference
    rotation=45,                        # The angle of rotation (between 0 and 360)
)

ring = GeoRing(
    Coordinate(-0.116092, 51.519865),   # centerpoint
    inner_radius=800,
    outer_radius=1000,
    properties={"name": "ring"}
)

# Same as a ring, but with a min/max angle
wedge = GeoRing(
    Coordinate(-0.101092, 51.514865),   # centerpoint
    inner_radius=300,
    outer_radius=500,
    angle_min=60,                       # The minimum angle of the wedge
    angle_max=190,                      # The maximum angle of the wedge
)

linestring = GeoLineString(
    [
        Coordinate(-0.123092, 51.515865), Coordinate(-0.118092, 51.514665), Coordinate(-0.116092, 51.514865),
        Coordinate(-0.116092, 51.518865), Coordinate(-0.108092, 51.512865)
    ],
)

point = GeoPoint(
    Coordinate(-0.116092, 51.519865), 
)

polygon = GeoPolygon(
    [
        Coordinate(-0.116092, 51.509865), Coordinate(-0.111092, 51.509865), 
        Coordinate(-0.113092, 51.506865), Coordinate(-0.116092, 51.509865)  # Note that the last coordinate is the same as the first
    ],
)
```

#### Cutting Holes
Holes are defined using GeoShapes and can be cut from any individual shape (on its own or as a component of a multishape)
```python
from geostructures import *

circle = GeoCircle(
    Coordinate(-0.131092, 51.509865), 
    radius=500, 
    holes=[
        GeoCircle(Coordinate(-0.131092, 51.509865), 250)
    ]
)

```

#### Defining Properties
You can attach whatever properties you want to any shape. Where supported (e.g. GeoJSON and shapefiles), these
properties will remain with the shape when you convert it to a different format.
```python
from geostructures import *

# You can define properties upon instantiation
point = GeoPoint(
    Coordinate(-0.116092, 51.519865), 
    properties={
        'example': 'property'
    }
)

# Or at any time afterwards. Shapes are immutable, so this returns a new
# shape (in-place modification is deprecated)
point = point.set_property(
    'example',      # The property key
    2,              # The property value
    inplace=False
)

```

#### Creating MultiShapes
Multishapes are treated as lists of GeoShapes (of their corresponding type) and can be assigned 
properties/holes/time bounds in the same way.

```python
from geostructures import *

# Multipolygons 
multipolygon = MultiGeoPolygon(
    [
        GeoCircle(Coordinate(-0.131092, 51.509865), 500),
        GeoBox(Coordinate(-0.154092, 51.539865), Coordinate(-0.140592, 51.505665))
    ],
    dt=...,
    properties=...,
)

multipoint = MultiGeoPoint(
    [
        GeoPoint(Coordinate(-0.154092, 51.539865)),
        GeoPoint(Coordinate(-0.140592, 51.505665))
    ],
    dt=...,
    properties=...,
)

multilinestring = MultiGeoLineString(
    [
        GeoLineString([Coordinate(-0.154092, 51.539865), Coordinate(-0.140592, 51.505665), ...]),
        GeoLineString([Coordinate(-0.116092, 51.518865), Coordinate(-0.108092, 51.512865), ...]),
    ],
    dt=...,
    properties=...,
)
```

#### Geometric Operations
Geostructures isn't a replacement for shapely (see conversion to shapely below), however supports 
many geometric operations.

```python
from datetime import datetime
from geostructures import *

circle = GeoCircle(Coordinate(-0.131092, 51.509865), radius=500, dt=datetime(2020, 1, 1))
ellipse = GeoEllipse(Coordinate(-0.093092, 51.529865), semi_major=1_000, semi_minor=250, rotation=45,
                     dt=datetime(2020, 1, 1))

# True/False, do these shapes intersect?
circle.intersects(ellipse)  # Both temporally and spatially
circle.intersects_shape(ellipse)  # Only spatially

# True/False, does the circle fully contain the ellipse?
circle.contains(ellipse)  # Both temporally and spatially
circle.contains_shape(ellipse)  # Only spatially

# Return the rectangle that circumscribes this shape (as a GeoBox)
circle.circumscribing_rectangle()

# Return the circle that circumscribes this shape (as a GeoCircle)
ellipse.circumscribing_circle()

# Get the xmin, xmax, ymin, ymax of this shape
circle.bounds

# Get the area of this shape in meters squared (requires pyproj)
circle.area

# Get the volume of this shape in meters squared seconds (requires pyproj)
circle.volume

# Get the coordinates that define this shapes outer shell
circle.bounding_coords()  # default 36 bounding points
circle.bounding_coords(k=360)  # or define the number of points to increase/decrease precision

# Get a list of all the linear rings that comprise this shape (includes holes)
circle.linear_rings()  # Also accepts k

# Return the convex hull as a GeoPolygon (only for multi-shapes and collections)
multishape = MultiGeoPolygon([circle, ellipse])
multishape.convex_hull()  # Also accepts k
```

#### Converting Between Formats
All objects can be converted to/from most common geospatial formats.
```python
from geostructures import *
from geostructures.collections import FeatureCollection

polygon = GeoPolygon(
    [
        Coordinate(-0.116092, 51.509865), Coordinate(-0.111092, 51.509865), 
        Coordinate(-0.113092, 51.506865), Coordinate(-0.116092, 51.509865)
    ]
)

# GeoJSON
polygon.to_geojson()
polygon.from_geojson( { a geojson object } )

# Well-Known Text (WKT)
polygon.to_wkt()
polygon.from_wkt( '<a wkt polygon string>' )

# Python Shapely
polygon.to_shapely()
polygon.from_shapely( a shapely polygon )

# FastKML
from fastkml import KML
k = KML()  # also works with fastkml.Folder
k.append(polygon.to_fastkml_placemark())
polygon.from_fastkml_placemark(k.features[0])

# Read any KML/KMZ source into a FeatureCollection. parse_kml auto-detects the
# input: a .kml/.kmz file path, a raw KML string or bytes, raw KMZ bytes, or an
# in-memory fastkml object.
from geostructures.parsers import parse_kml
parse_kml('/path/to/file.kml')      # or a .kmz
parse_kml('<kml>...</kml>')         # raw KML document
parse_kml(k)                        # an in-memory fastkml object

# serialize_kml is the inverse: write a collection (or a single shape) back out.
# KML vs KMZ is inferred from the file extension; pass kmz=True/False to override.
from geostructures.serializers import serialize_kml
serialize_kml(polygon, '/path/to/file.kml')   # plain KML
serialize_kml(polygon, '/path/to/file.kmz')   # zipped KMZ
serialize_kml(polygon)                         # returns bytes (no file written)

# The parsers/serializers modules mirror each other across {geojson, wkt, kml, shapefile}.
# Each serialize_* returns the serialized form when no file is given, or writes to a
# path / file-like when one is. (Text formats return str; kml/shapefile return bytes.)
from geostructures.parsers import parse_geojson, parse_wkt, parse_shapefile
from geostructures.serializers import serialize_geojson, serialize_wkt, serialize_shapefile

collection = FeatureCollection([polygon])

serialize_geojson(collection)                       # -> JSON string (indent=... to pretty-print)
serialize_geojson(collection, '/path/to/file.geojson')
parse_geojson(serialize_geojson(collection))

serialize_wkt(polygon)                              # -> 'POLYGON ((...))'  (single shape only)
parse_wkt(serialize_wkt(polygon))

serialize_shapefile(collection, '/path/to/file.zip')  # zip-archived shapefile set
parse_shapefile('/path/to/file.zip')

# Collections (and Tracks) of shapes have additional supported formats

# Creates a geopandas DataFrame
collection.to_geopandas()
collection.from_geopandas( a geopandas DataFrame )

# Creates a Polars or pandas DataFrame (see "Polars and pandas tables" below)
collection.to_polars()
collection.from_polars( a polars DataFrame or LazyFrame, lon_field=..., lat_field=... )
collection.to_pandas()
collection.from_pandas( a pandas DataFrame, lon_field=..., lat_field=... )

# Creates a GeoJSON FeatureCollection
collection.to_geojson()
collection.from_geojson( { a geojson featurecollection } )

# Read/Write a FeatureCollection to an ESRI Shapefile
from zipfile import ZipFile
with ZipFile('shapefile_name.zip', 'w') as zfile:
    collection.to_shapefile(zfile)

collection.from_shapefile('shapefile_name.zip')

# Shapefiles may contain multiple feature layers, so you can control which ones get read 
collection.from_shapefile('shapefile_name.zip', read_layers=['layer1', 'layer2'])
```

#### Polars and pandas tables
`to_polars()` writes a collection out as a Polars `DataFrame`, and `to_pandas()` as a pandas
`DataFrame` (`pip install geostructures[polars]` or `geostructures[pandas]`). The columns come
in this order: the data columns, then the times (under the source's names, with their zone, or
`datetime_start` and `datetime_end` where it had none; a column used for both is written once),
then the geometry.

```python
from datetime import datetime, timezone
import polars as pl
from geostructures import FeatureCollection

df = pl.DataFrame({
    'vessel': ['a', 'a', 'b', 'b'],
    'speed': [3.0, 7.5, 12.0, 0.5],
    'lon': [-0.12, -0.11, -0.10, -0.09],
    'lat': [51.50, 51.51, 51.52, 51.53],
    't': [datetime(2025, 1, 1, h, tzinfo=timezone.utc) for h in range(4)],
})
fields = dict(time_start_field='t', time_end_field='t', lon_field='lon', lat_field='lat')
fc = FeatureCollection.from_polars(df, **fields)

fc.to_polars().columns                       # ['vessel', 'speed', 't', 'geometry_type', 'lon', 'lat']
fc.to_polars().select(df.columns).equals(df) # True
fc.to_polars(geometry_as='wkt').columns      # ['vessel', 'speed', 't', 'geometry']
fc.to_pandas()['geometry'][0]                # 'POINT(-0.12 51.5)'
FeatureCollection.from_polars(fc.to_polars(), **fields) == fc   # True
```

- **Polars, `geometry_as='geostructures'`** (the default) writes `geometry_type`, a `pl.Enum` of
  geostructures' shape class names, then the longitude and latitude under the source's names
  (`longitude` and `latitude` where it had none, or was read with `crs=`), then `z` and `m` where
  the points have them. In this version it writes points only; a collection holding other shapes
  raises `ValueError` and points you to `geometry_as='wkt'`.
- **`geometry_as='wkt'`** writes one `geometry` column, each row the shape's `to_wkt()`, for
  every kind of shape. **pandas output is always WKT**, points included.
- `return_geometry=False` leaves the geometry out, `include_properties=[...]` chooses the data
  columns and their order, and `crs=` projects the coordinates or the WKT.
- `to_polars(lazy=True)` gives a `LazyFrame`. From a collection read from a `LazyFrame` with no
  `pipe` called on it, and nothing converted on the way in (no `crs=`, no WKT output, no
  coordinates wrapped into range, no times converted or with gaps, no subset), that is the
  source's own plan, so nothing runs and a later filter reaches the source. Where geostructures
  has to add its own columns to the plan, it first checks that the plan still gives the
  collection's rows in order, and raises `ValueError` if it does not (a `unique()` without
  `maintain_order`, for instance).
- A column geostructures writes whose name a data column already has is written as
  `gs_<name>` (then `gs_<name>_1`, ...), with a `ColumnRenamedWarning` once a session, and the
  data column keeps its name. `from_polars` and `from_pandas` read a `gs_<name>` column beside a
  `<name>` column as geostructures' own, so round trips don't add a prefix each time. That
  goes for a frame of your own too: one with both `lon` and `gs_lon` columns reads `gs_lon` as
  the longitude.

**Reading them back.** `from_polars` and `from_pandas` recognise `geometry_type` and don't keep
it as a property; every row must be `'GeoPoint'` in this version. A text `geometry_type` column
that is not one of geostructures' shape class names (a GIS export's own `'Point'`, for instance)
raises `ValueError` asking you to rename or drop it. Columns `z` and `m` after `geometry_type`
are the points' Z and M; before it they stay data. A `geometry` column of WKT points is read as
the points when the frame has no longitude and latitude columns, and comes back as `longitude`
and `latitude` on the next `to_polars()`. Through WKT, coordinates come back within 1e-12
degrees rather than bit for bit.

#### What holds a collection's data
Every collection keeps its points, its times and its data (the properties) in one of four
holders. Which one depends on how it was made, and `as_frame` moves it from one to another.
Reading only points no longer builds a `GeoPoint` for each row: the coordinates and times are
kept as arrays, and each shape is built the first time it is asked for (`fc[0]`, iterating, a
geostructures method that needs shapes). A shape built that way equals the one the reader built
before, with the same `dt` and `properties`, values and types.

| Made by | Holds its data in | Takes `pipe` |
|---|---|---|
| `FeatureCollection([...])`, `Track([...])` | the list of shapes | no |
| `from_polars` (a `DataFrame` or a `LazyFrame`) | that Polars frame | yes |
| `from_pandas` | that pandas frame | yes |
| `from_geopandas`, all points | a pandas frame of the attribute columns | yes |
| `from_geojson`, all points | geostructures' own light table | no |
| `from_shapefile`, all points | geostructures' own light table | no |
| `from_shapely`, `from_ragged_array`, all points | the coordinates alone (they carry no data) | no |
| `from_fastkml_folder`, `parse_kml` | the list of shapes | no |
| `from_geojson`, `from_shapefile`, `from_fastkml_folder`, given lines, polygons or a mix | the list of shapes, read shape by shape as before | no |
| `from_ragged_array`, `from_shapely`, given any other shapes or a mix | the coordinates alone, as arrays ([below](#how-a-collection-holds-its-shapes)) | no |
| `from_geopandas`, given any shapes not above or a mix | the source's geometries, each shape built when first asked for, as before | no |

"All points" is decided per file (per archive for a shapefile): every feature a point, all with
Z or all without (and the same for M in a shapefile). One line or polygon anywhere and the whole
source is read exactly as before. A `from_geopandas`
frame with all points also takes pandas code through `pipe`, and `fc['speed']`;
a later change to the GeoDataFrame never reaches the collection, and a `pipe` on the
collection never changes the GeoDataFrame.

**When warnings appear.** A point has no warnings of its own, so reading only points warns
exactly where it did before: a time with no zone still gives its one-time "UTC assumed" warning
during the read. A GeoJSON, shapefile or KML source with other shapes builds them during the
read, so a ring closed or flipped ("Polygon violates the right hand rule") still warns during
the read. `from_geopandas` builds such shapes when each is first asked for, as
before, so their warnings appear then. (`from_shapely` and `from_ragged_array` close and flip
rings as they read them, without a warning, except that `from_shapely` builds a shape with a NaN Z or M
during the read, so a clockwise ring of one still warns.)

**`as_frame`.** `fc.as_frame('light' | 'polars' | 'pandas')` gives a new collection of the
same class (a `Track` stays a `Track`) with its data in that holder; the original is unchanged
and the shapes and times never change. It takes shapes of every type, in any mix, and builds none of
them. Only a collection of points held in Polars or pandas takes `pipe`, so `as_frame` is the way into
it for the others. `from_geojson`, `from_shapefile`,
`from_fastkml_folder` and the two constructors also take the same choice as a keyword
(`as_frame='light'` is the default):

```python
gj = fc.to_geojson()                                      # the four points above
light = FeatureCollection.from_geojson(gj)
light.pipe(lambda d: d.sort('speed'))                     # AttributeError: pipe() needs a frame, ... use fc.as_frame('polars') or fc.as_frame('pandas') first
light.as_frame('polars').pipe(lambda d: d.filter(pl.col('speed') > 5))['speed'].to_list()  # [7.5, 12.0]
FeatureCollection.from_geojson(gj, as_frame='pandas').pipe(lambda d: d.query('speed > 5'))['vessel'].tolist()  # ['a', 'b']
light.as_frame('pandas')[0] == light[0]                   # True
```

| From | `'light'` | `'polars'` | `'pandas'` |
|---|---|---|---|
| a list of shapes, or the light table | itself | a Polars frame of the properties | a pandas frame of the properties |
| Polars | the light table | itself | converted |
| Polars, lazy | collected, then the light table | itself | collected, then converted |
| pandas | the light table | converted | itself |

- After `'polars'` or `'pandas'` the frame is the data: `fc[i].properties` shows a column a
  `pipe` added. A property some shapes lack is a missing value in the frame
  (`None` in a text column, which pandas 3 then holds as `object`).
- Column names the source had (`lon`, `t`...) are kept between Polars and pandas; a collection
  built from shapes uses `longitude`, `latitude`, `datetime_start` and `datetime_end`.
- A lazy collection is collected first for `'light'` and `'pandas'`, with the same row-order
  check as `collect()`.
- With any shape but a point in it (or points where some have Z and some not), a collection in a
  frame can be filtered, sliced, copied, pickled and written as any other, and `fc['speed']` reads a
  column. **It does not take `pipe` in this version**, which raises `ValueError`. Removing shapes keeps
  the frame; adding one leaves a list of shapes and no frame, with a `FrameDroppedWarning`. Both are to
  follow. A filter that leaves only points gives a collection that takes `pipe`.
- A shape that arrays can't hold exactly (one of a class of your own, say) is kept as it is, with its own
  `properties`.
- A wrong name raises `ValueError: as_frame takes 'light', 'polars' or 'pandas', not 'arrow'`; a
  tool that is not installed raises `ImportError` naming `geostructures[polars]` or
  `geostructures[pandas]`.
- A collection built from a list of shapes keeps the table that the first `to_polars()`,
  `to_pandas()` or `as_frame()` builds, so later calls are quicker. It is dropped when the
  collection is changed in place. Before `as_frame`, `fc[i]` is still the very shape you gave.

**Every reader into every writer.** Whatever holds a collection, each writer gives the same
output it gives for the same collection built from a list of shapes. Where a combination can't
work yet, it raises rather than giving something else:

| | Points (with or without Z) | Lines, polygons, a mix |
|---|---|---|
| as read, or after `as_frame('light')`, into every writer | works | works, except `to_polars(geometry_as='geostructures')`, which raises and names `'wkt'` |
| `as_frame('polars')` / `as_frame('pandas')` | works, into every writer | the same as the row above |
| `from_polars` / `from_pandas` of a table geostructures wrote | reads both forms back | WKT other than points raises: only points are read from WKT |
| `Track.from_shapely` / `Track.from_ragged_array` | `ValueError`: these sources hold no times | the same |

What a format can't hold is lost on the way through it, as before: KML gives every property
back as text, and shapely and ragged arrays keep no properties or times. A property some shapes lack is `None` once the
data is in a frame, and absent in the light table. (In a pandas frame it is `NaN` in a column of floats or of
categories and `NaT` in one of times, which hold no `None`, and `NaN` for any property a shape added later lacks.)

**Speed.** On the test machine, reading 1M points is 3 to 7 times faster than building each as it is read
(`from_geojson` 22 s to 7 s, `from_shapefile` 39 s to 8 s, `from_geopandas` 2.2 s to 0.3 s),
and the collection takes about 15 % of the memory. `to_polars()` on 11M Polars-held points
takes a few milliseconds instead of over a minute, because Polars shares the held columns
rather than copying them; pandas-held, it takes under a second.

#### How a collection holds its shapes
A collection can hold every type of shape at once, and each stays what it is: a circle is a centre
and a radius, never a polygon. Shapes read as arrays are held as arrays. A shape object is built only when
something needs it, and equals the one its constructor gives.

`from_shapely` holds every geometry this way, whatever the mix, and `from_ragged_array` its lines, polygons
and multi-shapes; most readers do so for a source of only points (the table above says which). **In this
version no reader gives boxes, circles, ellipses or rings as arrays** (Shapely has only their outlines,
which are polygons): those are held so once you add them to a collection already held as arrays. Reading
lines, polygons and mixes as arrays from the other readers is to follow. `FeatureCollection([...])` keeps the
shapes you give it.

| Shape | Held as | Bytes a shape in arrays | As an object |
|---|---|---|---|
| Point | longitude, latitude | 16 | 353 |
| Line of 20 vertices | its vertices, in one array for all lines | 328 | 2,833 |
| Polygon of 20 vertices | its rings, in one array for all polygons | 352 | 2,849 |
| The same with a hole of 20 vertices | the hole is one more ring | 696 | 5,737 |
| Box | two corners | 32 | 489 |
| Circle | centre, radius | 24 | 369 |
| Ellipse | centre, two axes, rotation | 40 | 385 |
| Ring or wedge | centre, two radii, two angles | 48 | 401 |
| Multi-shape | its parts, as above | its parts, and 8 to 16 more (a multipolygon of different shapes: 8, and 9 a part) | its parts, and more |

Z and M add 8 bytes each to a coordinate. A collection of several types adds 9 bytes a shape, to say
where each one is. A hole of another type than its polygon's (a circle in a box, say) is held in its own form
too. Times and properties come on top. A shape you have asked for, or added, is kept as an object as well.

**Some outputs build every shape.** `to_fastkml_folder`, `centroid` and `convex_hull` build them all, and
so do `to_geojson`, `to_pandas`, `to_polars(geometry_as='wkt')` and `to_shapefile` for shapes other than
points. The collection keeps them, so it can then take ten times the memory (lines of 20 vertices, after `to_geojson`),
except that one holding a `LazyFrame` does not keep those of `to_pandas` and `to_polars`.
`to_shapely` and `to_ragged_array` build none, and `to_geopandas` only
points, lines and polygons with M values.

**Some shapes are kept as the object itself,** because an array would not give the same shape back:

- one of your own subclasses of a shape class;
- one with a NaN Z or M, or with Z or M on only some of its vertices;
- one with a NaN or infinite radius or angle, or with no vertices or parts;
- a polygon of only two distinct vertices;
- one with a hole or part that is any of these, or that has a time or properties of its own.

They sit beside the others in the same collection, and nothing is refused or converted for it.

**`from_shapely` does its work as it reads.** It copies the coordinates and does not keep the
geometries, so the read takes 3 to 7 times as long as before (2.5 s rather than 0.5 s for 1 million
polygons of 20 vertices). `bounds` and in-place changes after it then build no shapes, and a filter only
those it has to test: `bounds` on those polygons takes 0.4 s rather than 18 s. M values are kept with Shapely
2.1 and later; Shapely 2.0 cannot tell them from Z. An SRID set on a geometry is not kept.

- `to_ragged_array` then gives coordinates that are read-only and may be the collection's own. Copy them to
  change them.
- If one geometry cannot be made into a shape (a multipolygon with an empty part, a polygon with an empty
  hole), the whole source is held as the geometries themselves, as before, and gains none of this. Asking for
  that shape, or for anything that needs every shape (`bounds`, a spatial filter, an in-place change), raises an
  `IndexError`; the other shapes, and slices without it, can be used.

**`bounds` and the filters work on the arrays.** A filter builds only the shapes it has to test exactly,
which are those whose bounding box meets the query's.

**A subset shares its parent's coordinates, unless it is of points alone.** A filter or a slice of a
collection of only points copies the coordinates it keeps. For any other, a mix included, it copies none, so a
small subset keeps the whole of its parent's arrays in memory; `copy()` gives one that holds only its own.
Whatever leaves the collection carries only the collection's own shapes: every `to_` method, a pickle and
a copy.

```python
import numpy as np
from geostructures import Coordinate, FeatureCollection, GeoCircle

rng = np.random.default_rng(0)
coords = rng.uniform((-1, 50), (1, 52), (20_000, 2))        # 10,000 lines of two vertices
lines = FeatureCollection.from_ragged_array(1, coords, (np.arange(0, 20_001, 2),))   # 1: LINESTRING
first = lines[:100]                                         # shares the coordinates of all 10,000
len(first.to_ragged_array()[1])                             # 200: its own vertices only
own = first.copy()                                          # holds those 200 alone

lines.append(GeoCircle(Coordinate(0, 51), 500))
lines[-1]                                                   # <GeoCircle at (0.0, 51.0); radius 500.0 meters>
```

**In-place methods change the arrays.** `append`, `extend`, `insert`, `pop`, `remove`, `clear`,
`del fc[i]`, `fc[i] = shape`, `+=` and `+` build no shape for the rows already there. Adding a shape, or
removing one from the middle, copies a few numbers for every row. So add many shapes with one `extend`
rather than an `append` each, and remove many with one `del fc[a:b]` rather than a `del` or `remove` each.
Removing from either end (`pop()`, `del fc[0]`) copies nothing until less than half of the arrays is in use.
A collection read by `from_geopandas` that is not all points still builds every shape at its first change.

**`pipe` takes points only in this version.** Lines, polygons and the rest are to follow; `as_frame` takes
them already. For a table of any collection use `to_polars(geometry_as='wkt')` or `to_pandas()`.

#### Coordinate reference systems
Inside geostructures every coordinate is WGS84 longitude and latitude. The converters take a
`crs` keyword (any string pyproj accepts, such as `'EPSG:3857'`; install `geostructures[proj]`)
that projects coordinates into WGS84 as they are read, and out of it as they are written.
Without `crs`, or with `'EPSG:4326'`, nothing changes and pyproj is not imported.

| Reads with `crs` | Writes with `crs` |
|---|---|
| `from_geojson`, `from_shapefile`, `from_geopandas`, `from_shapely`, `from_ragged_array`, `from_polars`, `from_pandas` | `to_shapefile` (writes an Esri `.prj`), `to_geopandas`, `to_shapely`, `to_ragged_array`, `to_polars`, `to_pandas` |

**A file's own CRS wins** over the keyword: a GeoJSON file's legacy top-level `crs` member, a
shapefile layer's `.prj`, and a GeoDataFrame's own CRS. `to_geojson` always writes WGS84, as
RFC 7946 requires, and KML takes no `crs`.

```python
merc = {'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'properties': {},
        'geometry': {'type': 'Point', 'coordinates': [-13358.34, 6710219.08]}}]}
p = FeatureCollection.from_geojson(merc, crs='EPSG:3857')[0].centroid
round(p.longitude, 2), round(p.latitude, 2)                      # (-0.12, 51.5)

lonlat = {'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'properties': {},
          'geometry': {'type': 'Point', 'coordinates': [-0.12, 51.5]}}],
          'crs': {'type': 'name', 'properties': {'name': 'urn:ogc:def:crs:OGC:1.3:CRS84'}}}
FeatureCollection.from_geojson(lonlat, crs='EPSG:3857')[0].centroid  # <Coordinate(-0.12, 51.5)>: the file's own CRS wins
```

**Shapefiles with a `.prj` (Behavior Change).** `from_shapefile` now reads each layer's `.prj`.
A `.prj` naming a CRS other than WGS84 has its coordinates projected to WGS84 as they are read;
before, they were taken as longitude and latitude whatever the `.prj` said. A WGS84 `.prj`, or
none, gives what it gave before. The common WGS84 texts (geostructures' own, Esri's
`GCS_WGS_1984`, GDAL's) are recognised without pyproj; any other `.prj` needs it. Where it can't
be checked, the layer is read as WGS84, as before, with a warning logged once a session. Pass `crs`
to name the CRS of a layer whose `.prj` is missing or can't be read; without pyproj, any `crs` but
WGS84 raises `ImportError`. With no `crs` either, a latitude beyond ±90 or a longitude beyond ±360
raises `ValueError`, since the values can't be degrees. The warnings are:

- without pyproj: `A shapefile .prj could not be checked because pyproj is not installed; its
  coordinates are read as WGS84 longitude and latitude. Install geostructures[proj] to read files
  in other CRSs.`
- a `.prj` that can't be read: `The .prj of shapefile layer 'name' could not be read; its
  coordinates are read as WGS84 longitude and latitude.`

#### Polars and pandas code on a collection: `pipe`
A collection read from a Polars or pandas frame keeps that frame. `fc.pipe(function)` hands the
frame to your function, which works on it in Polars' or pandas' own syntax, as many steps as it
likes, and reads the frame the function returns as the new collection.

```python
from datetime import datetime, timezone
import polars as pl
from geostructures import Coordinate, FeatureCollection, GeoBox, GeoPoint, Track

df = pl.DataFrame({
    'vessel': ['a', 'a', 'b', 'b'],
    'speed': [3.0, 7.5, 12.0, 0.5],  # metres per second
    'lon': [-0.12, -0.11, -0.10, -0.09],
    'lat': [51.50, 51.51, 51.52, 51.53],
    't': [datetime(2025, 1, 1, h, tzinfo=timezone.utc) for h in range(4)],
})
fc = FeatureCollection.from_polars(
    df, time_start_field='t', time_end_field='t', lon_field='lon', lat_field='lat'
)

def fast(d):
    return (
        d.filter(pl.col('speed') > 1)
         .with_columns(knots=pl.col('speed') * 1.944)
         .sort('t', descending=True)
    )

out = fc.pipe(fast).filter_by_intersection(          # geostructures' own methods follow on
    GeoBox(Coordinate(-0.115, 51.53), Coordinate(-0.095, 51.505))
)
out                          # <FeatureCollection with 2 shapes>
out[0]                       # <GeoPoint at (-0.1, 51.52)>
out[0].properties['knots']   # 23.328
```

The same on pandas:

```python
import pandas as pd

pfc = FeatureCollection.from_pandas(
    pd.DataFrame(df.to_dict(as_series=False)),
    time_start_field='t', time_end_field='t', lon_field='lon', lat_field='lat'
)
out = pfc.pipe(
    lambda d: d.query('speed > 1')
               .assign(knots=lambda x: x['speed'] * 1.944)
               .sort_values('t', ascending=False)
)
out[0]                       # <GeoPoint at (-0.1, 51.52)>
```

A collection read by `from_polars`, `from_pandas`, or `from_geopandas` (all points) holds a
frame. Any other holds none: call `fc.as_frame('polars')` or `fc.as_frame('pandas')` first.
`pipe` takes points only in this version. The frame's methods are not methods of the collection, so
`fc.sort('t')` raises `AttributeError` with the `pipe` to write instead, and `fc['x'] = ...`
raises `TypeError`. `fc['speed']` reads one column (on a `LazyFrame`, `collect()` first).

##### What the function sees
The frame is the one `to_polars()` gives: your data columns, then the times, `geometry_type`, and
each point's longitude and latitude, then `z` and `m` where the points have them. On pandas it is
the same without `geometry_type`: columns of numbers, not the WKT that `to_pandas()` writes. The
points and times have the names the source gave them (`lon`, `lat` and `t` above), or `longitude`,
`latitude`, `datetime_start` and `datetime_end` where it gave none. A source read with `crs=` has
`longitude` and `latitude`, in WGS84 degrees. A time column that had no zone has none here either,
and a source read with only a start column (or only an end) hands you that one, where `to_polars()`
writes both.
Where a data column already has one of these names it keeps it, and the other is `gs_<name>`.

The function can change the frame it is given, `inplace=True` and `d['x'] = ...` included, as
long as it returns it. The collection and the frame you read it from never change.

##### What comes back
**`pipe` treats returned rows as spatial observations.** Each row is a point where its longitude
and latitude columns say, at the time its time columns say, whatever the function did to them, and
every other column is data. geostructures does not follow which row came from which. So:

- **Every row needs a valid point.** The longitude and latitude must be there and finite, and the
  latitude from -90 to 90. A longitude past 180 is wrapped, as `from_polars` wraps it.
- **Aggregating the geometry columns can invent observations.** `d.group_by('vessel').max()` gives
  each vessel's greatest longitude beside its greatest latitude, which may be a place it never
  was. It is a valid point, so `pipe` accepts it.
- **For a summary that is not spatial, use `to_polars()` or `to_pandas()`** and work on the frame
  it gives.

| The function returns | You get |
|---|---|
| Rows filtered, sorted, joined or repeated, with new or changed data columns | A collection of the same class |
| Changed longitudes, latitudes or times | A collection with the points and times moved |
| The columns in another order | The same collection: the points and times are read by name |
| No `z` or `m` column, where the points had one | Points without it |
| A frame without the longitude, the latitude or a time column the collection had, such as `d.select('speed')` | `ValueError` |
| A row with no longitude or latitude (a full join, a `shift`), or a latitude past 90 | `ValueError` |
| An end before its start, or in a `Track` a row with no time | `ValueError` |
| `None` (usually a missing `return`), a Series, a number, or another kind of frame, such as a `DataFrame` for a `LazyFrame` | `TypeError` |

```python
fc.pipe(lambda d: d.with_columns(pl.col('t').dt.truncate('1d')))[1].dt.start    # 2025-01-01 00:00:00+00:00
fc.pipe(lambda d: d.with_columns(top=pl.col('speed').max().over('vessel')))['top'].to_list()  # [7.5, 7.5, 12.0, 12.0]
fc.pipe(lambda d: d.group_by('vessel').agg(pl.col('speed').max()))              # ValueError: ... without 'lon', 'lat', 't' ...
fc.to_polars().group_by('vessel').agg(pl.col('speed').max())                    # a Polars DataFrame
```

Rename a data column freely; a renamed `lon`, `lat` or `t` is a missing one. On pandas, `groupby`
and `set_index` put the columns they are given in the index: add `reset_index()`.

A collection read without times may stay so, and a row may have a missing time. Times keep the
zone their rows share. A frame's column has one zone, so **rows in several zones come back in UTC**
(GeoJSON written across a clock change has two offsets, for instance): the instants are the same.
Only an eager `pipe` that changes no point or time keeps each row's own zone.
On a `LazyFrame`, a missing start or end filled from a column in another zone is put in its own
column's zone instead, as a plan can't tell which rows are missing. Where the zone matters, convert
it inside the function that uses it.

`from_polars` and `from_pandas` are more lenient than `pipe`:

| In the frame | `from_polars`, `from_pandas` | `pipe` |
|---|---|---|
| A latitude past 90 | Carried over the pole: 95 is read as 85, half way round the world | `ValueError` |
| Longitudes or latitudes as text | Read as numbers | `ValueError` |
| A time column that holds no datetimes | Rows have no time | `ValueError` |
| `z` and `m` | The points' where they come after `geometry_type`, else data | The points' under the names they were handed in, in any order. A new one, on points that had none, is data |
| A `geometry` column beside the longitude and latitude, with no `geometry_type` | Left out | Data |

A `Track` gives a
`Track`, with its rows put in order of their start times, so **a sort inside a `Track`'s `pipe` has no effect
on its order**:

```python
track = Track.from_polars(
    df, time_start_field='t', time_end_field='t', lon_field='lon', lat_field='lat'
)
track.pipe(lambda d: d.filter(pl.col('speed') > 1))   # <Track with 3 shapes ...>
track.pipe(lambda d: d.sort('speed')) == track        # True
```

##### Lazy collections (Polars `LazyFrame`)
On a collection read from a `LazyFrame`, `pipe` adds to the plan and runs nothing, and pipes that
follow each other are one plan. The first thing that needs the points (`len()`, a shape, `bounds`,
geostructures' own filters) runs the plan for the points and times alone; the data columns stay in
the plan until they are read. `collect()` and `to_polars()` run the whole plan once.

```python
lfc = FeatureCollection.from_polars(
    df.lazy(), time_start_field='t', time_end_field='t', lon_field='lon', lat_field='lat'
)
chain = lfc.pipe(fast)     # runs nothing
len(chain)                 # 3: the plan runs, for the points and times only
chain.collect()            # a collection holding the collected DataFrame
fc.lazy()                  # a collection holding a LazyFrame
```

- A missing column, or one that holds text where numbers or times belong, raises when `pipe` is
  called, as on a `DataFrame`. A row that is not a valid point is found only when the plan runs, so that `ValueError`
  comes when the points are first needed.
- A filter on data in a later `pipe` still reaches the file a plan reads (`scan_parquet`). One on the
  longitude does so only in the first `pipe`, as each later one is given longitudes wrapped into range.
- Once the points have been read, the plan must give its rows in the same order when the data is
  read. Where it does not (a `unique()`, `group_by` or join without `maintain_order`, or a file
  rewritten between runs), geostructures raises `ValueError` rather than pair a row with another's
  point or time. It compares the coordinates, the times, and Z and M, so it also sees rows reordered
  among repeated points (a time column held as `pl.Object` is not compared). Keep the order, or
  `collect()` first.
- It cannot be changed in place (`append`, `pop`, `del`, ...): that raises `TypeError`;
  `collect()` it first.

##### Changing a collection in place
geostructures' own in-place methods (`append`, `extend`, `insert`, `pop`, `remove`, `clear`,
`del fc[i]`, `fc[i] = shape`, `+=`) change the frame, the points and the times together, and the
collection keeps its frame. An added point's properties are matched to the frame's columns by
name. Adding a shape that is not a plain `GeoPoint`, or any shape where the frame is beside others than
points, builds every shape and drops the frame, with a `FrameDroppedWarning`.

One held as arrays without a frame changes those: see
[How a collection holds its shapes](#how-a-collection-holds-its-shapes), which also says to add many
shapes with one `extend` and remove many with one `del fc[a:b]`.

```python
fc[0] = GeoPoint(Coordinate(-0.13, 51.50), dt=fc[0].dt, properties=fc[0].properties)
fc[0]                      # <GeoPoint at (-0.13, 51.5)>
```

##### `filter` and `filter_by_property` are deprecated
Both still work, with a `DeprecationWarning`. Filter on the data with `pipe`, after `as_frame`
where the collection holds no frame:

```python
fc.filter(lambda shape: shape.properties['speed'] > 5)       # deprecated
fc.filter_by_property('speed', lambda speed: speed > 5)      # deprecated
fc.pipe(lambda d: d.filter(pl.col('speed') > 5))             # Polars
pfc.pipe(lambda d: d[d['speed'] > 5])                        # pandas
```

To test each shape with a function, or filter a collection of other shapes than points, use
`filter_by_predicate(function)`.

##### Warnings, and pandas 2
`FrameDroppedWarning` above, and `ColumnRenamedWarning` from `to_polars` and `to_pandas`, are
`UserWarning` subclasses in `geostructures.errors`, so they can be filtered by class:

```python
import warnings
from geostructures.errors import FrameDroppedWarning
warnings.simplefilter('error', FrameDroppedWarning)   # a shape the frame cannot hold raises
```

pandas 2 works, with or without copy-on-write; geostructures logs once a session that pandas 3 is
recommended (it needs Python 3.11 or later).

#### Bounding Shapes by Time
All shapes can be bound by time instants or intervals
```python
from datetime import datetime, timedelta
from geostructures import *
from geostructures.time import TimeInterval

# Shapes can be bounded by a datetime to represent an instant in time
point_in_time = GeoPoint(Coordinate(-0.154092, 51.539865), dt=datetime(2020, 5, 1, 12))

# Or they can be bounded by a time interval
span_of_time = GeoPoint(
    Coordinate(-0.155092, 51.540865), 
    dt=TimeInterval(
        datetime(2020, 5, 1, 13),
        datetime(2020, 5, 1, 14)
    )
)

# Time spans can also be set after instantiation
another_point = GeoPoint(Coordinate(-0.154092, 51.539865))
another_point = another_point.set_dt(
    TimeInterval(datetime(2020, 5, 1, 16), datetime(2020, 5, 1, 17)),
    inplace=False
)

# You can buffer a time-bound shape with a timedelta
another_point = another_point.buffer_dt(timedelta(hours=6), inplace=False)

# Or strip shape's time bounds
another_point = another_point.strip_dt(inplace=False)

# Collections where all underlying shapes are time-bound can be represented as a Track, which
# supports additional features
track = Track([point_in_time, span_of_time])

# Slice by datetime
subset = track[datetime(2020, 5, 1, 12):datetime(2020, 5, 1, 13)]

# Get metrics between shapes
track.centroid_distances    # meters
track.speed_diffs           # meters per second
track.time_start_diffs      # timedeltas

# Remove shapes that are spatially distant but chronologically close
track.filter_impossible_journeys(max_speed=5)  # meters per second
```

#### Geohashing
Geostructures supports geohashing using both Uber's H3 and the original Niemeyer geohashing algorithm.
```python
from geostructures import *
from geostructures.geohash import H3Hasher, NiemeyerHasher, h3_to_geopolygon, niemeyer_to_geobox

box = GeoBox(Coordinate(-0.154092, 51.539865), Coordinate(-0.140592, 51.505665))
circle = GeoCircle(Coordinate(-0.131092, 51.509865), radius=500)
collection = FeatureCollection([box, circle])

# Create a H3 hasher
hasher = H3Hasher(resolution=10)

# Hash a singular shape to return the list of geohashes
set_of_geohashes = hasher.hash_shape(box)

# Convert the geohash into its corresponding GeoShape
geopolygon = h3_to_geopolygon(set_of_geohashes.pop())

# Hash a collection of shapes to return a dictionary of { geohash: [ corresponding geoshapes ] }
# or supply a custom aggregation function
hashmap = hasher.hash_collection(collection)

# Alternatively, hash using the Niemeyer algorithm
hasher = NiemeyerHasher(length=8, base=16)
set_of_geohashes = hasher.hash_shape(box)
geobox = niemeyer_to_geobox(set_of_geohashes.pop(), base=16)
hashmap = hasher.hash_collection(collection)

# Treat an ellipse as enclosing 95% of a 2-D Gaussian (normal) distribution, and return
# the most probable geohashes holding 90% of its probability as { geohash: probability }.
# A Gaussian never reaches zero, so grid_probability must be under 1 to avoid hashing the
# whole globe. Coarsens the resolution as needed to return no more than 50 geohashes.
ellipse = GeoEllipse(Coordinate(-0.131092, 51.509865), semi_major=500, semi_minor=200, rotation=45)
heatmap = H3Hasher(resolution=12).hash_gaussian(
    ellipse, shape_probability=0.95, grid_probability=0.9, max_hashes=50
)
```

#### Geodesics and Transformations

Geostructures supports geodesic calculations using the Haversine, Vincenty, and Karney formulae. 
These functions can be called individually, or you can set them globally to be used across the 
library.

By default, geostructures will use Haversine formulae for geodesic calculations.

```python
from geostructures import Coordinate
from geostructures.calc import rotate_coordinates
from geostructures.geodesic import (
    set_geodesic_algorithm,
    haversine_distance, vincenty_distance, karney_distance,
    haversine_bearing, vincenty_bearing, karney_bearing,
    haversine_destination, vincenty_destination, karney_destination,
)

# Tell geostructures to use Vincenty formula for all geodesic calculations
# Supports: 'haversine', 'vincenty', 'karney'
set_geodesic_algorithm('vincenty')

c1 = Coordinate(-0.154092, 51.539865)
c2 = Coordinate(-0.140592, 51.505665)

# Manually call functions without overriding geostructures' behavior
h_dist = haversine_distance(c1, c2)
v_dist = vincenty_distance(c1, c2)
k_dist = karney_distance(c1, c2)

h_bearing = haversine_bearing(c1, c2)
v_bearing = vincenty_bearing(c1, c2)
k_bearing = karney_bearing(c1, c2)

h_dest = haversine_destination(c1, 90, 1_000) # Start at c1 and travel 1km straight east
v_dest = vincenty_destination(c1, 90, 1_000)
k_dest = karney_destination(c1, 90, 1_000)


# Rotate coordinates around a defined origin
rotate_coordinates(
    [c1, c2],
    origin=Coordinate(-0.16, 50.24),
    degrees=45,
)

```

### Projections

This library assumes that all geospatial terms and structures conform to the 
[WGS84 standard](https://en.wikipedia.org/wiki/World_Geodetic_System) (CRS 4326).

### Sourcing

This library is designed to implement and extend the requirements of geospatial data laid out by:
* [GML 3.1.1 PIDF-LO Shape Application Schema (PDF Download)](https://portal.ogc.org/files/?artifact_id=21630)
* [RFC5491 (GEOPRIV PIDF-LO Usage)](https://www.rfc-editor.org/rfc/rfc5491.txt)
* [RFC7946 (The GeoJSON Format)](https://datatracker.ietf.org/doc/html/rfc7946)
* [ESRI Shapefile Technical Description - July 1998](http://www.esri.com/library/whitepapers/pdfs/shapefile.pdf)

### Reporting Issues / Requesting Features

The Geostructures team uses Github issues to track development goals. Please be as descriptive 
as possible so we can effectively triage your request.

### Contributing

We welcome all contributors! Please review [CONTRIBUTING.md](./CONTRIBUTING.md) for more information.

### Developers

Carl Best (Sr. Data Scientist/Project Owner)\
https://github.com/ccbest/

Robert Kleisley (Data Scientist / SME)\
https://github.com/Rkleisley

Eli Talbert (Sr. Data Scientist/PhD)\
https://github.com/etalbert102

Jessica Moore (Sr. Data Scientist)\
https://github.com/jessica-writes-code

Richard Marshall (Data Scientist/SME)\
https://github.com/RichardMarshall13

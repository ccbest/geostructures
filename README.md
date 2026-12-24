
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
  * Add support for reading pandas DataFrames into collections and writing them back (`from_pandas`, `to_pandas`), and frame calls on them (pandas only, without geopandas)

* `pip install geostructures[polars]`
  * Add support for reading Polars DataFrames and LazyFrames into collections (`from_polars`, `to_polars`), and frame calls on them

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
  frame calls made on it, and nothing converted on the way in (no `crs=`, no WKT output, no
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

| Made by | Holds its data in | Takes frame calls |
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
| `from_ragged_array`, given lines, polygons or multi-shapes | the coordinates alone, as one array | no |
| `from_geopandas`, `from_shapely`, given any shapes not above or a mix | the source's geometries, each shape built when first asked for, as before | no |

"All points" is decided per file (per archive for a shapefile): every feature a point, all with
Z or all without (and the same for M in a shapefile). One line or polygon anywhere and the whole
source is read exactly as before; that changes in step 4a. A `from_geopandas`
frame with all points also takes pandas' own methods (`query`, `sort_values`, `fc['speed']`);
a later change to the GeoDataFrame never reaches the collection, and a frame call on the
collection never changes the GeoDataFrame.

**When warnings appear.** A point has no warnings of its own, so reading only points warns
exactly where it did before: a time with no zone still gives its one-time "UTC assumed" warning
during the read. A GeoJSON, shapefile or KML source with other shapes builds them during the
read, so a ring closed or flipped ("Polygon violates the right hand rule") still warns during
the read. `from_geopandas` and `from_shapely` build such shapes when each is first asked for, as
before, so their warnings appear then. (`from_ragged_array` closes and flips rings as it reads
them, without a warning.)

**`as_frame`.** `fc.as_frame('light' | 'polars' | 'pandas')` gives a new collection of the
same class (a `Track` stays a `Track`) with its data in that holder; the original is unchanged
and the points and times never change. Only a collection held in Polars or pandas takes frame
calls, so `as_frame` is the way into them for the others. `from_geojson`, `from_shapefile`,
`from_fastkml_folder` and the two constructors also take the same choice as a keyword
(`as_frame='light'` is the default):

```python
gj = fc.to_geojson()                                      # the four points above
light = FeatureCollection.from_geojson(gj)
light.sort('speed')                                       # AttributeError: ... (it holds no frame, so it takes no frame calls; use fc.as_frame('polars') first)
light.as_frame('polars').filter(pl.col('speed') > 5).to_polars()['speed'].to_list()  # [7.5, 12.0]
FeatureCollection.from_geojson(gj, as_frame='pandas').query('speed > 5')['vessel'].tolist()  # ['a', 'b']
light.as_frame('pandas')[0] == light[0]                   # True
```

| From | `'light'` | `'polars'` | `'pandas'` |
|---|---|---|---|
| a list of shapes, or the light table | itself | a Polars frame of the properties | a pandas frame of the properties |
| Polars | the light table | itself | converted |
| Polars, lazy | collected, then the light table | itself | collected, then converted |
| pandas | the light table | converted | itself |

- After `'polars'` or `'pandas'` the frame is the data: `fc[i].properties` shows a column a
  frame call added. A property some shapes lack is a missing value in the frame.
- Column names the source had (`lon`, `t`...) are kept between Polars and pandas; a collection
  built from shapes uses `longitude`, `latitude`, `datetime_start` and `datetime_end`.
- A lazy collection is collected first for `'light'` and `'pandas'`, with the same row-order
  check as `collect()`.
- Frames hold points only in this version. On a collection with any other shape (or points where
  some have Z and some not), `'polars'` and `'pandas'` raise `ValueError`, such as `as_frame('polars'):
  frames hold points only in this version, and this FeatureCollection holds other shapes. Use
  to_polars() or to_pandas() for a table of it.` `to_polars()` and `to_pandas()` still give a
  table of every collection.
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
| `as_frame('polars')` / `as_frame('pandas')` | works, into every writer | `ValueError`: frames hold points only |
| `from_polars` / `from_pandas` of a table geostructures wrote | reads both forms back | WKT other than points raises: only points are read from WKT |
| `Track.from_shapely` / `Track.from_ragged_array` | `ValueError`: these sources hold no times | the same |

What a format can't hold is lost on the way through it, as before: KML gives every property
back as text, and shapely and ragged arrays keep no properties or times. A property some shapes lack is `None` once the
data is in a frame, and absent in the light table.

**Speed.** On the test machine, reading 1M points is 3 to 7 times faster than before step 3
(`from_geojson` 22 s to 7 s, `from_shapefile` 39 s to 8 s, `from_geopandas` 2.2 s to 0.3 s),
and the collection takes about 15 % of the memory. `to_polars()` on 11M Polars-held points
takes a few milliseconds instead of over a minute, because Polars shares the held columns
rather than copying them; pandas-held, it takes under a second.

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

#### Frame calls on a collection
A collection read from a Polars or pandas frame keeps that frame, and you can call the
frame's own methods on the collection, in that tool's own syntax. When the call gives back
the collection's rows (filtered, sorted, with new columns), the result is a collection again,
and each row keeps its point and its time. Frame calls and geostructures' own methods mix in
one chain.

Only a collection read by `from_polars` (from a `DataFrame` or a `LazyFrame`) or
`from_pandas` takes frame calls (`pip install geostructures[polars]` or
`geostructures[pandas]`). The syntax is always the held tool's: `fc.sort_values(...)` works on
a pandas-held collection and raises Polars' own error on a Polars-held one. A collection built
from a list of shapes, or read any other way (GeoJSON, shapefile, `from_geopandas`, ...), takes
none: an unknown name raises `AttributeError`, as before, saying it holds no frame.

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

out = (
    fc.filter(pl.col('speed') > 1)                     # Polars' own filter
      .sort('t', descending=True)                      # 't' is the time, lent to the call
      .with_columns(knots=pl.col('speed') * 1.944)     # a new data column
      .filter_by_intersection(                         # geostructures' own
          GeoBox(Coordinate(-0.115, 51.53), Coordinate(-0.095, 51.505))
      )
)
type(out).__name__       # 'FeatureCollection'
len(out)                 # 2
out[0]                   # <GeoPoint at (-0.1, 51.52)>
out[0].properties['knots']   # 23.328
```

The same chain on pandas:

```python
import pandas as pd
from geostructures import FeatureCollection

pdf = pd.DataFrame({
    'vessel': ['a', 'a', 'b', 'b'],
    'speed': [3.0, 7.5, 12.0, 0.5],
    'lon': [-0.12, -0.11, -0.10, -0.09],
    'lat': [51.50, 51.51, 51.52, 51.53],
    't': pd.date_range('2025-01-01', periods=4, freq='h', tz='UTC'),
})
pfc = FeatureCollection.from_pandas(
    pdf, time_start_field='t', time_end_field='t', lon_field='lon', lat_field='lat'
)
out = (
    pfc.query('speed > 1')
       .sort_values('t', ascending=False)
       .assign(knots=lambda d: d['speed'] * 1.944)
)
len(out)                 # 3
out[0]                   # <GeoPoint at (-0.1, 51.52)>
```

The examples below carry on from these two (`fc` is Polars-held, `pfc` pandas-held).

##### The lent columns
For the length of each call, geostructures adds each row's point and time to the frame as
columns, so the call can use them: it *lends* them. They take the names the source gave them
(`lon`, `lat` and `t` above), or `longitude`, `latitude`, `datetime_start` and `datetime_end`
when the reader was given no names. A time column used for both the start and the end is
lent once, and a source with no time column lends none. A source read with `crs=` lends
`longitude` and `latitude`, holding WGS84 degrees, not its own x and y columns. A lent time
carries the zone every row shares, and UTC when the rows' zones differ. A source time column
without a zone is lent without one, so a naive comparison (`pl.col('t') > datetime(2025, 1,
1)`) works as on the bare frame, and an export through a frame call writes it without one.

They can be read in any call (filters, sorts, expressions, joins), and `fc.columns` lists
them with the data columns:

```python
fc.columns                                  # ['vessel', 'speed', 'lon', 'lat', 't']
len(fc.filter(pl.col('lon') > -0.115))      # 3
```

**A change to a lent column does not take effect.** The points and times are geostructures',
and the lent columns are dropped after every call, so a change made to one is discarded,
without a warning, and the next call sees the true values again (`pipe` raises instead: see
"Several steps in one `pipe`"). To move a point or change its time, replace the shape with geostructures' own methods:

```python
moved = fc.with_columns(lon=pl.col('lon') + 10)
moved[0]                                     # <GeoPoint at (-0.12, 51.5)>: not moved

fc[0] = GeoPoint(Coordinate(-0.13, 51.50), dt=fc[0].dt, properties=fc[0].properties)
fc[0]                                        # <GeoPoint at (-0.13, 51.5)>
```

On pandas, assigning to a lent column by name is refused outright, since the name is in plain
sight:

```python
pfc['lon'] = pfc['lon'] + 1
# ValueError: 'lon' is lent by geostructures for the length of a call (each row's point,
# time or position), and cannot be assigned to; change points and times through
# geostructures' own methods.
```

If a data column already has a lent name (a column called `__row`, or `longitude` in a source
read with `crs=`), your column keeps its name and geostructures lends its own as `gs_<name>`
(`gs_row` for `__row`), or `gs_<name>_1`, `gs_<name>_2`, ... if that is taken too, logging
once:
`Data column(s) '__row' have the name of a column geostructures lends to frame calls; they
keep their names, and geostructures lends its own as gs_<name>. (this warning will not repeat)`

**Renaming data columns keeps a collection.** A call that only renames columns (the same
columns, of the same types, in the same order) stays a collection, with the data columns
under their new names and the lent columns under theirs. That covers a mapping
(`fc.rename({'speed': 'v'})`, `pfc.rename(columns={'speed': 'v'})`) and the forms that rename
every column (`fc.rename(str.upper)`, `fc.select(pl.all().name.suffix('_x'))`,
`pfc.add_suffix('_x')`): the lent columns keep their names. Renaming a lent column
(`fc.rename({'lon': 'x'})`) is discarded like any other change to one: the column keeps its
name and the result stays a collection. Renaming `__row` is ignored too. Neither gives a
warning. A call that renames and also changes the frame's width is not a rename; see the
`__row` notes below.

```python
fc.rename({'speed': 'v'}).columns            # ['vessel', 'v', 'lon', 'lat', 't']
fc.rename(str.upper).columns                 # ['VESSEL', 'SPEED', 'lon', 'lat', 't']
fc.select(pl.all().name.suffix('_x'))[1]     # <GeoPoint at (-0.11, 51.51)>
pfc.add_suffix('_x').columns.tolist()        # ['vessel_x', 'speed_x', 'lon', 'lat', 't']
fc.rename({'__row': 'r'}).columns            # ['vessel', 'speed', 'lon', 'lat', 't']
fc.rename({'lon': 'x'}).columns              # ['vessel', 'speed', 'lon', 'lat', 't']
```

##### Several steps in one `pipe`
`fc.pipe(function)` hands your function the Polars or pandas frame itself, lent columns
included. It can take as many steps as it likes in the tool's own syntax, and the points and
times are matched back to its rows once, at the end:

```python
def fast(d):
    d = d.with_columns(knots=pl.col('speed') * 1.944)
    return d.filter(pl.col('knots') > 10).sort('t', descending=True)

fc.pipe(fast)                                # <FeatureCollection with 2 shapes>
```

`pipe` gives a collection when what your function returns still holds the collection's own rows.
Anything else, such as a number, a Series or a summary frame, comes back as the tool's own
result (see "What comes back"): `fc.pipe(lambda d: d.height)` is `4`. There are three stricter
checks than on other calls, as a mistake inside a function is easy to miss:

- **A changed point or time raises `ValueError`**, where other calls discard the change:
  `The function given to pipe changed 't', which geostructures lends from each row's point and
  time, so the change cannot be kept. Put the new values in a column of another name, or change
  points and times through geostructures' own methods.` Each row is compared with the point it
  is matched to, so filtering, sorting and repeating rows are fine, and so are dropping or
  renaming a lent column and showing a time in another zone. A call over every column
  (pandas' `d.round(1)`) does change them: name the columns it should work on.
- **A function that returns `None` raises `TypeError`**, as it has usually lost its `return`.
  That includes one called only for what it does, such as `fc.pipe(print)`: have it return the
  frame it was given.
- **Another kind of frame raises `TypeError`**: a `DataFrame` where the function was given a
  `LazyFrame` (a `collect()` inside it), the reverse, or another tool's frame. Its rows could be
  neither matched nor checked. Call `collect()` or `lazy()` on the collection, before or after
  `pipe`, instead. A summary without `__row` may be of any kind.

The first check covers the lent columns that can still be told apart in what your function
returns: those under their own names, and renamed ones where renaming is the only change to the
set of columns. One that is renamed while another column is added or dropped is an ordinary data
column from then on, holding whatever your function put in it. The points and times themselves
never change either way.

```python
fc.pipe(lambda d: d.with_columns(pl.col('t').dt.truncate('1d')))      # ValueError: ... changed 't' ...
fc.pipe(lambda d: d.with_columns(day=pl.col('t').dt.truncate('1d')))  # <FeatureCollection with 4 shapes>
```

On a collection holding a `LazyFrame`, a changed point or time is found when the plan runs, so
the `ValueError` comes when the rows are first needed (`len()`, `collect()`, an export).

##### What comes back
| The call gives back | You get |
|---|---|
| The collection's rows: a filter, a sort, new columns, `head`, `unique`, a left join | A collection of the same class, each row with its point and time. A left join that repeats a row repeats its point |
| Polars `select(...)` or pandas `fc[['a', 'b']]` choosing columns | A collection holding only those data columns, with every point and time kept |
| A Series (`fc['speed']`), a scalar, a dict | The tool's own result, untouched |
| A grouping: Polars `group_by`, `group_by_dynamic`, `rolling`; pandas `groupby`, `resample` | The tool's own result, worked out without `__row`: `fc.group_by('vessel').first()` holds your columns and the lent ones |
| A summary (`describe()`, `min()`, `mean()`, `count()`, ...) or a reshape (`unpivot`, `melt`, `pivot`, `stack`, `unstack`) | The tool's own frame, worked out without `__row`, with no warning |
| An export: any name starting `to_`, `write_` or `sink_` that geostructures does not define itself | The tool's own result. It holds the lent columns, never `__row` |
| A frame that is no longer the collection's rows (`select(pl.col('speed').mean())`, `pl.all().cast(pl.String)`) | The tool's own frame without `__row`, with a `NotACollectionWarning` |

`fc[...]` is told apart by its key: an integer gives a shape and a slice a collection, as
always; a column name gives the column; a boolean mask the length of the collection gives the
rows where it is true; any other key goes to the frame's own `[]`. A boolean mask with missing
values raises `ValueError: The boolean mask has missing values, so it cannot choose rows. Fill
them first: with False to leave those rows out, or with True to keep them.`

`__row` is not a column you can name or count. `fc['__row']`, Polars `fc[:, '__row']` and
`fc.get_column_index('__row')`, and pandas `fc.loc[:, '__row']` and `fc.at[k, '__row']` raise
the tool's own missing-column error, as for any column the frame does not have. Positions count
the columns in `fc.columns` only: Polars `fc[:, -1]` and pandas `fc.iloc[:, -1]` are the last of
them (`t` here). A row given back as a pandas Series (`fc.iloc[0]`, `fc.loc[k]`) and a result
per column (`fc.apply(lambda c: c.max())`) have no `__row` entry.

```python
fc['speed'].to_list()                       # [3.0, 7.5, 12.0, 0.5]
len(fc[fc['speed'].to_numpy() > 5])         # 2
type(fc.describe()).__name__                # 'DataFrame'
fc.select('speed', 'vessel')                # <FeatureCollection with 4 shapes>
fc.select(pl.col('speed').mean())           # a Polars DataFrame, with:
# NotACollectionWarning: The call gave back a frame that is not the collection's rows (its
# '__row' column is gone or was changed), so it is returned as a plain Polars frame, not a
# collection.
```

Because the lent columns are lent again for every call, an export always holds them:
`fc.drop('t').write_parquet(...)` still writes `t`. To choose what is written, use
`to_polars()` or `to_geopandas()`, or the plain frame a call gave back.

The tool's own errors come through unchanged: an unknown method raises `AttributeError`, an
unknown column Polars' `ColumnNotFoundError` or pandas' `KeyError`, and pandas syntax on a
Polars-held collection (`fc.sort_values('t')`) Polars' `AttributeError`.

##### Calls that are refused
A row with no point or time cannot be part of a collection, so geostructures refuses a call
that would make one, rather than invent a point. It never reads your expression: it looks only
at what the call gives back.

- **A call that adds rows with no source row** (a full or outer join, a `shift`, or Polars'
  `extend` or `vstack` with a frame of yours): the collection
  is returned unchanged, with a `RowsRefusedWarning`:
  `The call gave rows that have no point or time (an outer join or a concat, for instance), so
  it was refused; the collection is returned unchanged.`
  A pandas call that changes the frame in place and would do the same is not applied:
  `The in-place call left rows that have no point or time, so it was not applied; the
  collection is unchanged.`
- **Assigning to a lent column** on pandas (`pfc['lon'] = ...`): `ValueError`, above.
- **Changing a collection that holds a `LazyFrame` in place**: `TypeError`, below.
- **Changing a `Track` in place so that it is out of time order**: not applied, below.
- **`serialize()` and `explain(optimized=False)` on a `LazyFrame`-held collection**: they
  would print the plan as geostructures built it, row numbers included, so they raise
  `TypeError`, below.

```python
flags = pl.DataFrame({'vessel': ['c'], 'flag': ['UK']})
same = fc.join(flags, on='vessel', how='full')    # RowsRefusedWarning
same is fc                                        # True

extra = pl.DataFrame({'vessel': ['c'], 'speed': [1.0], 'lon': [0.0], 'lat': [51.0], 't': [None]})
fc.extend(extra) is fc                            # True, with a RowsRefusedWarning
```

##### geostructures' own names, and shared names
A name the collection defines is always geostructures', and only a name it does not have goes
to the frame. `copy()`, `clear()`, `index`, and on a `Track` `first` and `last`, are always
geostructures': `fc.copy()` is a copy of the collection (still holding a frame), and pandas'
`index` is not reachable through a collection.

A few names belong to both. Each is told apart by what it is given, never by which tools are
installed:

| Name | geostructures' own when given | The frame's when given |
|---|---|---|
| `filter` | one Python function (deprecated: use `filter_by_predicate`) | anything else: `fc.filter(pl.col('speed') > 5)` |
| `count` | a shape | anything else: `fc.count()` |
| `remove` | a shape | anything else: `fc.remove(pl.col('speed') > 10)` on Polars |
| `pop` | nothing, or a position | a column name: `pfc.pop('knots')` on pandas |
| `insert` | a position and a shape | anything else: `pfc.insert(0, 'knots', values)` on pandas |
| `extend` | shapes, or another collection | a frame: Polars' own `extend`, refused with a `RowsRefusedWarning` (its rows have no point or time) |

To add rows, add them as shapes or as another collection (`fc.extend(other_fc)`, `fc + other_fc`).

```python
fc.count(fc[0])                                   # 1
fc.count()['speed'][0]                            # 4: Polars' count
len(fc.remove(pl.col('speed') > 10))              # 3: Polars' remove, a new collection
```

geostructures' own in-place methods (`append`, `extend`, `insert`, `pop`, `remove`, `clear`,
`del fc[i]`, `fc[i] = shape`, `+`, `+=`) change the frame, the points and the times together,
and the collection keeps its frame. An added point's properties are matched to the frame's
columns by name. Adding a shape that is not a plain `GeoPoint` builds every shape and drops
the frame, with a `FrameDroppedWarning`.

##### Lazy collections (Polars `LazyFrame`)
On a collection read from a `LazyFrame`, a frame call adds to the plan and runs nothing. The
result is a collection whose rows are not yet known. The first thing that needs them (`len()`,
a shape by index, iteration, `bounds`, geostructures' own filters, an export) runs the plan
for the row numbers alone and takes the points and times by them; the data columns stay in the
plan until a row's properties are read. The lent columns are lent again before every call, so
a change to one is not seen by the next call, as on a `DataFrame`.

```python
lfc = FeatureCollection.from_polars(
    df.lazy(), time_start_field='t', time_end_field='t', lon_field='lon', lat_field='lat'
)
chain = lfc.filter(pl.col('speed') > 1).with_columns(knots=pl.col('speed') * 1.944)  # runs nothing
len(chain)                                   # 3: the plan runs, for the rows only
type(chain.collect()).__name__               # 'FeatureCollection', holding a DataFrame
type(fc.lazy()).__name__                     # 'FeatureCollection', holding a LazyFrame
```

- `collect()` gives a collection holding the collected `DataFrame` (the whole plan run once),
  and `lazy()` one holding a `LazyFrame`.
- Summaries and exports (`count()`, `describe()`, `explain()`, `profile()`, `sink_*`) give
  Polars' own result and stay lazy, but first work out the rows, which runs the plan once
  when a chain is pending; their own plans then hold no `__row`. `fc.columns` and `fc.schema`
  give Polars' own `PerformanceWarning`, as on a bare `LazyFrame`; `fc.collect_schema()` does
  not.
- Some checks can only be made once the plan runs. A chain that added rows with no point or
  time, or changed `__row`, raises `ValueError` when its rows are first needed:
  `The lazy chain's rows cannot be matched to points: it gave rows that have no point or time
  (an outer join or a concat, for instance). On a lazy frame this is found only when the plan
  runs. Make the call on the collected collection (collect() first), where it is refused or
  gives the tool's own frame.`
- The plan must give its rows back in the same order every time it runs. Where it does not (a
  `unique()`, `group_by` or join without `maintain_order=True`, or a file rewritten between
  runs), frame calls that take the points or times, and `to_polars()` on their results, raise
  `ValueError`, and so do summaries such as `group_by().agg()`, even ones that read only data
  columns: `The LazyFrame gave back different points or times, or the same ones in another
  order, from when the collection was read, so its rows can no longer be matched to the
  points. ...` The check compares the times, and Z and M where the points have them, as well
  as the coordinates, so it also catches rows reordered among repeated points. A time column
  held as `pl.Object` is not checked. Keep the order, or `collect()` first.
- A frame call on a lazy `Track` works out its rows at once, to know whether they are still in
  time order.
- A collection holding a `LazyFrame` cannot be changed in place: `append`, `extend`, `insert`,
  `pop`, `remove`, `clear`, `del`, `+` and item assignment raise
  `TypeError: A FeatureCollection holding a lazy Polars frame cannot be changed in place
  (append, extend, insert, pop, remove, clear, del or item assignment); collect() it first.`

##### A `Track` that becomes a `FeatureCollection`
A frame call on a `Track` gives a new object. It is a `Track` when every row has a time and
the rows are still in time order (a filter keeps the order, at no extra cost), and a
`FeatureCollection` otherwise, with a `TrackOrderWarning`:
`The call gave rows that are not in time order, so the result is a FeatureCollection, not a
Track. The original track is unchanged.`

```python
track = Track.from_polars(
    df, time_start_field='t', time_end_field='t', lon_field='lon', lat_field='lat'
)
type(track.filter(pl.col('speed') > 1)).__name__   # 'Track'
type(track.sort('speed')).__name__                 # 'FeatureCollection', with the warning
len(track)                                         # 4: the track itself is unchanged
```

A call that changes a `Track` in place (pandas' `inplace=True`, a write through `loc`) cannot
change its class, so one that would leave it out of time order is not applied, with a
`TrackOrderWarning`:
`The in-place call left rows that are not in time order, so it was not applied: a Track cannot
become a FeatureCollection in place. The track is unchanged; make the call without inplace to
get a FeatureCollection.`

##### pandas: assignment and in-place calls
```python
pfc['knots'] = pfc['speed'] * 1.944          # sets a data column
pfc.sort_values('speed', inplace=True)       # changes the collection; returns None
pfc[0]                                       # <GeoPoint at (-0.09, 51.53)>
type(pfc.loc[pfc['speed'] > 5]).__name__     # 'FeatureCollection'
pfc.loc[pfc['speed'] > 5, 'speed'].tolist()  # [7.5, 12.0]
pfc.pop('knots').tolist()                    # [0.972, 5.832, 14.58, 23.328]
pdf.columns.tolist()                         # ['vessel', 'speed', 'lon', 'lat', 't']: never changed
```

- `fc['x'] = values` sets or replaces a data column. Polars frames do not take item
  assignment, so on a Polars-held collection it raises Polars' own error; use `with_columns`.
- Calls that change the frame in place (`inplace=True`, `pop('column')`,
  `insert(0, 'column', values)`, `update`, and writes through `loc`, `iloc`, `at` and `iat`)
  change the collection's frame, points and times together, and return what pandas returns.
- `fc.loc[...]` and `fc.iloc[...]` give a collection for rows and pandas' own result otherwise.
- The frame given to `from_pandas` is never changed, under pandas 3 and under pandas 2 with or
  without copy-on-write. pandas 2 works, and the first frame read or call in a session logs
  `pandas 2.2.2 is installed. geostructures works with pandas 2, but pandas 3 is recommended
  (it needs Python 3.11 or later). (this warning will not repeat)` (with your version).
- pandas 3.1 and later give their own `Pandas4Warning` when `inplace` is passed to `drop`,
  `drop_duplicates`, `dropna`, `eval`, `query`, `rename`, `rename_axis`, `reset_index`,
  `set_index`, `sort_index` or `sort_values` (pandas' deprecation of `inplace`, not
  geostructures').

##### The `__row` column
During a frame call geostructures adds one more column, `__row`, to the frame it hands to
Polars or pandas, and removes it afterwards. It is how geostructures knows which points and
times belong to which rows after a filter, a sort or a join. You never see it in a result, a
file or `fc.columns`, but expressions over "every column" can reach it:

- On Polars, `__row` is lent as a struct (`Struct({'__row': Int64})`), so `cs.numeric()` and
  `cs.integer()` skip it. Forms that touch every column whatever its type, such as
  `pl.all().cast(pl.String)` (or `pl.all() * 2` on a frame that is all numbers), do reach it: geostructures then sees the rows
  are no longer its own, and returns the tool's result as a plain frame with the
  `NotACollectionWarning`, not a collection. Write expressions over named columns, or exclude
  it: `pl.all().exclude('__row')`. That goes for `pl.concat_list(pl.all())` too, which would
  otherwise put `__row`'s values into your lists.
- On pandas, `__row` is a column of geostructures' own type, which pandas' value calls pass
  by. `clip`, `where`, `mask`, `replace`, `round`, `diff`, `pct_change`, arithmetic methods
  with a number (`mul(2)`, `add(1)`, ...), `abs`, `cumsum`, `fillna`, `ffill`, `interpolate`, `astype` of the
  whole frame, and a write to every column of a row (`fc.loc[k] = 1`) change your data exactly
  as on the bare frame, and every row keeps its point and time, so the result is a collection.
  `rank()` over the whole frame is the exception: pandas ranks a mixed frame through one array,
  so it gives a plain frame with the `NotACollectionWarning`, and so does arithmetic with
  another frame (`fc.add(other_df)`), where pandas aligns the columns and leaves `__row` empty.
- A call that renames `__row` cannot carry it out. In a `pipe` that renames it and drops a
  column, for instance, geostructures finds it by its type and drops it, and a data column of
  your own holding 0, 1, 2, ... is always kept.
- Names starting `__row` or `__gs_` are reserved for new columns. A column a call makes with
  such a name is dropped: `fc.with_columns(pl.all().shift().name.suffix('_prev'))` gives
  `speed_prev` and the like, but no `__row_prev`. A copy of `__row` under another name is
  dropped by its type, and a struct column the call makes (`pl.struct(pl.all())`) has its
  fields of those names taken out. A column your source already had is never dropped,
  whatever its name.
- A function you pass to a call sees the lent frame, `__row` included (and, on a `LazyFrame`,
  `__gs_lon` and `__gs_lat`, with `__gs_z`, `__gs_m`, `__gs_start` and `__gs_end` where the
  points have Z, M or times), because geostructures needs `__row` to give back a collection.
  That covers `pipe`, Polars' `map_rows`, and pandas' `apply`, `transform`, `map` and the
  functions given to `assign`, `loc` and `iloc`. So a function that counts columns counts one
  more than `fc.columns` shows: `pfc.assign(n=lambda d: d.shape[1])` gives 6 where the bare
  frame gives 5. Name the columns your function uses. What comes back never shows `__row`: a
  frame of the collection's rows is a collection, any other frame drops it, and a result per
  column has no `__row` entry.
- Grouping and windows (Polars `group_by`, `group_by_dynamic`, `rolling`; pandas `groupby`,
  `resample`, `rolling`, `expanding`, `ewm`) run on the frame without `__row`.
- pandas calls that name `__row` (`query`, `eval`, `drop`) fail as they would on the bare frame,
  and `set_axis(..., axis=1)` takes one name per column in `fc.columns`. A whole row written
  back (`fc.iloc[0] = fc.iloc[2]`) goes to your columns alone.

```python
pfc.replace(12.0, 11.0)['speed'].tolist()    # [0.5, 3.0, 7.5, 11.0]
pfc.replace(12.0, 11.0)[3]                   # <GeoPoint at (-0.1, 51.52)>: the point stays
fc[:, -1].name                               # 't'
fc.with_columns(pl.all().shift().name.suffix('_prev')).columns[:4]  # ['vessel', 'speed', 'vessel_prev', 'speed_prev']
pfc.pipe(lambda f: f.columns.tolist())       # ['vessel', 'speed', 'lon', 'lat', 't', '__row']
pfc.assign(n=lambda d: d.shape[1])['n'][0]   # 6: the function sees __row too
fc.group_by('vessel', maintain_order=True).first().columns  # ['vessel', 'speed', 'lon', 'lat', 't']
```
- Summaries (`fc.describe()`, `fc.min()`, `fc.count()`, ...) run on the frame without `__row`
  and return a plain frame.
- On a lazy collection, summaries and exports work out the rows first, so the plans that
  `explain()` and `profile()` show hold no `__row`. `serialize()` and `explain(optimized=False)`,
  which would show the plan as geostructures built it, raise
  `TypeError: serialize() would show the plan as geostructures built it, with the row numbers
  it keeps for a FeatureCollection; collect() it first, then call serialize() on the collected
  frame or lazy() it again.` (with the method's name and the collection's class).
- Some text can still name geostructures' bookkeeping columns. It is only text, the names of
  steps in a plan, never data:
  - `print()` and the notebook display of a `LazyFrame` that a summary gives back after a
    chain (`fc.filter(...).count()`), or that is given back as not the collection's rows (a
    lazy `select` of an aggregate), name `__row`.
  - For a collection read from a `LazyFrame`, `print()` and the notebook display of every
    `LazyFrame` given back, a summary's included, also name `__gs_lon` and `__gs_lat` (and
    `__gs_z`, `__gs_m`, `__gs_start` and `__gs_end` where the points have them), the
    columns that check the row order, with or without a chain. `explain()` and the timings
    frame of `profile()` can also name them after geostructures' own row subsets (`fc[i:j]`, a
    boolean mask as a Polars `Series` or numpy array, `Track[datetime]`). A collection made by
    `lazy()` from a `DataFrame` has none.
  - On a `LazyFrame`, Polars' own error messages (`fc.unnest('x')`) can name both. On a
    `DataFrame`-held collection they name neither.

`__row` is not hidden because Polars has no hidden or protected columns. Polars' extension
types (added in Polars 1.36) would let it be a type Polars refuses to compute on, but they are
marked unstable, so geostructures does not use them yet.

The warnings above, and `ColumnRenamedWarning` from `to_polars` and `to_pandas`, are
`UserWarning` subclasses in `geostructures.errors`: `NotACollectionWarning`,
`RowsRefusedWarning`, `TrackOrderWarning`, `FrameDroppedWarning` and `ColumnRenamedWarning`.
`warnings.filterwarnings` can match them by class or by message:

```python
import warnings
from geostructures.errors import TrackOrderWarning
warnings.simplefilter('error', TrackOrderWarning)   # a Track that would become a FeatureCollection raises
```

The notes that are logged once rather than warned (the `gs_` names a frame call lends, pandas 2)
go through the `geostructures` logger.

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

# Changelog

All notable changes to `geostructures` are documented here. This project adheres
to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### ⚠️ Breaking API Changes

- **Python 3.9 is no longer supported.** It reached end of life in October
  2025, and CI runners no longer provide it. `geostructures` now requires
  Python 3.10 or later; installs on 3.9 resolve to the last release that
  supported it.

- **The deprecated geodesic functions in `geostructures.calc` have been
  removed.** They were deprecated with a runtime warning in 0.14.0 and carried
  their own copies of the geodesic formulas, which had drifted from the
  maintained implementations in `geostructures.geodesic`.

  | Removed | Replacement |
  | --- | --- |
  | `calc.bearing_degrees` | `geodesic.bearing_degrees` |
  | `calc.haversine_distance_meters` | `geodesic.distance_meters` |
  | `calc.inverse_haversine_degrees` | `geodesic.destination_point` |
  | `calc.inverse_haversine_radians` | `geodesic.destination_point` |

  `calc.rotate_coordinates` is unaffected and stays where it is.

  Two differences to be aware of when migrating:

  - The replacements dispatch on the algorithm selected with
    `set_geodesic_algorithm` (Haversine by default), where the removed
    functions were always spherical Haversine. Call `geodesic.haversine_*`
    directly to pin the old behavior.
  - **`destination_point` does not carry the starting coordinate's Z value
    through to the result, where `inverse_haversine_*` did.** If you relied on
    that, set it on the result yourself. This difference is deliberate: shapes
    with curved boundaries derive their `bounding_coords` from
    `destination_point` around a center, and those coordinates are required to
    stay 2D so that WKT Z/M designators reflect what is actually emitted.

  `calc.bearing_degrees` already produced results identical to
  `geodesic.bearing_degrees` as of the rounding changes below, and
  `haversine_distance_meters` matches `geodesic.haversine_distance` to within
  floating point noise, so neither of those swaps changes values.

- **Shape coordinate containers are tuples.** `GeoPolygon.outline`,
  `GeoLineString.vertices`, the `holes` of every polygon-like shape, and the
  `geoshapes` of every multishape were lists, and editing them in place
  (`shape.outline.append(...)`) silently desynchronized the shape from its
  cached bounds, shapely conversion and hash. They are now tuples. Read access
  is unchanged; build a new shape to change its geometry. Constructors still
  accept lists, and `GeoPolygon.bounding_coords()` still returns a list (now
  a copy, so modifying it no longer corrupts the polygon).

- **Collection `geoshapes` are tuples.** `FeatureCollection.geoshapes` and
  `Track.geoshapes` were lists, and editing them in place left cached values
  (bounds, convex hull, and the new filtering arrays) describing the old
  contents. Modify the collection itself instead (`collection.append(shape)`,
  `del collection[i]`, ...; see Features), which keeps those values correct.
  Assigning `collection.geoshapes = [...]` still replaces the contents.
- **Slicing a `FeatureCollection` returns a `FeatureCollection`**, as slicing a
  `Track` already returned a `Track`, rather than a list of shapes. Indexing a
  single position still returns the shape.
- **`TimeInterval.start` and `TimeInterval.end` are read-only.** Intervals now
  store each endpoint as integer microseconds since the epoch (UTC) alongside
  the timezone it was given in, and `start`/`end` rebuild a `datetime` in that
  timezone on access. Assigning to them raises `AttributeError`; create a new
  interval instead. This makes intervals ~5x cheaper to construct. As a
  consequence:

  - Times have microsecond resolution. pandas `Timestamp`s are accepted, but
    digits below a microsecond are dropped (floored), and `start`/`end`
    return plain `datetime`s rather than `Timestamp`s. Two intervals whose
    times differ only in nanoseconds are now equal.
  - An endpoint must be representable as a `datetime` in UTC: values within
    a timezone offset of `datetime.min`/`datetime.max` (e.g.
    `datetime.min.replace(tzinfo=<UTC+1>)`) raise `ValueError`. The defaults
    of an open interval are unaffected.
  - Equality and hashing are unchanged: both compare the instants, regardless
    of timezone.
  - A `timedelta` end (`TimeInterval(start, timedelta(...))`) is added to the
    start's instant, so `elapsed` always equals the `timedelta`. Previously a
    `datetime` start with a DST-observing timezone (e.g. `ZoneInfo`) was
    advanced by wall-clock time, so an interval spanning a DST change was an
    hour longer or shorter than requested; pandas `Timestamp` starts already
    behaved this way.

### Deprecated

- **`filter(function)` is deprecated; use `filter_by_predicate(function)`.**
  It still works and gives a `DeprecationWarning`. On a collection holding a
  frame, `filter` with anything other than one function is the frame's own
  filter.

- **Mutating shapes is deprecated; shapes will become immutable.** Immutable
  shapes keep cached values (bounds, area, shapely conversion) and hashes
  correct, and are a prerequisite for planned array-backed collections. During
  the deprecation period both forms of mutation still work, log a warning, and
  discard the shape's cached values:

  - The `inplace` argument of `set_dt`, `set_property`, `buffer_dt` and
    `strip_dt`. It currently defaults to `True`; in a future release it will
    be removed and these methods will always return a new shape. Pass
    `inplace=False` and use the returned shape:
    `shape = shape.set_dt(dt, inplace=False)`. Code that calls these methods
    and ignores the return value will stop having any effect once the
    deprecation completes.
  - Assigning to a shape's attributes after construction (`shape.dt = ...`,
    `circle.radius = ...`). Create a new shape instead.

  Collections cache arrays derived from their shapes, so a shape mutated in
  place (via either deprecated route) after being added to a collection may
  not be reflected in that collection's filters.

### Fixed

- **A collection read from a Polars `LazyFrame` no longer takes another
  row's time where points repeat.** A plan can give its rows back in another
  order on a later run (`unique()` without `maintain_order`, for instance),
  and the check that raises `ValueError` for that compared only the
  coordinates. A device that does not move has the same ones in every row, so
  its rows were given each other's times, silently, by `collect()`, `pipe()`,
  `to_polars()` and the shapes' properties. The check now also compares the
  times, and Z and M where the points have them.
- **`Coordinate` raises `ValueError` for a NaN or infinite longitude or
  latitude**, where it looped for ever. A value too large to step back by
  360 (`1e20`, say) also looped for ever; it is now reduced in one exact
  step, to the value the stepping would give. Every other coordinate is
  bounded exactly as before.
- **A longitude of 180 (or one that wraps to it) is the float `-180.0`.** It
  was the int `-180`, which `to_geojson()` wrote as `-180` where a point read
  from a frame or file wrote `-180.0`.
- **A shape's own `from_geojson()` leaves the caller's dict as it was.**
  `GeoPoint.from_geojson()` and the other shapes' took the `datetime_start`
  and `datetime_end` keys out of the feature's `properties`, and the shape
  kept the caller's dict as its own. A feature whose `properties` is `null`
  now reads as one without properties, where it raised `AttributeError`.
- **Polygons read from a shapefile no longer warn about the right hand
  rule.** Esri draws an outer ring clockwise, so every polygon read back
  gave the warning "Polygon violates the right hand rule". The ring is now
  turned as it is read, to the same shape as before, without a warning.
- **`to_pandas()` of a Polars `Array` column works without pyarrow.** It
  raised "Data must be 1-dimensional"; each row is now a numpy array in an
  object column, as with pyarrow.
- **`to_polars()` of a `Decimal('NaN')` or infinite `Decimal` property**
  gives an `Object` column holding the values, where Polars panicked.

- **`to_shapefile()` keeps the decimals of float properties.** A float was
  written with no decimals, so `1.5` read back as `1`; files written
  by 0.14.1 and earlier have their floats cut this way. A float property is
  now written with 47 decimals in its 50-character field, which keeps the
  exact value of any float from 1e-30 to just under 1e48, and reads back as a
  float (`2.0` as `2.0`, no longer `2`). A column of ints and floats is
  written as floats. Int, string, bool and date properties are written as
  before. GDAL, fiona and geopandas read the exact value; ArcGIS may show
  fewer decimals. A float too large for the field (1e50 and above, or -1e50
  and below) raises `ValueError` naming the property, where its digits were
  cut and another number written.
- **`to_shapefile()` writes a NaN or `None` in a number property as a null.**
  A NaN failed the write with a misleading pyshp error about the number of
  records, and a `None` could turn the whole column into text; both now read
  back as `None`.
- **`from_shapefile()` raises for a coordinate that is NaN or infinite**,
  naming the layer and record, where it hung.
- **`from_geojson()` raises for a NaN or infinite coordinate instead of
  never returning.** A longitude or latitude of NaN or infinity (`NaN`,
  `Infinity`, or the strings `"nan"` and `"inf"`) left the read looping for
  ever; it now raises `ValueError` naming the feature, in every file.
- **`from_geojson()` reads `"properties": null` as no properties.** It raised
  `AttributeError`; the feature now gives a shape with no properties, as a
  feature without a `properties` member always did.
- **`from_geojson()` no longer changes the dict you pass it.** It removed the
  time properties (`datetime_start`, `datetime_end` or the names you gave)
  from each feature's `properties`.
- **`from_geojson()` says which feature has no coordinates.** A geometry with
  no `coordinates` (or `null`) raised `KeyError: 'coordinates'` (a Polygon,
  `IndexError`); it now raises `ValueError: Feature 3 has no coordinates`.
  In a file of points, a time that does not parse, an end before its start
  and a coordinate that is not a number keep their error and message, with
  the feature added at the end (`... (feature 3)`).

- **Lazily read collections no longer pair rows with the wrong points when
  the source changes order.** Frame calls on a collection read from a
  `LazyFrame`, summaries such as `group_by(...).agg(...)` included, and
  `to_polars()` now raise `ValueError` when the source gives its rows back in a
  different order on a later run (for instance `unique()` without
  `maintain_order=True`, or a file rewritten since it was read). They used to
  pair those rows with other rows' points and times without saying so.

- **`bounds` of `GeoCircle`, `GeoEllipse` and `GeoRing` now contains the
  shape.** The boxes were drawn through the shape's due north, east, south and
  west points (or, for a wedge, a coarse outline), but away from the equator a
  curved shape's widest point is not due east or west of its center, so parts
  of the shape stuck out: by up to 1.6 km for a 100 km circle at 85° latitude,
  and 16 km for a 100 km ring. Circles and full rings are now exact (a circle
  reaching a pole spans every longitude); ellipses and wedges are sampled and
  padded by the most the outline can bulge between samples, which also covers
  a wedge's straight edges. The values change slightly, and more at high
  latitudes. `circumscribing_rectangle()`, the GeoJSON `bbox` and
  `collection.bounds` change with them.
- **Zero-area polygons no longer crash `centroid`.** `GeoPolygon.centroid` and
  `MultiGeoPolygon.centroid` raised `ZeroDivisionError` ("weights sum to zero")
  for degenerate rings — collinear or duplicate coordinates — because there was
  no area to weight the triangle decomposition by. Such rings now fall back to
  the mean of their vertices.
- **`GeoPolygon.centroid` now reports a Z value whenever the polygon has one.**
  `has_z` is true if *any* coordinate carries a Z value, but the centroid took
  the first coordinate's Z, yielding `centroid.z is None` on a `has_z` polygon
  whose Z values started later in the outline. The first Z value present is now
  used.

- **`intersects_shape()` and `contains_shape()` no longer raise `KeyError` on
  shapes that traverse a segment twice.** A `GeoLineString` that doubles back
  along its own path, or a polygon with a spike that retraces an edge, produced
  two sweep line segments that compared equal, so only one entered the active
  set and the second attempt to retire it failed. Segments are now identified by
  position rather than by coordinates.
- **Shapes touching at exactly one boundary point now report an intersection
  regardless of argument order.** Where one segment's highest point was another
  segment's lowest, the sweep line could retire the first before ever testing it
  against the second, so `a.intersects_shape(b)` and `b.intersects_shape(a)`
  could disagree. Events at the same position are now ordered starts first.
- **Horizontal edges no longer linger in the sweep line's active set.** They
  generated two start events and no stop event, so once passed they were tested
  against every remaining edge in the shape. Answers were unaffected; the cost
  was wasted work.

- **`circumscribing_circle()` no longer raises `RecursionError` on large
  polygons.** The minimum bounding circle used a recursive formulation of
  Welzl's algorithm that recursed once per coordinate, so any `GeoPolygon` with
  roughly 990 or more vertices — an ordinary imported coastline or admin
  boundary — hit Python's recursion limit. It is now iterative and has been
  exercised to 100,000 coordinates.
- **`GeoBox.circumscribing_circle()` now contains the box.** It was centered on
  the box's centroid and measured out to a single corner, which at higher
  latitudes left the other corners outside the "circumscribing" circle — by 17%
  of the radius for a box spanning 70–85° N.
- **Bounding circles no longer disturb the caller's random state.** The
  algorithm drew from the global `random` module, so calling
  `circumscribing_circle()` shifted the sequence returned by the caller's own
  `random` calls. It now uses a private generator, seeded per call, which also
  makes results reproducible run to run.
- **`dist_xyz_meters` is accurate at short range.** It took `acos` of a dot
  product, which loses nearly all precision for close coordinates — it reported
  about a tenth of a meter between a coordinate and itself. It now recovers the
  angle with `atan2`, which is well-conditioned across the whole range.
- **`round_half_up` actually rounds halves up now.** It nudged values by a fixed
  `10 ** -(precision + 12)` before deferring to `round()`. That epsilon falls
  below the float's own spacing as the value grows, so the rounding mode changed
  silently with the magnitude of the input — at the precisions this library uses
  for coordinates, centroids, and geometric predicates it never took effect at
  all, leaving plain banker's rounding behind a function named for the opposite.
  It is now exact, and rounds halves **away from zero** rather than toward
  positive infinity, so `round_half_up(-0.5, 0)` is `-1.0` where it was `-0.0`.
  The previous direction quietly biased western longitudes and southern
  latitudes against their positive counterparts.
- **Boundary intersections are detected when Z values are present.**
  `find_line_intersection` compared a `(lon, lat)` pair against whole
  `to_float()` tuples, which carry Z when set, so a Z-carrying endpoint could
  never register as a boundary intersection.

- **Vincenty no longer falls back to Haversine silently.** When the iteration
  fails to converge — usually near-antipodal coordinates — `vincenty_distance`
  and `vincenty_bearing` return the spherical Haversine result instead. That is
  the right answer to return, but a caller who selected Vincenty for its
  accuracy was never told they had stopped receiving it. Both now warn once.
- **`serialize_kml` emits an XML declaration for non-UTF-8 output.** An XML
  document with no declaration is UTF-8 by definition, so a document encoded as
  anything else was undecodable by any consumer that did not already know which
  encoding had been chosen. UTF-8 output is unchanged.
- **`serialize_kml` infers KMZ from a stream's name.** The `.kmz` extension was
  only honored for a path, so passing an open file object for a `.kmz` path
  silently wrote uncompressed KML into it.
- **`parse_kml` reports an over-long string as a bad path.** A long garbage
  string reached the filesystem existence check and escaped as
  `OSError: [Errno 36] File name too long` rather than the `FileNotFoundError`
  a short garbage string produces. Strings containing null bytes behaved the
  same way.

### ⚠️ Behavior Changes

- **`to_shapefile()` writes the dbf fields in the order their names first
  appear.** The order came from a set, so it changed from one Python process
  to another. A property whose values are of more than one type (other than
  ints and floats, which are a float field) is now always a text field; its
  type also came from that set, so it was sometimes a number field that could
  not hold the text. The "Conflicting data types" warning is given as before.

- **`from_shapefile()` reads each layer's `.prj` and converts other CRSs to
  WGS84.** It took every coordinate as longitude and latitude whatever the
  file's `.prj` said, so a shapefile in a projected CRS was silently misread: a
  point at lon 14, lat 45 stored in EPSG:32633 came back as lon -15.30,
  lat -43.23. A layer whose `.prj` names another CRS is now projected to
  WGS84 as it is read, as `from_geopandas()` does. A layer with a WGS84
  `.prj`, or with none, is read as before (but see the next entry) and does
  not need pyproj.
  Reading a `.prj` in another CRS needs the `proj` extra; without it, the
  coordinates are read as WGS84, as before, with a one-time warning. A
  `.prj` that cannot be read (not WKT, say) is also read as WGS84 with a
  warning naming the layer, and an empty `.prj` counts as none. In both cases
  a `crs` you pass is used in place of WGS84.
- **`from_shapefile()` raises `ValueError` where a layer's CRS is not known
  and its values cannot be degrees.** With no `.prj`, or one that cannot be
  read or checked, and no `crs` given, a latitude beyond ±90 or a longitude
  beyond ±360 was wrapped into a valid-looking place: a UTM point at lon 14,
  lat 45 came back in the South Atlantic. The error names the layer and
  record. Pass `crs` to say what the values are in; `crs='EPSG:4326'` reads
  them as before. Projected values small enough to be degrees are still read
  as WGS84.
- **`from_geojson()` follows a file's own `crs` member.** A file with the
  2008 GeoJSON `"crs": {"type": "name", "properties": {"name": ...}}` member
  naming a CRS other than WGS84 was read as if it were WGS84; its coordinates
  are now projected to WGS84 as they are read (this needs pyproj,
  `geostructures[proj]`). A member naming WGS84 (`EPSG:4326`, `CRS84` and
  their URN forms), a `link` member, and a file without one are read exactly
  as before, and need no pyproj.
- **A GeoJSON file of points builds each point when it is first asked for.**
  `from_geojson()` on a file whose every feature is a Point no longer builds
  the shapes as it reads (see Performance), so a shape's own warnings would
  appear when it is built rather than during the read. A point has none of
  its own: the one warning such a read gives, that a time without a timezone
  is taken as UTC, is still given by the read, and as before only where a
  feature has one naive time and no other. A file with any other shape is
  read shape by shape, as before, and gives its warnings (a ring closed or
  flipped) during the read.

- **`from_geopandas()` converts frames in other CRSs to WGS84.** It read the
  geometry's coordinates as longitude and latitude whatever the frame's CRS, so
  a frame in a projected CRS was silently misread: a point at lon -76, lat 37
  stored in EPSG:3857 came back as lon 78.70, lat -54.00. A frame whose CRS is
  set and is not EPSG:4326 is now reprojected to EPSG:4326 first (the frame you
  pass in is not modified). Frames in EPSG:4326, and frames with no CRS, are
  read exactly as before.
- **`circumscribing_circle()` returns the smallest enclosing circle for every
  shape that computes one numerically.** `GeoLineString`, `GeoRing` wedges,
  `GeoBox`, `MultiGeoPoint`, `MultiGeoLineString`, and `MultiGeoPolygon`
  previously centered the circle on the shape's centroid and measured out to the
  farthest coordinate, giving a circle up to several times larger than
  necessary. `GeoCircle`, `GeoEllipse`, and full `GeoRing`s are unchanged —
  their circles are exact analytically, and computing one from discretized
  boundary coordinates would be smaller than the shape itself. Coordinates
  spanning more than a hemisphere cannot be covered by a spherical cap, and fall
  back to an enclosing but non-minimal circle with a warning.
- **Geometric predicates use an explicit tolerance instead of rounding.**
  `find_line_intersection` and the point-in-polygon ray caster snapped values to
  ten decimal places to absorb float error. Rounding is a grid rather than a
  tolerance, so two values the same tiny distance apart compared equal or
  unequal depending on which side of a grid line they happened to fall on. Both
  now compare against `COORDINATE_TOLERANCE` (1e-6 degrees, roughly 11 cm at the
  equator, matching the six decimal places coordinates are normalized to
  elsewhere). Points nearer an edge than that are treated as lying on it.
- **Computed values are no longer quantized unless you ask.** Functions that
  return values now keep their full precision by default; only functions that
  return formatted strings (`Coordinate.to_dms`, `to_qdms`) still round, because
  their output format requires a fixed number of digits.
  - `GeoBox.centroid` and `GeoLineString.centroid` rounded to seven decimal
    places, discarding roughly a centimeter of real precision and disagreeing
    with `GeoPolygon.centroid`, which never rounded.
  - `calc.bearing_degrees`' `precision` keyword now defaults to `None`, meaning
    no rounding, rather than `5`. Its output is now identical to that of its
    replacement, `geodesic.bearing_degrees`, so migrating no longer changes
    results. Pass `precision=5` to restore the old value.
  - `calc.inverse_haversine_radians` and `calc.inverse_haversine_degrees` no
    longer round to seven decimal places.

  - `Coordinate.to_projection` and `Coordinate.from_projection` no longer round
    to six decimal places. That constant was applied in the target CRS's own
    units, so it meant a micrometer in EPSG:3857 but eleven centimeters in a
    degree-based CRS like EPSG:4269. Reprojecting a coordinate with more than
    six decimal places used to discard up to 5.6 cm irrecoverably.

  `Coordinate.from_qdms` still rounds to six decimal places, matching the
  resolution its `DDDMMSSHH` input format can actually carry.

  **If you compared reprojected coordinates with `==`**, that comparison
  succeeded before only because both sides had been quantized onto the same
  6-decimal grid, and it silently failed for any input finer than that. Use the
  new `Coordinate.is_close` instead, or call `round_half_up(value, 6)` yourself
  to opt back into the old precision.

- **The `serialize_*` functions raise `TypeError` on inputs that are not shapes
  or collections.** They previously reached straight for a `to_wkt`/`to_geojson`
  method and surfaced an `AttributeError` naming a method the caller had never
  heard of.
- **`serialize_shapefile` raises `ValueError` on an empty collection.** A
  shapefile's geometry type is fixed by its header and taken from the shapes
  present, so an empty collection produced an archive containing no members at
  all — 22 bytes of end-of-central-directory record, which reads as a corrupt
  zip rather than as an empty result.
- **`to_geopandas()` labels the returned frame `EPSG:4326`.** The frame
  previously had no CRS (`crs` was `None`), although its coordinates are
  WGS84. Code that reprojects it with `to_crs()` no longer needs to call
  `set_crs()` first. **Calling `set_crs()` on it with a different CRS now
  raises `ValueError`**; use `to_crs()` to transform the coordinates, or pass
  `allow_override=True` to relabel them without transforming.
- **`from_shapely` no longer goes through WKT text.** A collection's
  `from_shapely` reads coordinates directly from the geometries, so they are
  now exact. Previously GEOS's WKT output lost the last bit of roughly 1 in
  200 coordinates on the way in.
- **Collections read from shapely create their shapes on demand.** Indexing,
  iterating, filtering and exporting create only the shapes they touch;
  accessing `geoshapes`, or modifying the collection, creates them all. A
  given row is always the same object once created.
- **`from_shapely` rejects unconvertible input up front with a `ValueError`:**
  missing, empty or unsupported geometries, and NaN or infinite coordinates.
  A missing geometry previously raised `AttributeError`.
- **`from_geopandas` and `to_geopandas` no longer go through WKT text.** Both
  read and write coordinates directly, so a GeoDataFrame round trip is now
  exact. Previously GEOS's WKT output lost the last bit of roughly 1 in 200
  coordinates on the way in, and `to_geopandas` rounded every coordinate to 12
  decimal places on the way out. The returned frame is still labelled
  `EPSG:4326`, and frames in other CRSs are still converted to WGS84 before
  they are read.
- **`to_geopandas` geometries are each shape's own `to_shapely()`.** Shapes
  carrying M values, which shapely geometries can't represent, are still
  exported via WKT.
- **Collections read from geopandas create their shapes on demand**, as
  collections read from shapely do, and `from_geopandas` rejects the same
  unconvertible input up front with a `ValueError`.
- **`GeoCircle`, `GeoEllipse` and `GeoRing` outlines are computed with numpy
  under Haversine.** `bounding_coords()` places all of a shape's outline points
  in one numpy call instead of one `math` call per point. `to_shapely()`, bulk
  collection conversion, WKT, GeoJSON and every other output are built from
  `bounding_coords()`, so they keep agreeing exactly with each other. Compared
  with earlier releases, some coordinates can differ in the last bit (about
  1e-15 degrees). The last bit can also vary between machines, because numpy
  may use CPU-specific vectorized trig routines. Vincenty and Karney outlines
  are still computed point by point.

- **`to_geopandas()` gives its columns in a fixed order: the data columns,
  then `datetime_start` and `datetime_end`, then `geometry`.** The order came
  from a Python set, so it changed from one session to the next (string
  hashing is randomised). Data columns now come in the order the collection
  holds them (a frame's own order, or the order the shapes' properties first
  name them), and `include_properties` still gives its own order. The
  columns, their names and types, the values and the CRS label are as before.

### Features

- **`from_shapefile(..., as_frame=..., crs=...)`, `to_shapefile(..., crs=...)`
  and `from_fastkml_folder(..., as_frame=...)`**, new last keywords.
  `as_frame` holds the data read in `'light'` (the default: geostructures' own
  table for a shapefile of points, the shapes for anything else), `'polars'`
  or `'pandas'`, as `as_frame()` does; frames hold points only for now.
  `from_shapefile`'s `crs` names the CRS of a layer whose `.prj` is missing
  or can't be read (one that can be read wins). `to_shapefile`'s `crs`
  projects the coordinates and writes that CRS's `.prj` as Esri WKT, which
  GDAL and pyproj both read back; without it the output is unchanged.
- **`from_geojson()` takes `as_frame` and `crs`**, two new last keywords.
  `as_frame='polars'` or `'pandas'` gives a collection holding its data in
  that tool's frame, ready for frame calls
  (`FeatureCollection.from_geojson(gj, as_frame='polars').filter(pl.col('speed') > 5)`),
  as `from_geojson(gj).as_frame('polars')` does; the default, `'light'`, holds
  it in geostructures' own light table. Frames hold points only for now, so
  `'polars'` and `'pandas'` raise `ValueError` for a file holding other
  shapes. `crs` names the CRS the file's coordinates are in (for instance
  `crs='EPSG:3857'`); they are projected to WGS84 as they are read, Z values
  passing through. A CRS named in the file's own `crs` member wins over the
  keyword. Without either, nothing is projected and pyproj is not imported.

- **Collections filter with numpy.** `filter_by_dt`, `filter_by_intersection`,
  `filter_contained_by`, `filter_contains`, `intersects`, and `Track` time
  slicing now work from arrays derived from the collection's shapes (computed
  on first use, and carried over to filtered results) rather than testing every
  shape. Candidates are first narrowed by bounding envelope and time; GeoPoints
  tested against a `GeoPolygon` or `GeoBox` are then resolved with a vectorized
  point-in-polygon test, and anything else with the existing per-shape methods,
  so results are unchanged. GeoPoints tested against a `GeoCircle`,
  `GeoEllipse` or `GeoRing` are resolved with vectorized distance and bearing
  tests while the Haversine algorithm is selected (the default), re-testing
  points within a hair of the boundary with the shape's own method so results
  stay identical. On 300k timed points, repeated filters run 30-145x faster
  than before, and filtering by a curved shape runs 11-12x faster.
  `collection.bounds` takes GeoPoints' coordinates from the same arrays,
  visiting only other shapes.
- **`collection + shape`** adds a single shape to a copy of a `FeatureCollection`
  or `Track`, and **`collection.filter(predicate)`** subsets by an arbitrary
  function, returning the same collection type. `+` reuses the filtering
  arrays of the collections it combines.
- **Collections can be modified in place.** `FeatureCollection` supports
  `append`, `extend`, `insert`, `remove`, `pop`, `clear`, `+=`, and item and
  slice assignment and deletion. `Track` supports the same except `insert`,
  and keeps itself ordered by start time: added shapes take their place in
  time (after any shapes starting at the same time), and replaced shapes are
  re-ordered. Both also gain `index` and `count`. Modifying a collection
  discards its cached values, and the filtering arrays are rebuilt on next use
  from values cached on each shape (bounding envelopes), so they stay cheap to
  rebuild.
- **`HasherBase.hash_gaussian(shape, shape_probability, grid_probability, max_hashes)`**
  — treats a `GeoCircle` or `GeoEllipse` as enclosing `shape_probability` of a
  2-D Gaussian (e.g. `0.95` for an ellipse containing 95% of the probability)
  and returns the most probable geohashes holding at least `grid_probability` of
  its probability, as `{geohash: probability}`. A Gaussian never reaches zero,
  so `grid_probability` must be under 1 to avoid hashing the whole globe. Starts
  at the hasher's resolution and coarsens as needed to return no more than
  `max_hashes` geohashes, falling back to `{'': 1.}` (the whole globe) if even
  the coarsest resolution needs more.
  Supported by `H3Hasher` and `NiemeyerHasher`, which gain `coarsen()`,
  `get_cell_boundary()` and `get_neighbors()` to support it.
- **`collection.to_polars(include_properties, lazy, return_geometry,
  geometry_as, crs)`** converts a `FeatureCollection` or `Track` to a Polars
  frame with one row per shape. Columns come in this order: the data columns,
  then the start and end times when any shape has one, then the geometry.
  Times keep the names the source gave them (`datetime_start` and
  `datetime_end` where it had none; one column, written once, where one source
  column held both) and their time zone. The geometry is, with
  `geometry_as='geostructures'` (the default), a `geometry_type` column (a
  `pl.Enum` of geostructures' shape class names) and then the coordinates:
  `longitude` and `latitude` under the source's own names, and `z` and `m`
  where the points have them. Points only for now: on a collection holding
  other shapes it raises `ValueError` naming `geometry_as='wkt'`, which
  writes one `geometry` column of each shape's `to_wkt()` text instead and
  works for every shape. `return_geometry=False` leaves the geometry out, and
  `crs` projects the coordinates (or the WKT) to another CRS. A collection
  read by `from_polars` gives back its frame's own data columns, not
  rebuilt, so `from_polars(df).to_polars().select(df.columns)` equals `df`;
  at 11 million rows read from Parquet it takes about 3 ms (it built a dict
  per row before, about 80 s). `lazy=True` returns a `LazyFrame`; for a
  collection holding one nothing is run, and with no frame calls made on it
  the plan is the source's own, renamed, so filters still reach the source.
  Where the plan is not the source's own (a subset, coordinates wrapped or
  projected on the way in, a time with a missing value, WKT), the stored
  points and times are added inside the plan, after a check that the plan's
  rows are the collection's in order: a plan that gives its rows back in
  another order on a later run (`unique()` without `maintain_order`, for
  instance) raises `ValueError` when collected, as collecting the
  collection does, rather than pairing rows with other rows' points.
  A column geostructures writes whose name a data column already has is
  written as `gs_<name>`, with a `geostructures.errors.ColumnRenamedWarning`
  once a session, and reads back under its own role (`from_polars` and
  `from_pandas` take `gs_<name>` beside a column `<name>` as geostructures'
  own), so round trips don't add another prefix each time. The output never shows the `__row` column frame calls use.
  The `geometry` keyword of earlier development versions (`'label'`, or
  `'shape'` for a column of the shapes themselves) is gone: it was never
  released. For a collection built from shapes, a property becomes a typed
  column only when every value stays equal in that type, and a `pl.Object`
  column otherwise: ints mixed with floats become `Float64` (unless an int is
  beyond 2**53), datetimes in several time zones become one UTC `Datetime`
  column (the same instants), and ints mixed with strings, or dicts with
  different keys, become `pl.Object` rather than being changed to fit one
  type. A shape that lacks a property has a null there. A collection read by
  `from_pandas` converts column by column without pyarrow, giving the types
  and values pyarrow's own conversion gives (a float NaN as null, a category
  of strings as `Categorical`, datetimes in their own unit); where pyarrow is
  installed its own conversion is used. Requires the `polars` extra
  (`pip install geostructures[polars]`).
- **`collection.to_pandas(include_properties, return_geometry, geometry_as,
  crs)`** converts a collection to a pandas `DataFrame`, with `to_polars`'
  columns and names, and the geometry always as WKT: one `geometry` column of
  each shape's `to_wkt()` text, for points too (`geometry_as='wkt'` is the
  only value; pandas has no column type for a line's or polygon's
  coordinates). A collection read by `from_pandas` gives back its frame's own
  data columns and index, sharing their memory; under pandas 2 without
  copy-on-write they are copied, so changing the output never changes the
  frame or the collection. Needs pandas only (`geostructures[pandas]`); a
  collection holding a Polars frame converts column by column, without
  pyarrow (giving the types pyarrow would: a `Categorical` or `Enum` as a
  pandas category, a `Date` as `datetime64[ms]`, datetimes in their own unit,
  an integer column with a missing value as `float64`), or with pyarrow's own
  conversion where it is installed.
- **`collection.as_frame(tool)` moves a collection's data into Polars, pandas
  or geostructures' own light table.** `tool` is `'polars'`, `'pandas'` or
  `'light'`; the result is a new collection of the same class (a `Track`
  stays a `Track`, in its order), and the original is unchanged. Only the
  data changes holder: every point and time stays exactly as it was. Moved
  into Polars or pandas, a collection takes frame calls, so
  `FeatureCollection(shapes).as_frame('polars').filter(pl.col('speed') > 5)`
  works, and a shape it hands out carries its row as the frame has it then (a
  column added by `with_columns` shows in `fc[i].properties`). Between Polars
  and pandas the tools' own conversion is used (column by column without
  pyarrow, as `to_pandas` and `to_polars` do), and the source's column names
  are kept. A collection holding a `LazyFrame` is collected first for
  `'pandas'` or `'light'`, with the same row-order check as `collect()`. A
  collection already held by the tool asked for is returned itself, and
  `'light'` on a collection built from shapes is that collection. Moved into
  the light table, a collection takes no frame calls. Frames hold points only
  for now: a collection holding other shapes raises `ValueError` for
  `'polars'` or `'pandas'` (`to_polars()` and `to_pandas()` still give a table
  of it). A property some shapes lack is a missing value in a frame, so it
  comes back as `None` in those rows. Another name raises `ValueError`, and a
  tool that is not installed raises `ImportError` naming the extra to install.
- **`FeatureCollection(shapes, as_frame='polars')` and
  `Track(shapes, as_frame=...)`**, a new last keyword, give the same
  collection as `FeatureCollection(shapes).as_frame(...)`. The default,
  `'light'`, keeps the list of shapes exactly as before.
- **A collection built from shapes keeps its table.** The first `to_polars()`,
  `to_pandas()` or `as_frame()` builds one table of the shapes' properties,
  times and points, and later calls reuse it; it is dropped when the
  collection is changed in place (`append`, `del fc[i]` and the rest), and
  built again when a shape in it is changed in place (the deprecated
  `inplace=True` methods). Nothing is built when the collection is made, and
  `fc[i]` is still the shape given. The table is left out of pickles, and
  `copy.copy(fc)` now gets its own list of the shapes, so changing the copy
  in place no longer changes the original (it shared the list before).
  `to_pandas()` on such a collection now
  keeps a column of mixed values (ints with floats, say) as an `object`
  column holding the values as they are, rather than letting pandas convert
  them.
- **A frame call on a collection that holds no frame says what to do.** The
  `AttributeError` now ends "use fc.as_frame('polars') or
  fc.as_frame('pandas') first", or, for a collection holding shapes other
  than points, that frames hold points only for now and `to_polars()` or
  `to_pandas()` give a table.
- **Collections display as a table in notebooks.** A `FeatureCollection` or
  `Track` on a line by itself shows a header, such as
  `FeatureCollection: 4,000 shapes x 6 fields (GeoPoint)`, and its
  `to_polars()` table; longer than ten shapes, only the first five and last five
  are shown and converted. Needs the `polars` extra; without it the notebook
  shows `repr()` as before. `repr()` and `print()` are unchanged.
- **Array-based shapely interchange.** Collections convert to and from shapely
  in vectorized calls: the new `collection.to_shapely()` returns a numpy array
  of geometries, each identical to that shape's own `to_shapely()`, and
  `from_shapely` accepts any sequence of geometries (a numpy array, a
  GeoSeries or a list) as well as a GeometryCollection. Reading 100k points
  with `from_shapely` takes ~0.02s, down from ~1.2s.
- **Array-based geopandas interchange.** `from_geopandas` and `to_geopandas`
  convert geometries, and `datetime64` time columns, as whole arrays. Reading
  300k timed points from geopandas is ~30x faster (6.9s to 0.23s), a read,
  filter and export of them ~16x faster (7.2s to 0.44s), and the collection
  holds them in under half the memory.
- **`to_polars()` and the notebook display read lazily held collections
  without creating their shapes.** For a collection read from shapely or
  geopandas, labels, times and properties come from the source data, and the
  result is the same as for ordinary shapes. `to_polars()` on 300k timed points
  read from geopandas takes ~1.3s, down from ~3.6s. `geometry_as='wkt'`
  creates the shapes of a collection that is not all points, as the text is
  each shape's own.
- **Coordinate arrays in and out: `from_ragged_array` and `to_ragged_array`.**
  Collections convert to and from the GeoArrow-compatible ("ragged array")
  layout of `shapely.from_ragged_array` and `shapely.to_ragged_array`: a
  geometry type, an array of coordinates, and offset arrays delimiting each
  geometry's parts. A collection built from arrays creates its shapes only as
  they are accessed; 300k points build in ~0.09s. Every shape must convert to
  the same shapely geometry type, though single geometries mixed with their
  multi type are promoted to it. Geometry only: no times or properties.
- **`from_ragged_array` of lines no longer needs shapely**, and nor does
  `to_ragged_array` of the collection it gives. The collection holds the
  coordinates as one array, so `bounds` and the filters create only the lines
  a filter has to test exactly. The arrays given are copied, unless they are
  read-only, when they are shared; the coordinates `to_ragged_array` gives
  back for such a collection are read-only. Pickles, copies and exports of a
  filtered collection carry only its own lines. Invalid input (offsets that
  do not fit the coordinates, or a line of one vertex) always raises
  `ValueError`. Lines with a NaN Z value are read as before, and created at
  once.
  A subset does not see a later change made in place (deprecated) to a line of
  the collection it was taken from, nor that collection a change to the
  subset's, unless the line had been created before the subset was taken.
- **`from_ragged_array` of polygons no longer needs shapely**, and nor does
  `to_ragged_array` of the collection it gives. All that is said of lines
  above holds for polygons, whose holes are held in the same array. Open rings
  are closed and clockwise ones reversed as `GeoPolygon` does it, once, as
  they are read, and without its "right hand rule" warning; `to_ragged_array`
  gives holes clockwise, as before. `to_shapely` on such a collection creates
  no shapes. A ring needs at least three vertices, and an empty ring now
  raises `ValueError` as the arrays are read.
- **`from_ragged_array` of multipoints, multilinestrings and multipolygons no
  longer needs shapely**, and nor does `to_ragged_array` of the collection it
  gives. All that is said of lines and polygons above holds for these, whose
  parts are held in the same way. A multi-shape with an empty part now raises
  `ValueError` as the arrays are read.
- **`from_ragged_array` no longer needs shapely for any input**: points, and
  shapes of any type with a NaN Z value, are now read without it too.
  `to_ragged_array` still does for points and for a collection with a NaN Z
  value. A NaN or infinite longitude or latitude of a point is named in the
  error, and a geometry type that is not one of the six always raises
  `ValueError`.
- **`FeatureCollection.from_polars(df, time_start_field, time_end_field,
  lon_field, lat_field)`**, and the same on `Track`, reads a Polars `DataFrame`
  or `LazyFrame` into a collection, the way back from `to_polars()`. Each row
  becomes a `GeoPoint` at its `longitude` and `latitude` columns (null, NaN or
  infinite values raise `ValueError`), with times read as `from_geopandas`
  reads them and every other column a property. It reads both forms
  `to_polars()` writes: a `geometry_type` column (Enum, Categorical or
  String; every row `'GeoPoint'` for now, else `ValueError`, which says to
  rename or drop a text `geometry_type` column of the frame's own to keep it
  as data) is not a property, and `z` and `m` columns after it are the
  points' Z and M (before it, where data columns go, they are data); and a `geometry` column of WKT points, read when the frame has no
  longitude and latitude columns, gives the points (a row that is not the WKT
  of a point raises `ValueError`). A `geometry` column holding shapes gives
  those shapes back as they are; beside a `geometry_type` column (a
  collection's own `geometry` property, as `to_polars()` writes it) any other
  `geometry` column is a property; otherwise it is dropped. Points are
  created only as they are accessed: reading, filtering,
  `bounds`, `to_polars()` and the notebook display create none, and Shapely is
  needed only to export them. 25 million points read in ~0.8s. Requires the
  `polars` extra.
- **`FeatureCollection.from_pandas(df, time_start_field, time_end_field,
  lon_field, lat_field, crs)`**, and the same on `Track`, reads a pandas
  `DataFrame` of points with `from_polars`' arguments. Each row becomes a
  `GeoPoint` at its `longitude` and `latitude` columns (null, NaN or infinite
  values raise `ValueError`), with times read as `from_geopandas` reads them
  and every other column a property, valued as `to_dict('records')` gives it;
  the index is not read. Like `from_polars`, it reads a `geometry_type`
  column and a `geometry` column of WKT points (as `to_pandas()` writes it)
  back. A `geometry` column holding shapes gives those shapes back as they
  are; any other `geometry` column is a property beside a `geometry_type`
  column, and dropped otherwise. Column names must
  be unique. The frame is held as it is: float64 coordinates and microsecond
  time columns without missing values are read without a copy, the other
  columns share the frame's memory, and a subset (a filter, a slice, a `Track`
  put in time order) takes its rows from the frame, the points and the times
  together. Points are created only as they are accessed: reading, filtering
  and `bounds` create none. Under pandas 2 without copy-on-write (its
  default), a later in-place write to the frame given is also seen in the
  collection's properties, as in any pandas view of that frame; under pandas
  3, or with copy-on-write on, the two stay independent. Needs pandas only,
  not geopandas or Shapely; requires the `pandas` extra. pandas 2 works,
  with a warning once per session recommending pandas 3 (which needs Python
  3.11 or later).
- **Frame calls: Polars and pandas methods on a collection.** A collection
  read by `from_polars` or `from_pandas` keeps its frame, and takes that
  frame's own methods in the tool's own syntax; a call that gives back the
  collection's rows is a collection again, each row with its point and time.
  The four entries below give the rules for a Polars `DataFrame`, a Polars
  `LazyFrame`, pandas, and geostructures' own in-place methods; the README's
  new section "Frame calls on a collection" has them all with examples. Across
  all three: for each call geostructures also lends a `__row` column (each
  row's position, removed afterwards), which a Polars expression over every
  column (`pl.all().cast(pl.String)`) can reach, giving Polars' own frame with
  a warning; pandas' calls over the whole frame pass it by (see below). A call that only renames data columns stays a collection, and
  renaming `__row` is ignored. The warnings are `UserWarning` subclasses in
  `geostructures.errors` (below): `NotACollectionWarning`,
  `RowsRefusedWarning`, `TrackOrderWarning` and `FrameDroppedWarning`.
- **Frame calls on a collection read by `from_polars` from a `DataFrame`.**
  A method or attribute the collection does not have is handed to the frame
  it holds, in Polars' own syntax, and a call that gives back the
  collection's rows (filtered, reordered or repeated) is a collection again,
  of the same class, with each row's point and time kept with it:
  `fc.filter(pl.col('speed') > 5).sort('t').with_columns(knots=pl.col('speed') * 1.944)`.
  For the length of each call the frame also holds each point's longitude
  and latitude and its times, under the names the source gave them, so they
  can be used in the call; a change made to one of them is not kept (move a
  point or change its time with geostructures' own methods). A source read
  with a `crs` lends `longitude` and `latitude`, in WGS84. Frame calls and
  geostructures' own methods mix in one chain. What is not the collection's
  rows comes back as Polars gave it: a Series (`fc['speed']`), a summary
  (`describe()`, `min()`, `count()`), an export (`write_parquet`, `to_dict`),
  or, with a `NotACollectionWarning`, a frame that no longer has the rows
  (`fc.select(pl.col('speed').mean())`). A call that adds rows with no point
  or time (a full join, `shift`) is refused with a `RowsRefusedWarning`, and
  the collection is returned unchanged; a left join repeats points. A frame
  call on a `Track` whose result is out of time order gives a
  `FeatureCollection`, with a `TrackOrderWarning`; the track itself is never
  changed. `fc['column']` gives a column and `fc[mask]` the rows where a
  boolean mask is true. `filter`, `count` and `remove` are geostructures' own
  when given a function or a shape and Polars' otherwise, `extend` is Polars'
  when given a frame (whose rows have no point or time, so it is refused like
  a concat), and `copy`, `clear`, `index`, `first` and `last` stay
  geostructures'. Reshapes (`unpivot`, `pivot`) give Polars' own frame. A
  call that only renames columns (`fc.rename(str.upper)`,
  `fc.select(pl.all().name.suffix('_x'))`) stays a collection, with the data
  columns renamed; a lent column renamed (`fc.rename({'lon': 'x'})`) is
  given its name back, as any change to one is discarded. The row numbers
  geostructures adds for the length of a call never reach a result or a
  column (`fc['__row']` raises Polars' own error). On a `LazyFrame`, a
  summary or export (`count()`, `describe()`, `explain()`, `profile()`,
  `sink_*`) stays lazy but first works out the rows (running the plan once
  after a chain), so its own plan is built without them; `serialize()` and
  `explain(optimized=False)`, which would print them, raise `TypeError`.
  Three places can still show geostructures' bookkeeping, in text only:
  `print()` and the notebook display of a `LazyFrame` given back by a
  summary after a chain, or as not the collection's rows, name `__row`;
  for a collection read from a `LazyFrame`, the same displays name the
  `__gs_lon` and `__gs_lat` columns (and `__gs_z`, `__gs_m`,
  `__gs_start` and `__gs_end` where the points have them) that check
  the row order, as does
  `explain()` after geostructures' own row subsets (`fc[i:j]`, a mask,
  `filter_by_*`, `Track[datetime]`); and on a `LazyFrame`, Polars' own error
  messages, such as `unnest('x')`'s, can name both. Collections built from
  shapes take no frame calls.
  `fc.lazy()` gives a collection holding a `LazyFrame` (see below).
- **Frame calls on a collection read by `from_polars` from a `LazyFrame`.**
  The same calls, in the same syntax, as on a `DataFrame`: each adds to the
  plan and runs nothing. The collection a chain gives works out its rows the
  first time something needs them (`len()`, a shape, iteration, `bounds`,
  geostructures' own filters, an export), by running the plan for those rows
  alone; the data columns stay in the plan until a row's properties are read.
  The lent columns are taken from the points again before every call, so a
  change made to one in one call is not seen by the next, as on a
  `DataFrame`. `fc.collect()` gives a collection holding the collected
  `DataFrame` (the plan run once) and `fc.lazy()` one holding a `LazyFrame`.
  Summaries and exports (`describe()`, `min()`, `sink_parquet`, `explain()`)
  give Polars' own result. Some checks can only be made when the plan runs: a
  chain that added rows with no point or time (a full join, `shift`), or
  changed the lent row numbers, raises `ValueError` when its rows are first
  needed, where a `DataFrame` refuses the call or returns Polars' frame;
  collect first to get those. A call on a `Track` works out its rows at once,
  to know whether they are still in time order. A collection holding a
  `LazyFrame` cannot be changed in place: `append`, `extend`, `insert`,
  `pop`, `remove`, `clear`, `del` and item assignment raise `TypeError`;
  `collect()` it first. These worked before, by creating every shape and
  dropping the frame.
- **`inspect()` on a collection holding a `LazyFrame` prints only your
  columns.** It gives Polars' own `LazyFrame`, and what it prints when the
  plan runs no longer includes the row numbers or any other column
  geostructures adds.
- **Frame calls that keep every row in place, such as `with_columns`, are
  faster.** They no longer copy the row numbers back to check that the rows
  are unchanged; the saving is largest on a Polars frame read from Parquet in
  many chunks.
- **Frame calls on a collection read by `from_pandas`.** The same calls as on
  a Polars `DataFrame`, in pandas' own syntax:
  `fc.query("kind == 'cargo'").sort_values(['track', 't']).assign(knots=...)`.
  The lent columns, the results that are pandas' own (a Series, a summary
  such as `describe()` or `count()`, an export such as `to_csv`), the
  refusals and the `Track` rule are as for Polars. `fc[['a', 'b']]` keeps the
  rows, so it is a collection holding only those data columns;
  `drop_duplicates()` compares every column but the row numbers. Reshapes
  (`melt`, `stack`, `pivot`) give pandas' own result, and `add_suffix`,
  `add_prefix` and other renames of every column stay a collection.
  `fc['knots'] = fc['speed'] * 1.944` sets a column; assigning to a lent
  column (`fc['lon'] = ...`) raises `ValueError`, since points and times are
  changed through geostructures' own methods. Calls that change the frame in
  place (`inplace=True`, `pop('column')`, `insert(0, 'column', values)`,
  `update`, and writes through `loc`, `iloc`, `at` and `iat`) change the
  collection's frame, points and times together and return what pandas
  returns; one that would leave rows with no point or time is not applied,
  with a warning, and on a `Track` one that would leave it out of time order
  is not applied, with a `TrackOrderWarning`. `fc.loc[...]` and `fc.iloc[...]`
  give a collection for rows and pandas' own result otherwise. The frame
  given to `from_pandas` and the stored points are never written to, under
  pandas 3 and under pandas 2 with or without copy-on-write. `pop`, `insert`
  and item assignment keep their geostructures meaning when given a
  position, a shape or a slice. Item assignment on a Polars-held collection
  now raises Polars' own error (use `with_columns`).
- **Frame calls keep every point matched, and never show the row numbers.**
  On pandas, a call that changes values over the whole frame (`clip`,
  `where`, `mask`, `replace`, `round`, `diff`, `pct_change`, arithmetic such
  as `mul`, `cumsum`, `fillna`, `interpolate`, `astype`, a numpy function
  through `transform`, `loc[k] = 1`) changes the data exactly as on the bare
  frame, every row keeps its point and time, and the result is a collection;
  some of these used to move points silently, and others were refused or
  gave a plain frame. A column's position counts the data and lent columns
  alone (Polars `fc[:, 2]` and `get_column_index`, pandas `fc.iloc[:, 2]`
  and `iat`), and Polars `fc[:, '__row']` and pandas `fc.loc[:, '__row']`
  and `fc.at[k, '__row']` raise the tool's missing-column error, as
  `fc['__row']` does; pandas `query`, `eval` and `drop` naming `__row` fail
  as on the bare frame, and `set_axis` takes one name per column. A row given
  back as a pandas Series (`iloc[0]`, `loc[k]`, `xs`, `squeeze()`) or a
  result per column (`apply(f)`) has no row-number entry, and is typed as on
  the bare frame; written back whole (`fc.iloc[0] = fc.iloc[2]`), it goes to
  the data alone. A new column a call makes with a name starting `__row` or
  `__gs_` (as `pl.all().shift().name.suffix('_prev')` does from the row
  numbers) is dropped, and a struct column it makes (`pl.struct(pl.all())`)
  loses fields of those names: both prefixes are reserved for new columns. A
  column the data already had is kept, whatever its name. Grouping and windows (`group_by`,
  `group_by_dynamic` and `rolling` on Polars, `groupby`, `resample`,
  `rolling`, `expanding` and `ewm` on pandas) run without the row numbers and
  give the tool's own result. A
  function given the frame (`pipe`, `map_rows`, `apply`) gets it with the row
  numbers, which it needs to give back a collection; what it returns never
  shows them. A source time column without a timezone is lent without one,
  so a naive comparison (`pl.col('t') > datetime(2025, 1, 1)`) works as on
  the bare frame, and an export through a frame call writes it without one;
  a zoned column keeps its zone. A source with data columns named both
  `__row` and `gs_row` (or `longitude` and `gs_longitude`, read with a
  `crs`) keeps both, and the lent column takes the next free name
  (`gs_row_1`); a `LazyFrame` source with a column named `__gs_lon` or
  `__gs_lat` no longer raises Polars' `DuplicateError`. A warning pandas
  gives during a frame call (the `inplace` deprecation, for instance) points
  at the line making the call, and a boolean mask with missing values raises
  `ValueError` saying to fill them.
- **`pipe` checks what its function gives back.** `fc.pipe(function)` raises
  `ValueError` where the function changed a row's longitude, latitude or time
  (other frame calls discard such a change), and `TypeError` where it returned
  `None`, or a frame of another kind than it was given (a `DataFrame` for a
  `LazyFrame`, for instance) that still holds geostructures' row numbers,
  which used to be handed back with them showing. Dropping or renaming those columns, and showing a time in another
  zone, are still fine. On a `LazyFrame` a change is found when the plan runs.
  Under pandas 2 without copy-on-write, a function that changes its frame in
  place no longer writes into the caller's frame or the stored times, or pairs
  sorted rows with other rows' points.
- **geostructures' own in-place methods keep a collection's frame.** On a
  collection read by `from_polars` or `from_pandas`, `append`, `extend`,
  `insert`, `pop`, `remove`, `clear`, `del fc[i]`, `fc[i] = shape`, the
  `geoshapes` setter, `+` and `+=` add or remove the same rows in the data,
  the points and the times, without creating the shapes already there, and
  the result still takes frame calls. They behave as on a collection built
  from shapes (a `Track` keeps its time order). An added point's properties
  are matched to the frame's columns by name: a column the point lacks is
  missing in its row, and a property the frame lacks becomes a new column,
  missing in the other rows. A property holding the point's time
  (`datetime_start`, `datetime_end`) or named as a lent column adds no
  column, so `fc[0] = fc[0]` changes nothing. In Polars a value a column's type cannot hold
  raises Polars' own error and the collection is unchanged; pandas widens
  the column as `pandas.concat` does (an integer column with a missing value
  becomes float). Adding another collection holding a frame of the same tool
  adds its rows as they are. Adding a shape the points cannot hold (anything
  but a `GeoPoint` with Z and M exactly where the points have them) creates
  every shape and leaves a list of
  shapes, as before, with a `FrameDroppedWarning`. These used to create
  every shape and drop the frame. On a collection holding a `LazyFrame`, `+`
  now raises `TypeError` like the in-place methods (`collect()` first), and
  `del fc['column']` raises `TypeError` without dropping the frame.
- **`geostructures.errors`** holds the warning classes geostructures gives,
  to filter them by class (`warnings.simplefilter('error',
  geostructures.errors.TrackOrderWarning)`), as pandas has `pandas.errors`:
  `NotACollectionWarning`, `RowsRefusedWarning`, `TrackOrderWarning`,
  `FrameDroppedWarning` and `ColumnRenamedWarning`. They can still be
  imported from where they were. Errors stay Python's own types.
- **`filter_by_predicate(function)`** filters a collection to the shapes for
  which a function returns True: what `filter(function)` did.
- **`from_geopandas()` holds a frame of points as a pandas frame, so the
  collection takes pandas' own methods.** When every geometry is a point,
  the attribute columns are kept as a pandas `DataFrame` (the times and the
  coordinates as arrays), as `from_pandas` keeps a frame, so
  `FeatureCollection.from_geopandas(gdf).query('speed < 5')` works, and
  reading 1 million points with 14 attribute columns takes about 0.3 s
  instead of about 7.7 s. Each shape's `properties` and `dt` are exactly as
  before, values and types. The columns share the GeoDataFrame's memory
  where pandas copies on write, and are copied where it does not (pandas 2
  by default), so a change to either never reaches the other. A frame
  holding any other geometry, points with and without Z together, or
  repeated column names is read as before. `from_shapely` and
  `from_ragged_array` given only points keep just their coordinates, so
  `as_frame('polars')` or `as_frame('pandas')` moves them into a frame. The
  cost is a little time on the way in and out: for 1 million points
  `from_shapely` takes about 0.1 s more, and `to_shapely()` and
  `to_ragged_array()` on such a collection take about 0.2 s more on pandas 3
  (about 0.5 s on pandas 2), as the shapely points are built again from the
  coordinates rather than handed back as they came in.
- **`crs=` on `from_ragged_array()` and `to_ragged_array()`**, as the last
  keyword, with the meaning it has on `from_shapely` and `to_shapely`:
  coordinates read in `crs` are projected to WGS84, and coordinates written
  are projected to `crs`. Without it nothing changes and pyproj is not
  imported.
- **`crs=` on `from_shapely`, `from_polars`, `from_geopandas`, `to_shapely` and
  `to_geopandas`**, on `FeatureCollection` and `Track`. geostructures still
  works in WGS84 throughout; the keyword says what CRS the coordinates are in
  outside it. On the way in, the source's coordinates are taken to be in `crs`
  and are projected to WGS84 as they are read (for `from_polars`, the
  longitude and latitude columns then hold x and y, e.g. easting and
  northing); reading stays lazy and creates no shapes. On the way out, the
  returned geometries are projected to `crs`, and `to_geopandas` labels the
  frame with it. A GeoDataFrame's own CRS takes precedence: `crs` is used only
  for a frame that has none. Only x and y are projected; Z and M values pass
  through, and curved shapes are outlined in WGS84 before their vertices are
  projected. A whole collection is projected in one pyproj call. A point that
  projects to NaN or infinity raises `ValueError` naming the CRS. The default,
  `None`, means WGS84, and with it (or `'EPSG:4326'`) every method returns
  exactly what it did before and does not need pyproj; any other value needs
  the `proj` extra.
- **`shape.contains_coordinates(lons, lats)`** tests many coordinates at once
  and returns a numpy boolean array, one value per pair, so a frame of points
  can be filtered by a shape without creating a `Coordinate` per row:
  `frame.filter(shape.contains_coordinates(frame['longitude'], frame['latitude']))`.
  `lons` and `lats` may be numpy arrays, lists, tuples, or Polars or pandas
  columns. Each result equals `contains_coordinate(Coordinate(lon, lat))`,
  including for values `Coordinate` wraps into range; a pair with a NaN, null
  or infinite value is `False`. Polygons, boxes, and (under Haversine) circles,
  ellipses and rings use the vectorized tests collections already use; other
  shapes, and subclasses that override `contains_coordinate`, test each pair.
  A multi-shape contains a pair if any of its parts does. One million pairs
  take ~1.2s against a 100-vertex `GeoPolygon` (~14s one at a time) and ~0.07s
  against a `GeoCircle` (~1.2s).
- **`Coordinate.to_projection` and `Coordinate.from_projection` reuse their
  pyproj transformer.** A `Transformer` was built on every call (~190µs); it is
  now built once per pair of CRS and shared, as pyproj transformers are
  thread-safe. Results are unchanged.
- **`H3Hasher` accepts resolution 0.** The base cells were rejected as though no
  resolution had been given.
- **`Coordinate.is_close(other, abs_tol=...)`** — a tolerance-based comparison
  for coordinates that have been through a calculation, a reprojection, or a
  serialization round trip. Longitude and latitude are compared within
  `abs_tol` (defaulting to the same tolerance geometric predicates use to decide
  whether a point lies on an edge), wrapping across the antimeridian; Z and M
  are compared strictly, since a tolerance in degrees says nothing about a value
  in meters. `==` remains exact — approximate closeness is not transitive, so it
  cannot back `__hash__`.
- **`bounding_edges` no longer emits a zero-length closing edge.** Because
  `bounding_coords` is self-closing, the boundary was closed a second time,
  producing a final `(first_coord, first_coord)` edge. An *n*-coordinate ring
  now yields *n - 1* edges rather than *n*. `edges()` was already correct and is
  unchanged.

### Performance

- **Shapefiles of points are read without building shapes.** When every
  layer `from_shapefile()` reads holds points (Point, PointZ or PointM, all
  with Z or all without, and the same for M), the coordinates go straight into
  arrays, each distinct time string is parsed once, and the other fields into
  geostructures' own table; each point is built when it is first asked for,
  and is the same point as before. 1 million points read in 9.1 s instead of
  28.5 s with a start and end time each, and in 5.4 s instead of 24.9 s
  without. An archive holding any other shape is
  read shape by shape as before, and its shapes' own warnings (a polygon ring
  turned round, say) still appear during the read; the warning for a time
  without a timezone also still appears during the read.
- **`to_shapefile()` writes a collection of points read from a file or a frame
  without building its shapes**, with the same output: 1 million points read
  from Polars are written in 18.9 s instead of 31.4 s.
- **`from_geojson()` reads a file of points without building a shape.** When
  every feature is a Point, the coordinates go into one array (Z included),
  each distinct time string is parsed once, and the properties go into the
  light table; each `GeoPoint` is built when it is first asked for, and is
  the same point, with the same time and properties, as before. On 1 million
  points with times, the read (with `json.loads`) went from 26.1 s to
  6.0 s, and the collection holds about 120 bytes a point
  against 780. `to_geojson()` on such a collection writes from the
  same arrays without building the shapes (11.3 s to 7.4 s),
  and its output is the same as before, value for value (except that a
  longitude of exactly 180, which a point holds as -180, is written `-180.0`
  where the shapes wrote `-180`). A file holding any
  other shape is read shape by shape, as before.

- **`to_geopandas()` takes a frame-held collection's data column by column.**
  For a collection of points held in a pandas or Polars frame or the light
  table, the data columns come from the held data rather than from one dict
  of properties per shape, each with the type and values it had before: 1
  million points with 14 attribute columns take about 1.2 s instead of
  about 12.6 s (2.1 s instead of 12.0 s on pandas 2).
- **Handing out every shape of a frame-held collection takes the rows
  together.** Iterating, `geoshapes` and geostructures' in-place methods on a
  collection holding a Polars `DataFrame`, a pandas frame or the light table
  read the rows of 10,000 shapes at a time rather than one by one. The shapes
  and their properties are the same.

- **Polygons and lines convert to shapely from numpy arrays.** Each shape
  computes its vertices once as an array of positions and keeps it alongside
  its shapely geometry. `to_shapely()` and bulk collection conversion both
  build from that array. Under Haversine, `GeoCircle`, `GeoEllipse` and
  `GeoRing` draw it straight from the numpy outline without creating
  `Coordinate` objects, so one circle's `to_shapely()` takes about half as
  long. The geometries are identical to before, and so are `bounding_coords()`,
  `linear_rings()` and every other output. The array is left out of pickles,
  and a curved shape redraws it if the geodesic algorithm has changed.

- **Lines read from shapely keep their vertices as an array.** A
  `GeoLineString` created by `from_shapely`, `from_geopandas` or
  `from_ragged_array` (directly or as part of a `MultiGeoLineString`) holds
  one read-only numpy array and builds its `Coordinate` objects only when
  `vertices` is first read. Equality, hashing, `bounds`, `centroid`, `has_z`,
  `has_m`, `copy()`, collection bounds and filtering, and conversion to
  shapely read the array directly. On 1,000 lines of 5,000 vertices, creating
  every line went from 4.9 s to 0.21 s, memory per line from about 640 KB
  to 80 KB, and `to_shapely()` of the created lines from 0.61 s to 0.08 s. `vertices` is still a tuple of
  `Coordinate` objects, the same ones on every read, and every value, hash,
  pickle and export is unchanged. Lines whose vertices `Coordinate` would
  store differently from a float array (a NaN Z or M value, or a longitude
  that `Coordinate` wraps to the integer `-180`) keep their `Coordinate`
  objects as before.

  Polygons read the same way do the same: a `GeoPolygon` (directly or as
  part of a `MultiGeoPolygon`), and each of its holes, holds its outline as
  one read-only array and builds `outline` only when it is first read. The
  outline is closed and turned to the right hand rule exactly as the
  constructor does it, with the same warnings. Equality, hashing, `repr`,
  `bounds`, `has_z`, `has_m`, `copy()`, collection bounds and filtering, and
  conversion to shapely (other than a `MultiGeoPolygon`'s own `to_shapely()`)
  read the arrays directly. On 1,000 polygons of 5,000
  vertices, creating every polygon went from 6.0 s to 0.42 s, memory per
  polygon from about 640 KB to 80 KB, and `to_shapely()` of the created
  polygons from 0.66 s to 0.05 s; on 100,000 polygons of 20 vertices,
  creation went from 3.3 s to 1.4 s and memory per polygon from about
  3.0 KB to 0.7 KB. As for lines, every value, hash, pickle and export is
  unchanged, and a polygon with any ring that cannot be stored exactly keeps
  its `Coordinate` objects.

- **`from_polars` holds its points and times as views of the frame's own
  columns.** The longitude, latitude and time columns are brought into one
  chunk (a no-op for a frame that already is one) and read without a copy
  where their type allows, instead of being copied into new arrays. A time
  column used for both the start and the end is held once, each endpoint's
  timezone is held once rather than once per row, and a collection keeps no
  per-row index or slot for shapes until a subset is taken or a shape is
  created. On 11 million points read from Parquet, the memory the collection
  adds went from 65 to 24 bytes a point (0 for a frame already in one
  chunk), `from_polars` from 0.42 s to 0.11 s, `bounds` from 159 to 24 ms,
  `filter_by_dt` from 215 to 75 ms, and `Track.from_polars` on rows already
  in time order from 0.84 s to 0.10 s, as such a track is no longer
  reordered. Every value and output is unchanged.

- **A collection read by `from_polars` keeps its data, points and times
  matched by position, and a `LazyFrame` stays lazy.** A subset (a filter, a
  slice, a `Track` put in time order) takes its rows from the frame, the
  points and the times together, instead of keeping an index into the
  collection it came from. A `LazyFrame` is now run only for the longitude,
  latitude and time columns; its other columns stay in the plan, subsets are
  added to the plan, and nothing more is run until a shape's properties are
  needed (indexing, iterating, `to_polars`, the notebook display, the other
  exports). `len`, `bounds` and the filters never run it. One visible
  difference for a `LazyFrame`: an error in the part of its plan not yet run
  now surfaces when its properties are first read, not in `from_polars`. When
  the plan is run, its longitude and latitude columns are read again and
  compared with the stored points, and a `ValueError` is raised if they
  differ, since a plan can give its rows back in another order on a later run
  (`unique`, `group_by` or a join without `maintain_order`) and data would
  otherwise be attached to the wrong point. A subset carries over the shapes
  its rows already had, but a shape created from a subset is no longer shared
  with the collection it came from (they are equal, not the same object). On
  11 million points from Parquet, `from_polars` on a `LazyFrame` went from
  0.32 s to 0.13 s; on a `DataFrame`, `filter_by_dt` keeping a third of the
  rows went from 92 to 196 ms and `Track.from_polars` on unsorted rows from
  1.26 s to 2.24 s, the cost of taking the frame's rows. Every value and
  output is unchanged.

- **Lazy chains run about a quarter faster.** On a collection read from a
  `LazyFrame`, frame calls take the stored points and times only for the rows
  the chain's filters keep, and not at all where no call reads them. Results
  are unchanged, with the default and the streaming engine alike.

### Packaging & Internal

- **The `polars` extra installs `cloudpickle`.** Pickling a collection read
  from a `LazyFrame` after frame calls needs it, as its plan now holds a
  Python function. Without it, that pickle raises an `ImportError` naming
  `geostructures[polars]` instead of Polars' own `ComputeError`.

- **A `pandas` extra.** `pip install geostructures[pandas]` installs pandas
  alone, which is all `from_pandas` needs, and a missing pandas now points to
  it. The `df` extra keeps geopandas. Both allow pandas 2 and 3
  (`pandas>=2,<4`); `df` previously excluded pandas 3. The README now lists
  the `pandas`, `polars` and `all` extras.

- **A light table for data that does not come from a frame.** A private
  `LightTable` (`geostructures/_light_table.py`) holds one numpy array per
  column instead of one dict per row: bool, int64, float64, numpy's
  `StringDType` or `datetime64[us]` where a column holds one type, and an
  object array of the values as they came for nested or mixed values. A key
  some rows lack is a missing value plus a presence mask, so each row read
  back as a dict is exactly the one it was built from: a missing key is
  absent, and an explicit `null` is `None`. No reader uses it yet. On 1
  million GeoJSON-like property dicts it holds 140 bytes a row against 366
  for the dicts, and is built in 1.8 s.

## [0.14.0] — 2026-07-12

Headline features: **round-trippable KML/KMZ + shapefile I/O**, a new
**serialization module**, **pluggable geodesic algorithms**, and a
**packaging modernization** (setup.py → pyproject.toml). This release also
includes a broad correctness and performance pass across the core geometry,
time, and collection types.

### Features

- **Serialization module (`geostructures.serializers`).** A write-side
  counterpart to `geostructures.parsers`:
  - `serialize_kml` — write a collection or shape to a `.kml` or `.kmz` file
    (format inferred from the extension; `kmz=` override), a stream, or bytes.
  - `serialize_geojson` — serialize to a GeoJSON string (or file), with optional
    `indent` pretty-printing.
  - `serialize_wkt` — serialize a single shape to WKT (or file).
  - `serialize_shapefile` — write a zip-archived ESRI shapefile set to a path,
    stream, or bytes.

  Each `serialize_*` returns the serialized form when no destination is given,
  or writes to a path / file-like when one is.
- **KML/KMZ reading (`parsers.parse_kml`).** Parse a `.kml`/`.kmz` file path,
  raw KML string/bytes, raw KMZ bytes, or an in-memory FastKML object into a
  `FeatureCollection`. KMZ archives are detected by zip magic number and all
  member `.kml` files are combined. Byte order marks and XML encoding
  declarations are handled regardless of fastkml's XML backend (lxml or
  stdlib). Open-ended KML `TimeSpan`s (only a `<begin>` or only an `<end>`)
  parse as zero-length intervals at the known endpoint. Requires the `kml`
  extra (FastKML).
- **`parsers.parse_shapefile`** — read a zip-archived shapefile set into a
  `FeatureCollection`. `parsers` and `serializers` now cover the same four
  formats: `{geojson, wkt, kml, shapefile}`.
- **Pluggable geodesics (`geostructures.geodesic`).** Haversine, Vincenty, and
  Karney implementations of distance, bearing, and destination-point
  (`haversine_*`, `vincenty_*`, `karney_*`), plus the dispatchers
  `distance_meters`, `bearing_degrees`, `destination_point` and a
  `set_geodesic_algorithm()` switch to select the active algorithm globally.
  (Karney requires the `karney` extra / `geographiclib`.)
- **`GeoLineString.length`** (geodesic length in meters) and
  **`GeoLineString.split_by_length(meters)`** (split a line into segments of a
  maximum length).

### ⚠️ Breaking API Changes

- **`parsers.parse_fastkml` and `parsers.read_kml` were removed**, superseded
  by the more general `parse_kml` (which accepts file paths, raw KML/KMZ
  strings and bytes, and in-memory FastKML objects). Migrate
  `parse_fastkml(obj)` → `parse_kml(obj)` and `read_kml(path)` →
  `parse_kml(path)`.
- **`Coordinate` is now immutable.** Coordinates use `__slots__` and reject
  attribute mutation (raises `AttributeError`). Invalid inputs now raise plain
  `ValueError`/`TypeError` instead of a pydantic `ValidationError` — update any
  `except ValidationError` handlers around coordinate construction.
- **Optional dependencies are no longer auto-installed.** The previous
  `sys.meta_path` import hook / auto-download behavior was removed. Optional
  features now raise a clear `ImportError` naming the extra to install (e.g.
  `pip install geostructures[kml]`). Extras: `kml`, `shapefile`, `df`, `shapely`,
  `proj`, `h3`, `mgrs`, `karney`, plus `all` and `dev`.
- **`Track.from_shapely` now raises** — shapely geometries carry no temporal
  information, which a `Track` requires.
- **`Track` distance calculations now honor the selected geodesic algorithm.**
  Results change if you call `set_geodesic_algorithm('vincenty'|'karney')`
  (default behavior is unchanged).
- **`TimeInterval` is consistently half-open `[start, end)`.** `isdisjoint` /
  `intersection` follow right-open semantics; instants intersect only when
  contained or equal — this can change boundary-touching results.
- **WKT output now carries `Z`/`M`/`ZM` dimensionality designators**
  (e.g. `POINT ZM (1 2 3 4)`), and **M values no longer leak into the Z slot**
  of position-based formats: GeoJSON positions and KML coordinates emit
  `(lon, lat[, z])` per their specs, dropping M rather than corrupting it into
  altitude. Shapefile output is unaffected (M round-trips there). If you relied
  on the old undesignated/M-polluted output, update your consumers.
- **KML property values:** `None`-valued properties are omitted from
  ExtendedData instead of round-tripping as the string `'None'`; KML placemarks
  containing a bare `LinearRing` geometry now parse as `GeoPolygon`s instead of
  being skipped.
- **Z/M-carrying shapes no longer crash or corrupt spatial math.** `bounds`,
  `centroid`, and `circumscribing_rectangle` on (multi)linestrings and polygons,
  collection centroids, `Track.convolve_duplicate_timestamps`, and H3 hashing
  previously either raised (`ValueError`/H3 rejection) or leaked M/Z values into
  results (e.g. a MultiGeoPoint centroid whose `z` was the average of the
  members' M values). All such computations now operate on lon/lat only.
- **`conversion` now raises on unknown units** rather than failing silently; the
  `mi` and `kn` factors were corrected.
- **Antimeridian `GeoBox`es now raise** on invalid corner ordering.

### Performance

- **~2.2× faster `Coordinate` construction** (0.85µs → 0.38µs), via the
  immutability / `__slots__` rework replacing per-instance pydantic validation.

### Packaging & Internal

- **Migrated from `setup.py` to `pyproject.toml`** (setuptools backend); the
  version is sourced from the top-level `VERSION` file. `setup.py`,
  `requirements.txt`, and `requirements-dev.txt` were removed.
- Conditional imports rewritten around an `import_optional()` helper with
  install-hint errors (now also covering shapely and pyshp).
- Numerous correctness fixes across geometry, WKT parsing, equality/hashing,
  time handling, and collections (see the commit history for specifics).

[0.14.0]: https://github.com/ccbest/geostructures/compare/v0.13.2...v0.14.0

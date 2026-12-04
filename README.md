# snow4flow-db

A catalog of, and access layer to, Snow4Flow data sets. Data files stay where they are, exactly
as they were delivered; a SQLite catalog records what each file holds so it can be found,
checked for gaps and opened lazily.

So far: the CARRA2 files downloaded from the CDS (daily and monthly, single and pressure levels).

## Install

Into the environment that has `pism-terra`:

```bash
pip install --no-deps -e .
```

## Use

```bash
s4f-db ingest carra2 /mnt/pism-smb/terra/s4f_carra2_3d/cds --root carra2-daily
s4f-db status --last-year 2025
s4f-db list --variable temperature --frequency daily --start 2003 --end 2004
```

`ingest` reads file headers only and can be re-run at any time: files already catalogued with
the same size and modification time are skipped, files that have disappeared are dropped.

```python
from snow4flow_db import Database

db = Database()
result = db.query(dataset="carra2", variable="temperature", frequency="daily", time=("2003", "2004"))
ds = result.to_xarray()   # lazy; 12 pressure levels on one axis, valid time, projected x/y
```

## Downloading CARRA2

```bash
s4f-db carra2 requests                                   # the CDS requests the database is built from
s4f-db carra2 update --frequency daily --dry-run         # what is missing, how big, how much room
s4f-db carra2 fetch --years 2010-2012 --frequency daily  # download those years, then catalogue them
s4f-db carra2 update                                     # everything missing, plus the year still growing
```

`update` and `fetch` compare the catalog with what the CDS offers and download only what is
missing, through pism-terra's per-year CDS cache, into the storage root that already holds such
files. A year the CDS holds only in part is requested for its complete months, downloaded to
`<root>/.staging`, and moved over the previous file once it holds more. Run `update` again
whenever new CARRA2 data is released.

Monthly files need a storage root of their own the first time:

```bash
s4f-db root carra2-monthly /path/to/monthly
s4f-db carra2 update --frequency monthly --root carra2-monthly
```

## One common location

```bash
s4f-db -v consolidate s4f-data ~/storstrommen/terra/s4f-data
s4f-db consolidate s4f-data ~/storstrommen/terra/s4f-data --drop-old-roots
```

`consolidate` copies every catalogued file that lives elsewhere into one root, laid out as
`carra2/<daily|monthly|static>/<variables>/<file>`, and catalogues the copies. The sources are not
touched. It can be interrupted and run again; files already there with the right size are skipped.
`--drop-old-roots` then removes the fully copied old roots from the catalog (not from disk), so
each file is listed once and new downloads go to the common root.

## Viewer

```bash
s4f-db serve            # then open http://127.0.0.1:8765
```

A map of any catalogued CARRA2 variable, level and date; click for a time series at a cell. Each
region is drawn in the projection its simulations use, north-up: Alaska in EPSG:5936, Arctic Canada
and Svalbard in EPSG:3413. The whole Arctic is drawn on CARRA2's own grid. The files are never
reprojected: the server warps the part of the field in view into the map's projection per image.

Only the storage chunks a view touches are read and they are kept in memory (about 2.7 GB at most;
`S4F_VIEWER_CACHE` sets the number of chunks), so a first look at an area and period is slow and
everything near it is fast.

Glacier outlines are two optional layers, RGI glacier complexes (-C-) and glaciers (-G-), each
with its own switch. Import them once (the complexes take a couple of minutes; from a network
share, copy the file to a local disk first):

```bash
s4f-db outlines complexes /path/to/s4f_c.fgb
s4f-db outlines glaciers /path/to/s4f_g.gpkg
```

That writes small copies in the map projection at several levels of detail to `outlines/` beside
the catalog; the sources are not changed.

The catalog lives at `$S4F_DATABASE_DIR/snow4flow.db`, or `~/.local/share/snow4flow/snow4flow.db`;
`--db` overrides it.

## Layout

- `snow4flow_db/catalog.py` - SQLite schema and queries. Files are stored as root + relative path,
  so relocating data (for instance to S3) changes one row in `roots`.
- `snow4flow_db/drivers/` - one module per data set: how to recognise, describe and open its files.
- `snow4flow_db/outlines.py` - glacier outlines for the viewer.
- `snow4flow_db/viewer/` - the web service and the map page.
- `snow4flow_db/database.py` - `Database.query(...)` and `QueryResult`.
- `snow4flow_db/cli.py` - the `s4f-db` command.

## Tests

```bash
python -m pytest
```

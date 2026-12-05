# snow4flow-db

[![License: GPL-3.0](https://img.shields.io/github/license/pism/snow4flow)](https://opensource.org/licenses/GPL-3.0)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Checked with mypy](http://www.mypy-lang.org/static/mypy_badge.svg)](http://mypy-lang.org/)
[![linting: pylint](https://img.shields.io/badge/linting-pylint-yellowgreen)](https://github.com/pylint-dev/pylint)

A catalog of, and access layer to, Snow4Flow data sets. Data files stay where they are, exactly
as they were delivered; a SQLite catalog records what each file holds so it can be found,
checked for gaps and opened lazily.

So far: the CARRA2 files downloaded from the CDS (daily and monthly, single and pressure levels)
and the Snow4Flow planning rasters (surface, ice thickness, bed and observations).

## Install

A conda environment `snow4flow` with everything needed, including `pism-terra` (from the main
branch on GitHub) and this package in editable mode:

```bash
conda env create -f environment.yml
conda activate snow4flow
```

Or, into an environment that already has `pism-terra`:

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

## Planning products (surface, ice thickness, bed)

The rasters written by pism-terra's `pism-s4f-planning`: one cloud-optimised GeoTIFF per variable
on a 100 m grid in the region's projection (EPSG:5936 for Alaska, EPSG:3413 for Arctic Canada and
Svalbard). Thickness and bed depend on the ice-thickness product a run was configured with, so
keep one output folder per product and catalogue their parent:

```bash
s4f-db ingest s4f_planning ~/storstrommen/terra/s4f/ingest     # holds maffezzoli/ and frank/
s4f-db list --dataset s4f_planning --product frank
```

Each file is recorded with its region, projection, grid and product; the product is the name of
the folder that holds the region folder, or `--product`. Like every `ingest`, it can be re-run
while runs are still writing: new files are added, files still being written are reported and
picked up next time.

```python
ds = db.query(dataset="s4f_planning", region="S4F_target_01", product="maffezzoli").to_xarray()
ds["bed"]        # lazy, x/y in EPSG:5936, y ascending; ds.rio.crs is set
```

Thickness and bed need `product=`; the surface is the same in every run and does not. It is the
Copernicus GLO-90 DEM resampled to the grid, in EGM2008 heights, with water and gaps set to 0.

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

A map of any catalogued CARRA2 variable, level and date, of the planning rasters and of ITS_LIVE ice
velocity; click for a time series at a cell. Each
region is drawn in the projection its simulations use, north-up: Alaska in EPSG:5936, Arctic Canada
and Svalbard in EPSG:3413. The whole Arctic is drawn on CARRA2's own grid. The files are never
reprojected: the server warps the part of the field in view into the map's projection per image.

Only the storage chunks a view touches are read and they are kept in memory (about 2.7 GB at most;
`S4F_VIEWER_CACHE` sets the number of chunks), so a first look at an area and period is slow and
everything near it is fast.

Catalogued planning rasters appear in the variable list, grouped by region and ice-thickness
product; picking one moves the map to its region. They are read through the files' overviews, so
a whole region draws in a second or two and a close-up almost at once. Clicking a static layer
states its value at that point. Zero ice thickness is left clear.

The surface elevation of the planning runs is a layer of its own, in `cmg.aktopo` colours from 0 to 3500 m: it shows
the region picked under "Region", or every region on the whole-domain map. So is the basal
topography, in `cmg.akbathtopo` colours from -2000 to 3500 m, with a choice of the ice-thickness product it was made
with (Maffezzoli or Frank, as far as they are catalogued). "Glacier surface" is the surface inside the
glacier outlines, drawn white over the surface elevation so that the glaciers stand out.

"3D view", under "View", shows the area on the map as terrain: the basal topography, the surface
elevation on top of it, and the other layers shown laid over the surface. Drag to turn it,
right-drag to move, scroll to zoom; the slider sets the vertical exaggeration, "Top view" looks
straight down and "Reset view" goes back to where it started. It needs WebGL, and fetches three.js
from a CDN the first time it is switched on.

ITS_LIVE ice velocity (120 m mosaics, v2.1) for Alaska, Arctic Canada North and Svalbard is one layer:
speed, its error, and the x and y components with their errors. It is not in the catalog: the server
reads the mosaics from ITS_LIVE's bucket on AWS as the view reaches them, so it needs a network
connection and is left out when the bucket cannot be reached. Values are shown only where ITS_LIVE's
own land-ice mask has ice; the speed starts in `cmg.speed` colours from 10 to 1000 m/yr.

The side panel lists the layers: CARRA2, surface elevation, basal topography, glacier surface, planning
rasters and ice velocity. Each has a switch and,
when on, its own variable, colours, colour range and opacity. They are drawn on top of each other,
and a click reads all that are shown.

Under ice velocity, "Flow lines" draws lines along the flow and "Animate flow" carries particles down
the glaciers. The motion is sped up beyond recognition: a step is a fraction of a grid cell, longer
on fast ice.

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

## Development

Work on `dev` (or a branch of your own) and open a pull request to `main`; `main` and `release`
do not take direct pushes. A pull request to `main` must add a line to `CHANGELOG.md`. A release is
a pull request from `main` to `release` labelled `major`, `minor`, `patch` or `bumpless`; merging it
tags the new version and publishes the release.

With the `snow4flow` environment active, turn on the checks once:

```bash
pre-commit install --hook-type pre-commit --hook-type pre-push
```

They run black, isort, numpydoc, mypy and pylint on each commit, and the tests before each push.

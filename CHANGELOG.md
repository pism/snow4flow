# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [PEP 440](https://www.python.org/dev/peps/pep-0440/)
and uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1]

### Changed
- The viewer opens with the surface elevation, the glacier surface and the ITS_LIVE ice speed switched on, and CARRA2 off.
- The viewer has a Layers list in place of the single Variable list: "CARRA2", "Ice velocity (ITS_LIVE)" and "Planning rasters" each have a switch and, when on, their own variable, colours, colour range and opacity (CARRA2 also level and date). Layers are drawn on top of each other, so ice velocity can be shown over a CARRA2 field. A click reads every layer shown: a time series for CARRA2, one value for each other layer.
- The surface elevation has left "Planning rasters" and is a layer of its own, "Surface elevation", below "CARRA2". It shows the raster of the region picked under "Region" (Alaska, Arctic Canada or Svalbard), or all three on the whole-domain map, in `cmg.aktopo` colours from 0 to 3500 m.
- ITS_LIVE is one layer covering Alaska, Arctic Canada North and Svalbard, read region by region as the view reaches them, instead of one entry per region. Besides the speed it offers the speed error, the x and y components and their errors.

### Added
- Viewer: the 3D view draws the surface elevation, glacier surface and basal topography as a shaded relief, lit from the north-west as on a shaded relief map. The server shades each pixel of their images (`hillshade=<vertical exaggeration>` in `/api/render`), so the relief is much finer than the terrain mesh. The ground (surface and bed) is drawn opaque, distant terrain stays sharp, the lights favour ambient light, and the vertical exaggeration starts at 5 instead of 10.
- The GPL-3.0 licence text (`LICENSE`), and badges in the README for the licence, black, mypy and pylint.
- Viewer: a 3D view. "View", above the Layers list, has a "3D view" switch, a vertical exaggeration slider, "Top view" and "Reset view". It shows the area on the map as terrain that can be turned, moved and zoomed: the basal topography is drawn first, the surface elevation on top of it, and every other layer shown is laid over the surface, each in the colours, range and opacity set in the Layers list. The server sends the heights from the new `/api/heights`; three.js is fetched when the view is first switched on.
- Viewer: a "Basal topography" layer below "Surface elevation", with a choice of ice-thickness product (Maffezzoli first, then whatever else is catalogued, such as Frank), in `cmg.akbathtopo` colours from -2000 to 3500 m. Like the surface elevation it follows the "Region" selection, and the bed is no longer listed under "Planning rasters".
- Viewer: a "Glacier surface" layer, the surface elevation inside the glacier outlines, drawn above the surface elevation in one colour (the new `white` colour map) so that the glaciers stand out, in the 3D view in particular. It follows the "Region" selection and has left "Planning rasters". It is read past the files' overviews, which lose most glaciers in a view of a whole region; the first such view of a large region takes some seconds.
- Viewer: "Flow lines" and "Animate flow" under "Ice velocity (ITS_LIVE)". Flow lines follow the velocity both ways from seeds spread over the moving ice; the animation carries particles along it, with trails fading toward their tails, seeded at random on moving ice and seeded anew when they grow old or leave it, as pism-terra's 3-D renderer does. The server sends the velocity of the view, turned to the map's axes, from the new `/api/flow`.

### Fixed
- The viewer's server no longer logs GDAL's "INIT_DEST was set to NO_DATA, but a NoData value was not defined" warning a dozen times per image; GDAL says this will become an error in a future release.
- The viewer shows why a layer could not be read (a missing file, for example) instead of "JSON.parse: unexpected character": the server now answers every failure as JSON with the message.
- The viewer lists every catalogued CARRA2 variable. Snow depth, snow water equivalent and snow on ice were left out, because their files are on a grid slightly larger than that of the other fields (2880 x 2880 instead of 2869 x 2869) and only the most common grid was kept.

## [0.1.0]

### Added
- `snow4flow-db`: a catalog (one SQLite file) of Snow4Flow data files registered where they are, with the command `s4f-db` (`init`, `ingest`, `status`, `list`, `serve`) and `Database.query(...)`, which opens the matching files lazily with xarray.
- CARRA2 driver: registers the NetCDF files as CDS delivered them (daily and monthly, single and pressure levels), reports missing request-years (`s4f-db status carra2`), downloads them through pism-terra (`s4f-db carra2 fetch`, `s4f-db carra2 update`) and gathers scattered downloads under one root (`s4f-db carra2 consolidate`).
- Planning-raster driver (`s4f-db ingest s4f_planning DIR`): registers the cloud-optimised GeoTIFFs written by `pism-s4f-planning` (surface, ice thickness, bed and observations) per region and ice-thickness product.
- Viewer (`s4f-db serve`): a map of any catalogued CARRA2 variable, level and date with a time series on click, drawn in each region's projection (Alaska in EPSG:5936, Arctic Canada and Svalbard in EPSG:3413, the whole domain on CARRA2's grid).
- Viewer: planning rasters as layers grouped by region and ice-thickness product, read through the files' overviews; a click states the value.
- Viewer: ITS_LIVE ice speeds (120 m mosaics, v2.1) for RGI regions 01, 03 and 07, read from ITS_LIVE's bucket on AWS, shown where its land-ice mask has ice, in `cmg.speed` colours from 10 to 1000 m/yr.
- Viewer: RGI glacier complexes (-C-) and glaciers (-G-) as optional outline layers, imported with `s4f-db outlines`; a checkbox switches the data layer off and on.
- `environment.yml` for a `snow4flow` conda environment with pism-terra from GitHub.
- Continuous integration and release automation with the [ASF HyP3 actions](https://github.com/ASFHyP3/actions), as in pism-terra: tests, static analysis and secret scanning on push, a changelog check on pull requests to `main`, a version label on pull requests to `release`, and tagging and releasing from `release`. Dependabot updates the pip and GitHub Actions dependencies weekly. Tagging and releasing run with the token in the `RELEASE_PAT` repository secret.
- The pre-commit hooks of pism-terra (black, isort, numpydoc, mypy, pylint, pytest before a push), plus one that refuses commits on `main` and `release`.

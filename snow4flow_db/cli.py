"""The ``s4f-db`` command."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from snow4flow_db.catalog import Catalog, default_db_path
from snow4flow_db.consolidate import consolidate
from snow4flow_db.drivers import DRIVERS, carra2, carra2_fetch, s4f_planning
from snow4flow_db.outlines import KINDS, import_outlines, outlines_dir


def _size(n_bytes: float) -> str:
    """
    Format a size.

    Parameters
    ----------
    n_bytes : float
        Bytes.

    Returns
    -------
    str
        The size in MB, GB or TB.
    """
    if n_bytes >= 1e12:
        return f"{n_bytes / 1e12:.2f} TB"
    return f"{n_bytes / 1e9:.1f} GB" if n_bytes >= 1e8 else f"{n_bytes / 1e6:.0f} MB"


def cmd_init(args: argparse.Namespace) -> int:
    """
    Create the catalog.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    int
        Exit status.
    """
    with Catalog(args.db) as catalog:
        print(f"catalog ready at {catalog.path}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    """
    Catalogue the files of one data set under a directory.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    int
        Exit status: 1 if any file could not be read.
    """
    with Catalog(args.db) as catalog:
        options: dict[str, Any] = {"root": args.root, "prune": not args.no_prune}
        if args.product:
            if args.dataset != s4f_planning.NAME:
                print(f"--product only applies to {s4f_planning.NAME}")
                return 1
            options["product"] = args.product
        counts = DRIVERS[args.dataset].ingest(catalog, args.directory, **options)
    print(", ".join(f"{v} {k}" for k, v in counts.items()))
    return 1 if counts["failed"] else 0


def cmd_status(args: argparse.Namespace) -> int:
    """
    Print what the catalog holds.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    int
        Exit status.
    """
    with Catalog(args.db, readonly=True) as catalog:
        print(f"catalog: {catalog.path}")
        for name, location in catalog.roots().items():
            print(f"root {name}: {location}")
        for dataset in catalog.datasets():
            span = f", {dataset['time_start'][:10]} to {dataset['time_end'][:10]}" if dataset["time_start"] else ""
            print(f"\n{dataset['name']}: {dataset['n_assets']} files, {_size(dataset['total_size'])}{span}")
        table = carra2.coverage(catalog, last_year=args.last_year)
        if len(table):
            print("\nCARRA2 coverage on the full grid (# complete, + partial, . missing):")
            decades = "".join(str(y)[2] if y % 10 == 0 else " " for y in table.columns)
            digits = "".join(str(y)[3] for y in table.columns)
            labels = [f"{f:8s}{l:9s}{v} [{p}]" for f, l, v, p in table.index]
            width = max(map(len, labels))
            print(f"{'':{width}s}  {decades}\n{'':{width}s}  {digits}")
            for label, (_, row) in zip(labels, table.iterrows()):
                print(f"{label:{width}s}  {''.join(row)}")
        runs = s4f_planning.coverage(catalog)
        if runs:
            print("\nPlanning products (region, ice-thickness product, grid):")
            for run in runs:
                ny, nx = run["grid_shape"].split("x")
                print(f"  {run['region']}  {run['product']}  {run['crs']}  {nx} x {ny}  {_size(run['size'])}")
                print(f"    {' '.join(run['variables'])}")
        assets = catalog.select_assets(region="*")
        notes: dict[str, int] = {}
        for asset in assets:
            for note in (asset["notes"] or "").split("; "):
                if note:
                    notes[note] = notes.get(note, 0) + 1
        for note, count in notes.items():
            print(f"\n{count} files: {note}")
        partial = [a for a in assets if not a["complete"]]
        if partial:
            print("\npartial files:")
            for asset in partial:
                print(f"  {asset['path']} ({asset['n_times']} {asset['frequency']} steps)")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    """
    Print the files matching a query.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    int
        Exit status.
    """
    with Catalog(args.db, readonly=True) as catalog:
        assets = catalog.select_assets(
            dataset=args.dataset,
            variable=args.variable,
            frequency=args.frequency,
            level_type=args.level_type,
            time=(args.start, args.end) if args.start or args.end else None,
            region=args.region,
            product=args.product,
        )
    rows = [
        {
            "frequency": a["frequency"],
            "level": a["level_type"],
            "variables": " ".join(a["variables"]),
            "year": a["year"],
            "region": a["region_key"],
            "product": a["product"],
            "size": _size(a["size"]),
            "path": a["path"],
        }
        for a in assets
    ]
    with pd.option_context("display.max_rows", None, "display.max_colwidth", None, "display.width", 250):
        print(pd.DataFrame(rows).to_string(index=False) if rows else "no files match")
    return 0


def cmd_root(args: argparse.Namespace) -> int:
    """
    Add a storage root or move an existing one.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    int
        Exit status.
    """
    directory = Path(args.directory).expanduser().resolve()
    if not directory.is_dir():
        print(f"{directory} is not a directory")
        return 1
    with Catalog(args.db) as catalog:
        catalog.set_root(args.name, directory)
    print(f"root {args.name}: {directory}")
    return 0


def cmd_consolidate(args: argparse.Namespace) -> int:
    """
    Copy every catalogued file into one common storage root.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    int
        Exit status: 1 if a file could not be copied.
    """
    with Catalog(args.db) as catalog:
        result = consolidate(
            catalog, args.name, args.directory, drop_old_roots=args.drop_old_roots, workers=args.workers
        )
    print(f"{result['copied']} files copied ({_size(result['bytes'])}), {result['present']} already there")
    for dataset, counts in result["ingest"].items():
        print(f"{dataset}: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    for root in result["dropped"]:
        print(f"root {root} removed from the catalog (its files are untouched)")
    for source, error in result["failed"].items():
        print(f"FAILED {source}: {error}")
    return 1 if result["failed"] else 0


def cmd_carra2_requests(_args: argparse.Namespace) -> int:
    """
    Print the CDS requests the database is built from.

    Parameters
    ----------
    _args : argparse.Namespace
        Parsed arguments; not used.

    Returns
    -------
    int
        Exit status.
    """
    for frequency, requests in carra2.request_sets().items():
        for name, (dataset, request) in requests.items():
            levels = ",".join(request.get("level_location", [])) or "-"
            print(
                f"{frequency:8s}{name:24s}{carra2.request_digest(request)}  {request['product_type']:15s}"
                f"{' '.join(request['variable'])}  [{levels}]  ({dataset})"
            )
    return 0


def parse_years(text: str | None) -> list[int] | None:
    """
    Parse a year selection.

    Parameters
    ----------
    text : str or None
        Comma-separated years and ranges, e.g. ``"1990-1999,2010"``.

    Returns
    -------
    list of int or None
        The years; None if ``text`` is empty.
    """
    if not text:
        return None
    years: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        years += range(int(first), int(last or first) + 1)
    return years


def cmd_carra2_fetch(args: argparse.Namespace) -> int:
    """
    Download missing CARRA2 files (``fetch``: of given years; ``update``: of every year).

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    int
        Exit status: 1 if a request failed or there is not enough room.
    """
    with Catalog(args.db) as catalog:
        tasks = carra2_fetch.plan(
            catalog,
            frequency=args.frequency,
            level_type=args.level_type,
            names=args.request,
            years=parse_years(getattr(args, "years", None)),
        )
        if not tasks:
            print("nothing to download: the catalog has everything the CDS offers for this selection")
            return 0
        needed: dict[Path, int] = {}
        unknown = 0
        for task in tasks:
            try:
                _, directory, _ = carra2_fetch.resolve_root(catalog, task.frequency, args.root)
            except ValueError as error:
                print(error)
                return 1
            needed[directory] = needed.get(directory, 0) + (task.size or 0)
            unknown += task.size is None
            what = (
                "all year" if task.months == carra2_fetch.ALL_MONTHS else f"months {task.months[0]}-{task.months[-1]}"
            )
            state = f"replaces a file with {task.have} steps" if task.have else "new"
            size = _size(task.size) if task.size else "size unknown"
            print(f"{task.frequency:8s}{task.name:24s}{task.year or 'static'}  {what}, {state}, {size}")
        print(f"\n{len(tasks)} files to download")
        short = False
        for directory, total in needed.items():
            free = shutil.disk_usage(directory).free
            print(f"{directory}: about {_size(total)} of known size, {_size(free)} free")
            short = short or total > free
        if unknown:
            print(f"{unknown} of the files are of requests never downloaded before, so their size is not known")
        if args.dry_run:
            return 0
        if short and not args.ignore_space:
            print("not enough free space; free some, narrow the selection, or pass --ignore-space")
            return 1
        result = carra2_fetch.run(catalog, tasks, root=args.root, max_workers=args.max_workers)
    print(f"\n{len(result['downloaded'])} files downloaded, {len(result['kept'])} refreshes brought nothing new")
    for name, reason in result["failed"].items():
        print(f"FAILED {name}: {reason}")
    return 1 if result["failed"] else 0


def cmd_outlines(args: argparse.Namespace) -> int:
    """
    Import glacier outlines for the viewer.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    int
        Exit status.
    """
    source = Path(args.file).expanduser()
    if not source.is_file():
        print(f"{source} is not a file")
        return 1
    written = import_outlines(args.kind, source, outlines_dir(args.db))
    print(f"{args.kind}: {written['features']} outlines, {written['size'] / 1e6:.0f} MB, in {written['path']}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """
    Run the browser viewer.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    int
        Exit status.
    """
    import uvicorn  # pylint: disable=import-outside-toplevel

    from snow4flow_db.viewer import create_app  # pylint: disable=import-outside-toplevel

    print(f"Snow4Flow viewer at http://{args.host}:{args.port}")
    uvicorn.run(create_app(args.db), host=args.host, port=args.port, log_level="info" if args.verbose else "warning")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run the ``s4f-db`` command.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv`` by default.

    Returns
    -------
    int
        Exit status.
    """
    parser = argparse.ArgumentParser(prog="s4f-db", description=__doc__)
    parser.add_argument("--db", default=None, help=f"catalog file (default: {default_db_path()})")
    parser.add_argument("-v", "--verbose", action="store_true", help="log each file as it is catalogued")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("init", help="create the catalog, or bring an older one up to date").set_defaults(run=cmd_init)

    ingest = commands.add_parser("ingest", help="catalogue files in place")
    ingest.add_argument("dataset", choices=sorted(DRIVERS))
    ingest.add_argument("directory", help="directory to search recursively")
    ingest.add_argument("--root", default=None, help="name for this storage root (default: derived from the directory)")
    ingest.add_argument("--no-prune", action="store_true", help="keep catalog rows of files that have disappeared")
    ingest.add_argument(
        "--product",
        default=None,
        help=f"{s4f_planning.NAME} only: ice-thickness product of the run (default: the name of its folder)",
    )
    ingest.set_defaults(run=cmd_ingest)

    status = commands.add_parser("status", help="show roots, data sets, CARRA2 year coverage and planning products")
    status.add_argument("--last-year", type=int, default=None, help="last year column of the coverage table")
    status.set_defaults(run=cmd_status)

    listing = commands.add_parser("list", help="list catalogued files")
    listing.add_argument("--dataset", default=None)
    listing.add_argument("--variable", default=None)
    listing.add_argument("--frequency", choices=["daily", "monthly", "static"], default=None)
    listing.add_argument("--level-type", choices=["single", "pressure"], default=None)
    listing.add_argument("--start", default=None, help="ISO date or year")
    listing.add_argument("--end", default=None, help="ISO date or year")
    listing.add_argument("--region", default="*", help="RGI id or S4F target (default: all files)")
    listing.add_argument("--product", default=None, help="ice-thickness product of a planning run")
    listing.set_defaults(run=cmd_list)

    root = commands.add_parser("root", help="add a storage root, or point an existing one at a new directory")
    root.add_argument("name")
    root.add_argument("directory")
    root.set_defaults(run=cmd_root)

    common = commands.add_parser("consolidate", help="copy every catalogued file into one common storage root")
    common.add_argument("name", help="name of the common root")
    common.add_argument("directory", help="its directory (created if missing)")
    common.add_argument(
        "--drop-old-roots",
        action="store_true",
        help="afterwards remove fully copied roots from the catalog (not from disk)",
    )
    common.add_argument("--workers", type=int, default=4, help="files copied at the same time")
    common.set_defaults(run=cmd_consolidate)

    c2 = commands.add_parser("carra2", help="CARRA2 requests and downloads").add_subparsers(
        dest="action", required=True
    )
    c2.add_parser("requests", help="list the CDS requests the database is built from").set_defaults(
        run=cmd_carra2_requests
    )
    for action, text in (
        ("fetch", "download the missing files of the given years"),
        ("update", "download every missing file and refresh the year still growing at the CDS"),
    ):
        sub = c2.add_parser(action, help=text)
        if action == "fetch":
            sub.add_argument("--years", required=True, help="years and ranges, e.g. 1990-1999,2010")
        sub.add_argument("--frequency", choices=["daily", "monthly", "static"], default=None)
        sub.add_argument("--level-type", choices=["single", "pressure"], default=None)
        sub.add_argument("--request", action="append", default=None, help="request name (repeatable); see `requests`")
        sub.add_argument(
            "--root",
            default=None,
            help="storage root to download into, by name or directory (default: where such files are)",
        )
        sub.add_argument("--max-workers", type=int, default=5, help="concurrent CDS jobs per request")
        sub.add_argument("--dry-run", action="store_true", help="show what would be downloaded and stop")
        sub.add_argument("--ignore-space", action="store_true", help="download even if the estimate exceeds free space")
        sub.set_defaults(run=cmd_carra2_fetch)

    outlines = commands.add_parser("outlines", help="import glacier outlines for the viewer")
    outlines.add_argument("kind", choices=list(KINDS), help="RGI -C- glacier complexes or -G- glaciers")
    outlines.add_argument("file", help="vector file with an rgi_id column, e.g. s4f_c.fgb or s4f_g.gpkg")
    outlines.set_defaults(run=cmd_outlines)

    serve = commands.add_parser("serve", help="run the browser viewer")
    serve.add_argument("--host", default="127.0.0.1", help="address to listen on")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(run=cmd_serve)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())

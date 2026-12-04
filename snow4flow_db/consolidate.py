"""
Copy catalogued files into one common storage root.

The sources are left alone. Each file goes to the place its data set's driver
assigns it in the common layout, under a temporary name until it is whole, so
an interrupted run can simply be started again.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from snow4flow_db.catalog import Catalog
from snow4flow_db.drivers import DRIVERS

logger = logging.getLogger(__name__)


def copy_file(source: Path, target: Path) -> None:
    """
    Copy a file, letting the file server do it where it can.

    GNU ``cp`` copies with ``copy_file_range``, which between two files on the
    same network share is carried out by the server, without the data
    travelling to this machine and back.

    Parameters
    ----------
    source : pathlib.Path
        File to copy.
    target : pathlib.Path
        File to write; replaced if it exists.
    """
    cp = shutil.which("cp")
    if cp is None:
        shutil.copyfile(source, target)
        return
    done = subprocess.run([cp, "--", str(source), str(target)], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise OSError(done.stderr.strip() or f"cp exited with status {done.returncode}")


def consolidate(
    catalog: Catalog,
    name: str,
    directory: str | Path,
    drop_old_roots: bool = False,
    workers: int = 4,
    copy: Callable[[Path, Path], None] = copy_file,
) -> dict[str, Any]:
    """
    Copy every catalogued file that lives elsewhere into a common root.

    Parameters
    ----------
    catalog : Catalog
        Catalog to read and update.
    name : str
        Name of the common root.
    directory : str or pathlib.Path
        Its directory; created if missing.
    drop_old_roots : bool, default False
        Once every file of another root is in the common root with the same
        size, remove that root from the catalog. Its files stay on disk.
    workers : int, default 4
        Files copied at the same time.
    copy : callable, default :func:`copy_file`
        Copies one file.

    Returns
    -------
    dict
        ``copied`` and ``present`` (file counts), ``bytes`` copied, ``failed``
        (source path to error), ``ingest`` (catalogue counts per data set) and
        ``dropped`` (roots removed from the catalog).
    """
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    existing = catalog.roots().get(name)
    if existing is not None and existing != str(directory):
        raise ValueError(f"root {name!r} already points at {existing}")
    catalog.set_root(name, directory)

    result: dict[str, Any] = {"copied": 0, "present": 0, "bytes": 0, "failed": {}, "ingest": {}, "dropped": []}
    sources = [a for a in catalog.select_assets(region="*") if a["root"] != name]
    done_roots = {a["root"] for a in sources}

    def one(asset: dict[str, Any]) -> None:
        """
        Copy one file into the common root, unless it is already there.

        Parameters
        ----------
        asset : dict
            Asset record of the file.
        """
        source = Path(asset["path"])
        target = directory / DRIVERS[asset["dataset"]].common_relpath(asset)
        try:
            if target.exists() and target.stat().st_size == asset["size"]:
                result["present"] += 1
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            copy(source, partial)
            if partial.stat().st_size != asset["size"]:
                raise OSError(f"copy is {partial.stat().st_size} bytes, source is {asset['size']}")
            os.utime(partial, ns=(asset["mtime_ns"], asset["mtime_ns"]))
            os.replace(partial, target)
            result["copied"] += 1
            result["bytes"] += asset["size"]
            logger.info("[%d of %d copied] %s", result["copied"] + result["present"], len(sources), target)
        except OSError as error:
            logger.error("%s: %s", source, error)
            result["failed"][str(source)] = str(error)
            done_roots.discard(asset["root"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, sources))

    for dataset in sorted({a["dataset"] for a in sources}):
        result["ingest"][dataset] = DRIVERS[dataset].ingest(catalog, directory, root=name)
    if drop_old_roots:
        for root in sorted(done_roots):
            catalog.remove_root(root)
            result["dropped"].append(root)
    return result

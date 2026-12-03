"""Per-data-set drivers: how to recognise, describe and open each data set's files."""

from snow4flow_db.drivers import carra2, carra2_fetch

#: Data set name to driver module.
DRIVERS = {carra2.NAME: carra2}

__all__ = ["DRIVERS", "carra2", "carra2_fetch"]

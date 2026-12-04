"""Per-data-set drivers: how to recognise, describe and open each data set's files."""

from snow4flow_db.drivers import carra2, carra2_fetch, s4f_planning

#: Data set name to driver module.
DRIVERS = {carra2.NAME: carra2, s4f_planning.NAME: s4f_planning}

__all__ = ["DRIVERS", "carra2", "carra2_fetch", "s4f_planning"]

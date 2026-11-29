"""FRLBM Workbench: CT Explorer and Rock Modeler.

The Python package keeps the historical ``ctpro_workbench`` import name so
that existing projects, scripts and serialized schemas remain readable.  All
user-facing product names are FRLBM.
"""

__version__ = "1.5.0"
DISPLAY_NAME = "FRLBM"
DISPLAY_SUBTITLE = "CT Explorer / Rock Modeler"
APP_TITLE = "%s v%s Workbench" % (DISPLAY_NAME, __version__)
__all__ = ["__version__", "DISPLAY_NAME", "DISPLAY_SUBTITLE", "APP_TITLE"]

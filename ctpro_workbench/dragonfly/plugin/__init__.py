"""FRLBM Dragonfly user plugin source.

The historical ``CTProBridge`` module is intentionally not exported.  The
product name shown in Dragonfly is English (``FRLBM Native Bridge``), which
also avoids the ``????`` rendering seen with non-ASCII plugin titles.
"""

# legacy marker kept below for readers of older deployment notes:
"""CTPro Dragonfly User Plugin (source code, copy of whole directory when deployed).

Official mechanism: The package in the user plugin directory is imported as a module by allCurrentUserPythonPlugins. py.
__init__.py exposure plugin class in the package; menu items are declared through OrsPlugin. menuItem.
"""

from .FRLBMBridge import FRLBMBridge

__all__ = ["FRLBMBridge"]

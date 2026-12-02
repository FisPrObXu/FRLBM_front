"""Compatibility imports for previously installed scripts."""

import sys
from importlib.abc import Loader, MetaPathFinder
from importlib import import_module
from importlib.util import find_spec, spec_from_loader

from frreact_workbench import APP_TITLE, DISPLAY_NAME, DISPLAY_SUBTITLE, __version__


_RENAMED = {
    "core.frlbm_reader": "core.frreact_reader",
    "dragonfly.ctpro_dragonfly_bridge": "dragonfly.frreact_dragonfly_bridge",
}


class _CompatibilityFinder(MetaPathFinder, Loader):
    """Resolve old imports to their FRReact modules without loading them twice."""

    @staticmethod
    def _canonical(fullname):
        legacy_prefix = __name__ + "."
        current_prefix = "frreact_workbench."
        if fullname.startswith(legacy_prefix):
            relative = fullname.removeprefix(legacy_prefix)
            return current_prefix + _RENAMED.get(relative, relative)
        relative = fullname.removeprefix(current_prefix)
        if fullname.startswith(current_prefix) and relative in _RENAMED:
            return current_prefix + _RENAMED[relative]
        return None

    def find_spec(self, fullname, path=None, target=None):
        if fullname in {__name__ + ".cli", __name__ + ".__main__"}:
            return None
        target_name = self._canonical(fullname)
        if target_name is None:
            return None
        try:
            canonical = find_spec(target_name)
        except ModuleNotFoundError:
            return None
        if canonical is None:
            return None
        return spec_from_loader(fullname, self, is_package=canonical.submodule_search_locations is not None)

    def create_module(self, spec):
        module = import_module(self._canonical(spec.name))
        spec.loader_state = module.__spec__
        return module

    def exec_module(self, module):
        if module.__spec__.loader is self:
            module.__spec__ = module.__spec__.loader_state


sys.meta_path.insert(0, _CompatibilityFinder())

"""Compatibility command and import for existing command-line scripts."""

import sys
from frreact_workbench import cli

if __name__ == "__main__":
    raise SystemExit(cli.main())
sys.modules[__name__] = cli

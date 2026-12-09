"""exptrack: lightweight ML experiment tracker."""

from importlib.metadata import version

from exptrack.tracking import Run, start_run

__version__ = version("exptrack")
__all__ = ["Run", "__version__", "start_run"]

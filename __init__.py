"""Hermes Epistemic plugin entry point.

Hermes imports this module to discover the SDK plugin declaration.
The implementation remains in the hermes_epistemic Python package.
"""

from .src.hermes_epistemic.hermes_plugin import plugin

__all__ = ["plugin"]

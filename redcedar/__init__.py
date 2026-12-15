"""Red Cedar — Python client for the Red Cedar quantum ML server."""

__version__ = "2.1.1"

from .client import connect, RedCedarClient

__all__ = ["connect", "RedCedarClient", "__version__"]

"""Optional dependencies: a clear error naming the pip extra that provides them."""

from __future__ import annotations

import importlib


def need(module: str, extra: str, what: str):
    """Import `module`, or raise ImportError saying which extra of murmind installs it."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(f"{what} needs the optional dependency {e.name or module}: "
                          f"pip install 'murmind[{extra}]'") from e

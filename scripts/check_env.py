"""Print optional dependency availability for this repository."""

from __future__ import annotations

import importlib


MODULES = [
    "numpy",
    "scipy",
    "astropy",
    "pyatmos",
    "jsbsim",
    "stonesoup",
    "plotly",
    "pykep",
]


def main() -> None:
    for module_name in MODULES:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            print(f"{module_name}: NOT INSTALLED")
            continue
        version = getattr(module, "__version__", "unknown")
        print(f"{module_name}: {version}")


if __name__ == "__main__":
    main()

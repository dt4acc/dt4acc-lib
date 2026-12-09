"""Physical apertures for a lattice that has none (yet)

pyAT loses a particle where it leaves an element's aperture
(``RApertures``: rectangular, ``EApertures``: elliptical). A lattice without
apertures loses particles only where they leave the dynamic aperture.
:func:`add_placeholder_apertures` gives every element without an aperture of
its own a rectangular one, e.g. the vacuum chamber in a rough guess until the
lattice comes with its own apertures. Elements that have one keep it.
"""
from typing import Iterable

import numpy as np

#: pyAT's aperture attributes
APERTURE_ATTRIBUTES = ("RApertures", "EApertures")


def has_aperture(element) -> bool:
    return any(hasattr(element, name) for name in APERTURE_ATTRIBUTES)


def add_placeholder_apertures(lattice: Iterable, half_width_x: float, half_height_y: float) -> int:
    """Rectangular aperture (+- ``half_width_x``, +- ``half_height_y``, in m,
    around the reference orbit) on every element of ``lattice`` without one

    Changes the elements in place, before the lattice is given to the
    simulator (it keeps a copy for ``reinit``). Returns how many elements got
    the placeholder; 0 once the lattice has apertures everywhere.
    """
    if half_width_x <= 0 or half_height_y <= 0:
        raise ValueError(f"aperture: expected positive half sizes, got {half_width_x!r}, {half_height_y!r}")
    limits = np.array([-half_width_x, half_width_x, -half_height_y, half_height_y], dtype=float)
    n = 0
    for element in lattice:
        if not has_aperture(element):
            element.RApertures = limits.copy()
            n += 1
    return n


__all__ = ["add_placeholder_apertures", "has_aperture", "APERTURE_ATTRIBUTES"]

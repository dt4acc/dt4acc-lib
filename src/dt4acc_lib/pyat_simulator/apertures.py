"""Where the beam hits the wall: the closed orbit and the lattice's apertures

A lattice can give its elements an aperture, as pyAT's tracking uses it:

* ``RApertures`` = ``[x_min, x_max, y_min, y_max]`` [m]: rectangular, the
  particle is lost outside of it,
* ``EApertures`` = ``[a, b]`` [m]: elliptical with half axes ``a`` and ``b``,
  the particle is lost at ``(x / a)**2 + (y / b)**2 >= 1``,

checked at an element's entrance in its frame (``T1``, then ``R1``).

pyAT's ``find_orbit`` tracks with them: a closed orbit through a wall is lost
on the way, the search ends without an orbit (NaN, or an error), and the
optics calculation fails as for an unstable ring. It does not say where.
:func:`raise_if_lost_at_aperture` finds out after such a failure: it searches
the closed orbit again on a copy without apertures; if there is one, the
first aperture it leaves is where the beam is lost
(:class:`ClosedOrbitOutsideAperture`, an ``OpticsCalculationError``). Only
after a failure: the orbit of a working ring costs nothing more.
"""
import copy
from typing import Sequence

import at
import numpy as np

from dt4acc_lib.interfaces.simulator.accelerator_simulator import OpticsCalculationError
from dt4acc_lib.pyat_simulator.pyat_lock import PYAT_LOCK

APERTURES = ("RApertures", "EApertures")


class ClosedOrbitOutsideAperture(OpticsCalculationError):
    """the closed orbit leaves an element's aperture: the beam is lost there"""

    def __init__(self, index: int, name: str, x: float, y: float, aperture: str):
        self.index, self.name, self.x, self.y, self.aperture = index, name, x, y, aperture
        super().__init__(
            f"Beam lost: closed orbit outside the aperture of element {index} {name!r}"
            f" (x = {x * 1e3:.3f} mm, y = {y * 1e3:.3f} mm; {aperture})"
        )


def has_apertures(lattice: Sequence) -> bool:
    return any(hasattr(element, name) for element in lattice for name in APERTURES)


def without_apertures(lattice: at.Lattice) -> at.Lattice:
    """a shallow copy of ``lattice`` whose elements have no apertures (those with them copied)"""
    bare = lattice.copy()
    for index, element in enumerate(bare):
        if any(hasattr(element, name) for name in APERTURES):
            element = copy.copy(element)
            for name in APERTURES:
                if hasattr(element, name):
                    delattr(element, name)
            bare[index] = element
    return bare


def _in_element_frame(element, coordinates: np.ndarray) -> np.ndarray:
    """``coordinates`` (6,) at the element's entrance as its pass method sees them: T1, then R1"""
    t1, r1 = getattr(element, "T1", None), getattr(element, "R1", None)
    if t1 is not None:
        coordinates = coordinates + np.asarray(t1, dtype=float)
    if r1 is not None:
        coordinates = np.asarray(r1, dtype=float) @ coordinates
    return coordinates


def _outside(element, x: float, y: float):
    """the aperture of ``element`` that (x, y) is outside of, as text; None if inside or none"""
    rectangle = getattr(element, "RApertures", None)
    if rectangle is not None:
        x_min, x_max, y_min, y_max = (float(v) for v in rectangle)
        if x < x_min or x > x_max or y < y_min or y > y_max:
            return f"RApertures x {x_min * 1e3:g} .. {x_max * 1e3:g} mm, y {y_min * 1e3:g} .. {y_max * 1e3:g} mm"
    ellipse = getattr(element, "EApertures", None)
    if ellipse is not None:
        a, b = (float(v) for v in ellipse)
        if (x / a) ** 2 + (y / b) ** 2 >= 1.0:
            return f"EApertures {a * 1e3:g} mm x {b * 1e3:g} mm"
    return None


def first_outside(lattice: Sequence, orbit: np.ndarray):
    """(index, x, y, aperture) of the first element whose aperture the closed
    orbit ``orbit`` (one row of 6 coordinates per element entrance, as
    ``find_orbit(refpts=...)``; more rows are ignored) is outside of; None if
    inside all. Rows that are not finite are skipped."""
    orbit = np.asarray(orbit, dtype=float)
    for index, element in enumerate(lattice):
        if index >= len(orbit):
            break
        if not any(hasattr(element, name) for name in APERTURES):
            continue
        row = orbit[index]
        if not np.all(np.isfinite(row)):
            continue
        row = _in_element_frame(element, row)
        x, y = float(row[0]), float(row[2])
        aperture = _outside(element, x, y)
        if aperture is not None:
            return index, x, y, aperture
    return None


def raise_if_lost_at_aperture(lattice: at.Lattice, cause: BaseException = None) -> None:
    """After the closed orbit of ``lattice`` (a ring) was not found: raises
    :class:`ClosedOrbitOutsideAperture` (from ``cause``) if the ring has a
    closed orbit without its apertures and that orbit leaves one; returns
    otherwise (no apertures, or no orbit without them either: another cause)"""
    if not has_apertures(lattice):
        return
    bare = without_apertures(lattice)
    try:
        with PYAT_LOCK:
            _, orbit = bare.find_orbit(refpts=np.arange(len(bare) + 1))
    except (at.AtError, ValueError, np.linalg.LinAlgError):
        return
    if not np.all(np.isfinite(orbit)):
        return
    found = first_outside(lattice, orbit)
    if found is None:
        return
    index, x, y, aperture = found
    raise ClosedOrbitOutsideAperture(index, getattr(lattice[index], "FamName", ""), x, y, aperture) from cause


__all__ = [
    "ClosedOrbitOutsideAperture", "first_outside", "has_apertures", "raise_if_lost_at_aperture", "without_apertures",
]

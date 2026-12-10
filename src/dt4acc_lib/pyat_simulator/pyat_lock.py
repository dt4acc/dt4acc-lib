"""One lock for every pyAT calculation of a process

pyAT's tracking engine (``atpass``) keeps the elements of the lattice it
tracked last in process wide memory; ``find_orbit``, ``find_m66`` and
``get_optics`` track several times in a row with ``keep_lattice=True`` and so
reuse them. Two threads that track different lattices at the same time (e.g.
two snapshots) then track one through the elements of the other: wrong
results, or a crash once that lattice is freed (seen with the SOLEIL II twin:
segmentation fault in ``_orbit6``).

So a process runs one pyAT calculation at a time: hold :data:`PYAT_LOCK`
around each one (re-entrant: a calculation may call another). Calculations
that should not wait for each other run in another process (see
:func:`dt4acc_lib.pyat_simulator.accelerator_simulator.calculate_optics`).
"""
import threading

#: held while pyAT tracks in this process
PYAT_LOCK = threading.RLock()

__all__ = ["PYAT_LOCK"]

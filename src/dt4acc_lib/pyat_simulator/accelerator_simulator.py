"""
accelerator_simulator.py
========================

PyATAcceleratorSimulator — replaces the old element_proxies-based version.

Uses ElementProxyFactory (new property proxy architecture) for all standard
AT element classes. Compound element IDs (e.g. "CQLN:<host_uuid>") are still
resolved via ADDON_PROXY_REGISTRY for correctors living on a host element.
"""
import copy
import logging
from typing import Optional, Sequence

import at
import numpy as np

from dt4acc_lib.interfaces.simulator.accelerator_simulator import AcceleratorSimulatorInterface, OpticsCalculationError
from dt4acc_lib.interfaces.simulator.element import ElementInterface
from dt4acc_lib.pyat_simulator.apertures import raise_if_lost_at_aperture
from dt4acc_lib.pyat_simulator.proxies.proxy_factory import ElementProxyFactory
from dt4acc_lib.pyat_simulator.pyat_lock import PYAT_LOCK

from ..model.input.twiss_in import TwissIn
from ..model.output.survey import SurveyDataForElement
from ..model.output.track import StatePerTurn

logger = logging.getLogger("dt4acc_lib")


class PyATAcceleratorSimulator(AcceleratorSimulatorInterface):
    """
    Accelerator simulator using ElementProxyFactory.

    Element lookup strategy:
      1. UUID attribute match: element.UUID == element_id  (SOLEIL .m lattice)
      2. FamName match: element.FamName == element_id      (MAX IV JSON lattice)

    Ring or line:
      * ring (``twiss_in`` None): periodic optics, closed orbit at the monitors
      * line (``twiss_in`` given): optics propagated from the beam entering
        the line, trajectory of its centroid at the monitors; no tune, no
        chromaticity
    """

    def __init__(
        self,
        *,
        at_lattice,
        proxy_factory: ElementProxyFactory = None,
        use_mp: bool = False,
        twiss_in: Optional[TwissIn] = None,
    ):
        """
        use_mp: track with pyAT's multiprocessing pool (off by default, see :meth:`track`)
        twiss_in: beam entering a transfer line; None: a ring
        """
        self.use_mp = use_mp
        self.acc_orig_store = copy.deepcopy(at_lattice)
        self.acc = None
        self.twiss_in = twiss_in
        self.reinit()

        # Todo: address proper Energy handling
        #       need to find out how energy is handled within pyat
        #       * is it the reference energy the lattice was designed for?
        #       * the reference energy of the reference particle
        #       * how is it changed and how is that traced?
        def retrieve_energy() -> float:
            return self.acc.energy

        if proxy_factory is None:
            proxy_factory = ElementProxyFactory(get_reference_energy=retrieve_energy)
        self.proxy_factory = proxy_factory

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(at_lattice={self.acc})"

    @property
    def is_ring(self) -> bool:
        return self.twiss_in is None

    def reinit(self):
        self.acc = copy.deepcopy(self.acc_orig_store)

    def replace_lattice(self, at_lattice: at.Lattice):
        """Simulate ``at_lattice`` from now on, in place of the lattice given so far

        Not checked: whatever refers to elements by their ids must still find
        them in ``at_lattice``. The application checks that before, e.g. with
        :func:`check_replacement`.
        ``reinit`` returns to ``at_lattice`` from now on.
        """
        self.acc_orig_store = copy.deepcopy(at_lattice)
        self.reinit()

    def get_optics_parameters(self, lattice=None, orbit=None):
        """Optics of ``lattice`` (default: the live one), see :func:`calculate_optics`

        ``orbit``: its closed orbit at the start when known (a ring), saves
        calculating it again
        """
        assert self.acc is not None, \
            f"{self.__class__.__name__} is not properly initialised"
        lattice = self.acc if lattice is None else lattice
        twiss_in = None if self.is_ring else self.twiss_in.as_at()
        return calculate_optics(lattice, twiss_in=twiss_in, orbit=orbit)

    def get_optics_parameters_for_snapshot(self, lattice=None, orbit=None):
        return self.get_optics_parameters(lattice=lattice, orbit=orbit)

    def get_track_parameters(self, lattice=None, guess=None):
        """Closed orbit for a ring, or the entering-beam trajectory for a line.

        The ring path deliberately stops after the closed-orbit calculation;
        it does not calculate Twiss parameters or tunes, see
        :func:`calculate_orbit` (``guess``: its start).
        """
        lattice = self.acc if lattice is None else lattice
        if not self.is_ring:
            return self.get_optics_parameters(lattice=lattice)[2]["closed_orbit"]
        return calculate_orbit(lattice, guess=guess)

    def snapshot_lattice(self) -> at.Lattice:
        """The live lattice as it is now, for calculations while it changes

        A shallow copy: the element objects are shared. That is safe as
        settings never change an element in place: :meth:`detach` replaces it
        by a copy first (:meth:`SimulatorBackend.set`). Call it under the
        lock that serialises the settings.

        Made without :meth:`at.Lattice.copy`: that checks each element again
        (milliseconds for 1000 elements, for each calculation); the elements
        here are those of a lattice pyAT checked already.
        """
        lattice = list.__new__(type(self.acc))
        list.extend(lattice, self.acc)
        lattice.__dict__.update(self.acc.__dict__)
        return lattice

    def detach(self, element_id: str) -> None:
        """Replace the element ``element_id`` of the live lattice by a copy,
        before a setting changes it (copy on write): lattices taken by
        :meth:`snapshot_lattice` keep the element as it was.

        Every position that holds the same element object gets the copy.
        Unknown ids are left to :meth:`get`, which reports them.
        """
        matches = self._find_by_uuid(element_id)
        if not matches:
            return
        (element,) = matches
        replacement = element.deepcopy()
        for index, candidate in enumerate(self.acc):
            if candidate is element:
                self.acc[index] = replacement

    def get_survey(self) -> Sequence[SurveyDataForElement]:
        with PYAT_LOCK:
            r = at.get_s_pos(self.acc)
        return r

    def track(
        self,
        p0,
        n_turns,
        data_needed_at_element_index: Sequence[int],
        start_index: int = 0,
        lattice=None,
    ):
        """Track the start vectors ``p0`` for ``n_turns``

        Without pyAT's multiprocessing pool unless ``use_mp``: the pool
        forks the process, and a fork of a process that already runs
        threads can leave the workers hanging. Seen in the ALS EPICS twin
        (dt4acc-als): the soft IOC's and PV Access threads and the shared
        event loop were running, the first setpoint write left the turn by
        turn, twiss and track reads hanging in ``Pool.starmap``, orbit and
        twiss PVs never updated. It does not depend on how many engines a
        process has (there was one). Tracking a few particles gains nothing
        from a pool.

        ``start_index``: track from that element on (the lattice rotated to start
        there, the same element objects); ``data_needed_at_element_index`` counts
        from it.
        """
        lattice = self.acc if lattice is None else lattice
        lattice = lattice.rotate(start_index) if start_index else lattice
        with PYAT_LOCK:
            r = at.tracking.lattice_track(
                lattice, p0, nturns=n_turns, refpts=data_needed_at_element_index, use_mp=self.use_mp,
            )
        return r

    def track_snapshot(
        self,
        p0,
        n_turns,
        data_needed_at_element_index: Sequence[int],
        lattice=None,
        start_index: int = 0,
    ):
        """Track using the supplied lattice snapshot."""
        return self.track(
            p0,
            n_turns,
            data_needed_at_element_index,
            start_index=start_index,
            lattice=lattice,
        )

    def _find_by_uuid(self, uuid: str) -> list:
        """Find element(s) by UUID (SOLEIL) or FamName (MAX IV). Returns [] if not found."""
        matches = [e for e in self.acc if getattr(e, "UUID", None) == uuid]
        if matches:
            return [matches[0]]
        matches = [e for e in self.acc if getattr(e, "FamName", None) == uuid]
        if matches:
            return [matches[0]]
        return []

    def _find_by_uuids(self, uuids: list) -> list:
        """Find multiple elements by a list of UUID/FamName strings."""
        result = []
        for uuid in uuids:
            matches = self._find_by_uuid(uuid)
            if matches:
                result.extend(matches)
        return result

    def get(self, element_id) -> ElementInterface:
        matches = self._find_by_uuid(element_id)
        if not matches:
            raise ValueError(
                f"Element with UUID/FamName {element_id!r} not found in lattice. "
                f"Check that the uuid field in the JSON setup matches either "
                f"element.UUID (SOLEIL) or element.FamName (MAX IV) in the lattice."
            )
        assert len(matches) == 1, \
            f"Expected exactly 1 element for {element_id!r}, got {len(matches)}"
        (element,) = matches
        return self.proxy_factory.get_proxy(element, element_id=element_id)


def calculate_optics(lattice, *, twiss_in=None, orbit=None):
    """``lattice.get_optics`` at all elements: ``(x0, ring parameters, element data)``

    A ring (``twiss_in`` None) periodic, starting from its closed orbit
    ``orbit`` at the start when given; a line from the beam entering it
    (``twiss_in``: pyAT's dict). One pyAT calculation of this process at a
    time (:data:`PYAT_LOCK`). A module function, so that another process can
    run it (:class:`~concurrent.futures.ProcessPoolExecutor`).

    Raises:
        OpticsCalculationError: pyAT failed (e.g. unstable ring); a ring
            whose closed orbit runs through an aperture: ClosedOrbitOutsideAperture,
            naming the element (see :mod:`dt4acc_lib.pyat_simulator.apertures`)
    """
    kwargs = {} if twiss_in is None else dict(twiss_in=twiss_in)
    if orbit is not None and twiss_in is None:
        kwargs["orbit"] = orbit
    try:
        with PYAT_LOCK:
            return lattice.get_optics(at.All, **kwargs)
    except (ValueError, at.AtError, np.linalg.LinAlgError) as ve:
        # optics calculation failure is not so uncommon: log only on info
        logger.info("calculate_optics: get_optics failed: %s, raising OpticsCalculationError", ve)
        if twiss_in is None:
            # a ring: where its closed orbit runs through the wall, if it does
            raise_if_lost_at_aperture(lattice, ve)
        raise OpticsCalculationError("Failed to calculate optics parameters") from ve


#: how far above 1 a one-turn eigenvalue's modulus may be for a stable ring.
#: pyAT's optics accept a 6D ring with a weak coupling of the horizontal and
#: the longitudinal plane, moduli 1 +- 5e-6 (SOLEIL II with a 0.3 mrad
#: corrector kick); an unstable ring is far above (BESSY II, SOLEIL II with a
#: wrong quadrupole: 5 - 70), or has no closed orbit at all
STABILITY_TOLERANCE = 1e-3


def calculate_orbit(lattice, guess=None):
    """Closed orbit of the ring ``lattice`` at all elements and its end, only if
    the ring is stable: the moduli of the one-turn matrix's eigenvalues at most
    1 + :data:`STABILITY_TOLERANCE`. Without Twiss parameters or tunes: the
    fast path of the orbit.

    ``guess``: a start for the search, e.g. the last closed orbit at the
    ring's start: after a small setting the search needs fewer steps. If it
    finds no orbit from there, it searches again from the default start.

    Raises:
        OpticsCalculationError: no closed orbit, or an unstable ring; a
            closed orbit through an aperture: ClosedOrbitOutsideAperture,
            naming the element (see :mod:`dt4acc_lib.pyat_simulator.apertures`)
    """
    refpts = np.arange(len(lattice) + 1)
    try:
        with PYAT_LOCK:
            orbit = None
            if guess is not None:
                try:
                    _, orbit = lattice.find_orbit(refpts=refpts, guess=np.asarray(guess, dtype=float))
                except at.AtError:
                    orbit = None
                if orbit is not None and not np.all(np.isfinite(orbit)):
                    orbit = None
            if orbit is None:
                _, orbit = lattice.find_orbit(refpts=refpts)
            find_matrix = lattice.find_m66 if lattice.is_6d else lattice.find_m44
            one_turn_matrix, _ = find_matrix(orbit=orbit[0])
        eigenvalues = np.linalg.eigvals(one_turn_matrix)
        max_eigenvalue = np.max(np.abs(eigenvalues))
        if not np.all(np.isfinite(eigenvalues)) or max_eigenvalue > 1 + STABILITY_TOLERANCE:
            raise OpticsCalculationError(
                "Unstable ring: maximum one-turn eigenvalue modulus "
                f"is {max_eigenvalue:.9g}"
            )
    except OpticsCalculationError as exc:
        # where the closed orbit runs through the wall, if it does
        raise_if_lost_at_aperture(lattice, exc)
        raise
    except (at.AtError, ValueError, np.linalg.LinAlgError) as exc:
        raise_if_lost_at_aperture(lattice, exc)
        raise OpticsCalculationError("Failed to calculate closed orbit stability") from exc
    return orbit


class LatticeMismatch(ValueError):
    """A lattice can not replace the present one: elements are missing or reordered"""


def _first_index_by_id(lattice: at.Lattice) -> dict:
    """{element id: index of its first element}; the UUID wins over the FamName, as in
    :meth:`PyATAcceleratorSimulator.get`"""
    by_famname, by_uuid = {}, {}
    for i, elem in enumerate(lattice):
        by_famname.setdefault(getattr(elem, "FamName", None), i)
        uuid = getattr(elem, "UUID", None)
        if uuid is not None:
            by_uuid.setdefault(uuid, i)
    return {**by_famname, **by_uuid}


def check_replacement(present: at.Lattice, new: at.Lattice, required_elements: Sequence[str]) -> None:
    """Raise :class:`LatticeMismatch` unless each of ``required_elements`` is in ``new``,
    in the same order as in ``present``

    For a lattice that differs from the present one in details only (e.g.
    insertion devices added). ``required_elements``: UUIDs or FamNames, found
    as by :meth:`PyATAcceleratorSimulator.get`; other elements may differ.
    The application runs it before replacing a lattice, or a check of its own.
    Elements missing from ``present`` too are not checked: nothing can refer to them.
    """
    index_present, index_new = _first_index_by_id(present), _first_index_by_id(new)
    required = [name for name in dict.fromkeys(required_elements) if name in index_present]
    missing = [name for name in required if name not in index_new]
    if missing:
        raise LatticeMismatch(
            f"{len(missing)} element(s) not in the new lattice: {', '.join(missing[:10])}"
            + (" ..." if len(missing) > 10 else "")
        )
    in_order = sorted(required, key=index_present.__getitem__)
    positions = [index_new[name] for name in in_order]
    for (a, pa), (b, pb) in zip(zip(in_order, positions), zip(in_order[1:], positions[1:])):
        if pb <= pa:
            raise LatticeMismatch(f"element order differs: {a!r} is no longer before {b!r}")


__all__ = [
    "PyATAcceleratorSimulator", "LatticeMismatch", "calculate_optics", "calculate_orbit", "check_replacement",
]

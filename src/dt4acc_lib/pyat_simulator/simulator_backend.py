"""

Todo:
    Share of responsibility: need to review it together with the twin controller
    The twin controller has all requests available.
    On the other hand the accelerator simulator knows e.g.: typically if twiss
    is calculated, orbit is calculated anyway.
"""
import asyncio
import contextlib
import itertools
import time
from dataclasses import dataclass
from copy import copy as _copy, deepcopy
import logging
import math
import threading
from concurrent.futures import Executor, ThreadPoolExecutor
from typing import Optional, Any, Dict, Sequence, Union, Tuple, List

import numpy as np
import numpy.typing as npt
from transitions import Machine

from dt4acc_lib.interfaces.backend.backend import SimulatorBackendRW
from dt4acc_lib.interfaces.simulator.accelerator_simulator import AcceleratorSimulatorInterface, OpticsCalculationError, \
    OpticsCalculationProhibitedError
from dt4acc_lib.interfaces.backend.calculation_states import CalculationStates
from dt4acc_lib.interfaces.simulator.result_element import ResultElement
from dt4acc_lib.interfaces.simulator.virtual_element import VirtualElementInterface
from dt4acc_lib.model.output.calculated_track import CalculatedTrack, CalculatedPosition
from dt4acc_lib.model.output.survey import SurveyDataForElement
from dt4acc_lib.model.output.tune import Tune, Chromaticity
from dt4acc_lib.model.output.twiss import Twiss, TwissAtPosition, TwissParameters
from dt4acc_lib.pyat_simulator.accelerator_simulator import calculate_optics, calculate_orbit
from dt4acc_lib.pyat_simulator.pyat_lock import PYAT_LOCK

from ..model.output.track import ParticleState, StatePerTurn, StatePerElement, ParticleStateCollection, StatesForTurns, \
    StatePerElementPerTurn
from ..model.output.track_as_np_wrapper import NPStatePerElementPerTurn, NPStatesForTurns

logger = logging.getLogger()


@dataclass(frozen=True)
class LatticeSnapshot:
    """A stable, detached view of the lattice and its calculation metadata."""

    generation: int
    lattice: Any
    names: Tuple[str, ...]
    uids: Tuple[str, ...]
    is_ring: bool
    twiss_in: Any


class OrbitElement(ResultElement):
    """Orbit as represented by beam position monitors

    Todo:
        is it required given that track element exists?
    """
    def __init__(self, backend):
        self.backend = backend

    def get(self, prop_id: str):
        raise NotImplementedError("Need to define orbit object?")


class TurnByTurnStart(VirtualElementInterface):
    def __init__(self):
        self._n_turns = 1
        self._p0: List[ParticleState] = []
        self._data_needed_at: List[str] = []
        #: element the tracking starts at; None: the start of the lattice
        self._start_at: Optional[str] = None
        #: element the beam ends at; None: no stop
        self._stop_at: Optional[str] = None
        self.count_runs = itertools.count()
        self.run_id = next(self.count_runs)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"n_turns={self.get_n_turns()}"
            f", p0={self.get_p0()}"
            f", data_needed_at={self.get_data_needed_at()}"
            f", start_at={self.get_start_at()}"
            f", stop_at={self.get_stop_at()}"
            f", run_id={self.run_id}"
            ")"
        )

    def get_n_turns(self) -> int:
        return self._n_turns

    def set_n_turns(self, n_turns):
        assert n_turns >= 1
        self._n_turns = n_turns

    def get_data_needed_at(self) -> Sequence[str]:
        return self._data_needed_at

    def set_data_needed_at(self, data_needed_at):
        self._data_needed_at = data_needed_at

    def get_p0(self) -> Sequence[ParticleState]:
        return self._p0

    def get_start_at(self) -> Optional[str]:
        return self._start_at

    def set_start_at(self, element: Optional[str]):
        """Track from this element (e.g. an injection point): turn 1 starts there"""
        self._start_at = element or None

    def get_stop_at(self) -> Optional[str]:
        return self._stop_at

    def set_stop_at(self, element: Optional[str]):
        """The beam ends at this element (see :meth:`SimulatorBackend.compute_track`);
        None or empty: no stop"""
        if element is not None and not isinstance(element, str):
            raise TypeError(f"stop_at: expected one element id, got {element!r}")
        self._stop_at = element or None

    def set_p0(self, p0):
        # Todo: which checks to apply
        # at is picky on this shape
        self._p0 = p0

    def set_run(self):
        self.run_id = next(self.count_runs)

    def get_run(self):
        return self.run_id

    def get(self, prop_id: str) -> Union[int, Sequence[ParticleState], Sequence[str]]:
        return {
            "n_turns": self.get_n_turns(),
            "data_needed_at": self.get_data_needed_at(),
            "p0": self.get_p0(),
            "start_at": self.get_start_at(),
            "stop_at": self.get_stop_at(),
            "start": self.get_run(),
        }[prop_id]

    def set(self, prop_id: str, value: Union[int, Sequence[ParticleState], Sequence[str]]) -> object:
        if prop_id == "n_turns":
            self.set_n_turns(n_turns=int(value))
        elif prop_id == "p0":
            self.set_p0(value)
        elif prop_id == "data_needed_at":
            self.set_data_needed_at(data_needed_at=value)
        elif prop_id == "start_at":
            self.set_start_at(value)
        elif prop_id == "stop_at":
            self.set_stop_at(value)
        elif prop_id == "start":
            self.set_run()
        else:
            raise AttributeError(f"Unknown property id {prop_id}")


class TurnByTurnElement(ResultElement):
    """Turn by turn data along the lattice
    """
    def __init__(self, backend):
        self.backend: SimulatorBackend = backend

    def get(self, prop_id: str) -> Union[int, NPStatesForTurns]:
        assert prop_id == "pos", f"Don't know how to handle {prop_id}"
        r =  self.backend.compute_track_using_track_start()
        return r


class TrackElement(ResultElement):
    """Orbit as represented by beam position monitors

    Todo:
        rename to OrbitElement or ClosedOrbit / ReferenceOrbit?
    """
    def __init__(self, backend):
        self.backend = backend

    def get(self, prop_id: str) -> Union[CalculatedTrack, None]:
        # Todo: check that prop_id matches to what is expected ..
        assert prop_id == "pos"
        names, uuids, closed_orbit = self.backend.get_track()
        if closed_orbit is None:
            return None
        r =  CalculatedTrack(
            track=[
                CalculatedPosition(fam_name=name, uid=uid, x=state[0], y=state[2])
                for name, uid, state in zip(names, uuids, closed_orbit)
            ]
        )
        return r
        raise NotImplementedError("Need to define track object ?")


class TwissElement(ResultElement):
    def __init__(self, backend):
        self.backend = backend

    def get(self, prop_id: str) -> Union[Twiss, None]:
        fam_names, elem_uids, optics_parameters = self.backend.get_optics()
        if optics_parameters is None:
            return None
        _, ring_pars, elem_data =  optics_parameters
        # whole columns at once: indexing each element's record is slow
        beta, alpha, mu = (np.asarray(elem_data[name]).tolist() for name in ("beta", "alpha", "mu"))
        r = Twiss(
            twiss=[
                TwissAtPosition(
                    fam_name=fam_name,
                    uid=elm_uid,
                    x=TwissParameters(beta=b[0], alpha=a[0], nu=m[0]),
                    y=TwissParameters(beta=b[1], alpha=a[1], nu=m[1]),
                )
                for fam_name, elm_uid, b, a, m in zip(fam_names, elem_uids, beta, alpha, mu)
            ])
        return r

class TuneElement(ResultElement):
    def __init__(self, backend):
        self.backend = backend

    def get(self, prop_id: str) -> Union[Tune, None]:
        assert prop_id == "transversal", f"Only prepared to handle transversal tune but got {prop_id}"
        if not self.backend.acc.is_ring:
            return Tune(x=math.nan, y=math.nan)
        _, __, optics_parameters = self.backend.get_optics()
        if optics_parameters is None:
            return None
        _, ring_pars, __ = optics_parameters
        tune = ring_pars["tune"]
        return Tune(x=tune[0], y=tune[1])


class ChromaticityElement(ResultElement):
    """Returns chromaticity (xi_x, xi_y) from AT.

    Uses at.get_optics with get_chrom=True which is available in pyAT >= 0.8.
    Falls back gracefully if not supported (e.g. 4D lattice without RF).

    Todo:
        * rework it that is uses backend
        * return proper object
    """
    def __init__(self, backend):
        self.backend = backend

    def get(self, prop_id: str) -> Chromaticity:
        assert prop_id == "transversal", f"Only prepared to handle transversal chromaticity but got {prop_id}"
        if not self.backend.acc.is_ring:
            return Chromaticity(x=math.nan, y=math.nan)
        if self.backend.get_state() in (CalculationStates.error, CalculationStates.acknowledged):
            return Chromaticity(x=math.nan, y=math.nan)
        try:
            # Todo: fix this translation
            import at
            snapshot = self.backend.snapshot()
            ring = snapshot.lattice
            with PYAT_LOCK:
                _, ring_pars, _ = ring.get_optics(at.All, get_chrom=True)
            chroma_hor, chroma_vert, _ = ring_pars["chromaticity"]
            assert not math.isnan(chroma_hor)
            assert not math.isnan(chroma_vert)
            return Chromaticity(x=float(chroma_hor), y=float(chroma_vert))
        except Exception:
            logger.info("Failed to retrieve chromaticity data from %s", self.backend)
        return Chromaticity(x=math.nan, y=math.nan)


class SurveyElement(ResultElement):
    """
    """
    def __init__(self, backend):
        self.backend = backend

    def get(self, prop_id: str) -> Sequence[SurveyDataForElement]:
        assert prop_id == "s", f"Only ready for s position but got {prop_id} "
        r = self.backend.get_survey()
        return r


class SimulationStateModel:
    """all methods added by class::`transitions.Machine`

    transitions used as bluesky seems not to use
    superstate machine anymore
    """


class SimulatorBackend(SimulatorBackendRW):
    """Simulation backend based on pyAT

    I assume today that the calculation engine works the following way:

    1. set to a state
    2. then calculations are triggered

    So the calculations shall only happen after the state was
    set (completely).This is not (and can not) directly observed
    here. Here the calculation is only conducted when its results
    are requested. Calculations use lattice snapshots and generation
    checks. Settings may be applied while a calculation is running; a
    completed result is published only for the snapshot it represents.

    Todo:
        * where to break async / sync or threaded approach?
        * calculation lock: defaults to a threading.lock
        * review that state transitions are all delegated to the
          state engine as appropriate
    """

    def __init__(
        self, *, acc: AcceleratorSimulatorInterface, name: str, logger=logger, calculation_lock=None,
        optics_executor: Optional[Executor] = None,
        orbit_executor: Optional[Executor] = None,
    ):
        """
        optics_executor: calculates the optics (Twiss, tunes) in another
            process, e.g. a :class:`~concurrent.futures.ProcessPoolExecutor`
            with one worker, so that the closed orbit does not wait for it
            (see :mod:`~dt4acc_lib.pyat_simulator.pyat_lock`).
            None: in this process. The caller shuts it down.
        orbit_executor: calculates a ring's closed orbit in other processes,
            used for nothing else (a ``ProcessPoolExecutor``; with two
            workers a new setting's orbit starts while the last one is still
            calculated). pyAT holds Python's interpreter lock while it tracks:
            in this process an orbit stops all other threads (e.g. an IOC's)
            for its duration. None: in this process. The caller shuts it down.
        """
        self.acc = acc
        self.optics_executor = optics_executor
        self.orbit_executor = orbit_executor
        self.logger = logger
        self.name = name

        self.optics = None
        self._optics_names = None
        self._optics_uids = None
        # These "must" be unique
        self.elem_uids = None
        # These are allowed to repeat
        self.elem_names = None

        # While calculation is running
        # * don't allow setting data
        # * don't provide calculation results:  Twiss, tune, orbit
        #
        # Todo: should reads also be protected (by a Read / Write Lock)
        #       should the lock be an asyncio lock?
        if calculation_lock is None:
            calculation_lock = threading.Lock()
        self.calculation_lock = calculation_lock
        self.optics_calculation_lock = threading.Lock()
        self.track_calculation_lock = threading.Lock()
        # two orbit reads at a time: with an orbit_executor of two processes
        # the orbit of a new setting need not wait for the one before
        self._read_executors = {
            name: ThreadPoolExecutor(max_workers=2 if name == "track" else 1, thread_name_prefix=f"{name}-read")
            for name in ("track", "twiss", "tune", "chromaticity")
        }
        self._generation = 0
        self._optics_generation = -1
        self._track_generation = -1
        self._track = None
        #: the last closed orbit at the ring's start: where the next search
        #: starts (kept over settings, dropped at a reset)
        self._orbit_guess = None
        #: (names, uids) of the snapshots' elements, made at the first one after a reset
        self._snapshot_ids = None
        self.model = SimulationStateModel()

        States = CalculationStates
        self.state = Machine(
            model=self.model,
            # fmt:off
            transitions=[
                dict( trigger = "calculate"   , source = States.pending      , dest = States.executing    , before=self._clear_optics_results ),
                dict( trigger = "finished"    , source = States.executing    , dest = States.finished                                         ),
                dict( trigger = "changed"     , source = States.finished     , dest = States.pending      , after=self._clear_stored_results  ),
                dict( trigger = "changed"     , source = States.pending      , dest = States.pending      , after=self._clear_stored_results  ),
                dict( trigger = "changed"     , source = States.executing    , dest = States.pending      , after=self._clear_stored_results  ),
                dict( trigger = "acknowledge" , source = States.error        , dest = States.acknowledged , after=self._clear_stored_results  ),
                dict( trigger = "clear"       , source = States.error        , dest = States.pending                                          ),
                dict( trigger = "clear"       , source = States.acknowledged , dest = States.pending                                          ),
                dict( trigger = "error"       , source = "*"                 , dest = States.error                                            ),
            ],
            # fmt:on
            states=[st for st in States],
            initial=States.pending,
        )

        # Todo: rename to virtual elements?
        # these elements are read only
        # data filled by simulation engine
        self.result_elements = dict(
            orbit=OrbitElement(backend=self),
            track=TrackElement(backend=self),
            turn_by_turn=TurnByTurnElement(backend=self),
            tune=TuneElement(backend=self),
            chromaticity=ChromaticityElement(backend=self),
            twiss=TwissElement(backend=self),
            survey=SurveyElement(backend=self),
        )
        # These elments provide info to be filled form outside
        # so that it is available in the calculation when needed
        self.virtual_element = dict(
            turn_by_turn_start=TurnByTurnStart(),
        )

    def get_state(self) -> CalculationStates:
        return CalculationStates(self.state.model.state)

    def _clear_stored_results(self):
        self._clear_optics_results()
        self._track = None
        self._track_generation = -1

    def _clear_optics_results(self):
        self.optics = None
        self._optics_names = None
        self._optics_uids = None
        self._optics_generation = -1

    def snapshot(self, max_retries: int = 5) -> LatticeSnapshot:
        """Return a detached, generation-consistent lattice snapshot.

        Calculations run on a snapshot while settings go on. A simulator
        with copy on write (:meth:`PyATAcceleratorSimulator.snapshot_lattice`)
        gives one in constant time under the settings lock: settings replace
        the element they change, never change it in place. The snapshot's
        elements must not be changed.

        Other simulators: the lattice is deep copied outside the settings
        lock, and copied again if a setting came in meanwhile; after
        ``max_retries`` the copy is made under the lock, so readers do not
        retry forever under sustained writes.
        """
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        snapshot_lattice = getattr(self.acc, "snapshot_lattice", None)
        if snapshot_lattice is not None:
            with self.calculation_lock:
                generation = self._generation
                lattice = snapshot_lattice()
                is_ring = self.acc.is_ring
                twiss_in = self._copy_twiss_in()
                # settings keep the elements' names: the same until a reset
                if self._snapshot_ids is None:
                    names, uids = self._element_ids_for_lattice(lattice, is_ring=is_ring)
                    self._snapshot_ids = tuple(names), tuple(uids)
                names, uids = self._snapshot_ids
            return LatticeSnapshot(generation=generation, lattice=lattice, names=names, uids=uids,
                                   is_ring=is_ring, twiss_in=twiss_in)
        for _ in range(max_retries):
            with self.calculation_lock:
                generation = self._generation
                source = self.acc.acc
                is_ring = self.acc.is_ring
                twiss_in = self._copy_twiss_in()
            try:
                lattice = deepcopy(source)
            except Exception:
                with self.calculation_lock:
                    changed = generation != self._generation or source is not self.acc.acc
                if changed:
                    continue
                raise
            with self.calculation_lock:
                stable = generation == self._generation and source is self.acc.acc
            if stable:
                return self._make_snapshot(generation, lattice, is_ring, twiss_in)
        with self.calculation_lock:
            generation = self._generation
            source = self.acc.acc
            is_ring = self.acc.is_ring
            twiss_in = self._copy_twiss_in()
            lattice = deepcopy(source)
            return self._make_snapshot(generation, lattice, is_ring, twiss_in)

    def _make_snapshot(self, generation: int, lattice, is_ring, twiss_in) -> LatticeSnapshot:
        names, uids = self._element_ids_for_lattice(lattice, is_ring=is_ring)
        return LatticeSnapshot(
            generation=generation,
            lattice=lattice,
            names=tuple(names),
            uids=tuple(uids),
            is_ring=is_ring,
            twiss_in=twiss_in,
        )

    def _copy_twiss_in(self):
        value = getattr(self.acc, "twiss_in", None)
        return None if value is None else deepcopy(value)

    def _snapshot_lattice(self):
        """Private compatibility wrapper; use :meth:`snapshot` in clients."""
        snapshot = self.snapshot()
        return snapshot.generation, snapshot.lattice

    def get_natural_view_name(self):
        return "design"

    async def reset(self):
        with self.calculation_lock:
            self._generation += 1
            self._clear_stored_results()
            self._orbit_guess = None
            self._snapshot_ids = None
            if self.model.is_error():
                self.model.clear()
            elif self.model.is_acknowledged():
                self.model.clear()
            elif not self.model.is_pending():
                self.model.changed()
            else:
                # Todo: what to do in this case?
                pass
            # Todo: find out where element names are added
            self.elem_uids = None
            self.elem_names = None

    async def reinit(self):
        """
        Open question: should it automatically call reset?
        (It currently does.)
        """
        with self.calculation_lock:
            self.acc.reinit()
        await self.reset()

    async def load_lattice(self, at_lattice):
        """Simulate ``at_lattice`` from now on, see
        :meth:`PyATAcceleratorSimulator.replace_lattice` (the lattice is not
        checked: the application does that before)

        Swapped under the calculation lock, then reset: the results of the
        present lattice are dropped and the model recomputes.
        """
        with self.calculation_lock:
            self.acc.replace_lattice(at_lattice)
        await self.reset()

    async def acknowledge(self):
        self.model.acknowledge()

    async def trigger(self, dev_id: str, prop_id: str):
        self.logger.info(
            "%s(name=%s) no trigger needed", self.__class__.__name__, self.name
        )

    async def read(self, dev_id: str, prop_id: str) -> object:
        """

        Todo:
            acquire lock for read too? So that no inconsistent
            state will be read?
        """
        result_element = self.result_elements.get(dev_id, None)
        if result_element:
            executor = self._read_executors.get(dev_id)
            if executor is not None:
                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(executor, result_element.get, prop_id)
            return result_element.get(prop_id)
        virtual_element = self.virtual_element.get(dev_id, None)
        if virtual_element:
            return virtual_element.get(prop_id)
        elem = self.acc.get(dev_id)
        return elem.peek(prop_id)

    async def set(self, dev_id: str, prop_id: str, value: object):
        with self.calculation_lock:
            # Guard against error state — changed() is only valid from
            # finished or pending. If in error, reject the set.
            if self.model.is_error():
                raise OpticsCalculationProhibitedError(
                    f"SimulatorBackend is in error state — "
                    f"call Reset before writing ({dev_id}.{prop_id})"
                )
            if not self.model.is_acknowledged():
                # if in acknowledged mode: user / higher layer needs to reset
                # it actively
                self.model.changed()
            virtual_element = self.virtual_element.get(dev_id, None)
            if virtual_element:
                result = virtual_element.set(prop_id, value)
            else:
                # copy on write: snapshots keep the element as it was
                detach = getattr(self.acc, "detach", None)
                if detach is not None:
                    detach(dev_id)
                elem = self.acc.get(dev_id)
                result = await elem.update(property_id=prop_id, value=value)
            self._generation += 1
            self._clear_stored_results()
            return result

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, acc={self.acc})"

    def get_optics(self):
        """
        Open questions: split it up in explicit functions; review when
        another backend is needed.
        """
        result = self._calculate_optics_if_required()
        if result is None:
            return self.get_element_names(), self.get_element_uids(), None
        names, uids, optics = result
        return names, uids, optics

    def _calculate_optics_if_required(self):
        with self.optics_calculation_lock:
            with self.calculation_lock:
                if self.model.is_acknowledged() or self.model.is_error():
                    return None
                if self.model.is_finished() and self.optics is not None:
                    return self._optics_names, self._optics_uids, self.optics
                if self.model.is_pending():
                    self.model.calculate()
            snapshot = self.snapshot()
            generation, lattice = snapshot.generation, snapshot.lattice
            names, uids = snapshot.names, snapshot.uids
            try:
                if self.optics_executor is None:
                    orbit = self._track_for_snapshot(snapshot)
                else:
                    # the worker finds the orbit itself unless it is known:
                    # calculating it here would make the fast orbit wait
                    orbit = self._cached_orbit_for(snapshot.generation)
                optics = self._optics_for_snapshot(snapshot, orbit)
            except (OpticsCalculationError, OpticsCalculationProhibitedError) as exc:
                with self.calculation_lock:
                    if generation != self._generation:
                        # The old snapshot failed, but a newer setting is
                        # pending. Its next slow read will calculate fresh optics.
                        return None
                    if self.model.is_executing():
                        self.model.error()
                logger.error("%s: optics calculation failed %s", self.__class__.__name__, exc)
                return None
            except Exception:
                with self.calculation_lock:
                    if generation != self._generation:
                        return None
                    if self.model.is_executing():
                        self.model.error()
                raise
            with self.calculation_lock:
                # Returned even if a newer setting arrived meanwhile (the view
                # shows the optics with a lag); kept as the result only if
                # not: the newer setting is calculated by the next slow read.
                if generation == self._generation and self.model.is_executing():
                    if self.acc.is_ring and orbit is not None:
                        optics[2]["closed_orbit"] = orbit
                    self.optics = optics
                    self._optics_names = names
                    self._optics_uids = uids
                    self._optics_generation = generation
                    self.model.finished()
                return names, uids, optics

    def get_track(self):
        """Return the fast closed orbit unless the backend needs a reset.

        After a calculation error is acknowledged, orbit and optics reads stay
        disabled until reset, matching the backend's documented error policy.
        """
        with self.calculation_lock:
            if self.model.is_error() or self.model.is_acknowledged():
                return self.get_element_names(), self.get_element_uids(), None
            generation = self._generation
            if self._optics_generation == generation and self.optics is not None:
                names = self._optics_names
                uids = self._optics_uids
                orbit = self.optics[2]["closed_orbit"]
                self._track = orbit
                self._track_generation = generation
                return names, uids, orbit
            if self._track_generation == generation and self._track is not None:
                return self.get_element_names(), self.get_element_uids(), self._track
        snapshot = self.snapshot()
        try:
            orbit = self._track_for_snapshot(snapshot)
        except (OpticsCalculationError, OpticsCalculationProhibitedError) as exc:
            with self.calculation_lock:
                if (
                    snapshot.generation == self._generation
                    and not self.model.is_error()
                    and not self.model.is_acknowledged()
                ):
                    self.model.error()
            logger.error("%s: orbit calculation failed %s", self.__class__.__name__, exc)
            return snapshot.names, snapshot.uids, None
        except Exception:
            with self.calculation_lock:
                if (
                    snapshot.generation == self._generation
                    and not self.model.is_error()
                    and not self.model.is_acknowledged()
                ):
                    self.model.error()
            if snapshot.generation != self._generation:
                return snapshot.names, snapshot.uids, None
            raise
        with self.calculation_lock:
            if self.model.is_error() or self.model.is_acknowledged():
                return snapshot.names, snapshot.uids, None
        return snapshot.names, snapshot.uids, orbit

    def _cached_orbit_for(self, generation: int):
        """the orbit already calculated for ``generation``, else None"""
        with self.calculation_lock:
            if self._track_generation == generation and self._track is not None:
                return self._track
            return None

    def _optics_for_snapshot(self, snapshot: LatticeSnapshot, orbit):
        """optics of ``snapshot``, starting from the closed orbit ``orbit`` if known
        (a ring); in :attr:`optics_executor`'s process if there is one"""
        orbit0 = orbit[0] if (orbit is not None and snapshot.is_ring) else None
        if self.optics_executor is None:
            return self.acc.get_optics_parameters_for_snapshot(lattice=snapshot.lattice, orbit=orbit0)
        twiss_in = None if snapshot.is_ring else snapshot.twiss_in.as_at()
        future = self.optics_executor.submit(
            calculate_optics, snapshot.lattice, twiss_in=twiss_in, orbit=orbit0
        )
        return future.result()

    def _track_for_snapshot(self, snapshot: LatticeSnapshot):
        """Return the orbit for a snapshot, sharing the fast-orbit cache.

        In this process one orbit is calculated at a time; with an
        :attr:`orbit_executor` orbits of different snapshots may be calculated
        at the same time (one per worker process)."""
        serial = self.track_calculation_lock if self.orbit_executor is None else contextlib.nullcontext()
        with serial:
            with self.calculation_lock:
                if self.model.is_error() or self.model.is_acknowledged():
                    raise OpticsCalculationProhibitedError("reset required after calculation error")
                if (
                    self._track_generation == snapshot.generation
                    and self._track is not None
                ):
                    return self._track
                if (
                    self._optics_generation == snapshot.generation
                    and self.optics is not None
                ):
                    return self.optics[2]["closed_orbit"]
                guess = self._orbit_guess if snapshot.is_ring else None
            if self.orbit_executor is not None and snapshot.is_ring:
                orbit = self.orbit_executor.submit(calculate_orbit, snapshot.lattice, guess=guess).result()
            elif guess is None:
                orbit = self.acc.get_track_parameters(lattice=snapshot.lattice)
            else:
                orbit = self.acc.get_track_parameters(lattice=snapshot.lattice, guess=guess)
            with self.calculation_lock:
                if snapshot.is_ring and orbit is not None:
                    self._orbit_guess = np.array(orbit[0], dtype=float)
                if snapshot.generation == self._generation and orbit is not None:
                    self._track = orbit
                    self._track_generation = snapshot.generation
            return orbit

    def _element_ids_for_lattice(self, lattice, is_ring=None):
        def extract_element_id(elem):
            return elem.UUID if hasattr(elem, "UUID") else elem.FamName

        elem_names = [elem.FamName for elem in lattice]
        elem_uids = [extract_element_id(elem) for elem in lattice]
        is_ring = self.acc.is_ring if is_ring is None else is_ring
        if is_ring:
            return elem_names + [elem_names[0]], elem_uids + [elem_uids[0]]
        return elem_names + [f"{elem_names[-1]}:exit"], elem_uids + [f"{elem_uids[-1]}:exit"]

    def _create_element_names_and_uids(self):
        def extract_element_id(elem):
            if hasattr(elem, "UUID"):
                return elem.UUID
            return elem.FamName

        elem_names = [elem.FamName for elem in self.acc.acc]
        elem_uids = [extract_element_id(elem) for elem in self.acc.acc]
        # optics has one point more than elements: the end of the lattice.
        # In a ring it is the first element again, in a line its exit
        if self.acc.is_ring:
            self.elem_names = elem_names + [elem_names[0]]
            self.elem_uids = elem_uids + [elem_uids[0]]
        else:
            self.elem_names = elem_names + [f"{elem_names[-1]}:exit"]
            self.elem_uids = elem_uids + [f"{elem_uids[-1]}:exit"]

    def get_element_names(self) -> Sequence[str]:
        if self.elem_names is None:
            self._create_element_names_and_uids()
        return self.elem_names

    def get_element_uids(self) -> Sequence[str]:
        if self.elem_uids is None:
            self._create_element_names_and_uids()
        return self.elem_uids

    def get_survey(self) -> Sequence[SurveyDataForElement]:
        # a sign of one layer too much ?
        elm_names = self.get_element_names()
        elm_uids = self.get_element_uids()
        s_pos = self.acc.get_survey()
        r = [
            SurveyDataForElement(s=float(s), name=name, uid=uid)
            for name, uid, s  in zip(elm_names, elm_uids, s_pos)
        ]
        return r

    def compute_track_using_track_start(self) -> NPStatesForTurns:
        start = self.virtual_element["turn_by_turn_start"]
        return self.compute_track(
            start.get_p0(), start.get_n_turns(), start.get_data_needed_at(), start_at=start.get_start_at(),
            stop_at=start.get_stop_at(),
        )

    def compute_track(
        self, p0: Sequence[ParticleState], n_turns: int, data_needed_at: Sequence[str], start_at: Optional[str] = None,
        stop_at: Optional[str] = None, lattice=None, snapshot: Optional[LatticeSnapshot] = None,
    ) -> NPStatesForTurns:
        """Track ``p0`` for ``n_turns``, recorded at ``data_needed_at``

        ``start_at``: the element tracking starts at (None: the start of the
        lattice); turns are counted from there, the data come in the order
        the beam passes the elements.

        ``stop_at``: the element (id) the beam ends at, at its entrance; as
        ``start_at``, exactly one element of that id. Data recorded at the
        stop itself still show the beam (as a screen that stops it); after
        it, and in all later turns, the beam is lost (NaN). None: no stop.
        One element only: which of several would be reached first is up to
        the application.
        """
        # That should be really fast ... no need to go further if that
        # can not be achieved

        # No need to compute without output
        assert len(data_needed_at) > 0
        # one entry per element (the optics' extra end point left out)
        if snapshot is not None:
            lattice = snapshot.lattice
            elem_uids = list(snapshot.uids[: len(lattice)])
        else:
            lattice = self.acc.acc if lattice is None else lattice
        if snapshot is None and lattice is self.acc.acc:
            elem_uids = self.get_element_uids()[: len(lattice)]
        elif snapshot is None:
            elem_uids = [
                elem.UUID if hasattr(elem, "UUID") else elem.FamName
                for elem in lattice
            ]
        start_index = 0
        if start_at is not None:
            starts = [idx for idx, uid in enumerate(elem_uids) if uid == start_at]
            if len(starts) != 1:
                raise ValueError(f"start_at {start_at!r}: expected one element of that id, found {len(starts)}")
            (start_index,) = starts
        n_elem = len(elem_uids)
        stop_index = None
        if stop_at is not None:
            stops = [idx for idx, uid in enumerate(elem_uids) if uid == stop_at]
            if len(stops) != 1:
                raise ValueError(f"stop_at {stop_at!r}: expected one element of that id, found {len(stops)}")
            # counted from the start, as the indices below
            stop_index = (stops[0] - start_index) % n_elem
        indices = sorted((idx - start_index) % n_elem for idx, uid in enumerate(elem_uids) if uid in data_needed_at)
        assert len(indices) > 0
        sel_elem_uids = [elem_uids[(idx + start_index) % n_elem] for idx in indices]
        assert len(sel_elem_uids) > 0
        p0 = np.array([p.as_array() for p in p0]).transpose()
        if len(p0) == 0:
            raise AssertionError("No start vector given for tracking!")

        start = time.time()
        track_snapshot = getattr(self.acc, "track_snapshot", None)
        if track_snapshot is None:
            track_data, info, loss_map = self.acc.track(
                p0,
                n_turns=n_turns if stop_index is None else 1,
                data_needed_at_element_index=indices,
            )
        else:
            track_data, info, loss_map = track_snapshot(
                p0,
                n_turns=n_turns if stop_index is None else 1,
                data_needed_at_element_index=indices,
                start_index=start_index,
                lattice=lattice,
            )
        end = time.time()
        dt = end - start
        logger.warning(
            "Computing %d turns took %s", n_turns, dt
        )
        if stop_index is not None:
            track_data = truncate_track_data_at_stop(track_data, indices, stop_index, n_turns)

        return NPStatesForTurns(fill_turns_to_element(track_data, sel_elem_uids))

        # return track_data
        track_data_model = fill_state_per_element(track_data, data_needed_at)
        return StatesForTurns(turns=track_data_model)


def first_element_reached(
    element_uids: Sequence[str], candidates: Sequence[str], start_at: Optional[str] = None
) -> Optional[str]:
    """Of ``candidates`` (element ids), the one a beam reaches first when
    tracked from ``start_at`` (None: the start of ``element_uids``, the
    lattice's element ids in order); None if none is in the lattice.

    For applications with several possible stops: the backend tracks to one
    (``stop_at``)."""
    uids = list(element_uids)
    start_index = uids.index(start_at) if start_at is not None else 0
    n_elem = len(uids)
    reached = sorted(((idx - start_index) % n_elem, uid) for idx, uid in enumerate(uids) if uid in set(candidates))
    return reached[0][1] if reached else None


def truncate_track_data_at_stop(
    track_data: npt.NDArray[np.floating], indices: Sequence[int], stop_index: int, n_turns: int
) -> npt.NDArray[np.floating]:
    """The first turn's data [coordinate, particle, element, turn], as ``n_turns``
    with the beam lost (NaN) after the element at ``stop_index``; ``indices``:
    the recorded elements'"""
    n_coordinates, n_particles, n_elements, _ = track_data.shape
    r = np.full((n_coordinates, n_particles, n_elements, n_turns), np.nan)
    reached = np.asarray(indices) <= stop_index
    r[:, :, reached, 0] = track_data[:, :, reached, 0]
    return r


def fill_turns_to_element(track_data: npt.NDArray[np.floating], elem_uids: Sequence[str]) -> Sequence[NPStatePerElementPerTurn]:
    return [
        NPStatePerElementPerTurn(observed_at_element, uid=uid)
        for observed_at_element, uid in zip(track_data.transpose(2, 0, 1, 3), elem_uids)
    ]


def fill_state_per_element(track_data, elm_uids: Sequence[str]) -> Sequence[StatePerTurn]:
    # check the state, in a manner that documents the assumption
    n_state_elms, n_particles, per_n_elems, n_turns = track_data.shape

    # That is the assumption for now: for each element there is data
    assert len(elm_uids) == per_n_elems

    return [
        StatePerTurn(fill_state_per_element_per_track(track, elm_uids))
        for track in track_data.transpose(3, 0, 1, 2)
    ]


def fill_state_per_element_per_track(one_track_data, elm_uids: Sequence[str]) -> Sequence[StatePerElement]:
    return [
       StatePerElement(ParticleStateCollection([ParticleState.from_sequence(p) for p in p_for_particles]), uid)
        for p_for_particles, uid in zip(one_track_data.transpose(2, 1, 0), elm_uids)
    ]


def rectify_uid_for_last_element_if_needed(uids: Sequence[str], copy=True) -> Sequence[str]:
    """
    """
    if uids[0] == uids[-1]:
        if copy:
            uids = _copy(uids)
        uids[-1] = uids[-1] + "_same_pos_as_start"
    return uids


__all__ = [
    "LatticeSnapshot",
    "SimulatorBackend",
    "first_element_reached",
    "truncate_track_data_at_stop",
]

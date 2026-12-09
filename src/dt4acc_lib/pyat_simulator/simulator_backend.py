"""

Todo:
    Share of responsibility: need to review it together with the twin controller
    The twin controller has all requests available.
    On the other hand the accelerator simulator knows e.g.: typically if twiss
    is calculated, orbit is calculated anyway.
"""
import itertools
import time
from copy import copy as _copy
import logging
import math
import threading
from typing import Optional, Any, Dict, Sequence, Union, Tuple, List

import numpy as np
import numpy.typing as npt
from transitions import Machine

from dt4acc_lib.bl.beam_survival import beam_size, survival_offsets, survival_start_vectors
from dt4acc_lib.interfaces.backend.backend import SimulatorBackendRW
from dt4acc_lib.interfaces.simulator.accelerator_simulator import AcceleratorSimulatorInterface, OpticsCalculationError, \
    OpticsCalculationProhibitedError
from dt4acc_lib.interfaces.backend.calculation_states import CalculationStates
from dt4acc_lib.interfaces.simulator.result_element import ResultElement
from dt4acc_lib.interfaces.simulator.virtual_element import VirtualElementInterface
from dt4acc_lib.model.output.beam_survival import BeamSurvival, BeamSurvivalSettings
from dt4acc_lib.model.output.particle_losses import ParticleLosses
from dt4acc_lib.model.output.calculated_track import CalculatedTrack, CalculatedPosition
from dt4acc_lib.model.output.survey import SurveyDataForElement
from dt4acc_lib.model.output.tune import Tune, Chromaticity
from dt4acc_lib.model.output.twiss import Twiss, TwissAtPosition, TwissParameters

from ..model.output.track import ParticleState, StatePerTurn, StatePerElement, ParticleStateCollection, StatesForTurns, \
    StatePerElementPerTurn
from ..model.output.track_as_np_wrapper import NPStatePerElementPerTurn, NPStatesForTurns

logger = logging.getLogger()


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
        names, uuids, optics_parameters = self.backend.get_optics()
        if optics_parameters is None:
            return None
        _, ring_pars, elem_data = optics_parameters
        r =  CalculatedTrack(
            track=[
                CalculatedPosition(fam_name=name, uid=uid, x=state[0], y=state[2])
                for name, uid, state in zip(names, uuids, elem_data["closed_orbit"])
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
        r = Twiss(
            twiss=[
                TwissAtPosition(
                    fam_name=fam_name,
                    uid=elm_uid,
                    x=TwissParameters(
                        beta=ed["beta"][0],
                        alpha=ed["alpha"][0],
                        nu=ed["mu"][0]
                    ),
                    y=TwissParameters(
                        beta=ed["beta"][1],
                        alpha=ed["alpha"][1],
                        nu=ed["mu"][1]
                    )
                )
                for fam_name, elm_uid, ed in zip(fam_names, elem_uids, elem_data)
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
        try:
            # Todo: fix this translation
            import at
            ring = self.backend.acc.acc
            _, ring_pars, _ = ring.get_optics(at.All, get_chrom=True)
            chroma_hor, chroma_vert, _ = ring_pars["chromaticity"]
            assert not math.isnan(chroma_hor)
            assert not math.isnan(chroma_vert)
            return Chromaticity(x=float(chroma_hor), y=float(chroma_vert))
        except Exception:
            logger.info("Failed to retrieve chromaticity data from %s", self.backend)
        return Chromaticity(x=math.nan, y=math.nan)


class BeamSurvivalElement(ResultElement):
    """Is the beam stored: particles around the closed orbit tracked for
    some turns (:meth:`SimulatorBackend.compute_beam_survival`)"""

    def __init__(self, backend):
        self.backend = backend

    def get(self, prop_id: str) -> Union[BeamSurvival, None]:
        assert prop_id == "stored", f"Only prepared to handle stored but got {prop_id}"
        return self.backend.compute_beam_survival()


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
    are requested. Calculation, setting, and  reading back
    calculation results are protected by a lock, so no more sets
    are made while calculation is running nor calculation results
    are delivered ahead of time.

    Todo:
        * where to break async / sync or threaded approach?
        * calculation lock: defaults to a threading.lock
        * review that state transitions are all delegated to the
          state engine as appropriate
    """

    def __init__(
        self, *, acc: AcceleratorSimulatorInterface, name: str, logger=logger, calculation_lock=None,
        beam_survival_settings: Optional[BeamSurvivalSettings] = None,
    ):
        self.acc = acc
        self.logger = logger
        self.name = name
        self.beam_survival_settings = (
            BeamSurvivalSettings() if beam_survival_settings is None else beam_survival_settings
        )

        self.optics = None
        self.beam_survival = None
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
        self.model = SimulationStateModel()

        States = CalculationStates
        self.state = Machine(
            model=self.model,
            # fmt:off
            transitions=[
                dict( trigger = "calculate"   , source = States.pending      , dest = States.executing    , before=self._clear_stored_results ),
                dict( trigger = "finished"    , source = States.executing    , dest = States.finished                                         ),
                dict( trigger = "changed"     , source = States.finished     , dest = States.pending      , after=self._clear_stored_results  ),
                dict( trigger = "changed"     , source = States.pending      , dest = States.pending      , after=self._clear_stored_results  ),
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
            beam_survival=BeamSurvivalElement(backend=self),
        )
        # These elments provide info to be filled form outside
        # so that it is available in the calculation when needed
        self.virtual_element = dict(
            turn_by_turn_start=TurnByTurnStart(),
        )

    def get_state(self) -> CalculationStates:
        return CalculationStates(self.state.model.state)

    def _clear_stored_results(self):
        self.optics = None
        self.beam_survival = None

    def get_natural_view_name(self):
        return "design"

    async def reset(self):
        with self.calculation_lock:
            self._clear_stored_results()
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
                return virtual_element.set(prop_id, value)
            elem = self.acc.get(dev_id)
            r = await elem.update(property_id=prop_id, value=value)
        return r

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, acc={self.acc})"

    def get_optics(self):
        """
        Open questions: split it up in explicit functions; review when
        another backend is needed.
        """
        self._calculate_optics_if_required()
        elem_names = self.get_element_names()
        uids = self.get_element_uids()

        if self.model.is_error() or self.model.is_acknowledged():
            # No optics data expected in this mode
            # Todo: should one raise an exception if in error?
            return elem_names, uids, None
        assert self.optics is not None, "expected some optics stored, but only found None"
        return elem_names, uids, self.optics

    def _calculate_optics_if_required(self):
        with self.calculation_lock:
            if self.model.is_acknowledged():
                logger.warning(
                    "Calculation of optics required, but in acknowledge mode,"
                    " need to be reset before it will calculate again")
                return

            if self.model.is_pending():
                self._calculate_optics()
            assert (
                self.model.is_finished() or self.model.is_error()
            ), f"expected to be in finished or error state, but I am in {self.model.state}"

    def _calculate_optics(self):
        """
        This method is only  a helper method for _calculate_tune_if_required,
        It is not to be called when already running
        """
        logger.debug("Calculating optics")
        assert (
            self.model.is_pending()
        ), f"expected to be in pending state, but I am in {self.model.state}"
        self.model.calculate()
        try:
            optics = self.acc.get_optics_parameters()
            self.model.finished()
        except OpticsCalculationError as oe:
            # Unfortunately a not more precise error
            # for the time being I have to assume that
            # it means no closed orbit was found
            self.model.error()
            logger.error(f"{self.__class__.__name__}: optics calculation failed {oe}")
            return None

        except Exception as exc:
            self.model.error()
            raise exc
        self.optics = optics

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

    def compute_beam_survival(self) -> Union[BeamSurvival, None]:
        """Is the beam stored: the closed orbit and particles at +- n_sigma
        beam sizes in x and y around it, tracked from the start of the
        lattice for n_turns

        The work flow; the computations are in :mod:`dt4acc_lib.bl.beam_survival`,
        the tracking is :meth:`compute_track` (as for the turn by turn data):
        a particle is lost as pyAT decides it (see ``ParticleLosses``): where
        it leaves an aperture of the lattice (for a placeholder see
        :mod:`dt4acc_lib.pyat_simulator.apertures`); without apertures only
        where it leaves the dynamic aperture.

        Stored if a closed orbit exists and no particle is lost. None for a
        transfer line. Kept until the lattice changes; the tracking holds the
        calculation lock, so no set changes the lattice while it runs.
        """
        if not self.acc.is_ring:
            return None
        settings = self.beam_survival_settings
        _, __, optics_parameters = self.get_optics()
        if optics_parameters is None:
            return BeamSurvival(stored=False, closed_orbit=False, n_turns=settings.n_turns,
                                n_sigma=settings.n_sigma, sigma=(math.nan, math.nan))
        with self.calculation_lock:
            if self.optics is not optics_parameters:
                # the lattice changed meanwhile: start over on the new optics
                retry = True
            else:
                retry = False
                if self.beam_survival is None:
                    self.beam_survival = self._track_beam_survival(optics_parameters)
                r = self.beam_survival
        return self.compute_beam_survival() if retry else r

    def _track_beam_survival(self, optics_parameters) -> BeamSurvival:
        """:meth:`compute_beam_survival` for these optics, under the calculation lock"""
        settings = self.beam_survival_settings
        _, __, elem_data = optics_parameters
        start = elem_data[0]
        emittance_x, sigma_e = self.acc.emittance_and_energy_spread()
        emittance = (emittance_x, emittance_x * settings.vertical_emittance_ratio)
        sigma = beam_size(start["beta"], start["dispersion"], emittance, sigma_e)
        offsets = survival_offsets(sigma, settings.n_sigma)
        p0 = survival_start_vectors(start["closed_orbit"], offsets)
        # recorded at the first element only: the losses are what is needed
        track = self.compute_track(p0, settings.n_turns, self.get_element_uids()[:1], losses=True)
        losses = track.losses
        return BeamSurvival(
            stored=not any(losses.lost), closed_orbit=True, n_turns=settings.n_turns, n_sigma=settings.n_sigma,
            sigma=sigma, offsets=offsets, losses=losses,
        )

    def compute_track_using_track_start(self) -> NPStatesForTurns:
        start = self.virtual_element["turn_by_turn_start"]
        return self.compute_track(
            start.get_p0(), start.get_n_turns(), start.get_data_needed_at(), start_at=start.get_start_at(),
            stop_at=start.get_stop_at(),
        )

    def compute_track(
        self, p0: Sequence[ParticleState], n_turns: int, data_needed_at: Sequence[str], start_at: Optional[str] = None,
        stop_at: Optional[str] = None, losses: bool = False,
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

        ``losses``: also where and when the particles are lost
        (``NPStatesForTurns.losses``), e.g. for the beam survival or loss
        monitors; pyAT's losses only, not the stop at ``stop_at``.
        """
        # That should be really fast ... no need to go further if that
        # can not be achieved

        # No need to compute without output
        assert len(data_needed_at) > 0
        # one entry per element (the optics' extra end point left out)
        elem_uids = self.get_element_uids()[: len(self.acc.acc)]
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
        track_data, info, extra = self.acc.track(
            p0, n_turns=n_turns if stop_index is None else 1, data_needed_at_element_index=indices,
            start_index=start_index, losses=losses,
        )
        end = time.time()
        dt = end - start
        logger.warning(
            "Computing %d turns took %s", n_turns, dt
        )
        if stop_index is not None:
            track_data = truncate_track_data_at_stop(track_data, indices, stop_index, n_turns)

        return NPStatesForTurns(
            fill_turns_to_element(track_data, sel_elem_uids),
            losses=particle_losses(extra["loss_map"], elem_uids, start_index) if losses else None,
        )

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


def particle_losses(loss_map, elem_uids: Sequence[str], start_index: int = 0) -> ParticleLosses:
    """pyAT's loss map as ParticleLosses; its element index counts from
    ``start_index`` (the lattice rotated to start there)"""
    n_elem = len(elem_uids)
    lost = [bool(v) for v in loss_map["islost"]]
    return ParticleLosses(
        lost=lost,
        turn=[int(t) if l else None for l, t in zip(lost, loss_map["turn"])],
        element=[elem_uids[(int(e) + start_index) % n_elem] if l else None for l, e in zip(lost, loss_map["elem"])],
        coord=[tuple(float(v) for v in c) if l else None for l, c in zip(lost, loss_map["coord"])],
    )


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


__all__ = ["SimulatorBackend", "first_element_reached", "truncate_track_data_at_stop"]
"""

Todo:
    review if required, or if it should rather follow
    the backend interface

"""
from abc import ABCMeta, abstractmethod
from typing import Sequence

from .element import ElementInterface
from ...model.output.survey import SurveyDataForElement
from ...model.output.track import StatePerTurn


class OpticsCalculationError(Exception):
   """Failed to calculate optics parameters.
   """

class OpticsCalculationProhibitedError(Exception):
    """Calculation of optics failed already

    state engine need to be reset (and properly some actor values)
    before starting calculation again

    Todo:
        necessary to distinquish between the two errors?
    """

class AcceleratorSimulatorInterface(metaclass=ABCMeta):
    """

    Todo:
        Derive from a list interface
    """

    @property
    def is_ring(self) -> bool:
        """False for a transfer line: no periodic solution, no tune, no chromaticity"""
        return True

    @abstractmethod
    def get(self, element_id) -> ElementInterface:
        """
        Review if derived classes use async implementations
        """
        pass

    @abstractmethod
    def track(
        self,
        p0: Sequence[float],
        n_turns: int,
        data_needed_at_element_index: Sequence[int],
    ):
        """track along the ring

        Args:
            p0: start vector
            n_turns: number of turns


        Returns:
            state for each particle for each requested device for each turn

        The design follows currently at.tracking.lattice_track
        Needs to be revisited as soon as an other calculation engine is
        to be integrated

        Todo:
            do we need to be able to start tracking at any point?
            Work on tracking output
        """

    def track_snapshot(
        self,
        p0: Sequence[float],
        n_turns: int,
        data_needed_at_element_index: Sequence[int],
        lattice=None,
        start_index: int = 0,
    ):
        """Track on a snapshot when supported, preserving old implementations."""
        # Older simulators can keep operating on their live lattice. PyAT
        # overrides this to track the detached snapshot.
        return self.track(p0, n_turns, data_needed_at_element_index)

    @abstractmethod
    def get_survey(self) -> Sequence[SurveyDataForElement]:
        """Get survey data information
        """

    @abstractmethod
    def get_optics_parameters(self, lattice=None):
        """Return closed orbit, Twiss, and ring parameters for the live lattice."""

    def get_optics_parameters_for_snapshot(self, lattice=None, orbit=None):
        """Calculate optics for a snapshot when supported by the simulator.

        The default preserves compatibility with simulators implementing the
        original no-argument method. Snapshot-aware simulators should override.
        """
        return self.get_optics_parameters()

    def get_track_parameters(self, lattice=None, guess=None):
        """Return the closed orbit or line trajectory at all lattice refpoints.

        ``guess``: where the closed orbit was found last (at the ring's
        start), a start for the search; an implementation may ignore it.

        The default keeps older simulator implementations usable. Backends
        that need a detached snapshot should override this method.
        """
        optics = self.get_optics_parameters()
        if optics is None:
            return None
        return optics[2]["closed_orbit"]

    @abstractmethod
    def reinit(self):
        """Reinitialise simulator from lattice

        Todo:
            better reset?
            Or should one already give a key or an
            other lattice it should get the parameters from
        """

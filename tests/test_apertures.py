"""A closed orbit through an element's aperture: the beam is lost, and the
error names the element (dt4acc_lib.pyat_simulator.apertures)"""
import asyncio

import at
import numpy as np
import pytest

from dt4acc_lib.interfaces.backend.calculation_states import CalculationStates
from dt4acc_lib.pyat_simulator.accelerator_simulator import (
    PyATAcceleratorSimulator,
    calculate_optics,
    calculate_orbit,
)
from dt4acc_lib.interfaces.simulator.accelerator_simulator import OpticsCalculationError
from dt4acc_lib.pyat_simulator.apertures import (
    ClosedOrbitOutsideAperture,
    first_outside,
    raise_if_lost_at_aperture,
    without_apertures,
)
from dt4acc_lib.pyat_simulator.simulator_backend import SimulatorBackend

#: elliptical apertures of the drifts, half axes [m]
CHAMBER = [0.01, 0.005]


def ring(chamber=CHAMBER) -> at.Lattice:
    """8 FODO cells, a corrector HV0 at the start, the drifts with an
    elliptical aperture (none if ``chamber`` is None)"""
    cells = [at.Corrector("HV0", 0.0, [0.0, 0.0])]
    for i in range(8):
        cells += [
            at.Monitor(f"BPM{i}"), at.Drift("D", 0.4), at.Quadrupole(f"QF{i}", 0.3, 1.0), at.Drift("D", 0.4),
            at.Dipole(f"B{i}", 1.0, 2 * np.pi / 8), at.Drift("D", 0.4), at.Quadrupole(f"QD{i}", 0.3, -1.0),
            at.Drift("D", 0.4),
        ]
    lattice = at.Lattice(cells, name="test ring", energy=1e9, periodicity=1)
    lattice.disable_6d()
    if chamber is not None:
        for element in lattice:
            if isinstance(element, at.Drift):
                element.EApertures = np.array(chamber, dtype=float)
    return lattice


def kicked(kick: float, chamber=CHAMBER) -> at.Lattice:
    lattice = ring(chamber)
    lattice[0].KickAngle = np.array([kick, 0.0])
    return lattice


def peak_orbit(lattice) -> float:
    """the largest |x| of the closed orbit at the drifts [m]"""
    _, orbit = lattice.find_orbit(refpts=np.arange(len(lattice) + 1))
    drifts = [i for i, e in enumerate(lattice) if isinstance(e, at.Drift)]
    return float(np.max(np.abs(orbit[drifts, 0])))


def test_a_centred_orbit_is_inside():
    assert first_outside(ring(), np.zeros((len(ring()) + 1, 6))) is None
    calculate_orbit(ring())
    calculate_optics(ring())


def test_a_kick_into_the_wall_is_a_beam_loss():
    kick = 2e-3
    assert peak_orbit(kicked(kick, chamber=None)) > CHAMBER[0], "the test needs an orbit beyond the chamber"
    with pytest.raises(ClosedOrbitOutsideAperture, match="Beam lost: closed orbit outside the aperture") as info:
        calculate_orbit(kicked(kick))
    assert info.value.name == "D" and abs(info.value.x) > CHAMBER[0]
    # the optics, when they find the closed orbit themselves (a worker process)
    with pytest.raises(ClosedOrbitOutsideAperture):
        calculate_optics(kicked(kick))


def test_a_small_kick_stays_inside():
    kick = 1e-4
    assert 0.0 < peak_orbit(kicked(kick)) < CHAMBER[0]
    calculate_orbit(kicked(kick))


def test_without_apertures_there_is_no_loss():
    calculate_orbit(kicked(2e-3, chamber=None))


def test_rectangular_aperture_and_the_element_frame():
    lattice = ring(chamber=None)
    orbit = np.zeros((len(lattice) + 1, 6))
    orbit[1, 0] = 0.002
    lattice[1].RApertures = np.array([-0.003, 0.003, -0.002, 0.002])
    assert first_outside(lattice, orbit) is None
    # the element displaced by T1 (pyAT: T1 added at the entrance): the orbit is off by 1.5 mm more
    lattice[1].T1 = np.array([0.0015, 0, 0, 0, 0, 0])
    index, x, _, aperture = first_outside(lattice, orbit)
    assert index == 1 and x == pytest.approx(0.0035) and aperture.startswith("RApertures")


def test_the_ellipse_is_checked_as_pyat_tracks():
    """a particle on the closed orbit is lost by pyAT's tracking where the check says so"""
    lattice = ring(chamber=None)
    lattice[1].EApertures = np.array([0.003, 0.002])
    for x, y, lost in ((0.0029, 0.0, False), (0.0031, 0.0, True), (0.002, 0.0014, False), (0.002, 0.0016, True)):
        orbit = np.zeros((len(lattice) + 1, 6))
        orbit[1, [0, 2]] = x, y
        assert (first_outside(lattice, orbit) is not None) == lost
        particle = np.zeros((6, 1))
        particle[[0, 2], 0] = x, y
        *_, data = lattice.track(particle, nturns=1, refpts=None, losses=True, use_mp=False)
        # element 0, the corrector, does not kick: the particle reaches element 1 as it started
        assert bool(data["loss_map"].islost[0]) == lost


def test_not_finite_rows_are_skipped():
    assert first_outside(ring(), np.full((len(ring()) + 1, 6), np.nan)) is None


def test_the_copy_without_apertures_leaves_the_lattice_as_it_is():
    lattice = ring()
    bare = without_apertures(lattice)
    assert not any(hasattr(e, "EApertures") for e in bare)
    assert sum(hasattr(e, "EApertures") for e in lattice) == 4 * 8
    assert bare.energy == lattice.energy and len(bare) == len(lattice)


def test_another_cause_is_not_called_a_beam_loss_at_an_aperture():
    """an unstable ring, its closed orbit inside the chamber: the error stays the one of the instability"""
    lattice = ring()
    lattice[3].PolynomB[1] = 20.0
    with pytest.raises(OpticsCalculationError, match="Unstable ring"):
        calculate_orbit(lattice)
    raise_if_lost_at_aperture(lattice)  # returns


def test_the_backend_goes_to_its_error_state():
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=kicked(2e-3)), name="lost")
    assert asyncio.run(backend.read("track", "pos")) is None
    assert backend.get_state() == CalculationStates.error

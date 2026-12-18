"""An over-focused ring has no stable optics: the backend enters its error
state, as for any other failed optics calculation, and does not raise"""
import asyncio

import at
import numpy as np

from dt4acc_lib.interfaces.backend.calculation_states import CalculationStates
from dt4acc_lib.pyat_simulator.accelerator_simulator import PyATAcceleratorSimulator
from dt4acc_lib.pyat_simulator.simulator_backend import SimulatorBackend


def ring() -> at.Lattice:
    """8 FODO cells"""
    cells = [at.Marker("START")]
    for i in range(8):
        cells += [
            at.Monitor(f"BPM{i}"),
            at.Drift("D", 0.4),
            at.Quadrupole(f"QF{i}", 0.3, 0.9),
            at.Drift("D", 0.4),
            at.Dipole(f"B{i}", 1.0, 2 * np.pi / 8),
            at.Drift("D", 0.4),
            at.Quadrupole(f"QD{i}", 0.3, -1.0),
            at.Drift("D", 0.4),
        ]
    lattice = at.Lattice(cells, name="ring", energy=1.5e9, periodicity=1)
    lattice.disable_6d()
    return lattice


def test_unstable_ring_leaves_the_backend_in_error_state():
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=ring()), name="ring")
    assert asyncio.run(backend.read("tune", "transversal")) is not None

    # pyAT: AtError("Unstable ring"), not a ValueError
    asyncio.run(backend.set("QF0", "main_strength", 5.0))

    assert asyncio.run(backend.read("tune", "transversal")) is None
    assert backend.get_state() == CalculationStates.error

"""LatticeWorkers: a worker keeps its copy of the lattice, a calculation sends
only the elements that changed"""
import asyncio

import at
import numpy as np
import pytest

from dt4acc_lib.pyat_simulator.accelerator_simulator import PyATAcceleratorSimulator, calculate_orbit
from dt4acc_lib.pyat_simulator.lattice_workers import LatticeWorkers, _Worker
from dt4acc_lib.pyat_simulator.simulator_backend import SimulatorBackend


def ring() -> at.Lattice:
    cells = [at.Corrector("HV0", 0.0, [0.0, 0.0])]
    for i in range(8):
        cells += [
            at.Monitor(f"BPM{i}"), at.Drift("D", 0.4), at.Quadrupole(f"QF{i}", 0.3, 1.0), at.Drift("D", 0.4),
            at.Dipole(f"B{i}", 1.0, 2 * np.pi / 8), at.Drift("D", 0.4), at.Quadrupole(f"QD{i}", 0.3, -1.0),
            at.Drift("D", 0.4),
        ]
    lattice = at.Lattice(cells, name="test ring", energy=1e9, periodicity=1)
    lattice.disable_6d()
    return lattice


def sizes(lattice):
    """what the worker has: its number of elements and the kick of HV0"""
    return len(lattice), float(lattice[0].KickAngle[0]), lattice.energy


@pytest.fixture(scope="module")
def workers():
    pool = LatticeWorkers(2)
    yield pool
    pool.shutdown()


def test_the_orbit_of_a_worker_follows_the_settings(workers):
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=ring()), name="ring")
    for kick in (0.0, 1e-4, -2e-4, 3e-4):
        asyncio.run(backend.set("HV0", "x_kick", kick))
        lattice = backend.snapshot().lattice
        remote = workers.submit(calculate_orbit, lattice).result()
        np.testing.assert_allclose(remote, calculate_orbit(lattice), atol=1e-15)
        assert workers.submit(sizes, lattice).result() == (len(lattice), kick, lattice.energy)


def test_only_changed_elements_are_sent(monkeypatch):
    updates = []
    submit = _Worker.submit

    def recording(self, fn, lattice, args, kwargs, full=False):
        before = self.sent
        future = submit(self, fn, lattice, args, kwargs, full)
        updates.append(None if before is None else sum(e is not s for e, s in zip(lattice, before)))
        return future

    monkeypatch.setattr(_Worker, "submit", recording)
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=ring()), name="ring")
    with LatticeWorkers(1) as pool:
        for kick in (0.0, 1e-4, 2e-4):
            asyncio.run(backend.set("HV0", "x_kick", kick))
            assert pool.submit(sizes, backend.snapshot().lattice).result()[1] == kick
    assert updates == [None, 1, 1]


def test_a_worker_out_of_sync_gets_the_whole_lattice():
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=ring()), name="ring")
    with LatticeWorkers(1) as pool:
        pool.submit(sizes, backend.snapshot().lattice).result()
        # an update the worker never gets
        next(pool._workers[0].sequence)
        asyncio.run(backend.set("HV0", "x_kick", 5e-4))
        assert pool.submit(sizes, backend.snapshot().lattice).result()[1] == 5e-4


def test_other_calls_and_errors(workers):
    assert workers.submit(pow, 2, 5).result() == 32
    assert workers.run_in_each(pow, 3, 2) == [9, 9]
    # an error of the calculation reaches the caller
    with pytest.raises(TypeError):
        workers.submit(divmod, ring(), 0).result()


def _thread_settings():
    import os
    return os.environ.get("OPENBLAS_NUM_THREADS"), os.environ.get("OMP_NUM_THREADS")


def test_workers_run_one_blas_thread_and_leave_this_process_alone():
    import os
    before = os.environ.get("OPENBLAS_NUM_THREADS")
    with LatticeWorkers(1) as pool:
        assert pool.run_in_each(_thread_settings) == [("1", "1")]
    assert os.environ.get("OPENBLAS_NUM_THREADS") == before


def _nice(lattice=None):
    import os
    return os.nice(0)


def test_warm_up_and_niceness():
    import os
    lattice = ring()
    with LatticeWorkers(2, niceness=3) as pool:
        assert pool.submit_to_each(sizes, lattice) == [sizes(lattice)] * 2
        assert pool.run_in_each(_nice) == [os.nice(0) + 3] * 2

"""Transfer line mode: optics and trajectory propagated from the entering beam"""
import asyncio
import math
import threading
import time

import at
import numpy as np
import pytest
from dt4acc_lib.model.input.twiss_in import TwissIn
from dt4acc_lib.model.output.track import ParticleState
from dt4acc_lib.interfaces.simulator.accelerator_simulator import OpticsCalculationError
from dt4acc_lib.interfaces.backend.calculation_states import CalculationStates
from dt4acc_lib.pyat_simulator.accelerator_simulator import PyATAcceleratorSimulator, calculate_orbit
from dt4acc_lib.pyat_simulator.simulator_backend import SimulatorBackend

ENERGY = 1.7185e9
TWISS_IN = TwissIn(beta=(8.0, 3.0), alpha=(-0.5, 1.2), dispersion=(0.1, 0.01, 0.0, 0.0))


def line_lattice() -> at.Lattice:
    """A short open line: a bend, two quadrupoles, a steerer, three monitors"""
    return at.Lattice(
        [
            at.Monitor("BPM1"),
            at.Drift("D1", 1.0),
            at.Dipole("B1", 1.0, 0.1),
            at.Drift("D2", 0.5),
            at.Quadrupole("QF", 0.3, 1.2),
            at.Drift("D3", 0.5),
            at.Corrector("HV1", 0.1, [0.0, 0.0]),
            at.Monitor("BPM2"),
            at.Drift("D4", 0.5),
            at.Quadrupole("QD", 0.3, -1.1),
            at.Drift("D5", 2.0),
            at.Monitor("BPM3"),
        ],
        name="test line",
        energy=ENERGY,
    )


def fodo_ring() -> at.Lattice:
    cells = []
    for i in range(8):
        cells += [
            at.Monitor(f"BPM{i}"),
            at.Drift("D", 0.4),
            at.Quadrupole(f"QF{i}", 0.3, 1.0),
            at.Drift("D", 0.4),
            at.Dipole(f"B{i}", 1.0, 2 * np.pi / 8),
            at.Drift("D", 0.4),
            at.Quadrupole(f"QD{i}", 0.3, -1.0),
            at.Drift("D", 0.4),
        ]
    ring = at.Lattice(cells, name="test ring", energy=ENERGY, periodicity=1)
    ring.disable_6d()
    return ring


def line_backend(twiss_in: TwissIn = TWISS_IN) -> SimulatorBackend:
    acc = PyATAcceleratorSimulator(at_lattice=line_lattice(), twiss_in=twiss_in)
    return SimulatorBackend(acc=acc, name="line")


def monitor_positions(backend: SimulatorBackend) -> dict:
    track = asyncio.run(backend.read("track", "pos"))
    return {p.fam_name: (p.x, p.y) for p in track.track if p.fam_name.startswith("BPM")}


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(beta=(1.0,)),
        dict(beta=(1.0, 0.0)),
        dict(beta=(1.0, -2.0)),
        dict(beta=(1.0, 1.0), alpha=(0.0, math.nan)),
        dict(beta=(1.0, 1.0), closed_orbit=(0.0,) * 4),
    ],
)
def test_twiss_in_rejects_invalid(kwargs) -> None:
    with pytest.raises(ValueError):
        TwissIn(**kwargs)


def test_ring_is_default() -> None:
    acc = PyATAcceleratorSimulator(at_lattice=fodo_ring())
    assert acc.is_ring
    assert not PyATAcceleratorSimulator(at_lattice=line_lattice(), twiss_in=TWISS_IN).is_ring


def test_line_optics_match_pyat() -> None:
    """Line mode gives what pyAT gives for the same entering beam"""
    acc = PyATAcceleratorSimulator(at_lattice=line_lattice(), twiss_in=TWISS_IN)
    _, _, elem_data = acc.get_optics_parameters()
    _, _, expected = line_lattice().get_optics(at.All, twiss_in=TWISS_IN.as_at())
    np.testing.assert_allclose(elem_data.beta, expected.beta)
    np.testing.assert_allclose(elem_data.alpha, expected.alpha)
    np.testing.assert_allclose(elem_data.dispersion, expected.dispersion)
    # starts where the entering beam says
    np.testing.assert_allclose(elem_data.beta[0], TWISS_IN.beta)
    np.testing.assert_allclose(elem_data.alpha[0], TWISS_IN.alpha)


def test_line_twiss_starts_at_twiss_in() -> None:
    twiss = asyncio.run(line_backend().read("twiss", "parameters"))
    first = twiss.twiss[0]
    assert first.fam_name == "BPM1"
    assert first.x.beta == pytest.approx(TWISS_IN.beta[0])
    assert first.y.beta == pytest.approx(TWISS_IN.beta[1])


def test_line_trajectory_is_tracked_centroid() -> None:
    """Monitors read the trajectory of the entering centroid, checked by tracking it"""
    x0 = (1e-3, -2e-4, -5e-4, 1e-4, 0.0, 0.0)
    backend = line_backend(TwissIn(beta=(8.0, 3.0), closed_orbit=x0))
    readings = monitor_positions(backend)

    lattice = line_lattice()
    refpts = lattice.get_uint32_index(at.Monitor)
    rout, *_ = lattice.track(np.array(x0, dtype=float).reshape(6, 1), refpts=refpts, nturns=1)
    for k, idx in enumerate(refpts):
        name = lattice[idx].FamName
        assert readings[name][0] == pytest.approx(rout[0, 0, k, 0], abs=1e-12)
        assert readings[name][1] == pytest.approx(rout[2, 0, k, 0], abs=1e-12)
    assert readings["BPM1"] == pytest.approx((x0[0], x0[2]))


def test_line_end_point_is_exit_not_first_element() -> None:
    """The extra point at the end of a line is its exit, not the first element again"""
    track = asyncio.run(line_backend().read("track", "pos"))
    names = [p.fam_name for p in track.track]
    uids = [p.uid for p in track.track]
    assert names[0] == "BPM1"
    assert names[-1] == "BPM3:exit"
    assert uids.count("BPM1") == 1
    assert len(set(uids)) == len(uids)


def test_line_steerer_moves_downstream_only() -> None:
    backend = line_backend()
    before = monitor_positions(backend)
    assert all(v == pytest.approx((0.0, 0.0), abs=1e-15) for v in before.values())

    asyncio.run(backend.set("HV1", "x_kick", 1e-4))
    after = monitor_positions(backend)
    # BPM2 sits right after the steerer: a thin kick there moves the angle, the
    # 0.1 m long corrector a bit of the position too
    assert after["BPM1"] == pytest.approx((0.0, 0.0), abs=1e-15)
    assert abs(after["BPM3"][0]) > 1e-5
    assert after["BPM3"][1] == pytest.approx(0.0, abs=1e-15)


def test_line_has_no_tune_and_no_chromaticity() -> None:
    backend = line_backend()
    tune = asyncio.run(backend.read("tune", "transversal"))
    chroma = asyncio.run(backend.read("chromaticity", "transversal"))
    assert math.isnan(tune.x) and math.isnan(tune.y)
    assert math.isnan(chroma.x) and math.isnan(chroma.y)


def test_ring_still_periodic() -> None:
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")
    # fodo_ring is a 4D ring (no RF); the fast path must not force a 6D orbit.
    track = asyncio.run(backend.read("track", "pos"))
    assert len(track.track) == len(fodo_ring()) + 1
    assert all(math.isfinite(point.x) and math.isfinite(point.y) for point in track.track)
    tune = asyncio.run(backend.read("tune", "transversal"))
    _, ring_data, _ = fodo_ring().get_optics(at.All)
    assert tune.x == pytest.approx(ring_data.tune[0])
    assert tune.y == pytest.approx(ring_data.tune[1])
    assert 0 < tune.x < 1 and 0 < tune.y < 1


def test_unstable_ring_fails_fast_orbit_and_remains_stopped_after_ack() -> None:
    ring = fodo_ring()
    ring[2].PolynomB[1] = 20.0
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=ring), name="unstable")

    with pytest.raises(OpticsCalculationError, match="Unstable ring"):
        backend.acc.get_track_parameters(lattice=backend.acc.acc)
    assert asyncio.run(backend.read("track", "pos")) is None
    assert backend.get_state() == CalculationStates.error

    asyncio.run(backend.acknowledge())
    assert asyncio.run(backend.read("track", "pos")) is None
    assert backend.get_state() == CalculationStates.acknowledged


def test_weakly_coupled_6d_ring_is_stable(monkeypatch) -> None:
    """A 6D one-turn matrix with moduli 1 +- 5e-6 (horizontal and longitudinal
    weakly coupled, as SOLEIL II after a corrector kick): pyAT's optics accept
    it, so does the orbit"""
    import at

    from dt4acc_lib.pyat_simulator.accelerator_simulator import calculate_orbit

    ring = fodo_ring()
    r = 1 + 5e-6
    matrix = np.diag([r, r, 1.0, 1.0, 1 / r, 1 / r])
    monkeypatch.setattr(at.Lattice, "find_m44", lambda self, orbit=None: (matrix[:4, :4], None))
    monkeypatch.setattr(at.Lattice, "find_m66", lambda self, orbit=None: (matrix, None))
    orbit = calculate_orbit(ring)
    assert np.all(np.isfinite(orbit))


def test_unstable_ring_optics_wraps_pyat_at_error() -> None:
    ring = fodo_ring()
    ring[2].PolynomB[1] = 20.0
    acc = PyATAcceleratorSimulator(at_lattice=ring)
    with pytest.raises(OpticsCalculationError):
        acc.get_optics_parameters(lattice=acc.acc)


def test_starting_optics_keeps_a_cached_fast_orbit() -> None:
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")
    orbit = backend.get_track()[2]
    assert backend.get_optics()[2] is not None
    assert backend._track is orbit


class DeepCopySnapshotSimulator(PyATAcceleratorSimulator):
    """A simulator without copy on write: the backend deep copies its lattice"""

    snapshot_lattice = None
    detach = None


def test_snapshot_keeps_settings_made_after_it() -> None:
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")
    snapshot = backend.snapshot()
    live_before = list(backend.acc.acc)
    quadrupole = backend.acc.acc[2]
    assert quadrupole.FamName == "QF0"

    asyncio.run(backend.set("QF0", "main_strength", 1.3))

    # copy on write: the setting changed a copy of the element in the live lattice
    assert snapshot.lattice[2] is quadrupole
    assert quadrupole.PolynomB[1] == pytest.approx(1.0)
    assert backend.acc.acc[2] is not quadrupole
    assert backend.acc.acc[2].PolynomB[1] == pytest.approx(1.3)
    # the elements not set are still shared
    assert all(backend.acc.acc[i] is live_before[i] for i in range(len(live_before)) if i != 2)
    assert snapshot.generation < backend.snapshot().generation


def test_snapshot_of_a_copy_on_write_simulator_is_not_deep_copied(monkeypatch) -> None:
    import dt4acc_lib.pyat_simulator.simulator_backend as simulator_backend

    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")

    def unexpected_copy(_):
        pytest.fail("the snapshot deep copied the lattice")

    monkeypatch.setattr(simulator_backend, "deepcopy", unexpected_copy)
    snapshot = backend.snapshot()
    assert snapshot.lattice is not backend.acc.acc
    assert len(snapshot.lattice) == len(backend.acc.acc)


def test_pyat_runs_under_the_process_lock(monkeypatch) -> None:
    """pyAT keeps the lattice it tracked last process wide: one calculation at a time"""
    from dt4acc_lib.pyat_simulator.pyat_lock import PYAT_LOCK

    owned = []
    lattice_pass = at.Lattice.find_orbit

    def recording(self, *args, **kwargs):
        owned.append(PYAT_LOCK._is_owned())
        return lattice_pass(self, *args, **kwargs)

    monkeypatch.setattr(at.Lattice, "find_orbit", recording)
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")
    assert backend.get_track()[2] is not None
    assert asyncio.run(backend.read("chromaticity", "transversal")) is not None
    assert backend.get_optics()[2] is not None
    assert owned and all(owned)


def test_orbit_search_starts_from_the_last_orbit(monkeypatch) -> None:
    """the next closed orbit search starts where the last one ended; the
    orbit is the same as from the default start, also from a wrong guess"""
    guesses = []
    find_orbit = at.Lattice.find_orbit

    def recording(self, *args, **kwargs):
        guesses.append(kwargs.get("guess"))
        return find_orbit(self, *args, **kwargs)

    monkeypatch.setattr(at.Lattice, "find_orbit", recording)
    ring = fodo_ring()
    ring.insert(1, at.Corrector("HV0", 0.0, [0.0, 0.0]))
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=ring), name="ring")
    first = backend.get_track()[2]
    assert guesses == [None]
    asyncio.run(backend.set("HV0", "x_kick", 1e-4))
    second = backend.get_track()[2]
    np.testing.assert_allclose(guesses[-1], first[0])
    expected = calculate_orbit(backend.acc.acc)
    np.testing.assert_allclose(second, expected, atol=1e-12)
    assert not np.allclose(second, first)
    # a transverse guess far off: the same orbit (in 4D the guess's delta is the momentum)
    np.testing.assert_allclose(calculate_orbit(backend.acc.acc, guess=np.array([1e-3, 0, 1e-3, 0, 0, 0])), expected, atol=1e-12)
    # a reset forgets the last orbit
    asyncio.run(backend.reset())
    backend.get_track()
    assert guesses[-1] is None


def test_concurrent_reads_and_settings_stay_consistent() -> None:
    """orbit, optics, chromaticity and tracking from several threads while
    settings change: no error, and the final results are those of the final
    lattice"""
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")
    stop = threading.Event()
    errors = []

    def repeat(fn):
        def run():
            try:
                while not stop.is_set():
                    fn()
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(repr(exc))
        return threading.Thread(target=run)

    async def read_all():
        await asyncio.gather(
            backend.read("track", "pos"), backend.read("twiss", "parameters"),
            backend.read("tune", "transversal"), backend.read("chromaticity", "transversal"),
        )

    readers = [
        repeat(backend.get_track),
        repeat(backend.get_optics),
        repeat(lambda: asyncio.run(read_all())),
        repeat(lambda: backend.compute_track(
            [ParticleState.from_sequence([1e-4, 0, 0, 0, 0, 0])], 4, ["BPM1", "BPM5"],
            snapshot=backend.snapshot(),
        )),
    ]
    for reader in readers:
        reader.start()
    try:
        for i in range(40):
            asyncio.run(backend.set("QF1", "main_strength", 1.0 + 0.002 * (i % 5)))
            time.sleep(0.01)
    finally:
        stop.set()
        for reader in readers:
            reader.join(timeout=30)
    assert not errors, errors[:3]
    expected = PyATAcceleratorSimulator(at_lattice=backend.acc.acc.deepcopy()).get_track_parameters()
    np.testing.assert_allclose(backend.get_track()[2], expected, atol=1e-15)


def test_optics_in_another_process_match() -> None:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    in_process = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        backend = SimulatorBackend(
            acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring", optics_executor=pool,
        )
        _, __, optics = backend.get_optics()
        assert backend.model.is_finished()
        unstable = fodo_ring()
        unstable[2].PolynomB[1] = 20.0
        failing = SimulatorBackend(
            acc=PyATAcceleratorSimulator(at_lattice=unstable), name="unstable", optics_executor=pool,
        )
        assert failing.get_optics()[2] is None
        assert failing.get_state() == CalculationStates.error
    expected = in_process.get_optics()[2]
    np.testing.assert_allclose(optics[2]["beta"], expected[2]["beta"], rtol=1e-12)
    np.testing.assert_allclose(optics[1]["tune"], expected[1]["tune"], rtol=1e-12)


def test_orbit_in_another_process_matches() -> None:
    """the closed orbit from a worker process is the one of this process, also
    after a setting; an unstable ring ends in the error state"""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    def ring():
        lattice = fodo_ring()
        lattice.insert(1, at.Corrector("HV0", 0.0, [0.0, 0.0]))
        return lattice

    in_process = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=ring()), name="ring")
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=ring()), name="ring", orbit_executor=pool)
        for kick in (0.0, 1e-4):
            for b in (backend, in_process):
                asyncio.run(b.set("HV0", "x_kick", kick))
            np.testing.assert_allclose(backend.get_track()[2], in_process.get_track()[2], atol=1e-15)
        unstable = fodo_ring()
        unstable[2].PolynomB[1] = 20.0
        failing = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=unstable), name="unstable",
                                   orbit_executor=pool)
        assert failing.get_track()[2] is None
        assert failing.get_state() == CalculationStates.error


def test_lattice_copy_does_not_hold_the_set_lock(monkeypatch) -> None:
    import dt4acc_lib.pyat_simulator.simulator_backend as simulator_backend

    backend = SimulatorBackend(acc=DeepCopySnapshotSimulator(at_lattice=fodo_ring()), name="ring")
    real_deepcopy = simulator_backend.deepcopy
    copying, release = threading.Event(), threading.Event()

    def blocked_copy(value):
        copying.set()
        assert release.wait(timeout=5), "test did not release lattice copy"
        return real_deepcopy(value)

    monkeypatch.setattr(simulator_backend, "deepcopy", blocked_copy)
    worker = threading.Thread(target=backend._snapshot_lattice)
    worker.start()
    try:
        assert copying.wait(timeout=5), "lattice copy did not start"
        assert backend.calculation_lock.acquire(timeout=0.5), "copy holds set lock"
        backend.calculation_lock.release()
    finally:
        release.set()
        worker.join(timeout=10)
    assert not worker.is_alive()


def test_lattice_copy_retries_if_settings_change_during_copy(monkeypatch) -> None:
    import dt4acc_lib.pyat_simulator.simulator_backend as simulator_backend

    backend = SimulatorBackend(acc=DeepCopySnapshotSimulator(at_lattice=fodo_ring()), name="ring")
    real_deepcopy = simulator_backend.deepcopy
    copying, release = threading.Event(), threading.Event()
    calls = 0

    def blocked_first_copy(value):
        nonlocal calls
        calls += 1
        if calls == 1:
            copying.set()
            assert release.wait(timeout=5), "test did not release first lattice copy"
        return real_deepcopy(value)

    monkeypatch.setattr(simulator_backend, "deepcopy", blocked_first_copy)
    result = []
    worker = threading.Thread(target=lambda: result.append(backend._snapshot_lattice()))
    worker.start()
    try:
        assert copying.wait(timeout=5), "lattice copy did not start"
        with backend.calculation_lock:
            backend.acc.acc[2].PolynomB[1] = 3.0
            backend._generation += 1
        release.set()
        worker.join(timeout=10)
    finally:
        release.set()
        worker.join(timeout=10)
    assert not worker.is_alive()
    assert calls == 2
    generation, snapshot = result[0]
    assert generation == backend._generation
    assert snapshot[2].PolynomB[1] == pytest.approx(3.0)


def test_chromaticity_uses_a_lattice_snapshot(monkeypatch) -> None:
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")
    original_lattice = backend.acc.acc
    snapshot = backend.snapshot()
    optics_calls = []
    get_optics = snapshot.lattice.get_optics

    def record_optics(*args, **kwargs):
        optics_calls.append(True)
        return get_optics(*args, **kwargs)

    snapshot.lattice.get_optics = record_optics
    monkeypatch.setattr(backend, "snapshot", lambda: snapshot)
    asyncio.run(backend.read("chromaticity", "transversal"))
    assert optics_calls
    assert backend.acc.acc is original_lattice


def test_cached_orbit_does_not_copy_the_lattice(monkeypatch) -> None:
    import dt4acc_lib.pyat_simulator.simulator_backend as simulator_backend

    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")
    first = backend.get_track()

    def unexpected_copy(_):
        pytest.fail("cached orbit lookup copied the lattice")

    monkeypatch.setattr(simulator_backend, "deepcopy", unexpected_copy)
    cached = backend.get_track()
    assert cached[2] is first[2]


def test_optics_reuses_the_fast_orbit_snapshot(monkeypatch) -> None:
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")
    first = backend.get_track()
    calls = []
    original = backend.acc.get_optics_parameters_for_snapshot

    def record_optics(*, lattice=None, orbit=None):
        calls.append(orbit)
        return original(lattice=lattice, orbit=orbit)

    monkeypatch.setattr(backend.acc, "get_optics_parameters_for_snapshot", record_optics)
    optics = backend.get_optics()[2]
    assert optics is not None
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], first[2][0])
    np.testing.assert_array_equal(backend.get_track()[2], optics[2]["closed_orbit"])


def test_completed_orbit_snapshot_is_returned_if_a_setting_changes() -> None:
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")
    started, release = threading.Event(), threading.Event()
    calls = 0

    def delayed_orbit(lattice=None, guess=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            assert release.wait(timeout=5), "test did not release orbit calculation"
        return np.full((6, len(lattice) + 1), calls, dtype=float)

    backend.acc.get_track_parameters = delayed_orbit
    result = []
    worker = threading.Thread(target=lambda: result.append(backend.get_track()))
    worker.start()
    try:
        assert started.wait(timeout=5), "orbit calculation did not start"
        with backend.calculation_lock:
            backend._generation += 1
            backend._clear_stored_results()
    finally:
        release.set()
        worker.join(timeout=30)

    assert not worker.is_alive()
    assert calls == 1, "a newer setting restarted the in-flight orbit calculation"
    assert np.all(result[0][2] == 1.0), "the completed snapshot was not returned"
    latest = backend.get_track()
    assert calls == 2
    assert np.all(latest[2] == 2.0), "the next read did not calculate the latest setting"


def test_optics_snapshot_finishes_when_settings_change() -> None:
    backend = SimulatorBackend(acc=PyATAcceleratorSimulator(at_lattice=fodo_ring()), name="ring")
    started, release = threading.Event(), threading.Event()
    calculate = backend.acc.get_optics_parameters
    calls = 0

    def delayed_calculation(lattice=None, orbit=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            assert release.wait(timeout=5), "test did not release optics calculation"
        return calculate(lattice=lattice)

    backend.acc.get_optics_parameters = delayed_calculation
    result = []
    worker = threading.Thread(target=lambda: result.append(backend.get_optics()[2]))
    worker.start()
    try:
        assert started.wait(timeout=5), "optics calculation did not start"
        with backend.calculation_lock:
            backend._generation += 1
            backend.model.changed()
    finally:
        release.set()
        worker.join(timeout=30)

    assert not worker.is_alive()
    assert len(result) == 1 and result[0] is not None
    assert calls == 1, "a newer setting restarted the in-flight optics calculation"
    assert backend.model.is_pending(), "the newer setting must remain pending"

    backend.get_optics()
    assert calls == 2
    assert backend.model.is_finished()

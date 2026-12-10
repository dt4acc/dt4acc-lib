"""Worker processes that keep a copy of the lattice: a calculation sends only
the elements that changed since that worker's last one

pyAT holds Python's interpreter lock while it tracks, so a twin calculates
in other processes (see :class:`~.simulator_backend.SimulatorBackend`'s
``orbit_executor`` and ``optics_executor``). Pickling the whole lattice for
each calculation (about 0.1 MB, a few ms each way for 1000 elements) costs the
twin's process more than the setting itself. :class:`LatticeWorkers` sends
it once per worker; then, for each calculation, the elements that are other
objects than the ones that worker has (copy on write:
:meth:`~.accelerator_simulator.PyATAcceleratorSimulator.detach` replaces an
element before a setting changes it, never changes one in place) and the
lattice's own attributes (energy, ...).

A worker that missed an update (its sequence number does not follow) gets
the whole lattice again.

Each worker runs one thread for numpy's BLAS and OpenMP (``threads=1``): for
the small matrices of the optics more threads are slower (BESSY II: Twiss
146 ms with 8 threads, 78 ms with one) and take the cores the other workers
calculate on.
"""
import contextlib
import itertools
import multiprocessing
import os
import threading
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from typing import Callable, List, Optional

import at

# --- in the worker process
_lattice: Optional[at.Lattice] = None
_sequence: Optional[int] = None


class OutOfSync(RuntimeError):
    """the worker's lattice is not the one the update was made for"""


def _call(sequence: int, kind: str, data, attributes, fn: Callable, args, kwargs):
    """apply the update ``sequence`` to this worker's lattice, then ``fn(lattice, *args, **kwargs)``"""
    global _lattice, _sequence
    if kind == "full":
        _lattice = data
    else:
        if _lattice is None or _sequence != sequence - 1:
            got, _sequence = _sequence, None
            raise OutOfSync(f"worker at update {got}, got {sequence}")
        for index, element in data.items():
            _lattice[index] = element
        _lattice.__dict__.update(attributes)
    _sequence = sequence
    return fn(_lattice, *args, **kwargs)


# --- in the twin's process
#: environment variables that set the threads of numpy's BLAS and of OpenMP
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
_environment_lock = threading.Lock()


@contextlib.contextmanager
def _threads_of_new_processes(threads: Optional[int]):
    """processes started meanwhile run ``threads`` BLAS / OpenMP threads (they
    are read when numpy loads: in the new process, from its environment)"""
    if threads is None:
        yield
        return
    with _environment_lock:
        saved = {name: os.environ.get(name) for name in THREAD_VARIABLES}
        os.environ.update({name: str(threads) for name in THREAD_VARIABLES})
        try:
            yield
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _started() -> int:
    return os.getpid()


class _Worker:
    """one process and what it has of the lattice"""

    def __init__(self, mp_context, initializer, initargs):
        self.pool = ProcessPoolExecutor(max_workers=1, mp_context=mp_context,
                                        initializer=initializer, initargs=initargs)
        self.lock = threading.Lock()
        self.sent: Optional[List] = None
        self.sequence = itertools.count()
        self.pending = 0

    def submit(self, fn, lattice: at.Lattice, args, kwargs, full: bool = False) -> Future:
        with self.lock:
            elements = list(lattice)
            sequence = next(self.sequence)
            if full or self.sent is None or len(elements) != len(self.sent):
                update = ("full", lattice, None)
            else:
                changed = {i: e for i, (e, s) in enumerate(zip(elements, self.sent)) if e is not s}
                if 2 * len(changed) > len(elements):
                    update = ("full", lattice, None)
                else:
                    update = ("changed", changed, dict(lattice.__dict__))
            self.sent = elements
            # submitted under the lock: the worker gets the updates in order
            return self.pool.submit(_call, sequence, *update, fn, args, kwargs)


class LatticeWorkers(Executor):
    """``n_workers`` processes (``spawn``), started now; ``submit(fn, lattice,
    ...)`` with a pyAT lattice first runs ``fn`` on that worker's copy of it,
    updated by the elements that changed. Other calls run as in a process
    pool. ``threads``: BLAS / OpenMP threads of each worker (None: as the
    environment says); ``niceness``: added to the workers' (e.g. slow
    calculations that should give way to a fast one). The caller shuts it
    down."""

    def __init__(self, n_workers: int = 1, mp_context=None, initializer=None, initargs=(),
                 threads: Optional[int] = 1, niceness: int = 0):
        if n_workers < 1:
            raise ValueError("n_workers must be at least 1")
        mp_context = mp_context or multiprocessing.get_context("spawn")
        self._workers = [_Worker(mp_context, initializer, initargs) for _ in range(n_workers)]
        self._lock = threading.Lock()
        # a process pool starts its process at the first call
        with _threads_of_new_processes(threads):
            self.run_in_each(_started)
        if niceness:
            self.run_in_each(os.nice, niceness)

    def submit(self, fn, /, *args, **kwargs) -> Future:
        with self._lock:
            worker = min(self._workers, key=lambda w: w.pending)
            worker.pending += 1
        if args and isinstance(args[0], at.Lattice):
            result = Future()
            self._run(worker, fn, args[0], args[1:], kwargs, result, full=False)
        else:
            result = worker.pool.submit(fn, *args, **kwargs)
        result.add_done_callback(lambda _: self._done(worker))
        return result

    def _done(self, worker: _Worker) -> None:
        with self._lock:
            worker.pending -= 1

    def _run(self, worker, fn, lattice, args, kwargs, result: Future, full: bool) -> None:
        inner = worker.submit(fn, lattice, args, kwargs, full=full)

        def finished(future: Future) -> None:
            if future.cancelled():
                result.cancel()
                return
            exc = future.exception()
            if isinstance(exc, OutOfSync) and not full:
                self._run(worker, fn, lattice, args, kwargs, result, full=True)
            elif exc is not None:
                result.set_exception(exc)
            else:
                result.set_result(future.result())

        inner.add_done_callback(finished)

    def submit_to_each(self, fn, lattice: at.Lattice, *args, **kwargs) -> list:
        """``fn(lattice, *args, **kwargs)`` once in each worker, e.g. a first
        calculation at start up: pyAT's first one in a process is slower
        (integrators loaded), and the worker gets its copy of the lattice now;
        waits for them"""
        futures = []
        for worker in self._workers:
            future = Future()
            self._run(worker, fn, lattice, args, kwargs, future, full=False)
            futures.append(future)
        return [f.result() for f in futures]

    def run_in_each(self, fn, *args, **kwargs) -> list:
        """``fn(*args, **kwargs)`` once in each worker (e.g. to import modules
        before the first calculation); waits for them"""
        futures = [w.pool.submit(fn, *args, **kwargs) for w in self._workers]
        return [f.result() for f in futures]

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        for worker in self._workers:
            worker.pool.shutdown(wait=wait, cancel_futures=cancel_futures)


__all__ = ["LatticeWorkers", "OutOfSync"]

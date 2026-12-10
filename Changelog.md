# Changelog

## for version 0
### for version 0.4

* version 0.4.3 simulation engine: 
  fix that reinit method awaits method reset,
  so reset is only working properly since this version

## for version 2
### for version 2.0

* 2.0.0a2 [TASK] #127 fast closed orbit, separate from the optics:
  `SimulatorBackend.get_track` calculates the closed orbit without Twiss
  (`calculate_orbit`), starting from the last orbit, and fails like the
  optics for an unstable ring;
  orbit and optics are cached separately, the optics start from a known orbit.
  Calculations run on `SimulatorBackend.snapshot()`: a setting copies the
  element it changes (copy on write), so a snapshot is a shallow copy taken
  in constant time. One pyAT calculation at a time per process
  (`pyat_lock.PYAT_LOCK`): pyAT keeps the lattice it tracked last process
  wide, two threads tracking different lattices crashed the process.
  `SimulatorBackend(optics_executor=..., orbit_executor=...)` calculate the
  optics and the orbit in other processes: pyAT holds Python's interpreter
  lock while it tracks. `lattice_workers.LatticeWorkers` are such processes:
  each keeps its copy of the lattice and gets only the elements that changed,
  and runs one BLAS / OpenMP thread (faster for these small matrices).

* 2.0.0a1 [FIX] packaging: the source distribution contains the package
  (`src`); the wheels on PyPI built from it (0.9.0, 2.0.0a0) contained no code

* [FIX] translation object EnergyIndependendtCurveUnitConversion
  forward interpolation (lattice -> device): constructs forward interpolation from dep / indep points 
  now it is the reverse of bwd / inverse


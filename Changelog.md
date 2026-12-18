# Changelog

## for version 0
### for version 0.4

* version 0.4.3 simulation engine: 
  fix that reinit method awaits method reset,
  so reset is only working properly since this version

## for version 2
### for version 2.0

* 2.0.0a1 [FIX] packaging: the source distribution contains the package
  (`src`); the wheels on PyPI built from it (0.9.0, 2.0.0a0) contained no code

* [FIX] translation object EnergyIndependendtCurveUnitConversion
  forward interpolation (lattice -> device): constructs forward interpolation from dep / indep points 
  now it is the reverse of bwd / inverse

* [FIX] simulator backend: an unstable ring (pyAT `AtError`) puts the
  backend in its error state, as a failed optics calculation does,
  instead of raising the `AtError` to the reader


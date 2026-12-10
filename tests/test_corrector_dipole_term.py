"""B1 / A1 of an at.Corrector: the equivalent dipole term of its KickAngle

A steerer is addressed by its dipole term (B1 = PolynomB[0], A1 =
PolynomA[0]) whether its lattice element is a multipole or a Corrector
(SOLEIL II: EM-COR/CDR*, EI-COR/C* are at.Corrector).
"""
import asyncio

import at
import numpy as np
import pytest

from dt4acc_lib.pyat_simulator.proxies.proxy_factory import (
    ElementProxyFactory,
    create_at_properties_lut_per_element_cls,
)


@pytest.fixture
def factory():
    return ElementProxyFactory(get_reference_energy=lambda: 2.75e9)


def _update(proxy, prop, value):
    handler = proxy.get_property_proxy(prop)
    asyncio.run(handler.update(proxy.obj, value))


def _px_py_after(element):
    """px, py of a particle on axis after the element, as AT tracks it"""
    ring = at.Lattice([element], energy=2.75e9)
    r_in = np.zeros((6, 1))
    r_out = ring.track(r_in, nturns=1)[0]
    return float(r_out[1, 0, 0, 0]), float(r_out[3, 0, 0, 0])


def test_corrector_knows_the_dipole_terms():
    lut = create_at_properties_lut_per_element_cls()
    assert {"x_kick", "y_kick", "B1", "A1"} <= set(lut["Corrector"])


@pytest.mark.parametrize("length", [0.0, 0.2])
def test_b1_a1_set_and_read_the_kick_angle(factory, length):
    cor = at.Corrector("COR", length, [0.0, 0.0])
    proxy = factory.get_proxy(cor, element_id="COR_001")
    leff = length if length > 0 else 1.0

    _update(proxy, "B1", 1e-4)
    _update(proxy, "A1", 3e-4)
    assert cor.KickAngle[0] == pytest.approx(-1e-4 * leff)
    assert cor.KickAngle[1] == pytest.approx(3e-4 * leff)
    assert proxy.peek("B1") == pytest.approx(1e-4)
    assert proxy.peek("A1") == pytest.approx(3e-4)
    # the kick angles stay reachable as before
    assert proxy.peek("x_kick") == pytest.approx(-1e-4 * leff)
    assert proxy.peek("y_kick") == pytest.approx(3e-4 * leff)


@pytest.mark.parametrize("length", [0.0, 0.2])
def test_corrector_b1_a1_kick_as_a_multipole(factory, length):
    """Same B1 / A1 on a Corrector and on a multipole: same px / py"""
    b1, a1 = 2e-4, -5e-5
    cor = at.Corrector("COR", length, [0.0, 0.0])
    proxy = factory.get_proxy(cor, element_id="COR_001")
    _update(proxy, "B1", b1)
    _update(proxy, "A1", a1)

    if length > 0:
        mul = at.Multipole("MUL", length, [a1, 0.0], [b1, 0.0])
    else:
        mul = at.ThinMultipole("MUL", [a1, 0.0], [b1, 0.0])

    px_c, py_c = _px_py_after(cor)
    px_m, py_m = _px_py_after(mul)
    assert px_c == pytest.approx(px_m, rel=1e-9, abs=1e-15)
    assert py_c == pytest.approx(py_m, rel=1e-9, abs=1e-15)
    leff = length if length > 0 else 1.0
    assert px_c == pytest.approx(-b1 * leff, rel=1e-9)
    assert py_c == pytest.approx(a1 * leff, rel=1e-9)

"""
Todo:
    The underlying object (e.g. a Quadrupole) does not
    need to have a KickAngle attribute

    What would be the appropriate treatment then?
    Fail or go ahead

"""
from .element_property_interface import ElementPropertyInterface
from .utils import manipulate_kick, peek_kick


class XKick(ElementPropertyInterface):
    def __repr__(self):
        return f"{self.__class__.__name__}()"

    def handles_property(self) -> str:
        return "x_kick"

    async def update(self, obj, value: float):
        obj.update(KickAngle=manipulate_kick(obj.KickAngle, kick_x=value))

    def peek(self, obj) -> float:
        return peek_kick(obj, "x_kick")


class YKick(ElementPropertyInterface):
    def __repr__(self):
        return f"{self.__class__.__name__}()"

    def handles_property(self) -> str:
        return "y_kick"

    async def update(self, obj, value: float):
        obj.update(KickAngle=manipulate_kick(obj.KickAngle, kick_y=value))

    def peek(self, obj) -> float:
        return peek_kick(obj, "y_kick")


def _effective_length(obj) -> float:
    """The element's length, 1 for a thin element (zero length)"""
    length = float(getattr(obj, "Length", 0.0))
    return length if length > 0.0 else 1.0


class KickAsDipoleTerm(ElementPropertyInterface):
    """The dipole term B1 / A1 of an element that only has a KickAngle

    An ``at.Corrector`` carries no PolynomB / PolynomA: its kick is
    ``KickAngle``. Callers that address every steerer by its dipole term
    (B1 = PolynomB[0], A1 = PolynomA[0], European indexing) reach it through
    the equivalent coefficient. AT kicks px by -PolynomB[0] * L and py by
    +PolynomA[0] * L, while a Corrector kicks them by KickAngle, hence

        B1 = -KickAngle[0] / L,  A1 = +KickAngle[1] / L

    L the element's length, 1 for a thin element (whose coefficient is
    integrated already), as for a multipole.
    """

    def __init__(self, normal_skew: str):
        assert normal_skew in ("normal", "skew"), normal_skew
        self.normal_skew = normal_skew
        self._index = 0 if normal_skew == "normal" else 1
        self._sign = -1.0 if normal_skew == "normal" else 1.0

    def __repr__(self):
        return f"{self.__class__.__name__}(normal_skew={self.normal_skew})"

    def handles_property(self) -> str:
        return "B1" if self.normal_skew == "normal" else "A1"

    async def update(self, obj, value: float):
        kick = self._sign * float(value) * _effective_length(obj)
        kicks = dict(kick_x=kick) if self._index == 0 else dict(kick_y=kick)
        obj.update(KickAngle=manipulate_kick(obj.KickAngle, **kicks))

    def peek(self, obj) -> float:
        return self._sign * float(obj.KickAngle[self._index]) / _effective_length(obj)


__all__ = ["XKick", "YKick", "KickAsDipoleTerm"]

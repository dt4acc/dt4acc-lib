from abc import abstractmethod, ABCMeta


class AlignmentInterface(metaclass=ABCMeta):
    """
    Candidate for removal: this functionality is superseded by the
    property changers.
    """
    @abstractmethod
    def get_x(self):
        pass

    @abstractmethod
    def get_y(self):
        pass

    @abstractmethod
    def get_roll(self):
        pass

    @abstractmethod
    def set_x(self, val):
        pass

    @abstractmethod
    def set_y(self, val):
        pass

    @abstractmethod
    def set_roll(self, val):
        pass


class ElementInterface(metaclass=ABCMeta):
    """
    Todo:
        * review if an method should be added that user is supposed
          to override and an other one that is the external
          interface?

        * should be the on_update_finished an event that has to
          be added here?

    Reason: after the element has been updated the proxy should
    trigger the on_update_finished.

    """

    @abstractmethod
    def get_name(self):
        pass

    @abstractmethod
    async def update(self, property_id: str, value: object):
        pass

    @abstractmethod
    def peek(self, property_id: str):
        raise NotImplementedError("use derived class instead")


class MagneticElementInterface(ElementInterface):
    """
    Superseded by the element interface. Alignment is not part of
    ElementInterface by design; it should be part of the magnet.
    """

    @abstractmethod
    def get_alignment(self) -> AlignmentInterface:
        pass

    @abstractmethod
    def get_main_field_value(self):
        pass

    @abstractmethod
    def set_main_field_value(self):
        pass

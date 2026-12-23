from .interface import Interface
from .interface_serial import InterfaceSerial
from .interface_tcp import InterfaceTcp
from .interface_udp import InterfaceUdp


class InterfaceSelector:
    """Selection of the transport class by its name"""

    ALIASES: dict[str, str] = {"wifi": "tcp"}

    @staticmethod
    def get_classes() -> dict[str, type[Interface]]:
        """Returning the classes of all transports by their name"""
        return {cls.TRANSPORT: cls for cls in (InterfaceSerial, InterfaceTcp, InterfaceUdp)}

    @classmethod
    def get_transports(cls) -> list[str]:
        """Returning the names of all transports incl. the aliases"""
        return [*cls.get_classes(), *cls.ALIASES]

    @classmethod
    def get_class(cls, transport: str) -> type[Interface]:
        """Returning the class of the transport (name not case sensitive), ValueError if it is unknown"""
        name = transport.lower()
        classes = cls.get_classes()
        name = cls.ALIASES.get(name, name)
        if name not in classes:
            raise ValueError(
                f"Unsupported transport: {transport} (available: {', '.join(cls.get_transports())})"
            )
        return classes[name]

    @classmethod
    def build(
        cls,
        transport: str,
        host: str = "auto",
        port: int = 4242,
        num_bytes_head: int = 1,
        num_bytes_data: int = 2,
        timeout: float = 1.0,
    ) -> Interface:
        """Creating the interface (not opened), parameters see Interface
        :param transport:       Name of the transport (usb, tcp, wifi, udp)
        """
        return cls.get_class(transport)(
            host=host,
            port=port,
            num_bytes_head=num_bytes_head,
            num_bytes_data=num_bytes_data,
            timeout=timeout,
        )

from ._interface import Interface
from ._interface_serial import InterfaceSerial
from ._interface_tcp import InterfaceTcp
from ._interface_udp import InterfaceUdp


class InterfaceSelector:
    """Selection of the transport class by its name (argument transport of BasicAPI / DeviceAPI).
    "usb": InterfaceSerial (also Bluetooth SPP), "tcp": InterfaceTcp (WiFi or Ethernet, "wifi" is the same),
    "udp": InterfaceUdp (Ethernet). A new transport is a subclass of Interface with its TRANSPORT name in get_classes().
    """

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
        """Creating the interface of the transport (not opened)
        :param transport:       String with the name of the transport ("usb", "tcp", "wifi" or "udp")
        :param host:            String with serial port or IP address / hostname, "auto": first device of find_devices()
        :param port:            Integer with port of the network transports
        :param num_bytes_head:  Number of bytes head, implemented on Pico
        :param num_bytes_data:  Number of bytes data, implemented on Pico
        :param timeout:         Floating value with timeout for the communication
        :return:                Object of the transport class
        """
        return cls.get_class(transport)(
            host=host,
            port=port,
            num_bytes_head=num_bytes_head,
            num_bytes_data=num_bytes_data,
            timeout=timeout,
        )

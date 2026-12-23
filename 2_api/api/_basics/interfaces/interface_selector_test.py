import pytest

from api._basics.interfaces.interface import Interface
from api._basics.interfaces.interface_selector import InterfaceSelector
from api._basics.interfaces.interface_serial import InterfaceSerial
from api._basics.interfaces.interface_tcp import InterfaceTcp
from api._basics.interfaces.interface_udp import InterfaceUdp


def test_selector_returns_the_transport_classes():
    assert InterfaceSelector.get_classes() == {
        "usb": InterfaceSerial,
        "tcp": InterfaceTcp,
        "udp": InterfaceUdp,
    }
    assert InterfaceSelector.get_transports() == ["usb", "tcp", "udp", "wifi"]
    for transport in InterfaceSelector.get_transports():
        cls = InterfaceSelector.get_class(transport.upper())
        assert issubclass(cls, Interface)
        assert cls.TRANSPORT == ("tcp" if transport == "wifi" else transport)
    with pytest.raises(ValueError):
        InterfaceSelector.get_class("can")


@pytest.mark.parametrize("transport", ["tcp", "wifi", "udp"])
def test_selector_builds_the_interface(transport):
    dut = InterfaceSelector.build(transport, host="127.0.0.1", port=5000, timeout=0.5)
    assert isinstance(dut, InterfaceSelector.get_class(transport))
    assert (dut.host, dut.port, dut.timeout, dut.is_open) == ("127.0.0.1", 5000, 0.5, False)

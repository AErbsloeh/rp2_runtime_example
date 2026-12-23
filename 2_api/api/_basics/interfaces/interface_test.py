import pytest
from serial.tools import list_ports

from api._basics.interfaces import interface
from api._basics.interfaces.discovery import DiscoveredDevice
from api._basics.interfaces.interface_serial import InterfaceSerial
from api._basics.interfaces.interface_tcp import InterfaceTcp
from api._basics.interfaces.interface_udp import InterfaceUdp


def _device(host: str, transport: str = "tcp", port: int = 4242) -> DiscoveredDevice:
    return DiscoveredDevice(
        host=host, port=port, transport=transport, link="eth", mac="", board_id="0" * 16, name="rp2"
    )


@pytest.mark.parametrize("cls", [InterfaceTcp, InterfaceUdp])
def test_common_rpc_format(cls):
    dut = cls(host="127.0.0.1", port=4242)
    assert dut.convert(0x02, 0x1234) == bytes([0x34, 0x12, 0x02])
    assert dut.total_num_bytes == 3 and dut.num_bytes == 2
    assert dut.serialize_string("abc") == [0x6162, 0x6320]
    assert dut.deserialize_string(b"abc  ", 3) == "abc"
    assert dut.host == "127.0.0.1" and not dut.is_open


@pytest.mark.parametrize("cls", [InterfaceTcp, InterfaceUdp])
def test_network_auto_takes_first_discovered_device(cls, monkeypatch):
    found = [_device("192.168.1.7", cls.TRANSPORT, 5000), _device("192.168.1.9", cls.TRANSPORT)]
    monkeypatch.setattr(interface, "discover_devices", lambda **kwargs: found)
    dut = cls(host="auto")
    assert (dut.host, dut.port) == ("192.168.1.7", 5000)
    assert cls.find_devices() == ["192.168.1.7", "192.168.1.9"]
    assert cls.is_device_available() and cls.is_device_available("192.168.1.9")
    assert not cls.is_device_available("192.168.1.8")


def test_network_auto_without_device(monkeypatch):
    monkeypatch.setattr(interface, "discover_devices", lambda **kwargs: [])
    with pytest.raises(ConnectionError):
        InterfaceTcp(host="auto")
    with pytest.raises(ValueError):
        InterfaceUdp(host="")
    assert not InterfaceTcp.is_device_available()


def test_serial_is_device_available(monkeypatch):
    class Port:
        def __init__(self, device: str, vid: int | None, pid: int | None) -> None:
            self.device, self.vid, self.pid = device, vid, pid

    ports = [Port("/dev/ttyS0", None, None), Port("/dev/ttyACM0", 0x2E8A, 0x0009)]
    monkeypatch.setattr(list_ports, "comports", lambda: ports)
    assert InterfaceSerial.find_devices() == ["/dev/ttyACM0"]
    assert InterfaceSerial.is_device_available() and InterfaceSerial.is_device_available("/dev/ttyS0")
    assert not InterfaceSerial.is_device_available("/dev/ttyACM1")

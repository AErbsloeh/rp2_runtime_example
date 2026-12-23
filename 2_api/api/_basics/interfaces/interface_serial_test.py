import os

from serial.tools import list_ports

from api._basics.interfaces.interface_serial import InterfaceSerial


def test_timeout_can_be_read_and_changed():
    master, slave = os.openpty()
    try:
        dut = InterfaceSerial(os.ttyname(slave), timeout=1.0)

        assert dut.timeout == 1.0
        dut.timeout = 0.05
        assert dut.timeout == 0.05
        assert dut.read(1) == b""
        dut.timeout = 1.0
        assert dut.timeout == 1.0
        dut.close()
    finally:
        os.close(master)
        os.close(slave)


class _Port:
    def __init__(self, device: str, vid: int | None, pid: int | None) -> None:
        self.device = device
        self.name = device
        self.vid = vid
        self.pid = pid


def test_find_rp2_ports(monkeypatch):
    ports = [
        _Port("/dev/ttyS0", None, None),
        _Port("/dev/ttyACM0", 0x2E8A, 0x000A),
        _Port("/dev/ttyACM1", 0x2E8A, 0x0003),
        _Port("/dev/ttyACM2", 0x2E8A, 0x0009),
    ]
    monkeypatch.setattr(list_ports, "comports", lambda: ports)
    assert InterfaceSerial.find_devices() == ["/dev/ttyACM0", "/dev/ttyACM2"]
    assert InterfaceSerial.get_comport_name() == "/dev/ttyACM0"
    assert InterfaceSerial.is_device_available()


def test_no_rp2_port(monkeypatch):
    monkeypatch.setattr(list_ports, "comports", lambda: [_Port("/dev/ttyS0", None, None)])
    assert InterfaceSerial.find_devices() == []
    assert not InterfaceSerial.is_device_available()
    try:
        InterfaceSerial.get_comport_name()
    except ConnectionError as err:
        assert "0x2E8A" in str(err)
    else:
        raise AssertionError("ConnectionError expected")

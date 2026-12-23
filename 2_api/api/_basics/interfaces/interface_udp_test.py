from socket import (
    AF_INET,
    SOCK_DGRAM,
    socket,
)
from threading import Thread

from api._basics.interfaces.interface_udp import InterfaceUdp


def _start_udp_server(responses: list[bytes]) -> tuple[int, list[bytes], Thread]:
    """Answers the first datagram with the responses (one datagram each) to its sender"""
    received = []
    server = socket(AF_INET, SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(2.0)
    port = server.getsockname()[1]

    def serve() -> None:
        with server:
            data, address = server.recvfrom(1024)
            received.append(data)
            for response in responses:
                server.sendto(response, address)

    thread = Thread(target=serve)
    thread.start()
    return port, received, thread


def test_convert_matches_rpc_command_layout():
    dut = InterfaceUdp(host="127.0.0.1", port=4242)
    assert dut.convert(0x02, 0x1234) == bytes([0x34, 0x12, 0x02])


def test_write_wfb_joins_datagrams_to_the_response():
    port, received, thread = _start_udp_server([b"\x02\x03", b"\x04\x05\x06"])
    dut = InterfaceUdp(host="127.0.0.1", port=port, timeout=1.0)

    dut.open()
    try:
        response = dut.write_wfb(bytes([0x00, 0x00, 0x02]), size=5)
    finally:
        dut.close()
        thread.join(timeout=2.0)

    assert response == bytes([0x02, 0x03, 0x04, 0x05, 0x06])
    assert received == [bytes([0x00, 0x00, 0x02])]


def test_read_keeps_the_rest_of_a_datagram():
    port, _, thread = _start_udp_server([b"\x01\x02\x03\x04\x05\x06"])
    dut = InterfaceUdp(host="127.0.0.1", port=port, timeout=1.0)

    dut.open()
    try:
        first = dut.write_wfb(bytes([0x00, 0x00, 0x02]), size=3)
        second = dut.read(3)
    finally:
        dut.close()
        thread.join(timeout=2.0)

    assert first == b"\x01\x02\x03"
    assert second == b"\x04\x05\x06"


def test_empty_buffer_discards_kept_and_waiting_data():
    port, _, thread = _start_udp_server([b"\x01\x02\x03\x04", b"\x05\x06"])
    dut = InterfaceUdp(host="127.0.0.1", port=port, timeout=1.0)

    dut.open()
    try:
        dut.write_wfb(bytes([0x00, 0x00, 0x02]), size=2)
        thread.join(timeout=2.0)
        discarded = dut.empty_buffer()
        dut.timeout = 0.1
        rest = dut.read(1)
    finally:
        dut.close()

    assert discarded == 4
    assert rest == b""

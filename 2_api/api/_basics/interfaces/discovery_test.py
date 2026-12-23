import socket
import threading

from api._basics.interfaces.discovery import (
    DISCOVERY_REQUEST,
    discover_devices,
    get_broadcast_addresses,
    parse_discovery_answer,
)

ANSWER_TCP = b"RP2RT;v=1;transport=tcp;link=eth;ip=127.0.0.1;port=4242;mac=02:00:00:00:55:00;id=E6614103E7452F2A;name=rp2-runtime"
ANSWER_UDP = b"RP2RT;v=1;transport=udp;link=eth;ip=127.0.0.1;port=4244;mac=02:00:00:00:55:01;id=0102030405060708;name=board-b"


def test_parse_answer():
    device = parse_discovery_answer(ANSWER_TCP, "10.0.0.1")
    assert device is not None
    assert device.host == "127.0.0.1"
    assert device.port == 4242
    assert device.transport == "tcp"
    assert device.link == "eth"
    assert device.mac == "02:00:00:00:55:00"
    assert device.board_id == "e6614103e7452f2a"
    assert device.name == "rp2-runtime"


def test_parse_answer_invalid():
    assert parse_discovery_answer(b"hello", "10.0.0.1") is None
    assert parse_discovery_answer(b"RP2RT;v=1;transport=tcp", "10.0.0.1") is None
    assert parse_discovery_answer(b"\xff\xfe", "10.0.0.1") is None


def test_parse_answer_without_ip_uses_sender():
    device = parse_discovery_answer(b"RP2RT;v=1;transport=tcp;port=4242", "10.0.0.7")
    assert device is not None and device.host == "10.0.0.7"


def test_broadcast_addresses():
    addresses = get_broadcast_addresses()
    assert addresses[-1] == "255.255.255.255"
    assert len(addresses) == len(set(addresses))


def _responder(answers: list[bytes], stop: threading.Event) -> tuple[int, threading.Thread]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(0.05)

    def run() -> None:
        with sock:
            while not stop.is_set():
                try:
                    data, sender = sock.recvfrom(64)
                except (TimeoutError, socket.timeout):
                    continue
                if data.startswith(DISCOVERY_REQUEST):
                    for answer in answers:
                        sock.sendto(answer, sender)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return sock.getsockname()[1], thread


def test_discover_devices_filters_transport():
    stop = threading.Event()
    port, thread = _responder([ANSWER_TCP, ANSWER_UDP, b"no answer"], stop)
    try:
        all_devices = discover_devices(timeout=0.3, port=port, addresses=["127.0.0.1"])
        tcp = discover_devices(timeout=0.3, transport="tcp", port=port, addresses=["127.0.0.1"])
        wifi = discover_devices(timeout=0.3, transport="wifi", port=port, addresses=["127.0.0.1"])
        udp = discover_devices(timeout=0.3, transport="udp", port=port, addresses=["127.0.0.1"])
    finally:
        stop.set()
        thread.join()
    assert [d.name for d in all_devices] == ["board-b", "rp2-runtime"]
    assert [d.port for d in tcp] == [4242] and tcp == wifi
    assert [d.port for d in udp] == [4244]


def test_discover_devices_nothing_found():
    assert discover_devices(timeout=0.2, port=9, addresses=["127.0.0.1"]) == []

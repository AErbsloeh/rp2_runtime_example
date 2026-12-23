import ipaddress
import socket
from dataclasses import dataclass
from time import monotonic

import psutil

DISCOVERY_PORT = 4243
DISCOVERY_REQUEST = b"RP2RT?"
DISCOVERY_PREFIX = "RP2RT;"


@dataclass(frozen=True)
class DiscoveredDevice:
    """Device which answered the discovery request"""

    host: str
    port: int
    transport: str
    link: str
    mac: str
    board_id: str
    name: str


def parse_discovery_answer(answer: bytes, sender: str) -> DiscoveredDevice | None:
    """Parsing the answer of a device
    :return:        DiscoveredDevice or None if the answer is invalid
    """
    try:
        text = answer.decode("ascii").strip()
    except UnicodeDecodeError:
        return None
    if not text.startswith(DISCOVERY_PREFIX):
        return None
    fields = dict(item.split("=", 1) for item in text.split(";")[1:] if "=" in item)
    try:
        return DiscoveredDevice(
            host=fields.get("ip") or sender,
            port=int(fields["port"]),
            transport=fields.get("transport", "tcp").lower(),
            link=fields.get("link", ""),
            mac=fields.get("mac", ""),
            board_id=fields.get("id", "").lower(),
            name=fields.get("name", ""),
        )
    except (KeyError, ValueError):
        return None


def get_broadcast_addresses() -> list[str]:
    """Broadcast addresses of all IPv4 networks of this computer and the limited broadcast 255.255.255.255"""
    addresses = []
    for interface in psutil.net_if_addrs().values():
        for address in interface:
            if (
                address.family != socket.AF_INET
                or not address.netmask
                or address.address.startswith("127.")
            ):
                continue
            network = ipaddress.IPv4Network(f"{address.address}/{address.netmask}", strict=False)
            addresses.append(str(network.broadcast_address))
    addresses.append("255.255.255.255")
    return list(dict.fromkeys(addresses))


def discover_devices(
    timeout: float = 1.0,
    transport: str | None = None,
    port: int = DISCOVERY_PORT,
    addresses: list[str] | None = None,
) -> list[DiscoveredDevice]:
    """Searching devices in the network with a UDP broadcast
    :param timeout:     Waiting time for answers [s]
    :param transport:   "tcp", "udp" or None for all
    :param port:        Discovery port of the firmware
    :param addresses:   Destinations, default: all broadcast addresses
    """
    if transport is not None:
        transport = "tcp" if transport.lower() == "wifi" else transport.lower()
    targets = addresses if addresses is not None else get_broadcast_addresses()
    found: dict[tuple[str, int], DiscoveredDevice] = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind(("", 0))
        t_start = monotonic()
        t_resend = t_start + timeout / 3
        sent_again = False

        def send_requests() -> None:
            for target in targets:
                try:
                    sock.sendto(DISCOVERY_REQUEST, (target, port))
                except OSError:
                    pass

        send_requests()
        while (remaining := t_start + timeout - monotonic()) > 0:
            if not sent_again and monotonic() >= t_resend:
                send_requests()
                sent_again = True
            sock.settimeout(
                min(remaining, max(0.01, t_resend - monotonic()) if not sent_again else remaining)
            )
            try:
                data, (sender, _) = sock.recvfrom(512)
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                break
            device = parse_discovery_answer(data, sender)
            if device is not None and (transport is None or device.transport == transport):
                found[(device.host, device.port)] = device
    return sorted(found.values(), key=lambda d: (d.name, tuple(int(p) for p in d.host.split("."))))

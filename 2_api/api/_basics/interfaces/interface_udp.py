from socket import AF_INET, SOCK_DGRAM, socket
from socket import timeout as SocketTimeout

from .interface import InterfaceNetwork


class InterfaceUdp(InterfaceNetwork):
    """UDP devices (Ethernet), no protection against lost data, parameters see Interface"""

    TRANSPORT = "udp"
    _rx_buffer: bytearray

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._rx_buffer = bytearray()

    def read(self, no_bytes: int) -> bytes:
        """Read content from device (from the received datagrams, the rest of a datagram is kept for the next call)"""
        device = self._get_device()
        while len(self._rx_buffer) < no_bytes:
            try:
                datagram = device.recv(65535)
            except SocketTimeout:
                break
            self._rx_buffer += datagram
        data = bytes(self._rx_buffer[:no_bytes])
        del self._rx_buffer[:no_bytes]
        return data

    def write(self, data: bytes) -> None:
        """Write content to device without feedback (one datagram)"""
        self._get_device().send(data)

    def open(self) -> None:
        """Opening the UDP socket (connected to the device, so only its datagrams are received)"""
        self.close()
        self._device = socket(AF_INET, SOCK_DGRAM)
        self._device.settimeout(self._timeout)
        self._device.connect((self._host, self._port))

    def close(self) -> None:
        super().close()
        self._rx_buffer = bytearray()

    def empty_buffer(self) -> int:
        num_bytes = len(self._rx_buffer)
        self._rx_buffer = bytearray()
        return num_bytes + self._drain_socket(65535, ignore=(ConnectionRefusedError,))

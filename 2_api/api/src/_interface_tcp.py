from socket import IPPROTO_TCP, TCP_NODELAY, create_connection
from socket import timeout as SocketTimeout

from ._interface import InterfaceNetwork


class InterfaceTcp(InterfaceNetwork):
    """Class for interacting with TCP devices (WiFi or Ethernet, firmware backends wifi and eth_tcp)
    :param host:           String with IP address or hostname of the device, "auto": first device of the discovery
    :param port:           Integer with TCP port of the device
    :param num_bytes_head: Number of bytes head, implemented on Pico
    :param num_bytes_data: Number of bytes data, implemented on Pico
    :param timeout:        Floating value with timeout for the communication
    """

    TRANSPORT = "tcp"

    def read(self, no_bytes: int) -> bytes:
        """Read content from device (the TCP stream is read until no_bytes or the timeout)"""
        device = self._get_device()
        data = bytes()
        while len(data) < no_bytes:
            try:
                chunk = device.recv(no_bytes - len(data))
            except SocketTimeout:
                break
            if not chunk:
                break
            data += chunk
        return data

    def write(self, data: bytes) -> None:
        self._get_device().sendall(data)

    def open(self) -> None:
        self.close()
        self._device = create_connection((self._host, self._port), timeout=self._timeout)
        self._device.setsockopt(IPPROTO_TCP, TCP_NODELAY, 1)
        self._device.settimeout(self._timeout)

    def empty_buffer(self) -> int:
        return self._drain_socket(4096)

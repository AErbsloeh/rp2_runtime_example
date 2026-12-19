from abc import ABC, abstractmethod
from logging import Logger, getLogger
from socket import gaierror, gethostbyname, socket
from socket import timeout as SocketTimeout

from ._discovery import discover_devices


class Interface(ABC):
    """Common base of the transports between API and device (InterfaceSerial, InterfaceTcp, InterfaceUdp).
    All transports have the same constructor arguments (host, port, num_bytes_head, num_bytes_data, timeout) and the same
    methods, so BasicAPI only selects the class. host="auto" searches the first device of the transport (find_devices).
    """

    TRANSPORT: str = ""  # name of the transport (argument transport of DeviceAPI)
    _logger: Logger
    _bytes_head: int
    _bytes_data: int
    _timeout: float
    _host: str

    def __init__(
        self,
        host: str,
        port: int = 4242,
        num_bytes_head: int = 1,
        num_bytes_data: int = 2,
        timeout: float = 1.0,
    ) -> None:
        """Base class of the transports
        :param host:            String with the device (serial port or IP address / hostname), "auto": first device of
                                find_devices()
        :param port:            Integer with the port of the network transports (not used by InterfaceSerial)
        :param num_bytes_head:  Number of bytes head, implemented on Pico
        :param num_bytes_data:  Number of bytes data, implemented on Pico
        :param timeout:         Floating value with timeout for the communication
        """
        self._logger = getLogger(type(self).__module__)
        self._bytes_head = num_bytes_head
        self._bytes_data = num_bytes_data
        self._timeout = timeout
        self._host = host

    # ----- search of the devices
    @classmethod
    @abstractmethod
    def find_devices(cls) -> list[str]:
        """Returning the hosts (serial ports or IP addresses) of all reachable devices of this transport"""

    @classmethod
    def is_device_available(cls, host: str = "auto") -> bool:
        """True if the device (host) is reachable, "auto": True if at least one device of this transport is reachable"""
        devices = cls.find_devices()
        return bool(devices) if host.lower() == "auto" else host in devices

    @property
    def host(self) -> str:
        """Returning the device of the connection (serial port or IP address / hostname, "auto" already resolved)"""
        return self._host

    # ----- connection
    @property
    @abstractmethod
    def is_open(self) -> bool:
        """Return True if the device is open, False otherwise"""

    @abstractmethod
    def open(self) -> None:
        """Starting a connection to device (an open connection is closed before)"""

    @abstractmethod
    def close(self) -> None:
        """Closing a connection to device"""

    @abstractmethod
    def fileno(self) -> int:
        """File descriptor of the open connection (for the C reader)"""

    @property
    def timeout(self) -> float:
        """Returning the communication timeout"""
        return self._timeout

    @timeout.setter
    def timeout(self, value: float) -> None:
        """Setting the communication timeout"""
        self._timeout = value
        self._apply_timeout(value)

    @abstractmethod
    def _apply_timeout(self, value: float) -> None:
        """Setting the timeout of the open connection"""

    # ----- transfer
    @abstractmethod
    def read(self, no_bytes: int) -> bytes:
        """Read content from device (less bytes after the timeout)"""

    @abstractmethod
    def write(self, data: bytes) -> None:
        """Write content to device without feedback"""

    @abstractmethod
    def empty_buffer(self) -> int:
        """Function for emptying the input buffer
        :return:    Integer with number of discarded input bytes
        """

    def write_wfb(self, data: bytes, size: int = 0) -> bytes:
        """Write all information to device and read the answer (size bytes, 0: as many bytes as written)"""
        self.write(data)
        return self.read(len(data) if size <= 0 else size)

    def write_wfb_lf(self, data: bytes) -> bytes:
        """Write all information to device and read the answer until LF (unlimited bytes)"""
        self.write(data)
        ret = bytes()
        while chunk := self.read(1):
            ret += chunk
            if chunk == b"\n":
                break
        return ret

    # ----- format of the RPC commands
    @property
    def total_num_bytes(self) -> int:
        """Returning the total number of bytes for each transmission"""
        return self._bytes_data + self._bytes_head

    @property
    def num_bytes(self) -> int:
        """Returning the number of data bytes in each transmission"""
        return self._bytes_data

    def convert(self, head: int, data: int) -> bytes:
        """Function for converting data to bytes
        :param head:    Header information, RPC command
        :param data:    Data to be converted
        :return:        Bytes converted from head + data
        """
        return data.to_bytes(self._bytes_data, byteorder="little") + head.to_bytes(
            self._bytes_head, byteorder="little"
        )

    def serialize_string(self, data: str) -> list:
        """String as list of integers with num_bytes each (filled up with spaces)"""
        n = self._bytes_data
        raw = data.encode("utf-8")
        raw += b" " * ((-len(raw)) % n)
        return [int.from_bytes(raw[i : i + n], "big") for i in range(0, len(raw), n)]

    @staticmethod
    def deserialize_string(data: bytes, length: int) -> str:
        return data[:length].decode("utf-8")


class InterfaceNetwork(Interface):
    """Common part of the network transports (InterfaceTcp, InterfaceUdp): socket to host:port, host="auto" takes the
    first device of the discovery (discover_devices) with this transport incl. its port"""

    DISCOVERY_TIMEOUT: float = 1.0
    _port: int
    _device: socket | None

    def __init__(
        self,
        host: str,
        port: int = 4242,
        num_bytes_head: int = 1,
        num_bytes_data: int = 2,
        timeout: float = 1.0,
    ) -> None:
        super().__init__(host, port, num_bytes_head, num_bytes_data, timeout)
        if host == "":
            raise ValueError(f"host must be set when using the {self.TRANSPORT} transport")
        if host.lower() == "auto":
            devices = discover_devices(timeout=self.DISCOVERY_TIMEOUT, transport=self.TRANSPORT)
            if not devices:
                raise ConnectionError(
                    f"No device with {self.TRANSPORT} transport found in the network (discovery)"
                )
            host, port = devices[0].host, devices[0].port
            self._logger.info(
                f"Found {devices[0].name or 'device'} at {host}:{port} ({len(devices)} device(s) in the network)"
            )
        self._host = host
        self._port = port
        self._device = None

    @classmethod
    def find_devices(cls) -> list[str]:
        """Returning the IP addresses of the devices in the network with this transport (discovery)"""
        return [
            device.host
            for device in discover_devices(timeout=cls.DISCOVERY_TIMEOUT, transport=cls.TRANSPORT)
        ]

    @classmethod
    def is_device_available(cls, host: str = "auto") -> bool:
        """True if the device answers the discovery ("auto": any device in the network with this transport)"""
        if host.lower() == "auto":
            return bool(cls.find_devices())
        try:
            address = gethostbyname(host)
        except gaierror:
            return False
        found = discover_devices(
            timeout=cls.DISCOVERY_TIMEOUT / 2, transport=cls.TRANSPORT, addresses=[address]
        )
        return any(device.host == address for device in found)

    @property
    def port(self) -> int:
        """Returning the port of the data connection"""
        return self._port

    @property
    def is_open(self) -> bool:
        return self._device is not None

    def _get_device(self) -> socket:
        if self._device is None:
            raise ConnectionError(f"{self.TRANSPORT.upper()} socket is not open")
        return self._device

    def _apply_timeout(self, value: float) -> None:
        if self._device is not None:
            self._device.settimeout(value)

    def fileno(self) -> int:
        return self._get_device().fileno()

    def close(self) -> None:
        if self._device is not None:
            self._device.close()
            self._device = None

    def _drain_socket(self, size: int, ignore: tuple = ()) -> int:
        """Reads and discards everything which is waiting in the socket, returns the number of bytes"""
        device = self._get_device()
        device.settimeout(0.0)
        num_bytes = 0
        try:
            while True:
                try:
                    data = device.recv(size)
                except (BlockingIOError, SocketTimeout, *ignore):
                    break
                if not data:
                    break
                num_bytes += len(data)
        finally:
            device.settimeout(self._timeout)
        return num_bytes

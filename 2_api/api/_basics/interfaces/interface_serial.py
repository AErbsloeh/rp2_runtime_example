from serial import EIGHTBITS, PARITY_NONE, STOPBITS_ONE, Serial
from serial.tools import list_ports

from .interface import Interface


class InterfaceSerial(Interface):
    """USB serial devices (also Bluetooth SPP), parameters see Interface
    :param baud:            Baud rate
    """

    TRANSPORT = "usb"
    USB_VID: int = 0x2E8A
    USB_PIDS: tuple[int, ...] = (
        0x0009,
        0x000A,
    )
    _device: Serial

    def __init__(
        self,
        host: str,
        port: int = 0,
        num_bytes_head: int = 1,
        num_bytes_data: int = 2,
        timeout: float = 1.0,
        baud: int = 230400,
    ) -> None:
        super().__init__(host, port, num_bytes_head, num_bytes_data, timeout)
        if host.lower() == "auto":
            self._host = self.get_comport_name()
        self._device = Serial(
            port=self._host,
            baudrate=baud,
            parity=PARITY_NONE,
            stopbits=STOPBITS_ONE,
            bytesize=EIGHTBITS,
            inter_byte_timeout=timeout,
            xonxoff=False,
            rtscts=False,
            dsrdtr=False,
            timeout=timeout,
        )

    @classmethod
    def is_rp2_port(cls, port) -> bool:
        """True if the port (of serial.tools.list_ports.comports) belongs to an RP2 device with the runtime firmware"""
        return port.vid == cls.USB_VID and port.pid in cls.USB_PIDS

    @classmethod
    def find_devices(cls) -> list[str]:
        """Returning the names of all serial ports of RP2 devices (USB_VID and USB_PIDS)"""
        return [port.device for port in list_ports.comports() if cls.is_rp2_port(port)]

    @classmethod
    def is_device_available(cls, host: str = "auto") -> bool:
        """True if the serial port exists ("auto": at least one RP2 device is connected via USB)"""
        if host.lower() == "auto":
            return bool(cls.find_devices())
        return host in [port.device for port in list_ports.comports()]

    @classmethod
    def get_comport_name(cls) -> str:
        """Returning the name of the first serial port of an RP2 device
        :return:    String with the name of the port, ConnectionError if no RP2 device is connected
        """
        ports = cls.find_devices()
        if not ports:
            found = [[port.name, port.vid, port.pid] for port in list_ports.comports()]
            raise ConnectionError(
                f"No serial port of an RP2 device found (VID 0x{cls.USB_VID:04X}, PID "
                f"{', '.join(f'0x{pid:04X}' for pid in cls.USB_PIDS)}), available: {found}"
            )
        return ports[0]

    @property
    def is_open(self) -> bool:
        return self._device.is_open

    def _apply_timeout(self, value: float) -> None:
        self._device.timeout = value
        self._device.inter_byte_timeout = value

    def fileno(self) -> int:
        return self._device.fileno()

    def read(self, no_bytes: int) -> bytes:
        return self._device.read(no_bytes)

    def write(self, data: bytes) -> None:
        self._device.write(data)

    def open(self) -> None:
        if self._device.is_open:
            self._device.close()
        self._device.open()

    def close(self) -> None:
        self._device.close()

    def empty_buffer(self) -> int:
        """Function for emptying input and output buffers
        :return:    Integer with number of discarded input bytes
        """
        num_bytes = self._device.in_waiting
        self._device.reset_input_buffer()
        self._device.reset_output_buffer()
        return num_bytes

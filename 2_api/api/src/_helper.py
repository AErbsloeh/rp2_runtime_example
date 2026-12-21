import binascii
from dataclasses import dataclass
from pathlib import Path

from ..definitions import DaqDataType


def get_path_to_project(new_folder: str = "", max_levels: int = 5) -> Path:
    """Function for getting the path to find the project folder structure in application.
    :param new_folder:  New folder path
    :param max_levels:  Max number of levels to get-out for finding pyproject.toml
    :return:            String with an absolute path to start the project structure
    """
    cwd = Path(".").absolute()
    current = cwd

    def is_project_root(p):
        return (p / "pyproject.toml").exists()

    for _ in range(max_levels):
        if is_project_root(current):
            return (current / new_folder).resolve()
        current = current.parent

    if is_project_root(current):
        return (current / new_folder).resolve()
    return cwd


@dataclass(frozen=True)
class DataAcquisitionConfig:
    """Dataclass with configuration of the Data Acquisition Unit
    Attributes:
        send_batch:       Boolean for sending data in batch mode
        sampling_rate:    Float with sampling rate [Hz]
        num_channels:     Integer with number of channels
        num_samples:      Integer with number of samples per channel
        head_cmd:         Integer with header command of data package
        tail_cmd:         Integer with tail command of data package
        num_bytes_total:  Integer with total number of bytes for each transmission
        bytes_sample:     Integer with number of bytes for each sample
        is_signed:        Boolean if data sample is signed or unsigned
        data_type:        Kind of the data as DaqDataType (SAMPLE, CONT_WINDOW, EVENT_WINDOW, FEATURE, EVENT, CLASS or SYSTEM)
    """

    send_batch: bool
    sampling_rate: float
    num_channels: int
    num_samples: int
    head_cmd: int
    tail_cmd: int
    num_bytes_total: int
    bytes_sample: int
    is_signed: bool
    data_type: DaqDataType = DaqDataType.SAMPLE

    @property
    def data_shape(self) -> tuple:
        """Returning tuple with shape of the data array during data acquisition (channels, samples)"""
        if self.send_batch:
            return self.num_channels, self.num_samples
        else:
            return (self.num_channels,)

    @property
    def dtype_sample(self) -> str:
        """Returning string with numpy data type definition for each data sample during data acquisition"""
        datatype = "i" if self.is_signed else "u"
        return f"<{datatype}{self.bytes_sample}"

    @property
    def expected_bytes_without_crc(self) -> int:
        """Return expected number of bytes for a DAQ packet without CRC bytes.
        Layout assumed: head(1) + index(1) + timestamp(8) + data + tail(1)
        where data = num_channels * num_samples * bytes_sample
        """
        timestamp_bytes = 8 if not self.send_batch else 16
        data_bytes = self.num_channels * self.num_samples * self.bytes_sample
        return 3 + timestamp_bytes + data_bytes

    @property
    def crc_bytes(self) -> int:
        """Number of extra CRC bytes appended to the packet (0 or 2)."""
        extra = self.num_bytes_total - self.expected_bytes_without_crc
        return extra if extra == 2 else 0

    @property
    def has_crc(self) -> bool:
        """True when packet contains a 2-byte CRC at the end."""
        return self.crc_bytes == 2


@dataclass(frozen=True)
class ProcessingLayout:
    """Dataclass with the layout of the data blocks of the embedded processing (`processing_config` of the firmware)
    Attributes:
        in_channels:        Integer with number of channels of the input block
        in_samples:         Integer with number of samples per channel of the input block
        in_bytes_value:     Integer with number of bytes of one value of the input block
        out_channels:       Integer with number of channels of the output block
        out_samples:        Integer with number of samples per channel of the output block
        out_bytes_value:    Integer with number of bytes of one value of the output block
    """

    in_channels: int
    in_samples: int
    in_bytes_value: int
    out_channels: int
    out_samples: int
    out_bytes_value: int

    @property
    def in_block_bytes(self) -> int:
        """Number of bytes of one input block"""
        return self.in_channels * self.in_samples * self.in_bytes_value

    @property
    def out_block_bytes(self) -> int:
        """Number of bytes of one output block"""
        return self.out_channels * self.out_samples * self.out_bytes_value


@dataclass(frozen=True)
class DaqStreamDescription:
    """Dataclass describing one LSL outlet fed by a DAQ stream of the device
    Attributes:
        name:           String with the LSL stream name
        head_cmd:       Integer with the packet head byte identifying this stream on the wire
        sampling_rate:  Float with nominal sampling rate [Hz]
        channel_labels: List with label of each channel
        channel_units:  List with unit of each channel
        channel_layout: List with channel layout (spatial information)
        is_batch:       Boolean if the stream delivers chunks (batch mode) instead of single samples
    """

    name: str
    head_cmd: int
    sampling_rate: float
    channel_labels: list[str]
    channel_units: list[str]
    channel_layout: list[list[int]]
    is_batch: bool


@dataclass(frozen=True)
class SystemState:
    """Dataclass for handling the system state of the device
    Attributes:
        pins:       String with enabled GPIO pins (selection from MCU)
        system:     String with actual system state
        error:      String with the last error of the system (error_code_t of the firmware), "NOTHING" without an error
        runtime:    Float with actual execution runtime after last reset [sec.]
        clock:      Integer with System Clock [kHz]
        firmware:   String with a firmware version on board
        firmware_hash:  String with the hash (8 hex digits) of the C sources of the firmware without comments (version.h)
        board_id:   String with the unique ID (16 hex digits) of the board (flash chip)
        temp:       Float with temperature [°C] of the board
    """

    pins: str
    system: str
    error: str
    runtime: float
    clock: int
    firmware: str
    firmware_hash: str
    board_id: str
    temp: float


@dataclass(frozen=True)
class FlashInfos:
    """Dataclass for handling the information from Flash device
    Attributes:
        manu_id:    Manufacturer ID
        dev_id:     Device ID
        mem_type:   Memory Type
        capacity:   Capacity in bytes
        status:     Status Register
        pagesize:   Number of bytes in each page
        blocksize:  Number of bytes in each block
    """

    manu_id: int
    dev_id: int
    mem_type: int
    capacity: int
    status: int
    pagesize: int
    blocksize: int

    @property
    def num_pages(self) -> int:
        """Returning the number of pages in the flash device"""
        return self.capacity // self.pagesize

    @property
    def num_blocks(self) -> int:
        """Returning the number of blocks in the flash device"""
        return self.capacity // self.blocksize

    @property
    def num_pages_per_block(self) -> int:
        """Returning the number of pages in each block"""
        return self.blocksize // self.pagesize


def convert_pin_state(state: int, pin_list: list[str]) -> str:
    """Function for converting the pin state
    :param state:       Integer with pin state from MCU
    :param pin_list:    List with stings of pin names in right order, defined in the firmware
    :return:            String with pin state
    """
    if state == 0:
        return "NONE"
    else:
        ret_text = ""
        for idx, led in enumerate(pin_list):
            if state & (1 << idx):
                ret_text += f"{led}" if len(ret_text) == 0 else f"+{led}"
        if ret_text == "":
            raise ValueError("Translated pin state is undefined")
        return ret_text


def convert_system_state(state: int, state_list: list[str]) -> str:
    """Function for converting the pin state
    :param state:           Integer with pin state from MCU
    :param state_list:      List with stings of pin names in right order, defined in the firmware
    :return:                String with pin state
    """
    if not 0 <= state < len(state_list):
        raise ValueError(f"Invalid system state: {state}")
    return state_list[state]


def convert_system_error(error: int, error_list: list[str]) -> str:
    """Function for converting the error code of the system
    :param error:           Integer with error code (error_code_t) from MCU
    :param error_list:      List with strings of error code names in right order, defined in the firmware
    :return:                String with the name of the error code
    """
    if not 0 <= error < len(error_list):
        raise ValueError(f"Invalid error code: {error}")
    return error_list[error]


def convert_rp2_adc_value(raw: int) -> float:
    """Function for converting the RP2 ADC value from integer to float"""
    if raw >= 4095:
        val0 = 4095
    elif raw < 0:
        val0 = 0
    else:
        val0 = raw
    return val0 * 3.3 / 4095


def convert_rp2_temp_value(raw: int) -> float:
    """Function for converting the RP2 temperatur value from integer to float"""
    volt = convert_rp2_adc_value(raw)
    return 27 - (volt - 0.706) / 0.001721


def build_checksum(data: bytes) -> int:
    """Function for calculating the CRC-16-CCITT checksum for the given data bytes"""
    return sum(data) % 2**16


def build_crc16_ccitt(data: bytes) -> int:
    """Function for calculating the CRC-16-CCITT checksum for the given data bytes"""
    return binascii.crc_hqx(data, 0xFFFF)


def build_crc_excluding_endframe(packet: bytes, crc_len: int = 2, exclude_endframe: bool = True) -> int:
    """Compute CRC over packet excluding the CRC field and optionally excluding the end-frame byte.

    Typical layout assumed: <payload> | CRC (crc_len bytes, little-endian) | END_FRAME (1 byte)

    This function returns the CRC computed over the payload (i.e. everything before the CRC field
    and before the optional end-frame byte).
    :param packet: full packet bytes
    :param crc_len: length of CRC field in bytes (default 2)
    :param exclude_endframe: when True, assume final byte is an end-frame and exclude it
    :return: integer CRC value
    """
    if crc_len < 0:
        raise ValueError("crc_len must be non-negative")
    min_len = crc_len + (1 if exclude_endframe else 0)
    if len(packet) < min_len:
        raise ValueError("Packet too short to contain CRC and optional end-frame")
    crc_start = -min_len
    # payload is everything up to the CRC field
    payload = packet[:crc_start]
    return build_crc16_ccitt(payload)

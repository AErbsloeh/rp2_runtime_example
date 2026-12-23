import binascii
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path


def get_path_to_project(new_folder: str = "", max_levels: int = 5) -> Path:
    """Absolute path in the project folder (the one with pyproject.toml)
    :param new_folder:  Folder inside the project
    :param max_levels:  Levels to search upwards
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


class DaqDataType(IntEnum):
    SAMPLE = 0x00
    CONT_WINDOW = 0x01
    EVENT_WINDOW = 0x02
    FEATURE = 0x03
    EVENT = 0x04
    CLASS = 0x05
    SYSTEM = 0x06


@dataclass(frozen=True)
class DataAcquisitionConfig:
    """Configuration of one DAQ stream"""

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


@dataclass(frozen=True)
class ProcessingLayout:
    """Layout of the input and output block of the embedded processing"""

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
    """Description of one LSL outlet of a DAQ stream"""

    name: str
    head_cmd: int
    sampling_rate: float
    channel_labels: list[str]
    channel_units: list[str]
    channel_layout: list[list[int]]
    is_batch: bool


@dataclass(frozen=True)
class SystemState:
    """System state of the device, runtime in s, clock in kHz, temp in °C"""

    pins: str
    system: str
    error: str
    runtime: float
    clock: int
    firmware: str
    firmware_hash: str
    board_id: str
    temp: float


def convert_pin_state(state: int, pin_list: list[str]) -> str:
    """Names of the enabled pins"""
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
    """Name of the system state"""
    if not 0 <= state < len(state_list):
        raise ValueError(f"Invalid system state: {state}")
    return state_list[state]


def convert_system_error(error: int, error_list: list[str]) -> str:
    """Name of the error code"""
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


def build_crc16_ccitt(data: bytes) -> int:
    """Function for calculating the CRC-16-CCITT checksum for the given data bytes"""
    return binascii.crc_hqx(data, 0xFFFF)


def build_crc_excluding_endframe(packet: bytes) -> int:
    """CRC over the packet without its CRC field (2 bytes) and end byte"""
    return build_crc16_ccitt(packet[:-3])

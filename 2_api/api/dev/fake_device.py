"""Fake device and threads, so that DeviceAPI can be tested without hardware"""

from logging import getLogger
from typing import Any, TypeVar

from .._basics.device_base import DeviceBase
from .._basics.helper import DataAcquisitionConfig

Api = TypeVar("Api", bound=DeviceBase)


class FakeDevice:
    timeout: float = 0.0

    def fileno(self) -> int:
        return 42


class FakeThreads:
    """Records which threads are registered instead of starting them"""

    def __init__(self) -> None:
        self.registered: list[tuple[str, tuple, dict]] = []
        self.started = False
        self.plotted: tuple | None = None
        self.waited_for_recording = False

    def register(self, func, args, kwargs=None) -> None:
        self.registered.append((func.__name__, args, kwargs or {}))

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def wait_until_recording(self) -> None:
        self.waited_for_recording = True

    def lsl_stream_util(self) -> None:
        pass

    def lsl_stream_system(self) -> None:
        pass

    def lsl_stream_system_c(self) -> None:
        pass

    def lsl_process_stream(self) -> None:
        pass

    def lsl_record_stream(self) -> None:
        pass

    def lsl_plot_stream(self, plot_config=None, window_length=0.0) -> None:
        self.plotted = (plot_config, window_length)


def make_daq_config() -> DataAcquisitionConfig:
    """Configuration of one DAQ stream with two channels"""
    return DataAcquisitionConfig(
        send_batch=True,
        sampling_rate=500.0,
        num_channels=2,
        num_samples=16,
        head_cmd=0xA0,
        tail_cmd=0xFF,
        num_bytes_total=85,
        bytes_sample=2,
        is_signed=False,
    )


def make_fake_api(cls: type[Api]) -> tuple[Api, FakeThreads, FakeDevice, list]:
    """Creating an API object which is not connected to a device
    :param cls:     DeviceBase or a class which inherits from it
    :return:        API object, its fake threads and fake device and the list with the calls to the device
    """
    dut: Any = cls.__new__(cls)
    threads = FakeThreads()
    device = FakeDevice()
    calls: list = []

    dut._threads = threads
    dut._device = device
    dut._logger = getLogger(__name__)
    dut._plot_config = None
    dut._num_package_loss = 0
    dut._num_skipped_bytes = 0

    dut._update_daq_sampling_rate = lambda sampling_rate: calls.append(("rate", sampling_rate))
    dut._get_number_daq_tasks = lambda: 1
    dut.get_daq_characteristics = lambda sel_daq_tasks=0: make_daq_config()
    dut._write_without_feedback = lambda head, data=0: calls.append(("write", head, data))
    return dut, threads, device, calls

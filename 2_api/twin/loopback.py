from collections.abc import Callable

import numpy as np

from .digital_twin import DigitalTwin
from .streams import DeviceLoopback, ErrorMonitor, LslGenerator

DEVICE_STREAM = "McuEcho"
ERROR_STREAM = "McuError"


class LoopbackTest:
    """Test signal -> device and digital twin -> error between device and twin

    Args:
        twin (DigitalTwin): Twin, its source stream gets the test signal
        process (Callable): Gets one sample, returns the result of the device or None
        read_results (Callable): Returns [samples][channels] if the device answers in blocks, else None
        signal (Callable): Maps the time [s] to the values of the test signal
        sampling_rate (float): Sampling rate of the test signal
        realtime (bool, optional): False runs block by block as fast as the device answers
        block_samples (int, optional): Block size if not real time
    """

    def __init__(
        self,
        twin: DigitalTwin,
        process: Callable[[int], int | None],
        read_results: Callable[[], list[list[int]]] | None,
        signal: Callable[[np.ndarray], np.ndarray],
        sampling_rate: float,
        realtime: bool = True,
        block_samples: int = 64,
    ) -> None:
        source = twin.source_stream_name
        generator = LslGenerator(source, sampling_rate, signal, realtime=realtime)
        self._twin = twin
        self._loopback = DeviceLoopback(
            process=process,
            name_in=source,
            name_out=DEVICE_STREAM,
            label="MCU",
            read_results=read_results,
            realtime=realtime,
            generator=generator,
            block_samples=block_samples,
        )
        self._monitor = ErrorMonitor(
            name_device=DEVICE_STREAM,
            name_twin=twin.output_stream_name,
            name_out=ERROR_STREAM,
            realtime=realtime,
        )
        self._parts = (generator, twin, self._monitor, self._loopback)

    @property
    def mae(self) -> float:
        """Running mean absolute error between device and twin"""
        return self._monitor.mae

    @property
    def exception(self) -> Exception | None:
        """Error of the device loopback"""
        return self._loopback.exception

    def start(self) -> None:
        for part in self._parts:
            part.start()

    def stop(self) -> None:
        for part in reversed(self._parts):
            part.stop()

    def plot(self, window_sec: float = 10.0) -> None:
        """Live plot of signal, device, twin and error, blocks until the window is closed"""
        self._twin.plot(
            window_sec=window_sec,
            extra_streams=[(DEVICE_STREAM, "MCU", "LSB")],
            error_streams=[(ERROR_STREAM, "Error", "LSB")],
            title_info=lambda: f"MAE: {self.mae:.2f}",
        )

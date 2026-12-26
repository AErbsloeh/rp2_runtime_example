from collections.abc import Callable
from pathlib import Path
from time import monotonic, sleep
from typing import TYPE_CHECKING, cast

import numpy as np
from elasticai.fpga_testing import ConfigurationDUT, VerilogProtocol
from elasticai.fpga_testing.verilog_protocol import BITWIDTH_HEADER

from ..definitions import Commands, CommandsFPGA
from .basic_api import BasicAPI
from .daq.live_visualize import LivePlotterChannelConfig
from .helper import DaqDataType, DaqStreamDescription, DataAcquisitionConfig

if TYPE_CHECKING:
    # Only for the type, so the API can still be imported with an older version of the package
    from elasticai.fpga_testing import StatusDUT

NO_FPGA_MESSAGE = (
    "No FPGA is declared: set _has_fpga = True in DeviceAPI (api/device_api.py) if an FPGA is connected"
)


class DeviceBase(BasicAPI):
    """Functions which are the same for each device, settings and DAQ tasks are in DeviceAPI"""

    _has_fpga: bool = False
    _protocol: VerilogProtocol

    @property
    def has_fpga(self) -> bool:
        """Checking if the device has an FPGA (set with _has_fpga by the developer of the device)
        :return:    True if an FPGA is connected to the microcontroller
        """
        return self._has_fpga

    def apply_data(self, data: bytes | bytearray | np.ndarray) -> None:
        """Writing data into the input block of the processing (APPLY_DATA, no response)
        :param data:    Bytes or array in the layout of get_processing_layout()
        """
        if isinstance(data, np.ndarray):
            little_endian: np.dtype = data.dtype.newbyteorder("<")
            raw = np.ascontiguousarray(data, dtype=little_endian).tobytes()
        else:
            raw = bytes(data)
        num_payload = self._num_bytes_data - 1
        num_frames = -(-len(raw) // num_payload)
        if num_frames > 256:
            raise ValueError(
                f"{len(raw)} bytes need {num_frames} transmissions, the counter allows 256 ({256 * num_payload} bytes)"
            )
        for counter in range(num_frames):
            chunk = raw[counter * num_payload : (counter + 1) * num_payload].ljust(num_payload, b"\x00")
            frame = bytes([counter]) + chunk
            self._write_without_feedback(Commands.APPLY_DATA, int.from_bytes(frame, byteorder="little"))

    def process_data(self, data: int | bytes | bytearray | np.ndarray | None = None) -> None:
        """Starting the processing of the input block, the result comes with the DAQ stream of its output
        :param data:    Integer (first value of the block), bytes or array, None: block of apply_data()
        """
        if isinstance(data, (int, np.integer)):
            raw = int(data).to_bytes(self._num_bytes_data, byteorder="little", signed=True)
            num_bytes_value = self.get_processing_layout().in_bytes_value
            fill = b"\xff" if data < 0 else b"\x00"
            self.apply_data(raw[:num_bytes_value].ljust(num_bytes_value, fill))
        elif data is not None:
            self.apply_data(data)
        self._write_without_feedback(Commands.PROCESS_DATA)

    def read_processing_results(self, stream_index: int = -1, timeout: float = 0.05) -> list[list[int]]:
        """Reading the processing results from the DAQ stream, not while the DAQ threads run
        :param stream_index:    DAQ stream of the results, without the system stream (-1: last)
        :param timeout:         Time [s] to wait for the next packet
        :return:                [samples][channels] of all packets until the timeout
        """
        if not self._daq_streams:
            self._register_daq_streams(self.get_daq_configs())
        heads = [
            head for head, config in self._daq_streams.items() if config.data_type != DaqDataType.SYSTEM
        ]
        head_result = heads[stream_index]
        timeout_before = self._device.timeout
        self._device.timeout = timeout
        results: list[list[int]] = []
        try:
            while True:
                head, data, _ = self._thread_read_packet()
                if head is None:
                    break
                if head == head_result:
                    results.extend(data if self._daq_streams[head].send_batch else [data])
        finally:
            self._device.timeout = timeout_before
        return results

    def _prepare_daq_start(
        self,
        sampling_rate: float,
        stream_names: list[str] | None,
        do_plot: bool,
        create_default_layout: Callable[[], None],
    ) -> tuple[list[DataAcquisitionConfig], list[DaqStreamDescription]]:
        """Preparing the DAQ and the plot layout
        :param create_default_layout:   Defines the layout if there is no plot_config.json
        :return:                        Configurations and LSL descriptions of the DAQ streams
        """
        daq_configs, streams = self._prepare_daq(sampling_rate, stream_names)
        if do_plot:
            names = [stream.name for stream in streams]
            if self._ensure_plot_config(Path("plot_config.json"), create_default_layout):
                streams = self._build_streams(names, daq_configs)
        return daq_configs, streams

    def _register_device_stream(
        self,
        streams: list[DaqStreamDescription],
        daq_configs: list[DataAcquisitionConfig],
        use_c_reader: bool,
        require_consumers: bool,
    ) -> None:
        """Registering the thread which publishes the DAQ streams into LSL"""
        if use_c_reader:
            self._threads.register(
                func=self._threads.lsl_stream_system_c,
                args=(streams, daq_configs, self._device.fileno()),
                kwargs={
                    "require_consumers": require_consumers,
                    "on_finished": self._store_c_reader_stats,
                },
            )
        else:
            self._threads.register(
                func=self._threads.lsl_stream_system,
                args=(
                    streams,
                    self._thread_read_packet,
                ),
                kwargs={"require_consumers": require_consumers},
            )

    def _run_daq(
        self,
        daq_configs: list[DataAcquisitionConfig],
        do_record: bool,
        do_plot: bool,
        window_sec: float,
    ) -> None:
        """Starting the threads and the DAQ, with do_plot it returns after the window is closed"""
        rates = [config.sampling_rate for config in daq_configs if config.data_type != DaqDataType.SYSTEM]
        self._device.timeout = 2 / min(rates or [config.sampling_rate for config in daq_configs])
        self._threads.start()
        if do_record:
            try:
                self._threads.wait_until_recording()
            except Exception:
                self._threads.stop()
                raise
        self._write_without_feedback(Commands.START_DAQ)

        if do_plot:
            plot_config = cast(LivePlotterChannelConfig, self._plot_config)
            self._threads.lsl_plot_stream(plot_config=plot_config, window_length=window_sec)

    def _check_fpga(self) -> None:
        if not self.has_fpga:
            raise RuntimeError(NO_FPGA_MESSAGE)

    def fpga_set_power_state(self, state: bool) -> None:
        """Setting the power state of the FPGA
        :param state:    Boolean value with the state of the FPGA (true = enabled, false = disabled)
        """
        self._check_fpga()
        self._write_without_feedback(CommandsFPGA.FPGA_POWER_STATE, int(state))
        sleep(0.5)

    def fpga_do_program_reset(self) -> None:
        """Resetting the FPGA program state"""
        self._check_fpga()
        self._write_without_feedback(CommandsFPGA.FPGA_PROGRAM_CYCLE, 0)
        sleep(2)

    def fpga_do_logic_reset(self, num_iterations: int = 1) -> None:
        """Do logic reset of the FPGA content
        :param num_iterations:      Integer with the number of iterations of the reset
        """
        self._check_fpga()
        if num_iterations < 1 or num_iterations > 255:
            raise ValueError("Number of iterations must be greater than [0, 256)!")
        self._write_without_feedback(CommandsFPGA.FPGA_LOGIC_RESET, num_iterations)
        sleep(0.1)

    def fpga_toggle_led(self) -> None:
        """Toggling the LED of the FPGA"""
        self._check_fpga()
        self.fpga_send_frame(self._protocol.toggle_led())

    def fpga_control_led(self, state: bool) -> None:
        """Controlling the LED of the FPGA
        :param:     State of the LED
        """
        self._check_fpga()
        self.fpga_send_frame(self._protocol.set_led(state))

    def fpga_send_frame(self, data: bytes) -> bytes:
        """Sending one frame to the FPGA and receiving one frame, see fpga_transfer_data() for several frames
        :param data:    Bytes of the frame
        :return:        Bytes with the frame from the FPGA
        """
        self._check_fpga()
        num_bytes = self._protocol.num_bytes
        if max(len(data), num_bytes) > self._num_bytes_data:
            raise ValueError(f"A frame to the FPGA can have at most {self._num_bytes_data} bytes")
        answer = self._write_with_feedback(
            head=CommandsFPGA.FPGA_RXTX_DATA,
            data=int.from_bytes(bytes=data, byteorder="big", signed=False),
            size=1 + self._num_bytes_data,
        )
        return answer[:num_bytes]

    def fpga_transfer_data(self, data: bytes) -> bytes:
        """Sending several frames of the SPI middleware, the firmware transfers one frame with each call
        :param data:    Bytes with complete frames
        :return:        Bytes with the data from the FPGA (same number as sent)
        """
        if len(data) % self._protocol.num_bytes:
            raise ValueError(f"The data has to consist of frames with {self._protocol.num_bytes} bytes")
        return b"".join(self.fpga_send_frame(frame) for frame in self._protocol.split(data))

    def fpga_select_dut(self, index: int) -> None:
        """Selecting the DUT (device under test) of the FPGA design, 0 = no DUT, 1 = first DUT (e.g. echo)
        :param index:   Integer with the number of the DUT
        """
        self.fpga_send_frame(self._protocol.select_dut(index))

    def fpga_write_data(self, adr: int, data: int) -> None:
        """Writing data into the selected DUT (the DUT takes it with fpga_start_test())
        :param adr:     Integer with the address in the DUT
        :param data:    Integer with the data (unsigned)
        """
        self.fpga_send_frame(self._protocol.write(adr, data))

    def fpga_start_test(self) -> None:
        """Starting the selected DUT with the written data (trigger), ignored by the FPGA while the DUT is busy"""
        self.fpga_send_frame(self._protocol.trigger())

    def fpga_stop_test(self) -> None:
        """Stopping the selected DUT, which resets it (write its data again before the next start)"""
        self.fpga_send_frame(self._protocol.stop())

    def fpga_get_status(self) -> "StatusDUT":
        """Reading the status of the selected DUT
        :return:    StatusDUT of elasticai.fpga_testing (is_busy, is_done, is_overflow, is_mod_ready, num_results)
        """
        requests = self._protocol.split(self._protocol.status_request(num_delay=0))
        answers = b"".join(self._fpga_request(frame) for frame in requests)
        return self._protocol.decode_status(answers, num_delay=0)

    def fpga_wait_until_ready(self, timeout: float = 1.0) -> "StatusDUT":
        """Waiting until the selected DUT is not busy anymore
        :param timeout: Longest time in seconds
        :return:        Last status, is_done is False if the run has no result
        """
        end = monotonic() + timeout
        while (status := self.fpga_get_status()).is_busy:
            if monotonic() > end:
                raise TimeoutError(f"The DUT is still busy after {timeout} s")
        return status

    def fpga_read_data(self, adr: int) -> int:
        """Reading the output of the selected DUT
        :param adr:     Integer with the address in the DUT
        :return:        Integer with the data (unsigned)
        """
        return self._protocol.parse(self._fpga_request(self._protocol.read(adr)))

    def fpga_read_header(self) -> ConfigurationDUT:
        """Reading the header information of the selected DUT (ID, type, number and bitwidth of inputs and outputs)
        and the clock cycles of its last run
        :return:    ConfigurationDUT of elasticai.fpga_testing
        """
        words = range(BITWIDTH_HEADER // self._protocol.bitwidth_data)
        answers = b"".join(self._fpga_request(self._protocol.header(adr)) for adr in reversed(words))
        return self._protocol.decode_header(bytes(2 * self._protocol.num_bytes) + answers)

    def _fpga_request(self, frame: bytes) -> bytes:
        """Sending a request and getting its answer with a second transmission without any effect
        :param frame:   Bytes of a read or header frame
        :return:        Bytes of the answer frame
        """
        self.fpga_send_frame(frame)
        answer = self.fpga_send_frame(self._protocol.empty())
        shift = self._protocol.bitwidth_data
        if int.from_bytes(answer, "big") >> shift != int.from_bytes(frame, "big") >> shift:
            raise RuntimeError(
                f"Wrong answer of the FPGA middleware: {answer.hex()} (request {frame.hex()})"
            )
        return answer

from pathlib import Path
from time import sleep
from typing import cast

import numpy as np
from elasticai.fpga_testing import ConfigurationDUT, VerilogProtocol
from elasticai.fpga_testing.verilog_protocol import BITWIDTH_HEADER

from .definitions import Commands, CommandsFPGA, DaqDataType
from .src._basic_api import BasicAPI
from .src._helper import (
    DataAcquisitionConfig,
    get_path_to_project,
)
from .src._live_visualize import LivePlotterChannelConfig

NO_FPGA_MESSAGE = (
    "No FPGA is declared: set _has_fpga = True in DeviceAPI (api/mcu_api.py) if an FPGA is connected"
)


class DeviceAPI(BasicAPI):
    _has_fpga: bool = False  # set to True by the developer of the device if an FPGA is connected
    _protocol = VerilogProtocol(bitwidth_data=16, bitwidth_adr=6)  # frame of spi_middleware.v
    __daq_config: DataAcquisitionConfig

    @property
    def has_fpga(self) -> bool:
        """Checking if the device has an FPGA (set with _has_fpga by the developer of the device)
        :return:    True if an FPGA is connected to the microcontroller
        """
        return self._has_fpga

    def apply_data(self, data: bytes | bytearray | np.ndarray) -> None:
        """Writing data into the input block of the embedded processing (command APPLY_DATA, no response)
        Each transmission has a counter (first data byte, index of the transmission) and the next bytes of the block, so the
        device puts the bytes to the right position even if a transmission is lost. The bytes are in the order of the block (little
        endian values, channels and samples as in the DAQ streams). An array is sent as it is in memory (C order), so its shape and
        data type have to match the layout of `get_processing_layout`. Bytes which are not applied are 0, bytes behind the end of the
        block are dropped. The processing starts with `process_data`
        :param data:    Bytes or array with the content of the input block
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
        """Handing the input block of the device to the processing function (`run_sequential` in the firmware)
        The device sends no response, the result is part of the DAQ stream of the processing output (`data1`). Read it with
        `read_processing_results` (or from the LSL stream `data1` while the DAQ runs).
        The block is 0 after each call, so it has to be applied again for the next call
        :param data:    None to process the block of `apply_data`; an integer goes into the first value of the block (signed 24 bit,
                        cut to the bytes of one value of the input block, the rest is 0); bytes or an array are applied with
                        `apply_data` first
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
        """Reading the results of the embedded processing from the DAQ stream of the processing output (`daq_out` in the firmware)
        The device sends the results block by block (e.g. 32 samples per packet), so the values of several `process_data` calls
        arrive together and later. The packets of other streams are dropped. It reads the device itself, so do not use it while the
        DAQ threads of `start_daq` read the device (in this case use the LSL stream of the DAQ stream, e.g. `data1`)
        :param stream_index:    Index of the DAQ stream with the results in firmware order, without the system stream
                                (DaqDataType.SYSTEM) (-1: last stream)
        :param timeout:         Time in seconds to wait for the next packet
        :return:                List with [samples][channels] of all packets received until the timeout (empty without data)
        """
        if not self._daq_streams:
            num_streams = self._get_number_daq_tasks()
            self._register_daq_streams([self.get_daq_characteristics(idx) for idx in range(num_streams)])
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

    def start_daq(
        self,
        sampling_rate: float,
        window_sec: float = 30.0,
        do_plot: bool = True,
        do_record: bool = True,
        do_process: bool = True,
        folder_name: str = "runs",
        stream_names: list[str] | None = None,
        use_c_reader: bool = False,
    ) -> None:
        """Changing the state of the DAQ with starting it
        :param sampling_rate:   Float with sampling rate [Hz]
        :param do_plot:         True to plot the data in real-time
        :param do_record:       True to record all LSL streams (raw DAQ streams, processed stream and utilization) to a HDF5 file
        :param do_process:      True to publish the processed LSL stream (of the first DAQ stream)
        :param window_sec:      Floating value with window length [in seconds] for live plotting
        :param folder_name:     String with folder name to save data in project folder
        :param stream_names:    List with LSL names for each DAQ stream of the device (in firmware order)
                                Default: ["data0", "data1", "data2", ...]
        :param use_c_reader:    True to read the device, decode the packets and push them into LSL with the C reader
                                (c_reader, POSIX only, compiled on first use) instead of the Python reader thread
        :return:                None
        """
        daq_configs, streams = self._prepare_daq(sampling_rate, stream_names)
        stream_names = [stream.name for stream in streams]
        self.__daq_config = daq_configs[0]
        if do_plot:
            if self._ensure_plot_config(
                Path("plot_config.json"), lambda: self._setup_default_plot_layout(do_process)
            ):
                streams = self._build_streams(stream_names, daq_configs)
        default_filt = self._build_stream_descriptions(["filt"], daq_configs[:1])[0]
        filt_labels, filt_units, filt_layout = self._get_stream_metadata(
            "filt", default_filt.channel_labels, default_filt.channel_units, default_filt.channel_layout
        )

        stream_idx = 0
        source_stream = stream_names[0]
        output_stream = source_stream

        if do_record:
            self._threads.register(func=self._threads.lsl_stream_util, args=(stream_idx, "util"))
            stream_idx += 1

        require_system_consumers = do_process or do_record or do_plot
        if use_c_reader:
            self._threads.register(
                func=self._threads.lsl_stream_system_c,
                args=(stream_idx, streams, daq_configs, self._device.fileno()),
                kwargs={
                    "require_consumers": require_system_consumers,
                    "on_finished": self._store_c_reader_stats,
                },
            )
        else:
            self._threads.register(
                func=self._threads.lsl_stream_system,
                args=(
                    stream_idx,
                    streams,
                    self._thread_read_packet,
                ),
                kwargs={"require_consumers": require_system_consumers},
            )
        stream_idx += 1

        if do_process:
            output_stream = "filt"
            require_process_consumers = do_record or do_plot
            self._threads.register(
                func=self._threads.lsl_process_stream,
                args=(
                    stream_idx,
                    source_stream,
                    output_stream,
                    self.__daq_config.num_samples,
                    self.__process_stream_init,
                    self.__process_stream_func,
                ),
                kwargs={
                    "require_consumers": require_process_consumers,
                    "channel_labels": filt_labels,
                    "channel_units": filt_units,
                    "channel_layout": filt_layout,
                },
            )
            stream_idx += 1

        if do_record:
            record_names = [output_stream]
            if do_process:
                record_names.append(source_stream)
            record_names += [*stream_names[1:], "util"]
            path2data = get_path_to_project(new_folder=folder_name)
            self._threads.register(
                func=self._threads.lsl_record_stream,
                args=(stream_idx, record_names, path2data),
            )
            stream_idx += 1

        # the slow system stream (one packet every few seconds) does not set the read timeout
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
            plot_config = cast(LivePlotterChannelConfig, self._plot_config)  # set by _ensure_plot_config
            self._threads.lsl_plot_stream(plot_config=plot_config, window_length=window_sec)

    def _setup_default_plot_layout(self, do_process: bool) -> None:
        self.setup_live_plotter(plot_titles=[["plot1", "plot2"], [None, "plot3"]])
        self.add_plot_channel(
            lsl_stream_name="data0",
            channel_name="CH0 Raw",
            channel_unit="LSB",
            curve_color="r",
            position=(0, 0),
            stream_channel_idx=0,
        )
        self.add_plot_channel(
            lsl_stream_name="data0",
            channel_name="CH0 Temp",
            channel_unit="LSB",
            curve_color="b",
            position=(1, 1),
            stream_channel_idx=1,
        )
        self.add_plot_channel(
            lsl_stream_name="data1",
            channel_name="CH1 Raw",
            channel_unit="LSB",
            curve_color="g",
            position=(0, 1),
            stream_channel_idx=0,
        )
        if do_process:
            self.add_plot_channel(
                lsl_stream_name="filt",
                channel_name="CH0 Filtered",
                channel_unit="LSB",
                curve_color="g",
                position=(0, 0),
                stream_channel_idx=0,
            )

    def __process_stream_init(self, sampling_rate: float) -> None:
        pass

    def __process_stream_func(self, data_in: list) -> list:
        data_out = list()
        for data in data_in:
            dat = [(65535 - data[0]), data[1]]
            data_out.append(dat)
        return data_out

    # ---------------------------------------------------------------- FPGA (only for devices with has_fpga)
    # With open() and close() of the device, is_active and transfer() make this class a handler for
    # InterfaceRunner of elasticai.fpga_testing (on-device tests of the FPGA design)
    def _check_fpga(self) -> None:
        if not self.has_fpga:
            raise RuntimeError(NO_FPGA_MESSAGE)

    def set_fpga_power_state(self, state: bool) -> None:
        """Setting the power state of the FPGA
        :param state:    Boolean value with the state of the FPGA (true = enabled, false = disabled)
        :return:        None
        """
        self._check_fpga()
        self._write_without_feedback(CommandsFPGA.FPGA_POWER_STATE, int(state))
        sleep(0.5)

    def fpga_do_program_reset(self) -> None:
        """Resetting the FPGA program state
        :return:    None
        """
        self._check_fpga()
        self._write_without_feedback(CommandsFPGA.FPGA_PROGRAM_CYCLE, 0)
        sleep(2)

    def fpga_do_logic_reset(self, num_iterations: int = 1) -> None:
        """Do logic reset of the FPGA content
        :param num_iterations:      Integer with the number of iterations of the reset
        :return:                    None
        """
        self._check_fpga()
        if num_iterations < 1 or num_iterations > 255:
            raise ValueError("Number of iterations must be greater than [0, 256)!")
        self._write_without_feedback(CommandsFPGA.FPGA_LOGIC_RESET, num_iterations)
        sleep(0.1)

    def fpga_toggle_led(self) -> None:
        """Toggling the LED of the FPGA
        :return:    None
        """
        self._check_fpga()
        self.fpga_send_data(self._protocol.toggle_led())

    def fpga_control_led(self, state: bool) -> None:
        """Controlling the LED of the FPGA
        :param:     State of the LED
        :return:    None
        """
        self._check_fpga()
        self.fpga_send_data(self._protocol.set_led(state))

    def fpga_send_data(self, data: bytes) -> bytes:
        """Instruction to send data from host computer to the FPGA and return data.
        :param data:    Bytes with data content to the FPGA
        :return:        Bytes with data from the FPGA
        """
        self._check_fpga()
        num_bytes = self._protocol.num_bytes
        if max(len(data), num_bytes) > self._num_bytes_data:
            raise ValueError(f"A frame to the FPGA can have at most {self._num_bytes_data} bytes")
        answer = self._write_with_feedback(
            head=CommandsFPGA.FPGA_RXTX_DATA,
            data=int.from_bytes(bytes=data, byteorder="big", signed=False),
            size=1 + self._num_bytes_data,  # the firmware always sends all bytes back
        )
        return answer[:num_bytes]  # the answer of the FPGA comes first

    def transfer(self, data: bytes) -> bytes:
        """Sending several frames of the SPI middleware, the firmware transfers one frame with each call
        :param data:    Bytes with complete frames
        :return:        Bytes with the data from the FPGA (same number as sent)
        """
        if len(data) % self._protocol.num_bytes:
            raise ValueError(f"The data has to consist of frames with {self._protocol.num_bytes} bytes")
        return b"".join(self.fpga_send_data(frame) for frame in self._protocol.split(data))

    def fpga_select_dut(self, index: int) -> None:
        """Selecting the DUT (device under test) of the FPGA design, 0 = no DUT, 1 = first DUT (e.g. echo)
        :param index:   Integer with the number of the DUT
        :return:        None
        """
        self.fpga_send_data(self._protocol.select_dut(index))

    def fpga_write_data(self, adr: int, data: int) -> None:
        """Writing data into the selected DUT (the DUT takes it with fpga_start_test())
        :param adr:     Integer with the address in the DUT
        :param data:    Integer with the data (unsigned)
        :return:        None
        """
        self.fpga_send_data(self._protocol.write(adr, data))

    def fpga_start_test(self) -> None:
        """Starting the selected DUT with the written data (trigger)
        :return:    None
        """
        self.fpga_send_data(self._protocol.trigger())

    def fpga_read_data(self, adr: int) -> int:
        """Reading the output of the selected DUT
        :param adr:     Integer with the address in the DUT
        :return:        Integer with the data (unsigned)
        """
        return self._protocol.parse(self._fpga_request(self._protocol.read(adr)))

    def fpga_read_header(self) -> ConfigurationDUT:
        """Reading the header information of the selected DUT (ID, type, number and bitwidth of inputs and outputs)
        :return:    ConfigurationDUT of elasticai.fpga_testing
        """
        words = range(BITWIDTH_HEADER // self._protocol.bitwidth_data)
        answers = b"".join(self._fpga_request(self._protocol.header(adr)) for adr in reversed(words))
        # decode_header() expects the answer to header_request(), which has two frames in front of the header words
        return self._protocol.decode_header(bytes(2 * self._protocol.num_bytes) + answers)

    def _fpga_request(self, frame: bytes) -> bytes:
        """Sending a request and getting its answer with a second transmission without any effect
        :param frame:   Bytes of a read or header frame
        :return:        Bytes of the answer frame
        """
        self.fpga_send_data(frame)
        answer = self.fpga_send_data(self._protocol.empty())
        shift = self._protocol.bitwidth_data  # the answer repeats command and address of the request
        if int.from_bytes(answer, "big") >> shift != int.from_bytes(frame, "big") >> shift:
            raise RuntimeError(
                f"Wrong answer of the FPGA middleware: {answer.hex()} (request {frame.hex()})"
            )
        return answer

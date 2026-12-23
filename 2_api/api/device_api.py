from elasticai.fpga_testing import VerilogProtocol

from ._basics.device_base import DeviceBase
from ._basics.helper import get_path_to_project


class DeviceAPI(DeviceBase):
    """Access to the device: its settings and the LSL streams and tasks of the DAQ"""

    _has_fpga: bool = False
    _protocol = VerilogProtocol(bitwidth_data=16, bitwidth_adr=6)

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
        """Starting the DAQ
        :param sampling_rate:   Sampling rate [Hz]
        :param window_sec:      Window length of the live plot [s]
        :param do_plot:         Live plot of the data
        :param do_record:       Record all LSL streams into a HDF5 file
        :param do_process:      Publish the processed stream of the first DAQ stream
        :param folder_name:     Folder of the recordings in the project
        :param stream_names:    LSL names of the DAQ streams, default: data0, data1, ...
        :param use_c_reader:    Read the device with the C reader (POSIX only)
        """
        daq_configs, streams = self._prepare_daq_start(
            sampling_rate, stream_names, do_plot, lambda: self._setup_default_plot_layout(do_process)
        )
        stream_names = [stream.name for stream in streams]
        source_stream = stream_names[0]
        output_stream = source_stream
        if do_record:
            self._threads.register(func=self._threads.lsl_stream_util, args=("util",))

        require_system_consumers = do_process or do_record or do_plot
        self._register_device_stream(streams, daq_configs, use_c_reader, require_system_consumers)

        if do_process:
            output_stream = "filt"
            filt = self._build_streams(["filt"], daq_configs[:1])[0]
            require_process_consumers = do_record or do_plot
            self._threads.register(
                func=self._threads.lsl_process_stream,
                args=(
                    source_stream,
                    output_stream,
                    daq_configs[0].num_samples,
                    self.__process_stream_init,
                    self.__process_stream_func,
                ),
                kwargs={
                    "require_consumers": require_process_consumers,
                    "channel_labels": filt.channel_labels,
                    "channel_units": filt.channel_units,
                    "channel_layout": filt.channel_layout,
                },
            )

        if do_record:
            record_names = [output_stream]
            if do_process:
                record_names.append(source_stream)
            record_names += [*stream_names[1:], "util"]
            path2data = get_path_to_project(new_folder=folder_name)
            self._threads.register(
                func=self._threads.lsl_record_stream,
                args=(record_names, path2data),
            )

        self._run_daq(daq_configs, do_record, do_plot, window_sec)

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

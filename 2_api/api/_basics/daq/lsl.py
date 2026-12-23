import sys
from collections.abc import Callable
from datetime import datetime
from logging import Logger, getLogger
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic, sleep

import numpy as np
import pylsl
from h5py import File
from psutil import cpu_percent, virtual_memory
from pylsl import StreamInfo, StreamInlet, StreamOutlet, proc_threadsafe, resolve_bypred
from pyqtgraph.Qt import QtWidgets
from tqdm import tqdm

from api._basics.daq.daq_reader import CDaqReader
from api._basics.daq.live_visualize import LivePlotter, LivePlotterChannelConfig
from api._basics.helper import DaqStreamDescription, DataAcquisitionConfig
from api.data_api import DataAPI, StreamRecording


def numpy_to_lsl_format(dtype: type | np.dtype) -> int:
    """Getting the LSL channel format (cf_*) that fits to a NumPy data type
    :param dtype:   NumPy data type (e.g. np.float32 or np.dtype("int16"))
    :return:        Integer with LSL datatype format cf_*
    """
    if np.issubdtype(dtype, np.float32):
        return pylsl.cf_float32
    if np.issubdtype(dtype, np.floating):
        return pylsl.cf_double64
    if np.issubdtype(dtype, np.int8):
        return pylsl.cf_int8
    if np.issubdtype(dtype, np.int16):
        return pylsl.cf_int16
    if np.issubdtype(dtype, np.int32):
        return pylsl.cf_int32
    if np.issubdtype(dtype, np.integer):
        return pylsl.cf_int64
    raise ValueError(f"No LSL datatype format available for {dtype}")


class ThreadLSL:
    _logger: Logger
    _event: Event
    _recording_ready: Event
    _lock: Lock
    _thread: list[Thread]
    _exception: Queue
    _thread_active: list[int]
    _is_active: bool
    _num_missed: int = 0
    _plotter: LivePlotter | None = None

    def __init__(self) -> None:
        """Class for managing all threads for the LSL data processing"""
        self._logger = getLogger(__name__)
        self._event = Event()
        self._recording_ready = Event()
        self._lock = Lock()
        self._exception = Queue()
        self._release_threads()

    @property
    def is_alive(self) -> bool:
        """Returning the state of all threads if they are alive"""
        if len(self._thread) == 0:
            return False
        else:
            return all([thread.is_alive() for thread in self._thread])

    @property
    def is_running(self) -> bool:
        """Returning the state of the thread handler if DAQ is running"""
        return self._event.is_set() and self._is_active

    @staticmethod
    def _get_h5_format(mode: int) -> str:
        """Formatting a mode into string"""
        match mode:
            case pylsl.cf_float32:
                return "float32"
            case pylsl.cf_double64:
                return "float64"
            case pylsl.cf_string:
                return "string"
            case pylsl.cf_int32:
                return "int32"
            case pylsl.cf_int16:
                return "int16"
            case pylsl.cf_int8:
                return "int8"
            case pylsl.cf_int64:
                return "int64"
            case _:
                raise ValueError("Unknown LSL datatype format")

    def register(self, func, args: tuple | list = (), kwargs: dict | None = None) -> None:
        """Registering a function for its own thread, it gets its heartbeat index as first argument"""
        if not len(self._thread):
            self._thread = [Thread(target=self._thread_watchdog_heartbeat, args=(), daemon=True)]
            self._logger.debug("Registering thread: heartbeat")
        args = (len(self._thread) - 1, *args)
        self._thread.append(Thread(target=self._run_thread, args=(func, args, kwargs or {}), daemon=True))
        self._logger.debug(f"Registering thread: {func.__name__}")

    def _run_thread(self, func, args, kwargs: dict) -> None:
        try:
            func(*args, **kwargs)
        except Exception as e:
            self._logger.error(f"Thread {func.__name__} stopped with error: {e!r}")
            with self._lock:
                self._exception.put(e)

    def start(self) -> None:
        """Starting all threads including heartbeat watchdog in own thread"""
        self._thread_active = list()
        self._recording_ready.clear()
        if len(self._thread) < 2:
            raise AssertionError("No threads registered")
        else:
            self._thread_active = [False for _ in self._thread[1:]]
            self._logger.debug("Enabled boolean array for all threads")
            self._num_missed = 0
            self._is_active = True
            self._event.set()
            for idx, p in enumerate(self._thread):
                p.start()
            self._logger.debug("Enabling all LSL threads")
            sleep(0.2)

    def wait_until_recording(self, timeout: float = 30.0) -> None:
        """Waiting until the recording is connected to all its streams
        :param timeout: Maximum waiting time [s]
        """
        deadline = monotonic() + timeout
        while not self._recording_ready.wait(timeout=0.05):
            self._check_exception()
            if monotonic() > deadline:
                raise TimeoutError("The recording did not connect to the LSL streams")

    def stop(self) -> None:
        """Stopping all threads and waiting for shutdown all threads"""
        self._event.clear()
        for p in self._thread:
            p.join(timeout=30.0)
        self._release_threads()
        self._logger.debug("Disabling all LSL threads")

    @staticmethod
    def _to_str_list(values: list | str | None, length: int) -> list[str]:
        if not values:
            return [""] * length
        if isinstance(values, str):
            return [values] * length
        return [str(val) if val is not None else "" for val in values]

    @staticmethod
    def _get_number_stream_samples(sampling_rate: float) -> int:
        return int(sampling_rate / 50) if sampling_rate > 500.0 else 10

    def _check_exception(self) -> None:
        """Function for checking if any exception information is available from any thread and return it"""
        try:
            exc = self._exception.get_nowait()
        except Empty:
            pass
        else:
            raise exc

    def wait_for_seconds(self, wait_time_sec: float) -> None:
        """Waiting routine during start and stop of DAQ and returning errors if happens
        :param wait_time_sec:   Time to wait for a second
        """
        sleep(1.0)
        for _ in tqdm(range(int(wait_time_sec))):
            if self._is_active:
                self._check_exception()
                sleep(1.0)
            else:
                raise RuntimeError(f"One thread is shutdown [{self._is_active}] - {self._thread_active}")
        self._check_exception()

    def _establish_lsl_outlet(
        self,
        idx: int,
        lsl_name: str,
        lsl_type: str,
        sampling_rate: float,
        channel_num: int,
        channel_labels: list[str],
        channel_units: list[str],
        channel_layout: list[list[int]] | list[int] | list[str],
        channel_type: int = pylsl.cf_int16,
        check_for_consumers: bool = False,
    ) -> StreamOutlet:
        info = StreamInfo(
            name=lsl_name,
            type=lsl_type,
            channel_count=channel_num,
            nominal_srate=sampling_rate,
            channel_format=channel_type,
            source_id=f"{lsl_name}_uid",
        )
        info.set_channel_labels(channel_labels)
        if len(channel_layout) > 0 and all(isinstance(val, str) for val in channel_layout):
            info.set_channel_types([str(val) for val in channel_layout])
        else:
            info.set_channel_types(str(list(channel_layout)))
        units: list[str | int] = [*channel_units]
        info.set_channel_units(units)

        outlet = StreamOutlet(info)
        self._logger.debug(f"LSL outlet ({lsl_name}, {idx}): {outlet.get_info()}")
        if check_for_consumers:
            if not outlet.wait_for_consumers(timeout=10.0):
                raise ConnectionError("no consumers available")
        self._logger.debug(f"LSL outlet ({lsl_name}, {idx}): running")
        return outlet

    def _establish_lsl_inlet(self, name: str, timeout: float = 10.0) -> StreamInlet:
        info = resolve_bypred(predicate=f"name='{name}'", minimum=1, timeout=timeout)
        if not info:
            raise ValueError(f"LSL stream with {name} not found")
        inlet = StreamInlet(
            info=info[0], max_buflen=60, max_chunklen=1024, recover=True, processing_flags=proc_threadsafe
        )
        self._logger.debug(f"LSL inlet ({name}): {info}")
        return inlet

    def _release_threads(self) -> None:
        self._thread = []
        self._thread_active = []
        self._is_active = False

    def _thread_watchdog_heartbeat(self) -> None:
        while self._event.is_set() and self._is_active:
            check_alive = all([thread.is_alive() for thread in self._thread[1:]])
            try:
                with self._lock:
                    self._logger.debug(f"LSL thread feedback: {self._thread_active}")
                    checker = all(self._thread_active)
                    for i, _ in enumerate(self._thread_active):
                        self._thread_active[i] = False
                if check_alive and checker:
                    self._num_missed = 0
                else:
                    self._num_missed += 1
                    self._logger.debug(f"Detected missed package: {self._num_missed}")
                if self._num_missed >= 5:
                    self._is_active = False
                    self._logger.debug("Disabling LSL threads")
            except Exception as e:
                with self._lock:
                    self._exception.put(e)
            sleep(2.0)

    def lsl_stream_file(
        self,
        stim_idx: int,
        name: str,
        path2data: str,
        name_type: str,
        file_index: int = -1,
        format: int = pylsl.cf_int16,
    ) -> None:
        """Publishing the content of a data file as LSL stream (mock of the DAQ)"""
        path0 = Path(path2data)
        if not path0.exists():
            raise AttributeError("File is not available")
        reader = DataAPI(path2data=path0)
        reader.select_file(file_index)
        data: StreamRecording = reader.get_data(name_type)

        outlet = self._establish_lsl_outlet(
            idx=stim_idx,
            lsl_name=name,
            lsl_type="mock_daq",
            channel_units=data.units,
            sampling_rate=float(data.sampling_rate),
            channel_labels=data.label,
            channel_layout=data.layout,
            channel_num=int(data.num_channels),
            channel_type=format,
            check_for_consumers=False,
        )

        while self._event.is_set() and self._is_active:
            try:
                for stime, sdata in zip(data.time, data.data.T):
                    if not self._event.is_set():
                        break
                    with self._lock:
                        self._thread_active[stim_idx] = outlet.have_consumers()
                    outlet.push_sample(x=sdata.tolist(), timestamp=stime, pushthrough=True)
                    sleep(1 / data.sampling_rate)
            except Exception as e:
                with self._lock:
                    self._exception.put(e)
        with self._lock:
            self._thread_active[stim_idx] = False

    def _establish_daq_outlets(
        self, stim_idx: int, streams: list[DaqStreamDescription], channel_type: int
    ) -> list[StreamOutlet]:
        return [
            self._establish_lsl_outlet(
                idx=stim_idx,
                lsl_name=stream.name,
                lsl_type="stream_daq",
                sampling_rate=stream.sampling_rate,
                channel_num=len(stream.channel_labels),
                channel_labels=stream.channel_labels,
                channel_units=stream.channel_units,
                channel_layout=stream.channel_layout,
                channel_type=channel_type,
                check_for_consumers=False,
            )
            for stream in streams
        ]

    @staticmethod
    def _has_consumers(outlets: list[StreamOutlet]) -> bool:
        return any(outlet.have_consumers() for outlet in outlets)

    def _wait_for_consumers(self, outlets: list[StreamOutlet], timeout: float) -> None:
        deadline = monotonic() + timeout
        while not self._has_consumers(outlets):
            if monotonic() > deadline:
                raise ConnectionError("no consumers available")
            sleep(0.05)

    def lsl_stream_system(
        self,
        stim_idx: int,
        streams: list[DaqStreamDescription],
        daq_func,
        format: int = pylsl.cf_int32,
        require_consumers: bool = True,
        consumer_timeout: float = 10.0,
    ) -> None:
        """Reading the device and publishing each DAQ stream as LSL outlet
        :param stim_idx:    Index in the heartbeat array
        :param streams:     Descriptions of the LSL outlets
        :param daq_func:    Returns (head_cmd, data, timestamp) of the next packet, (None, [], None) on timeout
        """
        created = self._establish_daq_outlets(stim_idx, streams, format)
        outlets = {stream.head_cmd: (outlet, stream.is_batch) for stream, outlet in zip(streams, created)}
        if require_consumers:
            self._wait_for_consumers(created, consumer_timeout)

        while self._event.is_set() and self._is_active:
            try:
                head, data, tb = daq_func()
                if head is None or not data or tb is None:
                    continue
                outlet, is_batch = outlets[head]
                if is_batch:
                    if len(tb) != len(data):
                        continue
                    outlet.push_chunk(x=data, timestamp=tb, pushthrough=True)
                else:
                    outlet.push_sample(x=data, timestamp=tb, pushthrough=True)
                with self._lock:
                    self._thread_active[stim_idx] = (not require_consumers) or self._has_consumers(
                        created
                    )
            except Exception as e:
                with self._lock:
                    self._exception.put(e)
        with self._lock:
            self._thread_active[stim_idx] = False

    def lsl_stream_system_c(
        self,
        stim_idx: int,
        streams: list[DaqStreamDescription],
        configs: list[DataAcquisitionConfig],
        fd: int,
        require_consumers: bool = True,
        consumer_timeout: float = 10.0,
        on_finished=None,
        poll_interval: float = 0.1,
    ) -> None:
        """Like lsl_stream_system, but a C thread (c_reader) reads the device and pushes into LSL"""
        outlets = self._establish_daq_outlets(stim_idx, streams, pylsl.cf_int32)

        reader: CDaqReader | None = None
        try:
            reader = CDaqReader.from_pylsl(configs, outlets)
            if require_consumers:
                self._wait_for_consumers(outlets, consumer_timeout)
            reader.start(fd)
            while self._event.is_set() and self._is_active:
                stats = reader.stats()
                if not stats.running:
                    raise ConnectionError(f"C reader stopped with error code {stats.error}")
                with self._lock:
                    self._thread_active[stim_idx] = (not require_consumers) or self._has_consumers(
                        outlets
                    )
                sleep(poll_interval)
        except Exception as e:
            with self._lock:
                self._exception.put(e)
        finally:
            if reader is not None:
                reader.stop()
                if on_finished is not None:
                    on_finished(reader.stats())
                reader.close()
            with self._lock:
                self._thread_active[stim_idx] = False

    def lsl_stream_util(self, stim_idx: int, name: str, sampling_rate: float = 2.0) -> None:
        """Publishing the utilization of the host computer as LSL stream"""
        if sampling_rate > 2.0:
            raise ValueError("Please reduce sampling rate lower than 2.0 Hz")

        outlet = self._establish_lsl_outlet(
            idx=stim_idx,
            lsl_name=name,
            lsl_type="utilization",
            sampling_rate=sampling_rate,
            channel_num=2,
            channel_labels=["CPU", "RAM"],
            channel_units=["%", "%"],
            channel_layout=[[1, 2]],
            channel_type=pylsl.cf_float32,
            check_for_consumers=False,
        )

        while self._event.is_set() and self._is_active:
            try:
                cpu = cpu_percent()
                mem = virtual_memory().percent
                outlet.push_sample(x=[cpu, mem], timestamp=0.0, pushthrough=True)
                with self._lock:
                    self._thread_active[stim_idx] = outlet.have_consumers()
                sleep(1 / sampling_rate)
            except Exception as e:
                with self._lock:
                    self._exception.put(e)
        with self._lock:
            self._thread_active[stim_idx] = False

    def lsl_process_stream(
        self,
        stim_idx: int,
        name_in: str,
        name_out: str,
        num_samples: int,
        func_init_daq,
        func_process_daq,
        lsl_format: int = 0,
        require_consumers: bool = True,
        channel_labels: list[str] | None = None,
        channel_units: list[str] | None = None,
        channel_layout: list[list[int]] | None = None,
    ) -> None:
        """Processing an LSL stream chunk by chunk into a new stream
        :param num_samples:       Samples of one processing step
        :param func_init_daq:     Called once with the sampling rate
        :param func_process_daq:  Gets a chunk (list) and returns the processed chunk
        :param channel_labels:    Labels, units and layout of the output, default: like the input
        """
        inlet = self._establish_lsl_inlet(name_in)
        info_in = inlet.info(timeout=10.0)
        sampling_rate = info_in.nominal_srate()
        num_channels = info_in.channel_count()

        if channel_labels is None:
            channel_labels = info_in.get_channel_labels() or [f"CH{idx}" for idx in range(num_channels)]
        if channel_units is None:
            channel_units = info_in.get_channel_units() or [""] * num_channels
        if channel_layout is None:
            channel_layout = info_in.get_channel_types() or [""] * num_channels

        outlet = self._establish_lsl_outlet(
            idx=stim_idx,
            lsl_name=name_out,
            lsl_type=info_in.type(),
            sampling_rate=sampling_rate,
            channel_units=channel_units,
            channel_num=num_channels,
            channel_labels=channel_labels,
            channel_layout=channel_layout,
            channel_type=inlet.info().channel_format() if lsl_format == 0 else lsl_format,
            check_for_consumers=False,
        )
        func_init_daq(sampling_rate)

        while self._event.is_set():
            try:
                data_buf, ts_buf = inlet.pull_chunk(max_samples=num_samples, timeout=0.1)
                if not data_buf or ts_buf is None:
                    continue

                data_out = func_process_daq(data_buf)
                outlet.push_chunk(x=data_out, timestamp=ts_buf, pushthrough=True)
                with self._lock:
                    self._thread_active[stim_idx] = (not require_consumers) or outlet.have_consumers()
            except Exception as e:
                with self._lock:
                    self._exception.put(e)
        with self._lock:
            self._thread_active[stim_idx] = False

    def lsl_record_stream(
        self,
        stim_idx: int,
        names: list[str],
        path2save: Path | str,
        extra_attrs: dict[str, str | int | float] | None = None,
    ) -> None:
        """Recording LSL streams into a HDF5 file
        :param names:       Names of the LSL streams
        :param path2save:   Folder of the file
        :param extra_attrs: Additional attributes of the file
        """
        if type(names) is not list:
            raise TypeError("names must be a list")

        inlets = [self._establish_lsl_inlet(name) for name in names]
        for inlet in inlets:
            inlet.open_stream(timeout=10.0)
        infos = [inlet.info(timeout=10.0) for inlet in inlets]
        now = datetime.today()

        path2file = Path(path2save) / f"{now.strftime('%Y%m%d_%H%M%S')}_{names[0]}.h5"
        path2file.parent.mkdir(parents=True, exist_ok=True)
        with File(path2file.as_posix(), "w") as f:
            f.attrs["creation_date"] = now.strftime("%Y-%m-%d")
            f.attrs["data_format"] = infos[0].channel_format()
            for key, value in (extra_attrs or {}).items():
                f.attrs[key] = value

            recordings = []
            for name, inlet, info in zip(names, inlets, infos):
                channels = info.channel_count()
                times = f.create_dataset(f"{name}_time", (0,), maxshape=(None,), dtype=float)
                times.attrs["unit"] = "s"
                data = f.create_dataset(
                    f"{name}_data",
                    (0, channels),
                    maxshape=(None, channels),
                    dtype=self._get_h5_format(info.channel_format()),
                )
                data.attrs["unit"] = self._to_str_list(info.get_channel_units(), channels)
                data.attrs["label"] = self._to_str_list(info.get_channel_labels(), channels)
                data.attrs["layout"] = self._to_str_list(info.get_channel_types(), channels)
                data.attrs["sampling_rate"] = info.nominal_srate()
                data.attrs["channel_count"] = channels
                data.attrs["type"] = info.type()
                max_samples = self._get_number_stream_samples(info.nominal_srate())
                recordings.append((inlet, times, data, max_samples))
            f.flush()
            self._recording_ready.set()

            next_flush = monotonic() + 1.0
            while self._event.is_set() and self._is_active:
                try:
                    for inlet, times, data, max_samples in recordings:
                        data_new, time_new = inlet.pull_chunk(max_samples=max_samples, timeout=0.01)
                        if not time_new:
                            continue
                        with self._lock:
                            self._thread_active[stim_idx] = True
                        idx, new = len(times), len(time_new)
                        times.resize((idx + new,))
                        times[idx : idx + new] = time_new
                        data.resize((idx + new, data.shape[1]))
                        data[idx : idx + new, :] = np.asarray(data_new)
                    if monotonic() >= next_flush:
                        f.flush()
                        next_flush = monotonic() + 1.0
                except Exception as e:
                    self._exception.put(e)
            with self._lock:
                self._thread_active[stim_idx] = False

    def lsl_plot_stream(
        self,
        plot_config: LivePlotterChannelConfig,
        window_length: float = 10.0,
        title_info: Callable[[], str] | None = None,
    ) -> None:
        """Live plot of LSL streams with the LivePlotter
        :param title_info:  Text for the window title, updated once per second
        """
        app = QtWidgets.QApplication.instance()
        if app is None:
            app = QtWidgets.QApplication(sys.argv)

        self._plotter = LivePlotter(plot_config, window_width_sec=window_length, title_info=title_info)
        try:
            app.exec()
        finally:
            self._plotter = None

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

import numpy as np
from pylsl import resolve_bypred

from api._basics.daq.live_visualize import ChannelConfig, LivePlotterChannelConfig
from api._basics.daq.lsl import ThreadLSL, numpy_to_lsl_format
from api._basics.helper import get_path_to_project

TWIN_OUTPUT_STREAM = "DigitalTwinOutput"
CURVE_COLORS = ("r", "b", "g", "m", "c", "y")


def build_comparison_plot_config(
    rows: list[tuple[str, str, str]], num_channels: int
) -> LivePlotterChannelConfig:
    """Plot configuration to compare streams: one row per stream, one column per channel
    :param rows:            (LSL stream name, label, unit) for each row
    :param num_channels:    Number of channels of each stream
    """
    if not rows:
        raise ValueError("At least one stream is needed for plotting")
    if num_channels < 1:
        raise ValueError("At least one channel is needed for plotting")
    labels = [label for _, label, _ in rows]
    if len(set(labels)) != len(labels):
        raise ValueError("Labels of the rows must differ")

    plot_title: list[list[str | None]] = [
        [f"{label} CH{idx}" for idx in range(num_channels)] for label in labels
    ]
    channel_configs = [
        ChannelConfig(
            lsl_stream_name=stream,
            channel_name=f"{label} CH{idx}",
            channel_unit=unit,
            curve_color=CURVE_COLORS[idx % len(CURVE_COLORS)],
            position=(row, idx),
            stream_channel_idx=idx,
        )
        for row, (stream, label, unit) in enumerate(rows)
        for idx in range(num_channels)
    ]
    return LivePlotterChannelConfig(plot_title=plot_title, channel_configs=channel_configs)


@dataclass
class DigitalTwinConfig:
    """Configuration of the DigitalTwin

    Args:
        pipeline (list[Callable]): Processing functions, the last one needs a NumPy return annotation
        lsl_layer_name_datasource (str): LSL stream with the input data
        output_stream_name (str): LSL stream with the processed data
        save_h5 (bool): Record the processed stream into a H5 file
        path2save (Path | str | None): Folder of the H5 file, default: runs
        num_samples (int): Chunk size of one processing step
    """

    pipeline: list[Callable]
    lsl_layer_name_datasource: str
    output_stream_name: str = TWIN_OUTPUT_STREAM
    save_h5: bool = True
    path2save: Path | str | None = None
    num_samples: int = 16


class DigitalTwin:
    _config: DigitalTwinConfig
    _threads: ThreadLSL
    _output_dtype: type
    _is_running: bool

    def __init__(self, config: DigitalTwinConfig) -> None:
        """Preparing the digital twin, the LSL streams are connected by start()"""
        if not config.pipeline:
            raise ValueError("The pipeline needs at least one function")
        self._config = config
        self._output_dtype = self._format_output_pipeline(config.pipeline[-1])
        self._threads = ThreadLSL()
        self._is_running = False

    @property
    def source_stream_name(self) -> str:
        """Name of the LSL stream the digital twin receives its data from"""
        return self._config.lsl_layer_name_datasource

    @property
    def output_stream_name(self) -> str:
        """Name of the LSL stream with the processed data"""
        return self._config.output_stream_name

    def start(self) -> None:
        """Start the digital twin by launching the processing thread and (optional) the recording thread"""
        if self._is_running:
            return
        self._threads.register(
            func=self._threads.lsl_process_stream,
            args=(
                self.source_stream_name,
                self.output_stream_name,
                self._config.num_samples,
                lambda sampling_rate: None,
                self._process_chunk,
            ),
            kwargs={"lsl_format": numpy_to_lsl_format(self._output_dtype), "require_consumers": False},
        )
        if self._config.save_h5:
            path2save = self._config.path2save
            self._threads.register(
                func=self._threads.lsl_record_stream,
                args=(
                    [self.output_stream_name],
                    get_path_to_project("runs") if path2save is None else path2save,
                ),
                kwargs={
                    "extra_attrs": {
                        "process_pipeline": ", ".join(map(self._get_function_name, self._config.pipeline))
                    }
                },
            )
        self._threads.start()
        self._is_running = True

    def wait(self, time_sec: float) -> None:
        """Waiting while the twin runs and raising errors of its threads"""
        self._threads.wait_for_seconds(time_sec)

    def process(self, data: np.ndarray) -> np.ndarray:
        """Processing an array offline, chunk by chunk like the running twin

        Args:
            data (np.ndarray): [samples] or [samples, channels]
        """
        values = np.asarray(data)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if len(values) == 0:
            raise ValueError("No samples to process")
        size = self._config.num_samples
        chunks = [
            np.asarray(self._process_chunk(values[start : start + size].tolist()))
            for start in range(0, len(values), size)
        ]
        return np.concatenate(chunks).astype(self._output_dtype)

    def plot(
        self,
        window_sec: float = 10.0,
        source_unit: str = "LSB",
        twin_unit: str = "LSB",
        extra_streams: list[tuple[str, str, str]] | None = None,
        error_streams: list[tuple[str, str, str]] | None = None,
        title_info: Callable[[], str] | None = None,
    ) -> None:
        """Live plot of source and processed stream, blocks until the window is closed

        Args:
            extra_streams (list, optional): (stream, label, unit) of rows between source and twin
            error_streams (list, optional): (stream, label, unit) of rows below the twin
            title_info (Callable, optional): Text for the window title
        """
        streams = resolve_bypred(predicate=f"name='{self.source_stream_name}'", minimum=1, timeout=10.0)
        if not streams:
            raise ValueError(f"LSL stream with {self.source_stream_name} not found")
        plot_config = build_comparison_plot_config(
            rows=[
                (self.source_stream_name, "Input", source_unit),
                *(extra_streams or []),
                (self.output_stream_name, "Twin", twin_unit),
                *(error_streams or []),
            ],
            num_channels=streams[0].channel_count(),
        )
        self._threads.lsl_plot_stream(
            plot_config=plot_config, window_length=window_sec, title_info=title_info
        )

    def stop(self) -> None:
        """Stop the digital twin by signaling the threads to terminate and waiting for them to finish"""
        if not self._is_running:
            return
        self._threads.stop()
        self._is_running = False

    def _process_chunk(self, chunk: list) -> list:
        """Applying the pipeline on one chunk [samples][channels]"""
        data = np.asarray(chunk)
        for func in self._config.pipeline:
            data = func(data)
        return np.asarray(data).tolist()

    @staticmethod
    def _get_function_name(func: Callable) -> str:
        if isinstance(func, partial):
            func = func.func
        return getattr(func, "__name__", str(func))

    @staticmethod
    def _format_output_pipeline(pipeline_function: Callable) -> type:
        """Output data type from the return annotation of the function"""
        return_type = get_type_hints(pipeline_function).get("return")

        if get_origin(return_type) is not np.ndarray:
            raise TypeError(
                "The output of the last function in the pipeline must be a NumPy array, and it must be annotated with the return type. For example: def func(...) -> np.ndarray[np.float32]: ..."
            )

        args = get_args(return_type)
        if args:
            return args[0]
        return return_type

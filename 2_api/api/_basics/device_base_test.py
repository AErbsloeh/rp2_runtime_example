import numpy as np
import pytest

from api._basics.daq.daq_reader import DaqReaderStats
from api._basics.device_base import DeviceBase
from api._basics.helper import DataAcquisitionConfig, ProcessingLayout
from api.definitions import Commands
from api.dev.fake_device import make_daq_config, make_fake_api


def _slow_config() -> DataAcquisitionConfig:
    return DataAcquisitionConfig(
        send_batch=False,
        sampling_rate=250.0,
        num_channels=1,
        num_samples=1,
        head_cmd=0xFA,
        tail_cmd=0xBC,
        num_bytes_total=15,
        bytes_sample=2,
        is_signed=False,
    )


def test_run_daq_sends_the_start_command_after_the_recording_is_connected():
    dut, threads, _, _ = make_fake_api(DeviceBase)
    order = []
    threads.wait_until_recording = lambda: order.append("recording")
    dut._write_without_feedback = lambda head, data=0: order.append(head)

    dut._run_daq([make_daq_config()], do_record=True, do_plot=False, window_sec=1.0)

    assert order == ["recording", Commands.START_DAQ]


def test_run_daq_does_not_wait_for_the_recording_without_it():
    dut, threads, device, _ = make_fake_api(DeviceBase)

    dut._run_daq([make_daq_config(), _slow_config()], do_record=False, do_plot=False, window_sec=1.0)

    assert threads.started is True
    assert threads.waited_for_recording is False
    assert device.timeout == 2 / 250.0


def test_run_daq_stops_the_threads_if_the_recording_does_not_connect():
    dut, threads, _, calls = make_fake_api(DeviceBase)

    def fail():
        raise TimeoutError("no recording")

    threads.wait_until_recording = fail

    with pytest.raises(TimeoutError):
        dut._run_daq([make_daq_config()], do_record=True, do_plot=False, window_sec=1.0)

    assert threads.started is False
    assert calls == []


def test_c_reader_thread_gets_the_file_descriptor_and_stores_its_statistics():
    dut, threads, _, _ = make_fake_api(DeviceBase)

    dut._register_device_stream([], [make_daq_config()], use_c_reader=True, require_consumers=False)

    name, args, kwargs = threads.registered[0]
    assert name == "lsl_stream_system_c"
    assert args[2] == 42
    kwargs["on_finished"](DaqReaderStats(10, 3, 7, 0, 0, False))
    assert dut._num_package_loss == 3


def _prepare(dut: DeviceBase, do_plot: bool = False, create_default_layout=lambda: None):
    return dut._prepare_daq_start(500.0, None, do_plot, create_default_layout)


def test_streams_without_plot_definition_use_default_metadata():
    dut, *_ = make_fake_api(DeviceBase)

    _, streams = _prepare(dut)

    assert (streams[0].channel_labels, streams[0].channel_units, streams[0].channel_layout) == (
        ["CH0", "CH1"],
        ["LSB", "LSB"],
        [[0], [1]],
    )


def test_streams_use_the_plot_definition_for_their_metadata():
    dut, *_ = make_fake_api(DeviceBase)
    configs = [make_daq_config(), _slow_config()]
    dut._get_number_daq_tasks = lambda: len(configs)
    dut.get_daq_characteristics = lambda sel_daq_tasks=0: configs[sel_daq_tasks]
    dut.setup_live_plotter(plot_titles=[["Raw", "Second"]])
    dut.add_plot_channel("data0", "Voltage A", "mV", "r", (0, 0), 1)
    dut.add_plot_channel("data1", "Current", "uA", "g", (0, 1), 0)

    _, streams = _prepare(dut)

    assert [stream.name for stream in streams] == ["data0", "data1"]
    assert [stream.head_cmd for stream in streams] == [0xA0, 0xFA]
    assert (streams[0].channel_labels, streams[0].channel_units, streams[0].channel_layout) == (
        ["CH0", "Voltage A"],
        ["LSB", "mV"],
        [[0], [0, 0]],
    )
    assert (streams[1].channel_labels, streams[1].channel_units, streams[1].channel_layout) == (
        ["Current"],
        ["uA"],
        [[0, 1]],
    )


def test_plot_channel_outside_of_a_stream_is_rejected():
    dut, *_ = make_fake_api(DeviceBase)
    dut.setup_live_plotter(plot_titles=[["Raw"]])
    dut.add_plot_channel("data0", "Voltage", "mV", "r", (0, 0), 5)

    with pytest.raises(ValueError):
        _prepare(dut)


@pytest.fixture
def plot_config_file(tmp_path, monkeypatch):
    """Temporary project folder for plot_config.json"""
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path / "sub")
    return tmp_path / "plot_config.json"


def _default_layout(dut: DeviceBase):
    def create() -> None:
        dut.setup_live_plotter(plot_titles=[["Raw"]])
        dut.add_plot_channel("data0", "Default", "mV", "r", (0, 0), 0)

    return create


def test_default_layout_is_saved_in_the_project_folder_and_read_from_there(plot_config_file):
    dut, *_ = make_fake_api(DeviceBase)
    _prepare(dut, do_plot=True, create_default_layout=_default_layout(dut))
    assert plot_config_file.exists()
    assert not (plot_config_file.parent / "sub" / "plot_config.json").exists()

    layout = plot_config_file.read_text().replace("Default", "Temperature")
    plot_config_file.write_text(layout, encoding="utf-8")
    dut, *_ = make_fake_api(DeviceBase)
    _, streams = _prepare(dut, do_plot=True, create_default_layout=_default_layout(dut))

    assert streams[0].channel_labels == ["Temperature", "CH1"]


def test_layout_defined_in_code_is_preferred_over_the_file(plot_config_file):
    dut, *_ = make_fake_api(DeviceBase)
    _default_layout(dut)()

    _prepare(dut, do_plot=True, create_default_layout=lambda: pytest.fail("not needed"))

    assert not plot_config_file.exists()


def _make_process_dut():
    dut = DeviceBase.__new__(DeviceBase)

    class Device:
        def __init__(self) -> None:
            self.sent = []

        def convert(self, head, data):
            return data.to_bytes(3, byteorder="little") + head.to_bytes(1, byteorder="little")

        def write(self, data):
            self.sent.append(data)

    dut._device = Device()
    dut._processing_layout = ProcessingLayout(
        in_channels=2, in_samples=1, in_bytes_value=2, out_channels=1, out_samples=1, out_bytes_value=2
    )
    return dut


def _frame(data: bytes, head: Commands) -> bytes:
    return data + bytes([head])


def test_process_data_applies_value_and_triggers_without_waiting_for_response():
    dut = _make_process_dut()
    for value in (0, 1, -1, 42000, -8388608, 8388607):
        assert dut.process_data(value) is None
    sent = dut._device.sent
    assert len(sent) == 12
    assert sent[0] == _frame(b"\x00\x00\x00", Commands.APPLY_DATA)
    assert sent[1] == _frame(b"\x00\x00\x00", Commands.PROCESS_DATA)
    assert sent[4] == _frame(b"\x00\xff\xff", Commands.APPLY_DATA)
    assert sent[6] == _frame(b"\x00" + (42000).to_bytes(2, "little"), Commands.APPLY_DATA)
    assert sent[10] == _frame(b"\x00\xff\xff", Commands.APPLY_DATA)


def test_process_data_rejects_values_outside_the_data_bytes():
    dut = _make_process_dut()
    with pytest.raises(OverflowError):
        dut.process_data(8388608)
    assert dut._device.sent == []


def test_apply_data_sends_array_with_counter_in_the_order_of_the_block():
    dut = _make_process_dut()
    dut.apply_data(np.array([[1, 2], [3, 4]], dtype="<u2"))
    assert dut._device.sent == [
        _frame(b"\x00\x01\x00", Commands.APPLY_DATA),
        _frame(b"\x01\x02\x00", Commands.APPLY_DATA),
        _frame(b"\x02\x03\x00", Commands.APPLY_DATA),
        _frame(b"\x03\x04\x00", Commands.APPLY_DATA),
    ]


def test_apply_data_pads_the_last_transmission_with_zeros():
    dut = _make_process_dut()
    dut.apply_data(b"\x01\x02\x03")
    assert dut._device.sent == [
        _frame(b"\x00\x01\x02", Commands.APPLY_DATA),
        _frame(b"\x01\x03\x00", Commands.APPLY_DATA),
    ]


def test_apply_data_rejects_data_which_does_not_fit_to_the_counter():
    dut = _make_process_dut()
    dut.apply_data(bytes(2 * 256))
    assert len(dut._device.sent) == 256
    with pytest.raises(ValueError):
        dut.apply_data(bytes(2 * 256 + 1))
    assert len(dut._device.sent) == 256


def test_process_data_without_value_only_triggers_the_processing():
    dut = _make_process_dut()
    dut.process_data()
    assert dut._device.sent == [_frame(b"\x00\x00\x00", Commands.PROCESS_DATA)]


def test_process_data_applies_bytes_before_the_trigger():
    dut = _make_process_dut()
    dut.process_data(b"\x01\x02\x03\x04")
    assert dut._device.sent == [
        _frame(b"\x00\x01\x02", Commands.APPLY_DATA),
        _frame(b"\x01\x03\x04", Commands.APPLY_DATA),
        _frame(b"\x00\x00\x00", Commands.PROCESS_DATA),
    ]


def test_get_processing_layout_is_read_once():
    dut = DeviceBase.__new__(DeviceBase)
    calls = []

    def write_with_feedback(head, data=0, size=0):
        calls.append((head, size))
        return bytes([2, 0, 1, 0, 2, 1, 0, 1, 0, 2])

    dut._write_with_feedback = write_with_feedback
    layout = dut.get_processing_layout()
    assert dut.get_processing_layout() == layout
    assert calls == [(Commands.GET_CHARAC_PROCESSING, 11)]
    assert (layout.in_channels, layout.in_samples, layout.in_bytes_value) == (2, 1, 2)
    assert (layout.out_channels, layout.out_samples, layout.out_bytes_value) == (1, 1, 2)
    assert layout.in_block_bytes == 4
    assert layout.out_block_bytes == 2


def test_read_processing_results_returns_samples_of_the_result_stream_only():
    dut = DeviceBase.__new__(DeviceBase)
    dut._daq_streams = {
        0xA0: DataAcquisitionConfig(False, 100.0, 2, 1, 0xA0, 0xFF, 15, 2, False),
        0xFA: DataAcquisitionConfig(True, 100.0, 1, 2, 0xFA, 0xBC, 27, 2, False),
    }

    class Device:
        timeout = 1.0

    dut._device = Device()
    packets = [
        (0xA0, [1, 2], 1.0),
        (0xFA, [[5], [6]], [1.0, 2.0]),
        (0xFA, [[7], [8]], [3.0, 4.0]),
        (None, [], None),
    ]
    timeouts = []

    def read_packet():
        timeouts.append(dut._device.timeout)
        return packets.pop(0)

    dut._thread_read_packet = read_packet
    assert dut.read_processing_results(timeout=0.2) == [[5], [6], [7], [8]]
    assert timeouts == [0.2] * 4
    assert dut._device.timeout == 1.0

"""Tests of the user part DeviceAPI.start_daq()"""

from pathlib import Path

import pytest

from api.definitions import Commands
from api.dev.fake_device import make_fake_api
from api.device_api import DeviceAPI


@pytest.fixture(autouse=True)
def project_folder(tmp_path, monkeypatch):
    """start_daq() creates plot_config.json and the folder of the recordings here"""
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"do_record": False, "do_process": False}, ["system"]),
        ({"do_record": False, "do_process": True}, ["system", "process"]),
        ({"do_record": True, "do_process": True}, ["util", "system", "process", "record"]),
        ({"do_record": False, "do_process": False, "use_c_reader": True}, ["system_c"]),
    ],
)
def test_start_daq_registers_the_threads(options, expected):
    dut, threads, _, calls = make_fake_api(DeviceAPI)

    dut.start_daq(sampling_rate=500.0, do_plot=False, **options)

    names = {"system": "lsl_stream_system", "system_c": "lsl_stream_system_c", "util": "lsl_stream_util",
             "process": "lsl_process_stream", "record": "lsl_record_stream"}  # fmt: skip
    assert [name for name, _, _ in threads.registered] == [names[key] for key in expected]
    assert calls[-1] == ("write", Commands.START_DAQ, 0)


def test_start_daq_processes_the_first_stream_and_records_it():
    dut, threads, _, _ = make_fake_api(DeviceAPI)

    dut.start_daq(sampling_rate=500.0, do_plot=False)

    _, _, process, record = threads.registered
    assert process[1][:2] == ("data0", "filt")
    assert record[1][0] == ["filt", "data0", "util"]


def test_start_daq_uses_the_plot_definition_for_the_processed_stream():
    dut, threads, _, _ = make_fake_api(DeviceAPI)
    dut.setup_live_plotter(plot_titles=[["Raw", "Filtered"]])
    dut.add_plot_channel("filt", "Voltage filtered", "mV", "w", (0, 1), 0)

    dut.start_daq(sampling_rate=500.0, do_plot=False, do_record=False)

    kwargs = threads.registered[1][2]
    assert kwargs["channel_labels"] == ["Voltage filtered", "CH1"]
    assert kwargs["channel_units"] == ["mV", "LSB"]
    assert kwargs["channel_layout"] == [[0, 1], [1]]


@pytest.mark.parametrize("do_process", [True, False])
def test_start_daq_shows_the_default_plot_layout(do_process):
    dut, threads, _, _ = make_fake_api(DeviceAPI)

    dut.start_daq(sampling_rate=500.0, window_sec=5.0, do_record=False, do_process=do_process)

    assert Path("plot_config.json").exists()
    plot_config, window_length = threads.plotted
    assert window_length == 5.0
    assert ("filt" in [channel.lsl_stream_name for channel in plot_config.channel_configs]) is do_process


@pytest.mark.parametrize(
    "do_record, do_process, expected",
    [(False, False, [False]), (False, True, [True, False]), (True, True, [True, True])],
)
def test_start_daq_waits_for_consumers_only_if_someone_reads(do_record, do_process, expected):
    dut, threads, _, _ = make_fake_api(DeviceAPI)

    dut.start_daq(sampling_rate=500.0, do_plot=False, do_record=do_record, do_process=do_process)

    waiting = [kwargs["require_consumers"] for _, _, kwargs in threads.registered if kwargs]
    assert waiting == expected

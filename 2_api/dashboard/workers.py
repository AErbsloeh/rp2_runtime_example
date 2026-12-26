"""Jobs of the dashboard in own processes: DAQ, FPGA, twin and plots"""

import importlib
import json
import sys
import threading
from pathlib import Path

from api.device_api import DeviceAPI

from .settings import device_kwargs, load_twin_functions, recording_file

PLOT_MODULE = "examples.plot_data"


class StopFlag:
    """Stop request of the dashboard ("stop" on stdin), closes also open plot windows"""

    def __init__(self, with_qt: bool) -> None:
        self.event = threading.Event()
        self.timer = None
        threading.Thread(target=self._read_stdin, daemon=True).start()
        if with_qt:
            from PyQt6 import QtCore, QtWidgets

            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
            self.timer = QtCore.QTimer()
            self.timer.timeout.connect(lambda: app.quit() if self.event.is_set() else None)
            self.timer.start(200)

    def _read_stdin(self) -> None:
        for line in sys.stdin:
            if line.strip() == "stop":
                break
        self.event.set()

    def close(self) -> None:
        self.event.set()
        if self.timer is not None:
            self.timer.stop()


def daq_worker(settings: dict, options: dict) -> None:
    """DeviceAPI.start_daq() until the stop request or until the plot windows are closed"""
    stop = StopFlag(with_qt=options["plot"])
    dut = DeviceAPI(**device_kwargs(settings))
    running = False
    try:
        print("Starting DAQ", flush=True)
        dut.start_daq(sampling_rate=options["rate"], window_sec=options["window"], do_plot=options["plot"],
                      do_record=options["record"], do_process=options["process"], folder_name=options["folder"],
                      stream_names=options.get("stream_names") or None, use_c_reader=options["c_reader"])  # fmt: skip
        running = True
        while not options["plot"] and not stop.event.wait(0.5):
            if not dut.is_daq_running:
                raise RuntimeError("DAQ threads stopped")
    finally:
        stop.close()
        if running:
            dut.stop_daq()
        dut.close()


def fpga_worker(settings: dict, options: dict) -> None:
    """One action on the FPGA, progress is printed as PROGRESS lines"""
    from api.dev import flash_api
    from api.dev.flash_api import FlashFPGA

    def progress(iterable, desc: str = "", **_):
        items = list(iterable)
        for idx, item in enumerate(items):
            if idx % max(1, len(items) // 200) == 0:
                print(f"PROGRESS {idx} {len(items)} {desc.rstrip(': ')}", flush=True)
            yield item
        print(f"PROGRESS {len(items)} {len(items)} {desc.rstrip(': ')}", flush=True)

    flash_api.tqdm = progress
    action, path = options["action"], Path(options.get("file", ""))
    if action in ("info", "flash", "check"):
        dut = FlashFPGA(vendor=options["vendor"], **device_kwargs(settings))
    else:
        dut = DeviceAPI(**device_kwargs(settings))
    try:
        if action in ("info", "flash", "check"):
            print("RESULT " + json.dumps({"flash": dut.get_flash_infos().__dict__}), flush=True)
        if action == "flash":
            if options["erase"]:
                print("PROGRESS 0 0 Erasing the FPGA flash", flush=True)
                dut.erase_flash_all()
            dut.write_bitstream_into_flash(
                path, start_page=options["start_page"], do_check=options["verify"]
            )
            print(f"Bitstream {path.name} written", flush=True)
        if action == "check" or (action == "flash" and options["verify"]):
            if not dut.check_bitstream_from_flash(path, options["start_page"]):
                raise RuntimeError("The content of the flash differs from the bitstream")
            print("Flash content matches the bitstream", flush=True)
        if action == "start" or (action == "flash" and options["start_after"]):
            dut.fpga_set_power_state(True)
            dut.fpga_do_program_reset()
            dut.fpga_do_logic_reset()
            print("FPGA started (power on, program and logic reset)", flush=True)
        if action == "power_on":
            dut.fpga_set_power_state(True)
            print("FPGA power on", flush=True)
        if action in ("program_reset", "logic_reset"):
            dut.fpga_do_program_reset() if action == "program_reset" else dut.fpga_do_logic_reset()
            print(f"FPGA {action.replace('_', ' ')} done", flush=True)
        if action == "power_off":
            dut.fpga_set_power_state(False)
            print("FPGA switched off", flush=True)
    finally:
        dut.close()


def twin_worker(settings: dict, options: dict) -> None:
    """Digital twin: loopback test with the device (like examples/run_twin.py) or twin on an LSL stream"""
    import numpy as np

    from twin import DigitalTwin, DigitalTwinConfig, LoopbackTest

    functions, _ = load_twin_functions()
    loopback = options["mode"] == "loopback"
    source = "TestStream" if loopback else options["source"]
    stop = StopFlag(with_qt=options["plot"])
    twin = DigitalTwin(DigitalTwinConfig(pipeline=[functions[n] for n in options["pipeline"]],
                                         lsl_layer_name_datasource=source, save_h5=options["record"],
                                         num_samples=options["num_samples"]))  # fmt: skip
    test = None
    if loopback:
        sig, realtime = options["signal"], options["realtime"]

        def test_signal(t: np.ndarray) -> np.ndarray:
            return (
                sig["offset"]
                + sig["amp1"] * np.sin(2 * np.pi * sig["freq1"] * t)
                + sig["amp2"] * np.sin(2 * np.pi * sig["freq2"] * t)
            )

        device = DeviceAPI(**device_kwargs(settings))
        test = LoopbackTest(twin, process=device.process_data, read_results=device.read_processing_results,
                            signal=test_signal, sampling_rate=options["rate"], realtime=realtime,
                            block_samples=options["block_samples"])  # fmt: skip
    runner = twin if test is None else test

    def report() -> None:
        while not stop.event.wait(1.0):
            if test is not None:
                print(f"METRIC {json.dumps({'mae': test.mae})}", flush=True)
                if test.exception is not None:
                    print(f"ERROR Device loopback: {test.exception}", flush=True)
                    stop.close()

    try:
        runner.start()
        print("Twin started", flush=True)
        threading.Thread(target=report, daemon=True).start()
        if not options["plot"]:
            stop.event.wait()
        elif test is None:
            twin.plot(window_sec=options["window"])
        else:
            test.plot(window_sec=options["window"])
    finally:
        stop.close()
        runner.stop()
        if test is not None:
            print(f"METRIC {json.dumps({'mae': test.mae})}", flush=True)


def plot_worker(settings: dict, options: dict) -> None:
    """Plots of a recording, open until closed or stopped"""
    import logging

    import matplotlib.pyplot as plt

    from api.data_api import DataAPI

    logging.getLogger("api.data_api").setLevel(logging.WARNING)
    plot = importlib.import_module(PLOT_MODULE)
    path = recording_file(options["folder"], options["file"])
    reader = DataAPI(path.parent)
    reader.select_file([p.name for p in reader.get_overview_files].index(path.name))

    def titled(title: str) -> None:
        plt.gcf().suptitle(title, fontsize=10)
        plt.gcf().canvas.manager.set_window_title(title)

    for name in options["streams"]:
        data = reader.get_data(name)
        print(f"{name}: {data.num_channels} channel(s), {data.time.size} samples", flush=True)
        if data.time.size < 3:
            print(f"WARNING {name}: too few samples for the plots", flush=True)
            continue
        if "data" in options["plots"]:
            plot.plot_transient_data(data, show_plot=False)
            titled(f"{name} – {path.name}")
        if "histogram" in options["plots"]:
            plot.plot_histogram_time(data, show_plot=False)
            titled(f"{name}: sampling period – {path.name}")
        if "period" in options["plots"]:
            plot.plot_transient_time(data, do_logy=options["logy"], show_plot=False)
            titled(f"{name}: sampling period over time – {path.name}")
        if "drift" in options["plots"]:
            plot.plot_transient_drift(data, do_logy=options["logy"], show_plot=False)
            titled(f"{name}: drift – {path.name}")
    if "util" in options["plots"]:
        plot.plot_transient_util(reader.get_utilization(), show_plot=False)
        titled(f"Utilization – {path.name}")
    if not plt.get_fignums():
        raise RuntimeError("Nothing to plot")

    stop = StopFlag(with_qt=False)
    timer = plt.gcf().canvas.new_timer(interval=200)
    timer.add_callback(lambda: plt.close("all") if stop.event.is_set() else None)
    timer.start()
    print(f"{len(plt.get_fignums())} plot window(s) open", flush=True)
    plt.show()


def run_worker(config: dict) -> int:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    worker = {"daq": daq_worker, "fpga": fpga_worker, "twin": twin_worker, "plot": plot_worker}[
        config["kind"]
    ]
    try:
        worker(config["settings"], config["options"])
    except KeyboardInterrupt:
        pass
    except Exception as err:
        print(f"ERROR {err}", flush=True)
        return 1
    return 0

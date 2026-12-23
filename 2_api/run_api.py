"""run_api: dashboard for the device API (DeviceAPI) in the browser, the main file for the user

Holds the connection to the device (USB, TCP or UDP) and serves the dashboard (run_api.html, next to this file) on
http://localhost:8081: device search (USB ports and network discovery), profiles, system state, LED, echo, reset, DAQ
with LSL and plot windows, layout of the plots (plot_config.json), digital twin (package twin, functions of
examples/twin_config.py), plots of recorded data (examples/plot_data.py) and flashing of an FPGA bitstream
(FlashFPGA).

DAQ, twin and FPGA jobs run in own Python processes (this file with --worker), because the plot windows (Qt) need the
main thread of their process. While a job uses the device, the dashboard releases the connection and connects again
afterwards. Profiles (run_api.json) and plot layout (plot_config.json) are in the project folder (folder with
pyproject.toml, otherwise the working directory, like start_daq()).

Closing the browser tab ends the dashboard and releases the terminal (disable with --keep-running).

Usage: uv run run_api.py [--http-port 8081] [--no-browser] [--keep-running]   (installed package: run_api)
"""

import argparse
import collections
import importlib
import inspect
import json
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from serial.tools import list_ports

from api.mcu_api import DeviceAPI
from api.src._basic_api import SYSTEM_STREAM_NAME
from api.src._discovery import discover_devices
from api.src._helper import (
    convert_pin_state,
    convert_rp2_temp_value,
    convert_system_state,
    get_path_to_project,
)
from api.src._interface_selector import InterfaceSelector
from api.src._interface_serial import InterfaceSerial

HTML_FILE = Path(__file__).resolve().with_name("run_api.html")
PROJECT_DIR = get_path_to_project()
PROFILE_FILE = PROJECT_DIR / "run_api.json"
LAYOUT_FILE = PROJECT_DIR / "plot_config.json"  # the file start_daq(do_plot=True) uses
UPLOAD_DIR = Path(tempfile.gettempdir()) / "rp2_dashboard_bitstreams"
TWIN_MODULE = "examples.twin_config"  # functions for the pipeline of the twin
STATE_INTERVAL = 1.0  # seconds between two reads of the system state
MAX_ERRORS = 3  # failed reads in a row until the connection is marked as lost
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
RESERVED_STREAM_NAMES = ("filt", "util")  # LSL streams which start_daq() creates itself
PG_COLORS = {"r": "#ff0000", "g": "#00ff00", "b": "#0000ff", "c": "#00ffff", "m": "#ff00ff", "y": "#ffff00",
             "k": "#000000", "w": "#ffffff"}  # fmt: skip
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_\-]+$")
COLOR_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")
LSL_LOG = re.compile(r"\.cpp:\d+\s+(INFO|WARN|ERR)\|")
JOB_NAMES = {"daq": "DAQ", "fpga": "FPGA job", "twin": "Twin", "plot": "Plot"}
PLOT_MODULE = "examples.plot_data"  # plot functions for recorded data
# plots of examples/plot_data.py for a recording: name -> description
PLOT_TYPES = {"data": "data over time", "histogram": "histogram of the sampling period",
              "period": "sampling period over time", "drift": "drift of the timestamps", "util": "utilization (CPU, RAM)"}  # fmt: skip
FPGA_ACTIONS = {"info": "reading the flash information", "flash": "flashing the bitstream",
                "check": "checking the flash", "start": "starting the FPGA", "power_off": "switching off the FPGA"}  # fmt: skip


# ---------------------------------------------------------------- helpers and validation
def number(data: dict, key: str, default, low, high, cast=float, message: str = ""):
    """Value of data[key] as number in [low, high], ValueError with message otherwise"""
    try:
        value = cast(data.get(key, default))
        if low <= value <= high:
            return value
    except (TypeError, ValueError):
        pass
    raise ValueError(message or f"{key} has to be between {low} and {high}")


def list_usb_devices() -> list[dict]:
    """All serial ports, the RP2 devices first"""
    devices = [
        {
            "port": port.device,
            "description": port.description if port.description and port.description != "n/a" else "",
            "serial": port.serial_number or "",
            "vid_pid": f"{port.vid:04X}:{port.pid:04X}" if port.vid is not None else "",
            "is_rp2": InterfaceSerial.is_rp2_port(port),
        }
        for port in list_ports.comports()
    ]
    return sorted(devices, key=lambda d: (not d["is_rp2"], d["port"]))


def validate_settings(data: dict) -> tuple[dict, dict]:
    """Connection settings from the dashboard, returns (settings, errors per field)"""
    errors: dict[str, str] = {}
    transport = str(data.get("transport", "usb")).lower()
    settings: dict = {"name": str(data.get("name", "")).strip(), "transport": transport}
    if transport not in InterfaceSelector.get_transports():
        errors["transport"] = (
            f"Connection has to be one of {', '.join(InterfaceSelector.get_transports())}"
        )
    settings["host"] = str(data.get("host", "")).strip() or "auto"
    if " " in settings["host"]:
        errors["host"] = "Invalid serial port, IP address or hostname"
    checks = [("timeout", 0.1, 0.01, 10.0, float, "Timeout between 0.01 and 10 s")]
    if transport != "usb":
        checks.append(("port", None, 1, 65535, int, "Port has to be between 1 and 65535"))
    for key, default, low, high, cast, message in checks:
        try:
            settings[key] = number(data, key, default, low, high, cast, message)
        except ValueError as err:
            errors[key] = str(err)
    return settings, errors


def device_kwargs(settings: dict) -> dict:
    """Arguments of DeviceAPI / FlashFPGA for the connection settings"""
    kwargs = {key: settings[key] for key in ("transport", "host", "timeout")}
    return kwargs if settings["transport"] == "usb" else {**kwargs, "port": settings["port"]}


def describe_target(settings: dict) -> str:
    port = "" if settings["transport"] == "usb" else f":{settings['port']}"
    return f"{settings['transport'].upper()} {settings['host']}{port}"


def load_profiles() -> list[dict]:
    try:
        return [p for p in json.loads(PROFILE_FILE.read_text()) if isinstance(p, dict) and p.get("name")]
    except (OSError, ValueError):
        return []


def save_profiles(profiles: list[dict]) -> None:
    PROFILE_FILE.write_text(json.dumps(profiles, indent=2, ensure_ascii=False) + "\n")


def validate_daq(data: dict) -> dict:
    """Arguments of DeviceAPI.start_daq"""
    folder = str(data.get("folder", "runs")).strip() or "runs"
    if not NAME_PATTERN.match(folder):
        raise ValueError("Folder name: only letters, digits, _ and -")
    options = {
        "rate": number(
            data, "rate", 1000, 0.001, 10e3, message="Sampling rate has to be between 0 and 10000 Hz"
        ),
        "window": number(data, "window", 30, 1, 600, message="Window has to be between 1 and 600 s"),
        "folder": folder,
    }
    return options | {
        key: bool(data.get(key, key != "c_reader")) for key in ("plot", "record", "process", "c_reader")
    }


# ---------------------------------------------------------------- DAQ layout (plot_config.json)
def default_layout() -> dict:
    """Layout of DeviceAPI._setup_default_plot_layout, which start_daq() writes if the file is missing"""
    api = DeviceAPI.__new__(DeviceAPI)  # no connection, only the plot configuration is built
    api._plot_config = None
    api._setup_default_plot_layout(do_process=True)
    config = api._plot_config
    return {
        "plot_title": [list(row) for row in config.plot_title],
        "channel_configs": [
            {**ch.__dict__, "position": list(ch.position)} for ch in config.channel_configs
        ],
        "stream_names": [],
    }


def load_layout() -> dict:
    if not LAYOUT_FILE.exists():
        return {**default_layout(), "exists": False}
    return {"stream_names": [], **json.loads(LAYOUT_FILE.read_text(encoding="utf-8")), "exists": True}


def validate_layout(data: dict) -> dict:
    """Layout from the dashboard in the format of plot_config.json"""
    titles = data.get("plot_title")
    if not isinstance(titles, list) or not titles or not all(isinstance(r, list) and r for r in titles):
        raise ValueError("The plot grid needs at least one row and one column")
    if len(titles) > 8 or max(len(row) for row in titles) > 8:
        raise ValueError("The plot grid has at most 8 rows and 8 columns")
    grid = [[(str(t).strip()[:60] or None) if t is not None else None for t in row] for row in titles]

    stream_names = [str(name).strip() for name in data.get("stream_names") or []]
    for name in stream_names:
        if not NAME_PATTERN.match(name) or name in RESERVED_STREAM_NAMES:
            raise ValueError(f"Invalid stream name {name!r} (letters, digits, _ and -, not filt or util)")
    if len(set(stream_names)) != len(stream_names):
        raise ValueError("The stream names have to be unique")

    channels = []
    for idx, ch in enumerate(data.get("channel_configs") or []):
        where = f"Channel {idx + 1}"
        stream, name = str(ch.get("lsl_stream_name", "")).strip(), str(ch.get("channel_name", "")).strip()
        color = str(ch.get("curve_color", "#257de0")).strip()
        color = PG_COLORS.get(color, color)
        try:
            channel_idx = int(ch.get("stream_channel_idx", 0))
            row, col = (int(v) for v in ch.get("position", [0, 0]))
        except (TypeError, ValueError) as err:
            raise ValueError(f"{where}: channel and position have to be numbers") from err
        if not NAME_PATTERN.match(stream) or not name or not COLOR_PATTERN.match(color):
            raise ValueError(f"{where}: stream, name or colour is invalid")
        if not 0 <= channel_idx < 256:
            raise ValueError(f"{where}: channel index has to be between 0 and 255")
        if not (0 <= row < len(grid) and 0 <= col < len(grid[row])) or grid[row][col] is None:
            raise ValueError(f"{where}: the plot ({row + 1}, {col + 1}) does not exist or has no title")
        channels.append({"lsl_stream_name": stream, "channel_name": name[:60],
                         "channel_unit": str(ch.get("channel_unit", "")).strip()[:20], "curve_color": color.lower(),
                         "position": [row, col], "stream_channel_idx": channel_idx})  # fmt: skip
    if not channels:
        raise ValueError("The layout needs at least one channel")
    return {"plot_title": grid, "channel_configs": channels} | (
        {"stream_names": stream_names} if stream_names else {}
    )


def save_layout(layout: dict) -> None:
    LAYOUT_FILE.write_text(json.dumps(layout, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- FPGA bitstreams (uploaded in the dashboard)
def list_bitstreams() -> list[dict]:
    if not UPLOAD_DIR.exists():
        return []
    files = [
        p for p in sorted(UPLOAD_DIR.iterdir()) if p.is_file() and p.suffix.lower() in (".bit", ".bin")
    ]
    return [
        {"path": str(p), "name": p.name, "size": p.stat().st_size, "mtime": p.stat().st_mtime}
        for p in files
    ]


def save_upload(name: str, content: bytes) -> dict:
    name = re.sub(r"[^A-Za-z0-9_.\-]", "_", Path(name).name)
    if Path(name).suffix.lower() not in (".bit", ".bin"):
        raise ValueError("Only *.bit and *.bin files")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    (UPLOAD_DIR / name).write_bytes(content)
    return {"path": str(UPLOAD_DIR / name), "name": name, "size": len(content)}


def validate_fpga(data: dict) -> dict:
    options = {"action": str(data.get("action", "")), "vendor": str(data.get("vendor", "amd")).lower()}
    if options["action"] not in FPGA_ACTIONS:
        raise ValueError(f"Unknown FPGA action: {options['action']}")
    if options["vendor"] not in ("amd", "lattice", "ccgm"):
        raise ValueError("Vendor has to be amd, lattice or ccgm")
    if options["action"] in ("flash", "check"):
        if str(data.get("file", "")) not in {f["path"] for f in list_bitstreams()}:
            raise ValueError("Please upload and select a bitstream")
        options |= {
            "file": str(data["file"]),
            "start_page": number(
                data, "start_page", 0, 0, 1 << 24, int, "Start page has to be 0 or larger"
            ),
            "erase": bool(data.get("erase", False)),
            "verify": bool(data.get("verify", True)),
            "start_after": bool(data.get("start_after", True)),
        }
    return options


# ---------------------------------------------------------------- digital twin
def load_twin_functions() -> tuple[dict, str]:
    """Functions of examples/twin_config.py ("Class.method" or "function" -> function) and the path of the file"""
    try:
        module = importlib.reload(
            importlib.import_module(TWIN_MODULE)
        )  # reload: changes are taken at once
    except ImportError:
        return {}, ""
    functions = {}
    for cls_name, cls in inspect.getmembers(module, inspect.isclass):
        if cls.__module__ == module.__name__:
            functions |= {
                f"{cls_name}.{n}": m.__func__
                for n, m in cls.__dict__.items()
                if isinstance(m, staticmethod)
            }
    for name, func in inspect.getmembers(module, inspect.isfunction):
        if func.__module__ == module.__name__ and not name.startswith("_"):
            functions[name] = func
    return functions, str(module.__file__)


def can_end_pipeline(func) -> bool:
    """True if the function can be the last one of the pipeline (NumPy return annotation with data type)"""
    from twin.digital_twin import DigitalTwin

    try:
        DigitalTwin._format_output_pipeline(func)
    except Exception:
        return False
    return True


def validate_twin(data: dict) -> dict:
    functions, _ = load_twin_functions()
    pipeline = [str(name) for name in data.get("pipeline") or []]
    if not pipeline or any(name not in functions for name in pipeline):
        raise ValueError("The pipeline needs at least one function, all of examples/twin_config.py")
    if not can_end_pipeline(functions[pipeline[-1]]):
        raise ValueError(
            f"{pipeline[-1]} cannot be the last function: it needs a return annotation like -> np.ndarray[np.int32]"
        )
    mode, source = str(data.get("mode", "loopback")), str(data.get("source", "data0")).strip()
    if mode not in ("loopback", "stream"):
        raise ValueError("Mode has to be loopback or stream")
    if mode == "stream" and not NAME_PATTERN.match(source):
        raise ValueError("Please enter the name of the LSL source stream")
    signal = data.get("signal") if isinstance(data.get("signal"), dict) else {}
    defaults = {"offset": 36768, "amp1": 10000, "freq1": 5, "amp2": 2000, "freq2": 100}
    return {
        "mode": mode, "pipeline": pipeline, "source": source,
        "rate": number(data, "rate", 500, 0.001, 10e3, message="Sampling rate has to be between 0 and 10000 Hz"),
        "window": number(data, "window", 10, 1, 600, message="Window has to be between 1 and 600 s"),
        "num_samples": number(data, "num_samples", 16, 1, 4096, int, "Chunk has to be between 1 and 4096"),
        "block_samples": number(data, "block_samples", 64, 1, 4096, int, "Block has to be between 1 and 4096"),
        "signal": {key: number(signal, key, value, -1e9, 1e9) for key, value in defaults.items()},
        "realtime": bool(data.get("realtime", False)),
        "plot": bool(data.get("plot", True)),
        "record": bool(data.get("record", False)),
    }  # fmt: skip


# ---------------------------------------------------------------- recordings (h5 files of the DAQ)
def recordings_folder(folder: str) -> Path:
    """Folder of the recordings in the project folder (like folder_name of start_daq)"""
    folder = str(folder).strip() or "runs"
    if not NAME_PATTERN.match(folder):
        raise ValueError("Folder name: only letters, digits, _ and -")
    return PROJECT_DIR / folder


def recording_file(folder: str, name: str) -> Path:
    """Path of a recording, only files of the folder"""
    path = recordings_folder(folder) / Path(str(name)).name
    if path.suffix != ".h5" or not path.is_file():
        raise ValueError(f"Recording {name} not found in {path.parent}")
    return path


def list_recordings(folder: str) -> dict:
    path = recordings_folder(folder)
    files = (
        sorted(path.glob("*.h5"), key=lambda p: p.stat().st_mtime, reverse=True) if path.is_dir() else []
    )
    return {
        "folder": str(path),
        "files": [{"name": p.name, "size": p.stat().st_size, "mtime": p.stat().st_mtime} for p in files],
    }


def recording_info(folder: str, name: str) -> dict:
    """Streams of a recording (attributes of the h5 file, without reading the data)"""
    import h5py

    streams = []
    with h5py.File(recording_file(folder, name), "r") as file:
        for key in sorted(k for k in file.keys() if k.endswith("_data")):
            stream, data = key[: -len("_data")], file[key]
            time_key = f"{stream}_time"
            times = file[time_key] if time_key in file else None
            duration = float(times[-1] - times[0]) if times is not None and times.shape[0] > 1 else 0.0
            text = lambda values: [v.decode() if isinstance(v, bytes) else str(v) for v in values]  # noqa: E731
            streams.append({"name": stream, "type": str(data.attrs.get("type", "")),
                            "channels": int(data.attrs.get("channel_count", data.shape[-1] if data.ndim > 1 else 1)),
                            "rate": float(data.attrs.get("sampling_rate", 0.0)), "samples": int(data.shape[0]),
                            "duration": duration, "labels": text(data.attrs.get("label", [])),
                            "units": text(data.attrs.get("unit", []))})  # fmt: skip
    return {"file": name, "streams": streams}


def validate_plot(data: dict) -> dict:
    folder = str(data.get("folder", "runs")).strip() or "runs"
    name = recording_file(folder, data.get("file", "")).name
    streams = [str(n) for n in data.get("streams") or []]
    plots = [str(n) for n in data.get("plots") or []]
    known = {s["name"] for s in recording_info(folder, name)["streams"]}
    if any(n not in known for n in streams):
        raise ValueError("Unknown stream of the recording")
    if any(n not in PLOT_TYPES for n in plots) or not plots:
        raise ValueError("Please select at least one plot")
    if not streams and plots != ["util"]:
        raise ValueError("Please select at least one stream")
    if "util" in plots and "util" not in known:
        raise ValueError("The recording has no utilization (stream util)")
    return {
        "folder": folder,
        "file": name,
        "streams": streams,
        "plots": plots,
        "logy": bool(data.get("logy", False)),
    }


# ---------------------------------------------------------------- worker processes (this file with --worker)
class StopFlag:
    """Stop request of the dashboard ("stop" on stdin or stdin closed). With plot windows a Qt timer ends the event loop,
    so the blocking plot call returns"""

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
        running = True  # with plot windows start_daq() returns after they are closed
        while not options["plot"] and not stop.event.wait(0.5):
            if not dut.is_daq_running:
                raise RuntimeError("DAQ threads stopped")
    finally:
        stop.close()
        if running:
            dut.stop_daq()
        dut.close()


def fpga_worker(settings: dict, options: dict) -> None:
    """One action on the FPGA (flash with FlashFPGA, start and power with DeviceAPI), the progress bars of the API are printed as PROGRESS lines for the dashboard"""
    from api.dev import fpga_api
    from api.dev.fpga_api import FlashFPGA

    def progress(iterable, desc: str = "", **_):
        items = list(iterable)
        for idx, item in enumerate(items):
            if idx % max(1, len(items) // 200) == 0:
                print(f"PROGRESS {idx} {len(items)} {desc.rstrip(': ')}", flush=True)
            yield item
        print(f"PROGRESS {len(items)} {len(items)} {desc.rstrip(': ')}", flush=True)

    fpga_api.tqdm = progress
    action, path = options["action"], Path(options.get("file", ""))
    if action in ("info", "flash", "check"):  # FlashFPGA switches the FPGA off (program mode)
        dut = FlashFPGA(vendor=options["vendor"], **device_kwargs(settings))
    else:
        dut = DeviceAPI(**device_kwargs(settings))
    try:
        if action in ("info", "flash", "check"):
            print("RESULT " + json.dumps({"flash": dut.get_flash_infos().__dict__}), flush=True)
        if action == "flash":
            if options["erase"]:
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
            dut.set_fpga_power_state(True)
            dut.fpga_do_program_reset()
            dut.fpga_do_logic_reset()
            print("FPGA started (power on, program and logic reset)", flush=True)
        if action == "power_off":
            dut.set_fpga_power_state(False)
            print("FPGA switched off", flush=True)
    finally:
        dut.close()


def twin_worker(settings: dict, options: dict) -> None:
    """Digital twin: loopback test with the device (like examples/run_twin.py) or twin on an LSL stream"""
    import numpy as np

    from twin import DeviceLoopback, DigitalTwin, DigitalTwinConfig, ErrorMonitor, LslGenerator

    functions, _ = load_twin_functions()
    loopback = options["mode"] == "loopback"
    source = "TestStream" if loopback else options["source"]
    stop = StopFlag(with_qt=options["plot"])
    twin = DigitalTwin(DigitalTwinConfig(pipeline=[functions[n] for n in options["pipeline"]],
                                         lsl_layer_name_datasource=source, save_h5=options["record"],
                                         num_samples=options["num_samples"]))  # fmt: skip
    parts, monitor, mcu = [twin], None, None
    if loopback:
        sig, realtime = options["signal"], options["realtime"]

        def test_signal(t: np.ndarray) -> np.ndarray:
            return (
                sig["offset"]
                + sig["amp1"] * np.sin(2 * np.pi * sig["freq1"] * t)
                + sig["amp2"] * np.sin(2 * np.pi * sig["freq2"] * t)
            )

        generator = LslGenerator(source, options["rate"], test_signal, realtime=realtime)
        device = DeviceAPI(**device_kwargs(settings))
        mcu = DeviceLoopback(process=device.process_data, name_in=source, name_out="McuEcho", label="MCU",
                             read_results=device.read_processing_results, realtime=realtime, generator=generator,
                             block_samples=options["block_samples"])  # fmt: skip
        monitor = ErrorMonitor(name_device="McuEcho", name_twin=twin.output_stream_name, name_out="McuError",
                               realtime=realtime)  # fmt: skip
        parts = [generator, twin, monitor, mcu]

    def report() -> None:
        while not stop.event.wait(1.0):
            if monitor is not None:
                print(f"METRIC {json.dumps({'mae': monitor.mae})}", flush=True)
            if mcu is not None and mcu.exception is not None:
                print(f"ERROR Device loopback: {mcu.exception}", flush=True)
                stop.close()

    try:
        for part in parts:
            part.start()
        print("Twin started", flush=True)
        threading.Thread(target=report, daemon=True).start()
        if options["plot"]:
            twin.plot(window_sec=options["window"],
                      extra_streams=[("McuEcho", "MCU", "LSB")] if loopback else None,
                      error_streams=[("McuError", "Error", "LSB")] if loopback else None,
                      title_info=(lambda: f"MAE: {monitor.mae:.2f}") if monitor is not None else None)  # fmt: skip
        else:
            stop.event.wait()
    finally:
        stop.close()
        for part in reversed(parts):
            part.stop()
        if monitor is not None:
            print(f"METRIC {json.dumps({'mae': monitor.mae})}", flush=True)


def plot_worker(settings: dict, options: dict) -> None:
    """Plots of examples/plot_data.py for a recording, the windows stay open until they are closed or the stop request"""
    import logging

    import matplotlib.pyplot as plt

    from api.data_api import DataAPI

    logging.getLogger("api.data_api").setLevel(logging.WARNING)  # no list of the datasets for each stream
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
    timer = plt.gcf().canvas.new_timer(
        interval=200
    )  # closes the windows on the stop request of the dashboard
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


@dataclass
class Job:
    """A worker process of the dashboard"""

    kind: str
    proc: subprocess.Popen
    options: dict
    uses_device: bool
    started: float = field(default_factory=time.time)
    ended: float = 0.0
    exit_code: int | None = None
    progress: dict = field(default_factory=dict)
    result: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

    @property
    def running(self) -> bool:
        return self.proc.poll() is None

    def as_dict(self) -> dict:
        return {"running": self.running, "options": self.options, "progress": self.progress, "result": self.result,
                "metrics": self.metrics, "exit_code": self.exit_code,
                "duration": (time.time() if self.running else self.ended) - self.started}  # fmt: skip


# ---------------------------------------------------------------- session
class Session:
    """API object and everything the dashboard shows, all calls of the API go through self.lock"""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.api: DeviceAPI | None = None
        self.settings: dict | None = None
        self.state: dict | None = None
        self.state_error = ""
        self.num_errors = 0
        self.lost = False
        self.led_on: bool | None = None
        self.daq_info: dict | None = None
        self.jobs: dict[str, Job] = {}  # last worker process of each kind
        self.system_stream_name = ""
        self.log: collections.deque = collections.deque(maxlen=100)
        threading.Thread(target=self._state_loop, daemon=True).start()

    def add_log(self, text: str, level: str = "info") -> None:
        self.log.append({"time": time.time(), "text": text, "level": level})

    # ----- connection
    def connect(self, settings: dict) -> None:
        self.disconnect(quiet=True)
        with self.lock:
            self.api = DeviceAPI(**device_kwargs(settings))
            device = self.api._device  # "auto" resolved: workers and reconnects use the found device
            settings = (
                settings
                | {"host": device.host}
                | ({"port": device.port} if hasattr(device, "port") else {})
            )
            self.settings, self.state, self.state_error, self.num_errors, self.lost = (
                settings,
                None,
                "",
                0,
                False,
            )
            self._read_state()
            self.led_on = None if self.state is None else "LED" in self.state["pins"]
        self.add_log(f"Connected to {describe_target(settings)}", "good")
        try:
            self.read_daq_info()
        except Exception as err:  # the state is shown even without DAQ information
            self.add_log(f"Cannot read the DAQ information: {err}", "warning")

    def disconnect(self, quiet: bool = False) -> None:
        self.stop_all_jobs(keep=("plot",))  # the plots of recordings do not need the device
        with self.lock:
            if self.api is not None:
                try:
                    self.api.close()
                except Exception:
                    pass
                if not quiet:
                    self.add_log(f"Disconnected from {describe_target(self.settings)}")
            self.api, self.state, self.daq_info, self.lost = None, None, None, False

    def _device_job(self) -> Job | None:
        """The running job which holds the connection to the device"""
        return next((job for job in self.jobs.values() if job.uses_device and job.running), None)

    def _require_idle(self) -> DeviceAPI:
        if self.api is None:
            raise RuntimeError("No device connected")
        if (job := self._device_job()) is not None:
            raise RuntimeError(
                f"Not possible while the {JOB_NAMES[job.kind]} is running, please stop it first"
            )
        return self.api

    def run(self, func, *args):
        """Calls a method; after a failed command the late answer is dropped from the input buffer"""
        try:
            return func(*args)
        except Exception:
            with self.lock:
                self._recover()
            raise

    def _recover(self) -> None:
        if self.api is not None and self._device_job() is None:
            try:
                time.sleep(0.05)
                self.api._device.empty_buffer()
            except Exception:
                pass

    # ----- system state
    def _read_state(self) -> None:
        try:
            state = self.api.get_state()
        except Exception as err:
            self._recover()
            self.num_errors += 1
            self.state_error = f"Cannot read the state: {err}"
            if self.num_errors >= MAX_ERRORS and not self.lost:
                self.lost = True
                self.add_log("No answer from the device anymore (connection lost?)", "critical")
            return
        if self.lost:
            self.add_log("Device answers again", "good")
        self.num_errors, self.lost, self.state_error = 0, False, ""
        self.state = {"system": state.system, "error": state.error, "pins": state.pins, "clock_khz": state.clock, "temp": round(state.temp, 2),
                      "firmware": state.firmware, "firmware_hash": state.firmware_hash, "board_id": state.board_id,
                      "runtime": state.runtime, "time": time.time()}  # fmt: skip

    def _state_loop(self) -> None:
        while True:
            time.sleep(STATE_INTERVAL)
            if self.api is None or self._device_job() is not None or not self.lock.acquire(timeout=0.2):
                continue
            try:
                if self.api is not None and self._device_job() is None:
                    self._read_state()
            finally:
                self.lock.release()

    def _apply_system_sample(self, sample: list, timestamp: float) -> None:
        """Sample of the system stream of the firmware: state, clock [10 kHz], pins, raw value of the temperature"""
        api, state = self.api, self.state
        if api is None or state is None or len(sample) < 4:
            return
        code, clock, pins, temp_raw = (int(value) for value in sample[:4])
        try:
            system = convert_system_state(code, api._state_names)
        except ValueError:
            system = f"#{code}"
        try:
            pin_text = convert_pin_state(pins, api._pin_names)
        except ValueError:
            pin_text = f"0x{pins:04X}"
        self.state = state | {"system": system, "pins": pin_text, "clock_khz": 10 * clock, "source": "lsl",
                              "temp": round(convert_rp2_temp_value(temp_raw), 2), "runtime": float(timestamp),
                              "time": time.time()}  # fmt: skip

    def _system_stream_loop(self, proc: subprocess.Popen) -> None:
        """State from the LSL stream of the system stream while the DAQ runs (an answer of GET_SYSTEM_STATE would be
        mixed into the DAQ packets)"""
        import pylsl

        inlet, deadline = None, time.time() + 20.0
        while proc.poll() is None and inlet is None:
            infos = pylsl.resolve_byprop("name", self.system_stream_name, timeout=1.0)
            local = [
                info for info in infos if info.hostname() == socket.gethostname()
            ]  # several devices possible
            if infos:
                inlet = pylsl.StreamInlet((local or infos)[0])
            elif time.time() > deadline:
                self.add_log(
                    f'No LSL stream "{self.system_stream_name}" found (firmware without system stream?)',
                    "warning",
                )
                return
        try:
            while inlet is not None and proc.poll() is None:
                sample, timestamp = inlet.pull_sample(timeout=1.0)
                if sample is not None:
                    self._apply_system_sample(sample, timestamp)
        except Exception as err:
            self.add_log(f'LSL stream "{self.system_stream_name}": {err}', "warning")
        finally:
            if inlet is not None:
                inlet.close_stream()

    # ----- actions
    def action(self, name: str) -> str:
        with self.lock:
            api = self._require_idle()
            if name in ("led_on", "led_off", "led_toggle"):
                {"led_on": api.enable_led, "led_off": api.disable_led, "led_toggle": api.toggle_led}[
                    name
                ]()
                toggled = None if self.led_on is None else not self.led_on
                self.led_on = {"led_on": True, "led_off": False, "led_toggle": toggled}[name]
                return name
            if name == "reset":
                api.do_reset()
                for _ in range(
                    10
                ):  # USB: the port comes back after the restart, network: the socket opens again
                    try:
                        api.open()
                        break
                    except Exception:
                        time.sleep(0.5)
                else:
                    raise RuntimeError("Device not reachable after the reset, please connect again")
                api._drain_input_buffer(max_tries=3, wait_sec=0.1)
                self.num_errors = 0
            elif name != "refresh":
                raise ValueError(f"Unknown action: {name}")
            self._read_state()
            self.read_daq_info()
            return name

    def echo(self, data: dict) -> dict:
        with self.lock:
            api = self._require_idle()
            start = time.perf_counter()
            if "value" in data:
                value = number(
                    data, "value", 0, -8388608, 8388607, int, "Value has to be a 24 bit integer"
                )
                answer, expected = api.echo_value(value), value
            else:
                if not (expected := str(data.get("text", ""))):
                    raise ValueError("Text is missing")
                answer = api.echo(expected)
            return {"answer": answer, "ok": answer == expected, "ms": 1e3 * (time.perf_counter() - start)}

    def read_daq_info(self) -> dict:
        with self.lock:
            api = self._require_idle()
            configs = [api.get_daq_characteristics(idx) for idx in range(api._get_number_daq_tasks())]
            api._register_daq_streams(
                configs
            )  # for read_processing_results (the results come with a DAQ stream)
            streams = [{"index": idx, "head": f"0x{c.head_cmd:02X}", "type": c.data_type.name, "channels": c.num_channels,
                        "samples": c.num_samples, "bytes_sample": c.bytes_sample, "signed": c.is_signed,
                        "batch": c.send_batch, "rate": c.sampling_rate, "packet_bytes": c.num_bytes_total,
                        "crc": c.has_crc} for idx, c in enumerate(configs)]  # fmt: skip
            processing = None
            try:
                p = api.get_processing_layout()
                processing = {"in": [p.in_channels, p.in_samples, p.in_bytes_value],
                              "out": [p.out_channels, p.out_samples, p.out_bytes_value]}  # fmt: skip
            except Exception:
                api._processing_layout = None
            self.daq_info = {"streams": streams, "processing": processing}
            return self.daq_info

    # ----- worker processes (DAQ, FPGA, twin)
    def _start_job(self, kind: str, options: dict, uses_device: bool) -> Job:
        with self.lock:
            if kind in self.jobs and self.jobs[kind].running:
                raise RuntimeError(f"The {JOB_NAMES[kind]} is already running")
            if uses_device:
                self._require_idle().close()  # the worker opens its own connection (port and socket are exclusive)
            config = json.dumps({"kind": kind, "settings": self.settings, "options": options})
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", config], cwd=PROJECT_DIR,
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    bufsize=1)  # fmt: skip
            job = self.jobs[kind] = Job(kind=kind, proc=proc, options=options, uses_device=uses_device)
        threading.Thread(target=self._watch_job, args=(job,), daemon=True).start()
        return job

    def _watch_job(self, job: Job) -> None:
        """Output of the worker into the log, connects again when it ends"""
        prefix = {"daq": "DAQ", "fpga": "FPGA", "twin": "Twin", "plot": "Plot"}[job.kind]
        for line in job.proc.stdout:
            line = line.rstrip()
            kind, _, rest = line.partition(" ")
            if kind == "PROGRESS":
                done, total, *desc = rest.split(" ")
                job.progress = {"done": int(done), "total": int(total), "desc": " ".join(desc)}
            elif kind in ("RESULT", "METRIC"):
                (job.result if kind == "RESULT" else job.metrics).update(json.loads(rest))
            elif LSL_LOG.search(line):  # liblsl: only errors (except the lost outlets at the stop)
                if "ERR|" in line and "re-connecting" not in line:
                    self.add_log(f"{prefix} (LSL): " + line.split("|", 1)[-1].strip()[:300], "warning")
            elif line and "%|" not in line:  # no progress bars of tqdm
                level = {"INFO": "info", "WARNING": "warning"}.get(kind)
                level = level or ("critical" if re.search(r"ERROR|Error|Traceback", line) else "info")
                self.add_log(f"{prefix}: " + line[:300], level)
        job.exit_code, job.ended = job.proc.wait(), time.time()
        failed = f" (exit code {job.exit_code})" if job.exit_code else ""
        self.add_log(f"{JOB_NAMES[job.kind]} ended{failed}", "critical" if failed else "info")
        if not job.uses_device:
            return
        with self.lock:
            for _ in range(20 if self.api is not None else 0):
                try:
                    self.api.open()
                    self.api._drain_input_buffer(max_tries=3, wait_sec=0.1)
                    self.num_errors = 0
                    self._read_state()
                    self.add_log("Connected again")
                    return
                except Exception:
                    time.sleep(0.5)
            if self.api is not None:
                self.lost = True
                self.add_log(
                    f"Not connected again after the {JOB_NAMES[job.kind]}, please connect again",
                    "critical",
                )

    def stop_job(self, kind: str, quiet: bool = False) -> None:
        job = self.jobs.get(kind)
        if job is None or not job.running:
            return
        if kind == "fpga":  # stopping while flashing leaves a broken bitstream
            raise RuntimeError("The FPGA job cannot be stopped, please wait until it ends")
        try:
            job.proc.stdin.write("stop\n")
            job.proc.stdin.flush()
        except OSError:
            pass
        try:
            job.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            job.proc.kill()
            self.add_log(f"{JOB_NAMES[kind]} did not respond and was killed", "critical")
        if not quiet:
            self.add_log(f"{JOB_NAMES[kind]} stopped")

    def stop_all_jobs(self, keep: tuple[str, ...] = ()) -> None:
        for kind, job in list(self.jobs.items()):
            if job.running and kind not in keep:
                job.proc.wait() if kind == "fpga" else self.stop_job(kind, quiet=True)

    def start_daq(self, options: dict) -> dict:
        names = (load_layout().get("stream_names") or []) if LAYOUT_FILE.exists() else []
        streams = (self.daq_info or {}).get("streams", [])
        if names and len(names) != len(streams):
            raise ValueError(f"The DAQ layout names {len(names)} streams, the device has {len(streams)}: "
                             "please adapt the stream names in the tab DAQ")  # fmt: skip
        system = [s["index"] for s in streams if s["type"] == "SYSTEM"]
        self.system_stream_name = (names[system[0]] if names else SYSTEM_STREAM_NAME) if system else ""
        job = self._start_job("daq", options | {"stream_names": names}, uses_device=True)
        if self.system_stream_name:
            threading.Thread(target=self._system_stream_loop, args=(job.proc,), daemon=True).start()
        parts = [f"{options['rate']:g} Hz"] + [
            k.replace("_", " ") for k in ("plot", "record", "process", "c_reader") if options[k]
        ]
        self.add_log("DAQ started (" + ", ".join(parts) + ")", "good")
        return options

    def start_fpga(self, options: dict) -> dict:
        self._start_job("fpga", options, uses_device=True)
        self.add_log(f"FPGA: {FPGA_ACTIONS[options['action']]} started", "good")
        return options

    def start_plot(self, options: dict) -> dict:
        self.stop_job("plot", quiet=True)  # a new plot replaces the open windows
        self._start_job("plot", options, uses_device=False)
        what = ", ".join(PLOT_TYPES[name] for name in options["plots"])
        streams = ", ".join(options["streams"]) or "util"
        self.add_log(f"Plot of {options['file']} ({streams}: {what})", "good")
        return options

    def start_twin(self, options: dict) -> dict:
        self._start_job("twin", options, uses_device=options["mode"] == "loopback")
        what = (
            "loopback test with the device"
            if options["mode"] == "loopback"
            else f"stream {options['source']}"
        )
        self.add_log(f"Twin started ({what}, pipeline {' → '.join(options['pipeline'])})", "good")
        return options

    def status(self) -> dict:
        busy, daq = self._device_job(), self.jobs.get("daq")
        return {
            "connected": self.api is not None, "lost": self.lost, "settings": self.settings,
            "target": describe_target(self.settings) if self.settings and self.api else "",
            "state": self.state, "state_error": self.state_error, "led_on": self.led_on, "busy": busy.kind if busy else "",
            "daq_running": bool(daq and daq.running), "daq_options": daq.options if daq else {},
            "daq_duration": time.time() - daq.started if daq and daq.running else 0.0,
            "jobs": {kind: job.as_dict() for kind, job in self.jobs.items()}, "daq_info": self.daq_info,
            "log": list(self.log)[-40:],
        }  # fmt: skip


# ---------------------------------------------------------------- HTTP
SESSION: Session


def save_profile(data: dict) -> dict:
    settings, errors = validate_settings(data)
    if not settings["name"]:
        errors["name"] = "Name is missing"
    if errors:
        return {"errors": errors}
    profiles = sorted(
        [p for p in load_profiles() if p["name"] != settings["name"]] + [settings],
        key=lambda p: p["name"].lower(),
    )
    save_profiles(profiles)
    SESSION.add_log(f'Profile "{settings["name"]}" saved')
    return {"ok": True, "profiles": profiles}


def delete_profile(data: dict) -> dict:
    profiles = [p for p in load_profiles() if p["name"] != str(data.get("name", ""))]
    save_profiles(profiles)
    SESSION.add_log(f'Profile "{data.get("name", "")}" deleted')
    return {"ok": True, "profiles": profiles}


def connect(data: dict) -> dict:
    settings, errors = validate_settings(data)
    if errors:
        return {"errors": errors}
    SESSION.connect(settings)
    return {"ok": True}


def store_layout(data: dict) -> dict:
    layout = validate_layout(data)
    save_layout(layout)
    SESSION.add_log(f"DAQ layout saved ({LAYOUT_FILE.name})")
    return {"ok": True, "layout": layout}


def discover(query: dict) -> dict:
    transport = (query.get("transport") or ["usb"])[0].lower()
    if transport == "usb":
        return {"transport": transport, "devices": list_usb_devices()}
    if transport not in ("tcp", "udp"):
        raise ValueError("transport has to be usb, tcp or udp")
    return {
        "transport": transport,
        "devices": [d.__dict__ for d in discover_devices(timeout=1.0, transport=transport)],
    }


def twin_functions(_query: dict) -> dict:
    functions, path = load_twin_functions()
    return {"path": path, "functions": [{"name": name, "doc": (func.__doc__ or "").strip().split("\n")[0],
                                         "can_end": can_end_pipeline(func)} for name, func in functions.items()]}  # fmt: skip


SHUTDOWN_DELAY_SEC = 3.0  # grace time: a reload of the page (or a second tab) cancels the shutdown
SHUTDOWN = {"enabled": True, "server": None, "timer": None}


def cancel_shutdown() -> None:
    timer = SHUTDOWN["timer"]
    if timer is not None:
        timer.cancel()
        SHUTDOWN["timer"] = None


def request_shutdown(data: dict) -> dict:
    """Button "Quit": stops the dashboard at once. Otherwise the browser tab was closed: stops the dashboard after a
    short time, if no page asks for the status again (not with --keep-running)"""
    if data.get("now") and SHUTDOWN["server"] is not None:
        threading.Timer(0.5, SHUTDOWN["server"].shutdown).start()  # the answer is sent before
    elif SHUTDOWN["enabled"] and SHUTDOWN["server"] is not None:
        cancel_shutdown()
        SHUTDOWN["timer"] = threading.Timer(SHUTDOWN_DELAY_SEC, SHUTDOWN["server"].shutdown)
        SHUTDOWN["timer"].daemon = True
        SHUTDOWN["timer"].start()
    return {"ok": True}


def status(_query: dict) -> dict:
    cancel_shutdown()  # an open page asks for the status every second
    return SESSION.status()


GET_ROUTES = {
    "/api/status": status,
    "/api/devices": lambda q: {"usb": list_usb_devices(), "profiles": load_profiles()},
    "/api/discover": discover,
    "/api/layout": lambda q: load_layout() | {"path": str(LAYOUT_FILE)},
    "/api/layout/default": lambda q: default_layout(),
    "/api/fpga/files": lambda q: {"files": list_bitstreams()},
    "/api/twin/functions": twin_functions,
    "/api/recordings": lambda q: list_recordings((q.get("folder") or ["runs"])[0]),
    "/api/recordings/info": lambda q: recording_info(
        (q.get("folder") or ["runs"])[0], (q.get("file") or [""])[0]
    ),
}
POST_ROUTES = {
    "/api/connect": connect,
    "/api/disconnect": lambda d: SESSION.disconnect() or {"ok": True},
    "/api/shutdown": request_shutdown,
    "/api/profiles/save": save_profile,
    "/api/profiles/delete": delete_profile,
    "/api/action": lambda d: {"ok": True, "message": SESSION.run(SESSION.action, str(d.get("name", "")))},
    "/api/echo": lambda d: SESSION.run(SESSION.echo, d),
    "/api/daq/start": lambda d: {"ok": True, "options": SESSION.run(SESSION.start_daq, validate_daq(d))},
    "/api/daq/stop": lambda d: SESSION.stop_job("daq") or {"ok": True},
    "/api/layout": store_layout,
    "/api/fpga/run": lambda d: {"ok": True, "options": SESSION.run(SESSION.start_fpga, validate_fpga(d))},
    "/api/twin/start": lambda d: {
        "ok": True,
        "options": SESSION.run(SESSION.start_twin, validate_twin(d)),
    },
    "/api/twin/stop": lambda d: SESSION.stop_job("twin") or {"ok": True},
    "/api/plot/start": lambda d: {"ok": True, "options": SESSION.start_plot(validate_plot(d))},
    "/api/plot/stop": lambda d: SESSION.stop_job("plot") or {"ok": True},
}


class Handler(BaseHTTPRequestHandler):
    server_version = "DeviceDashboard/1.0"

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, data, status: int = 200) -> None:
        self._send(json.dumps(data).encode(), "application/json; charset=utf-8", status)

    def _read_body(self, limit: int) -> bytes:
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length > limit:
            raise ValueError("Request too large")
        return self.rfile.read(length)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            return self._send(HTML_FILE.read_bytes(), "text/html; charset=utf-8")
        if url.path not in GET_ROUTES:
            return self._send_json({"error": "Not found"}, 404)
        try:
            self._send_json(GET_ROUTES[url.path](parse_qs(url.query)))
        except Exception as err:
            self._send_json({"error": str(err) or err.__class__.__name__}, 500)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        upload = url.path == "/api/fpga/upload"
        # only requests of the dashboard itself (protects against other web pages in the browser)
        origin = self.headers.get("Origin")
        if origin is not None and urlparse(origin).netloc != self.headers.get("Host", ""):
            return self._send_json({"error": "Foreign origin"}, 403)
        content_type = "application/octet-stream" if upload else "application/json"
        if self.headers.get("Content-Type", "").split(";")[0].strip() != content_type:
            return self._send_json({"error": f"Content-Type {content_type} expected"}, 415)
        if not upload and url.path not in POST_ROUTES:
            return self._send_json({"error": "Not found"}, 404)
        try:
            if upload:
                name = unquote((parse_qs(url.query).get("name") or [""])[0])
                info = save_upload(name, self._read_body(MAX_UPLOAD_BYTES))
                SESSION.add_log(f"Bitstream {info['name']} uploaded ({info['size'] / 1024:.0f} kB)")
                return self._send_json({"ok": True, "file": info})
            data = json.loads(self._read_body(1_000_000) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("JSON object expected")
            result = POST_ROUTES[url.path](data)
            self._send_json(result, 400 if "errors" in result else 200)
        except Exception as err:
            message = str(err) or err.__class__.__name__
            SESSION.add_log(message, "critical")
            self._send_json({"error": message}, 500)


def main() -> None:
    global SESSION
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--http-port", type=int, default=8081, help="Port of the dashboard (default 8081)"
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser")
    parser.add_argument(
        "--keep-running",
        action="store_true",
        help="Keep the dashboard running after the browser tab is closed",
    )
    parser.add_argument("--worker", metavar="JSON", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        sys.exit(run_worker(json.loads(args.worker)))

    SESSION = Session()
    server = ThreadingHTTPServer(("127.0.0.1", args.http_port), Handler)
    SHUTDOWN["enabled"], SHUTDOWN["server"] = not args.keep_running, server
    url = f"http://localhost:{args.http_port}"
    print(
        f"Dashboard: {url}  (stop with Ctrl+C{'' if args.keep_running else ' or by closing the browser tab'})"
    )
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        cancel_shutdown()
        SESSION.disconnect(quiet=True)
        SESSION.stop_all_jobs()
        server.server_close()
        print("Dashboard closed")


if __name__ == "__main__":
    main()

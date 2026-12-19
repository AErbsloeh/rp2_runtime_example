"""run_api: dashboard for the device API (DeviceAPI) in the browser, the main file for the user

The script holds the connection to the device with the Python API (USB, TCP or UDP) and serves the dashboard
(run_api.html, next to this file) on http://localhost:8081. In the dashboard you select a device (USB devices are found
automatically, network devices are saved as profiles) and change its settings (transport, port, host, timeout).
The names of the pins and system states come from the API (DeviceAPI, extend_pins_list / extend_states_list). Once connected it shows the system state (incl. firmware hash and board ID),
switches the LED, runs echo tests, shows the DAQ streams and starts and stops the DAQ. Further tabs edit the layout of
the DAQ plots (plot_config.json), run the digital twin (package twin, functions of examples/twin_config.py) and flash a
bitstream into the FPGA flash (FlashFPGA).

DAQ, twin and FPGA jobs run in separate Python processes (this file with --worker), because the plot windows (Qt)
need the main thread of their process. While a job uses the device, the dashboard releases the connection and connects
again when the job ends.

Usage: uv run run_api.py [--http-port 8081] [--no-browser]   (installed package: run_api)
The project folder is the folder with pyproject.toml (searched from the working directory, like the DAQ of the API):
profiles (run_api.json), plot layout (plot_config.json) and twin functions (examples/twin_config.py) are there.
"""

import argparse
import collections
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
from urllib.parse import urlparse

from serial.tools import list_ports

from api.mcu_api import DeviceAPI
from api.src._basic_api import SYSTEM_STREAM_NAME
from api.src._helper import (
    convert_pin_state,
    convert_rp2_temp_value,
    convert_system_state,
    get_path_to_project,
)

HTML_FILE = Path(__file__).resolve().parent / "run_api.html"
BASE_DIR = Path(
    get_path_to_project()
)  # project folder (pyproject.toml), also used by start_daq() for plot_config.json
PROFILE_FILE = BASE_DIR / "run_api.json"
FIRMWARE_DIR = BASE_DIR.parent / "0_firmware"
USB_VID = 0x2E8A
USB_PIDS = (0x0009, 0x000A)
STATE_INTERVAL = 1.0  # seconds between two reads of the system state
MAX_ERRORS = 3  # failed state reads in a row until the connection is marked as lost
LSL_LOG = re.compile(r"\.cpp:\d+\s+(INFO|WARN|ERR)\|")


# ---------------------------------------------------------------- helpers
def list_usb_devices() -> list[dict]:
    """All serial ports, the RP2 devices (VID 0x2E8A with the PID of the runtime firmware) first"""
    devices = []
    for port in list_ports.comports():
        is_rp2 = port.vid == USB_VID and port.pid in USB_PIDS
        devices.append(
            {
                "port": port.device,
                "description": port.description if port.description and port.description != "n/a" else "",
                "serial": port.serial_number or "",
                "vid_pid": f"{port.vid:04X}:{port.pid:04X}" if port.vid is not None else "",
                "is_rp2": is_rp2,
            }
        )
    devices.sort(key=lambda d: (not d["is_rp2"], d["port"]))
    return devices


def find_build_hashes() -> list[dict]:
    """Firmware hashes of the build folders of 0_firmware (version.h, written by cmake/version_hash.cmake)"""
    builds = []
    for header in sorted(FIRMWARE_DIR.glob("build*/version.h")):
        match = re.search(r'PROGRAM_HASH_STR\s+"([0-9a-fA-F]{8})"', header.read_text(errors="ignore"))
        if match:
            builds.append(
                {
                    "folder": header.parent.name,
                    "hash": match.group(1).lower(),
                    "mtime": header.stat().st_mtime,
                }
            )
    return builds


def validate_settings(data: dict) -> tuple[dict, dict]:
    """Checks the settings from the dashboard, returns (settings, errors)"""
    errors: dict[str, str] = {}
    settings: dict = {"name": str(data.get("name", "")).strip()}
    transport = str(data.get("transport", "usb")).lower()
    if transport not in ("usb", "tcp", "udp"):
        errors["transport"] = "Connection has to be USB, TCP or UDP"
    settings["transport"] = transport
    if transport == "usb":
        settings["com_name"] = str(data.get("com_name", "AUTOCOM")).strip() or "AUTOCOM"
    else:
        host = str(data.get("host", "")).strip()
        if not host or " " in host:
            errors["host"] = "IP address or hostname is missing"
        settings["host"] = host
        try:
            port = int(data.get("port", ""))
            if not 1 <= port <= 65535:
                raise ValueError
            settings["port"] = port
        except (TypeError, ValueError):
            errors["port"] = "Port has to be between 1 and 65535"
    try:
        timeout = float(data.get("timeout", 0.1))
        if not 0.01 <= timeout <= 10.0:
            raise ValueError
        settings["timeout"] = timeout
    except (TypeError, ValueError):
        errors["timeout"] = "Timeout between 0.01 and 10 s"
    return settings, errors


def load_profiles() -> list[dict]:
    try:
        profiles = json.loads(PROFILE_FILE.read_text())
        return [p for p in profiles if isinstance(p, dict) and p.get("name")]
    except (OSError, ValueError):
        return []


def save_profiles(profiles: list[dict]) -> None:
    PROFILE_FILE.write_text(json.dumps(profiles, indent=2, ensure_ascii=False) + "\n")


def describe_target(settings: dict) -> str:
    if settings["transport"] == "usb":
        return f"USB {settings['com_name']}"
    return f"{settings['transport'].upper()} {settings['host']}:{settings['port']}"


LAYOUT_FILE = (
    BASE_DIR / "plot_config.json"
)  # the file which start_daq(do_plot=True) uses (project folder)
FPGA_BUILD_DIR = BASE_DIR.parent / "1_fpga" / "build"
UPLOAD_DIR = Path(tempfile.gettempdir()) / "rp2_dashboard_bitstreams"
RESERVED_STREAM_NAMES = ("filt", "util")  # LSL streams which start_daq() creates itself
PG_COLORS = {"r": "#ff0000", "g": "#00ff00", "b": "#0000ff", "c": "#00ffff", "m": "#ff00ff", "y": "#ffff00",
             "k": "#000000", "w": "#ffffff"}  # fmt: skip
STREAM_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_\-]+$")
COLOR_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")
MAX_UPLOAD_BYTES = 64 * 1024 * 1024


def device_kwargs(settings: dict) -> dict:
    """Arguments of DeviceAPI / FlashFPGA for the connection settings"""
    kwargs: dict = {"timeout": settings["timeout"], "transport": settings["transport"]}
    if settings["transport"] == "usb":
        kwargs["com_name"] = settings["com_name"]
    else:
        kwargs["host"] = settings["host"]
        kwargs["port"] = settings["port"]
    return kwargs


def validate_daq(data: dict) -> dict:
    """Checks the DAQ options from the dashboard (arguments of DeviceAPI.start_daq)"""
    try:
        rate = float(data.get("rate", 1000))
        window = float(data.get("window", 30))
    except (TypeError, ValueError) as err:
        raise ValueError("Sampling rate and window have to be numbers") from err
    if not 0 < rate < 10e3:
        raise ValueError("Sampling rate has to be between 0 and 10000 Hz")
    if not 1 <= window <= 600:
        raise ValueError("Window has to be between 1 and 600 s")
    folder = str(data.get("folder", "runs")).strip() or "runs"
    if not STREAM_NAME_PATTERN.match(folder):
        raise ValueError("Folder name: only letters, digits, _ and -")
    options = {"rate": rate, "window": window, "folder": folder}
    for key in ("plot", "record", "process", "c_reader"):
        options[key] = bool(data.get(key, key != "c_reader"))
    return options


# ---------------------------------------------------------------- DAQ layout (plot_config.json)
def default_layout() -> dict:
    """Default layout of DeviceAPI (_setup_default_plot_layout), the one start_daq() writes if the file is missing"""
    api = DeviceAPI.__new__(DeviceAPI)  # no connection, only the plot configuration is built
    api._plot_config = None
    api._setup_default_plot_layout(do_process=True)
    config = api._plot_config
    return {
        "plot_title": [list(row) for row in config.plot_title],
        "channel_configs": [
            {**channel.__dict__, "position": list(channel.position)} for channel in config.channel_configs
        ],
        "stream_names": [],
    }


def load_layout() -> dict:
    if not LAYOUT_FILE.exists():
        return {**default_layout(), "exists": False}
    data = json.loads(LAYOUT_FILE.read_text(encoding="utf-8"))
    data.setdefault("stream_names", [])
    return {**data, "exists": True}


def validate_layout(data: dict) -> dict:
    """Checks the layout from the dashboard and returns it in the format of plot_config.json"""
    titles = data.get("plot_title")
    if (
        not isinstance(titles, list)
        or not titles
        or not all(isinstance(row, list) and row for row in titles)
    ):
        raise ValueError("The plot grid needs at least one row and one column")
    if len(titles) > 8 or max(len(row) for row in titles) > 8:
        raise ValueError("The plot grid has at most 8 rows and 8 columns")
    plot_title = [
        [(str(t).strip()[:60] or None) if t is not None else None for t in row] for row in titles
    ]

    stream_names = [str(name).strip() for name in data.get("stream_names") or []]
    for name in stream_names:
        if not STREAM_NAME_PATTERN.match(name):
            raise ValueError(f"Invalid stream name {name!r} (allowed: letters, digits, _ and -)")
        if name in RESERVED_STREAM_NAMES:
            raise ValueError(f'The stream name "{name}" is used by start_daq() itself')
    if len(set(stream_names)) != len(stream_names):
        raise ValueError("The stream names have to be unique")

    channels = []
    for idx, ch in enumerate(data.get("channel_configs") or []):
        where = f"Channel {idx + 1}"
        stream = str(ch.get("lsl_stream_name", "")).strip()
        if not STREAM_NAME_PATTERN.match(stream):
            raise ValueError(f"{where}: invalid stream name {stream!r}")
        name = str(ch.get("channel_name", "")).strip()
        if not name:
            raise ValueError(f"{where}: the name is missing")
        try:
            channel_idx = int(ch.get("stream_channel_idx", 0))
            row, col = (int(v) for v in ch.get("position", [0, 0]))
        except (TypeError, ValueError) as err:
            raise ValueError(f"{where}: channel and position have to be numbers") from err
        if not 0 <= channel_idx < 256:
            raise ValueError(f"{where}: channel index has to be between 0 and 255")
        if (
            not (0 <= row < len(plot_title) and 0 <= col < len(plot_title[row]))
            or plot_title[row][col] is None
        ):
            raise ValueError(f"{where}: the plot ({row + 1}, {col + 1}) does not exist or has no title")
        color = str(ch.get("curve_color", "#257de0")).strip()
        color = PG_COLORS.get(color, color)
        if not COLOR_PATTERN.match(color):
            raise ValueError(f"{where}: invalid colour {color!r}")
        channels.append(
            {
                "lsl_stream_name": stream,
                "channel_name": name[:60],
                "channel_unit": str(ch.get("channel_unit", "")).strip()[:20],
                "curve_color": color.lower(),
                "position": [row, col],
                "stream_channel_idx": channel_idx,
            }
        )
    if not channels:
        raise ValueError("The layout needs at least one channel")
    layout = {"plot_title": plot_title, "channel_configs": channels}
    if stream_names:
        layout["stream_names"] = stream_names
    return layout


def save_layout(layout: dict) -> None:
    LAYOUT_FILE.write_text(json.dumps(layout, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- FPGA bitstreams
def list_bitstreams() -> list[dict]:
    """Bitstreams of 1_fpga/build and the uploaded files"""
    files = []
    for source, folder, pattern in (("build", FPGA_BUILD_DIR, "**/*"), ("upload", UPLOAD_DIR, "*")):
        if not folder.exists():
            continue
        for path in sorted(folder.glob(pattern)):
            if path.is_file() and path.suffix.lower() in (".bit", ".bin"):
                stat = path.stat()
                files.append(
                    {
                        "path": str(path),
                        "name": str(path.relative_to(folder)),
                        "source": source,
                        "size": stat.st_size,
                        "mtime": stat.st_mtime,
                    }
                )
    return files


def save_upload(name: str, content: bytes) -> dict:
    name = Path(name).name
    if Path(name).suffix.lower() not in (".bit", ".bin"):
        raise ValueError("Only *.bit and *.bin files")
    safe = re.sub(r"[^A-Za-z0-9_.\-]", "_", name)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / safe
    path.write_bytes(content)
    return {"path": str(path), "name": safe, "size": len(content)}


def validate_fpga(data: dict) -> dict:
    action = str(data.get("action", ""))
    if action not in ("info", "flash", "check", "start", "power_off"):
        raise ValueError(f"Unknown FPGA action: {action}")
    vendor = str(data.get("vendor", "amd")).lower()
    if vendor not in ("amd", "lattice", "ccgm"):
        raise ValueError("Vendor has to be amd, lattice or ccgm")
    options = {"action": action, "vendor": vendor}
    if action in ("flash", "check"):
        path = str(data.get("file", ""))
        if path not in {f["path"] for f in list_bitstreams()}:
            raise ValueError("Please select a bitstream of the list")
        try:
            start_page = int(data.get("start_page", 0))
        except (TypeError, ValueError) as err:
            raise ValueError("Start page has to be an integer") from err
        if start_page < 0:
            raise ValueError("Start page has to be 0 or larger")
        options.update(
            file=path,
            start_page=start_page,
            erase=bool(data.get("erase", False)),
            verify=bool(data.get("verify", True)),
            start_after=bool(data.get("start_after", True)),
        )
    return options


# ---------------------------------------------------------------- digital twin
def twin_config_file() -> Path:
    """examples/twin_config.py of the project folder, otherwise the one of the installed package examples"""
    path = BASE_DIR / "examples" / "twin_config.py"
    if not path.exists():
        import importlib.util

        spec = importlib.util.find_spec("examples")
        if spec is not None and spec.submodule_search_locations:
            path = Path(next(iter(spec.submodule_search_locations))) / "twin_config.py"
    return path


def load_twin_functions() -> dict:
    """Functions of examples/twin_config.py for the pipeline ("Class.method" -> function)"""
    import importlib.util
    import inspect

    path = twin_config_file()
    if not path.exists():
        return {}
    spec = importlib.util.spec_from_file_location("twin_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    functions = {}
    for cls_name, cls in inspect.getmembers(module, inspect.isclass):
        if cls.__module__ != module.__name__:
            continue
        for name, member in cls.__dict__.items():
            if isinstance(member, staticmethod):
                functions[f"{cls_name}.{name}"] = member.__func__
    for name, func in inspect.getmembers(module, inspect.isfunction):
        if func.__module__ == module.__name__ and not name.startswith("_"):
            functions[name] = func
    return functions


def can_end_pipeline(func) -> bool:
    """True if the function can be the last one of the pipeline (NumPy return annotation with data type, checked by the twin)"""
    from twin.digital_twin import DigitalTwin

    try:
        DigitalTwin._format_output_pipeline(func)
    except Exception:
        return False
    return True


def describe_twin_functions() -> list[dict]:
    result = []
    for name, func in load_twin_functions().items():
        doc = (func.__doc__ or "").strip().split("\n")[0]
        result.append({"name": name, "doc": doc, "can_end": can_end_pipeline(func)})
    return result


def validate_twin(data: dict) -> dict:
    mode = str(data.get("mode", "loopback"))
    if mode not in ("loopback", "stream"):
        raise ValueError("Mode has to be loopback or stream")
    functions = load_twin_functions()
    pipeline = [str(name) for name in data.get("pipeline") or []]
    if not pipeline:
        raise ValueError("The pipeline needs at least one function")
    for name in pipeline:
        if name not in functions:
            raise ValueError(f"Unknown pipeline function: {name}")
    if not can_end_pipeline(functions[pipeline[-1]]):
        raise ValueError(
            f"{pipeline[-1]} cannot be the last function of the pipeline: it needs a NumPy return annotation with "
            "data type (e.g. -> np.ndarray[np.int32])"
        )
    try:
        options = {
            "mode": mode,
            "pipeline": pipeline,
            "rate": float(data.get("rate", 500)),
            "window": float(data.get("window", 10)),
            "num_samples": int(data.get("num_samples", 16)),
            "block_samples": int(data.get("block_samples", 64)),
            "signal": {key: float(data.get("signal", {}).get(key, default)) for key, default in
                       (("offset", 36768), ("amp1", 10000), ("freq1", 5), ("amp2", 2000), ("freq2", 100))},
        }  # fmt: skip
    except (TypeError, ValueError, AttributeError) as err:
        raise ValueError("Please check the numbers of the twin settings") from err
    if not 0 < options["rate"] <= 10e3:
        raise ValueError("Sampling rate has to be between 0 and 10000 Hz")
    if not 1 <= options["window"] <= 600:
        raise ValueError("Window has to be between 1 and 600 s")
    if not 1 <= options["num_samples"] <= 4096 or not 1 <= options["block_samples"] <= 4096:
        raise ValueError("Chunk and block size have to be between 1 and 4096")
    options["realtime"] = bool(data.get("realtime", False))
    options["plot"] = bool(data.get("plot", True))
    options["record"] = bool(data.get("record", False))
    source = str(data.get("source", "data0")).strip()
    if mode == "stream" and not STREAM_NAME_PATTERN.match(source):
        raise ValueError("Please enter the name of the LSL source stream")
    options["source"] = source
    return options


# ---------------------------------------------------------------- worker processes
class StopFlag:
    """Stop request of the dashboard: "stop" on stdin or stdin closed. With plot windows (Qt) a timer of the Qt
    application ends the event loop, so the blocking plot call returns"""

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
        if self.timer is not None:
            self.timer.stop()


def open_device(settings: dict, cls=DeviceAPI, **extra):
    return cls(**extra, **device_kwargs(settings))


def daq_worker(settings: dict, options: dict) -> int:
    """Runs DeviceAPI.start_daq() until the dashboard stops it or the plot windows are closed"""
    stop = StopFlag(with_qt=options["plot"])
    dut = open_device(settings)
    is_running = False
    try:
        print("Starting DAQ", flush=True)
        # with plot windows start_daq() returns after they are closed (or the stop request)
        dut.start_daq(
            sampling_rate=options["rate"],
            window_sec=options["window"],
            do_plot=options["plot"],
            do_record=options["record"],
            do_process=options["process"],
            folder_name=options["folder"],
            stream_names=options.get("stream_names") or None,
            use_c_reader=options["c_reader"],
        )
        is_running = True
        while not stop.event.is_set() and not options["plot"]:
            if not dut.is_daq_running:
                raise RuntimeError("DAQ threads stopped")
            stop.event.wait(0.5)
    finally:
        stop.close()
        if is_running:
            dut.stop_daq()
        dut.close()
    return 0


def fpga_worker(settings: dict, options: dict) -> int:
    """Runs one action of FlashFPGA, the progress bars of the API are printed as PROGRESS lines for the dashboard"""
    from api import fpga_api as fpga_module
    from api.fpga_api import FlashFPGA

    def progress(iterable, desc: str = "", **_):
        items = list(iterable)
        step = max(1, len(items) // 200)
        for idx, item in enumerate(items):
            if idx % step == 0:
                print(f"PROGRESS {idx} {len(items)} {desc.rstrip(': ')}", flush=True)
            yield item
        print(f"PROGRESS {len(items)} {len(items)} {desc.rstrip(': ')}", flush=True)

    fpga_module.tqdm = progress
    DeviceAPI.has_fpga = True
    dut = open_device(
        settings, FlashFPGA, vendor=options["vendor"]
    )  # switches the FPGA off (program mode)
    try:
        action = options["action"]
        if action in ("info", "flash", "check"):
            info = dut.get_flash_infos()
            print("RESULT " + json.dumps({"flash": info.__dict__}), flush=True)
        if action == "flash":
            path = Path(options["file"])
            if options["erase"]:
                dut.erase_flash_all()
            dut.write_bitstream_into_flash(
                path, start_page=options["start_page"], do_check=options["verify"]
            )
            print(f"Bitstream {path.name} written", flush=True)
        if action in ("flash", "check") and (action == "check" or options["verify"]):
            if not dut.check_bitstream_from_flash(Path(options["file"]), options["start_page"]):
                raise RuntimeError("The content of the flash differs from the bitstream")
            print("Flash content matches the bitstream", flush=True)
        if action == "start" or (action == "flash" and options["start_after"]):
            dut.set_fpga_power_state(True)
            dut.fpga_do_program_reset()
            dut.fpga_do_logic_reset()
            print("FPGA started (power on, program and logic reset)", flush=True)
        if action == "power_off":
            print("FPGA switched off", flush=True)
    finally:
        dut.close()
    return 0


def twin_worker(settings: dict, options: dict) -> int:
    """Runs the digital twin: loopback test with the device (like examples/run_twin.py) or the twin on an LSL stream"""
    import numpy as np

    from twin import DeviceLoopback, DigitalTwin, DigitalTwinConfig, ErrorMonitor, LslGenerator

    functions = load_twin_functions()
    pipeline = [functions[name] for name in options["pipeline"]]
    stop = StopFlag(with_qt=options["plot"])
    parts: list = []
    monitor = None
    loopback = None
    if options["mode"] == "loopback":
        sig = options["signal"]

        def test_signal(t: np.ndarray) -> np.ndarray:
            return (
                sig["offset"]
                + sig["amp1"] * np.sin(2 * np.pi * sig["freq1"] * t)
                + sig["amp2"] * np.sin(2 * np.pi * sig["freq2"] * t)
            )

        realtime = options["realtime"]
        source = "TestStream"
        generator = LslGenerator(source, options["rate"], test_signal, realtime=realtime)
        twin = DigitalTwin(
            DigitalTwinConfig(
                pipeline=pipeline,
                lsl_layer_name_datasource=source,
                save_h5=options["record"],
                num_samples=options["num_samples"],
            )
        )
        device = open_device(settings)
        loopback = DeviceLoopback(
            process=device.process_data,
            name_in=source,
            name_out="McuEcho",
            label="MCU",
            read_results=device.read_processing_results,
            realtime=realtime,
            generator=generator,
            block_samples=options["block_samples"],
        )
        monitor = ErrorMonitor(
            name_device="McuEcho",
            name_twin=twin.output_stream_name,
            name_out="McuError",
            realtime=realtime,
        )
        parts = [generator, twin, monitor, loopback]
    else:
        twin = DigitalTwin(
            DigitalTwinConfig(
                pipeline=pipeline,
                lsl_layer_name_datasource=options["source"],
                save_h5=options["record"],
                num_samples=options["num_samples"],
            )
        )
        parts = [twin]

    def report() -> None:
        while not stop.event.is_set():
            if monitor is not None:
                print(f"METRIC {json.dumps({'mae': monitor.mae})}", flush=True)
            if loopback is not None and loopback.exception is not None:
                print(f"ERROR Device loopback: {loopback.exception}", flush=True)
                stop.event.set()
            stop.event.wait(1.0)

    try:
        for part in parts:
            part.start()
        print("Twin started", flush=True)
        threading.Thread(target=report, daemon=True).start()
        if options["plot"]:
            extra = [("McuEcho", "MCU", "LSB")] if monitor is not None else None
            errors = [("McuError", "Error", "LSB")] if monitor is not None else None
            twin.plot(
                window_sec=options["window"],
                extra_streams=extra,
                error_streams=errors,
                title_info=(lambda: f"MAE: {monitor.mae:.2f}") if monitor is not None else None,
            )
        else:
            stop.event.wait()
    finally:
        stop.event.set()
        stop.close()
        for part in reversed(parts):
            part.stop()
        if monitor is not None:
            print(f"METRIC {json.dumps({'mae': monitor.mae})}", flush=True)
    return 0


def run_worker(config: dict) -> int:
    """Entry of the worker process (this script with --worker JSON)"""
    import logging

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    worker = {"daq": daq_worker, "fpga": fpga_worker, "twin": twin_worker}[config["kind"]]
    try:
        return worker(config["settings"], config["options"])
    except KeyboardInterrupt:
        return 0
    except Exception as err:
        print(f"ERROR {err}", flush=True)
        return 1


JOB_NAMES = {"daq": "DAQ", "fpga": "FPGA job", "twin": "Twin"}
FPGA_ACTIONS = {
    "info": "reading the flash information",
    "flash": "flashing the bitstream",
    "check": "checking the flash",
    "start": "starting the FPGA",
    "power_off": "switching off the FPGA",
}


@dataclass
class Job:
    """A worker process of the dashboard (this script with --worker)"""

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
        running = self.running
        return {
            "running": running,
            "options": self.options,
            "duration": (time.time() if running else self.ended) - self.started,
            "progress": self.progress,
            "result": self.result,
            "metrics": self.metrics,
            "exit_code": self.exit_code,
        }


# ---------------------------------------------------------------- session
class Session:
    """Holds the API object and everything the dashboard shows. All calls of the API go through self.lock"""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.api: DeviceAPI | None = None
        self.settings: dict | None = None
        self.state: dict | None = None
        self.state_error = ""
        self.num_errors = 0
        self.lost = False
        self.log: collections.deque = collections.deque(maxlen=100)
        self.led_on: bool | None = None
        self.daq_info: dict | None = None
        self.jobs: dict[str, Job] = {}  # worker processes (DAQ, FPGA, twin), the last one of each kind
        self.system_stream_name = ""
        threading.Thread(target=self._state_loop, daemon=True).start()

    # ----- log
    def add_log(self, text: str, level: str = "info") -> None:
        self.log.append({"time": time.time(), "text": text, "level": level})

    # ----- connection
    def connect(self, settings: dict) -> None:
        self.disconnect(quiet=True)
        with self.lock:
            kwargs: dict = {"timeout": settings["timeout"], "transport": settings["transport"]}
            if settings["transport"] == "usb":
                kwargs["com_name"] = settings["com_name"]
            else:
                kwargs["host"] = settings["host"]
                kwargs["port"] = settings["port"]
            self.api = DeviceAPI(**kwargs)
            self.settings = settings
            self.state = None
            self.state_error = ""
            self.num_errors = 0
            self.lost = False
            self.daq_info = None
            self._read_state()
            self.led_on = None if self.state is None else "LED" in self.state["pins"]
        self.add_log(f"Connected to {describe_target(settings)}", "good")
        try:
            self.read_daq_info()
        except Exception as err:  # the state is shown even if the DAQ information is not available
            self.add_log(f"Cannot read the DAQ information: {err}", "warning")

    def disconnect(self, quiet: bool = False) -> None:
        self.stop_all_jobs()
        with self.lock:
            if self.api is not None:
                try:
                    self.api.close()
                except Exception:
                    pass
                if not quiet:
                    self.add_log(f"Disconnected from {describe_target(self.settings)}")
            self.api = None
            self.state = None
            self.lost = False

    def _require_api(self) -> DeviceAPI:
        if self.api is None:
            raise RuntimeError("No device connected")
        return self.api

    def _require_idle(self) -> DeviceAPI:
        api = self._require_api()
        job = self._device_job()
        if job is not None:
            raise RuntimeError(
                f"Not possible while the {JOB_NAMES[job.kind]} is running, please stop it first"
            )
        return api

    def _recover(self) -> None:
        """After a failed command, bytes of the late answer are still in the input buffer and would be read as the answer of the
        next command, so they are dropped"""
        if self.api is not None and self._device_job() is None:
            try:
                time.sleep(0.05)
                self.api._device.empty_buffer()
            except Exception:
                pass

    def run(self, func, *args):
        """Calls a method of the session and cleans the input buffer if it fails"""
        try:
            return func(*args)
        except Exception:
            with self.lock:
                self._recover()
            raise

    # ----- system state
    def _read_state(self) -> None:
        api = self._require_api()
        try:
            state = api.get_state()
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
        self.num_errors = 0
        self.lost = False
        self.state_error = ""
        self.state = {
            "system": state.system,
            "pins": state.pins,
            "clock_khz": state.clock,
            "temp": round(state.temp, 2),
            "firmware": state.firmware,
            "firmware_hash": state.firmware_hash,
            "board_id": state.board_id,
            "runtime": state.runtime,
            "time": time.time(),
        }

    def _state_loop(self) -> None:
        while True:
            time.sleep(STATE_INTERVAL)
            if self.api is None or self._device_job() is not None:
                continue
            if not self.lock.acquire(timeout=0.2):
                continue
            try:
                if self.api is not None and self._device_job() is None:
                    self._read_state()
            except Exception:
                pass
            finally:
                self.lock.release()

    # ----- actions
    def action(self, name: str) -> str:
        with self.lock:
            api = self._require_idle()
            if name == "led_on":
                api.enable_led()
                self.led_on = True
                return "LED on"
            if name == "led_off":
                api.disable_led()
                self.led_on = False
                return "LED off"
            if name == "led_toggle":
                api.toggle_led()
                self.led_on = None if self.led_on is None else not self.led_on
                return "LED toggled"
            if name == "reset":
                api.do_reset()
                # USB: the port comes back after the restart, network: the firmware opens the socket again
                for _ in range(10):
                    try:
                        api.open()
                        break
                    except Exception:
                        time.sleep(0.5)
                else:
                    raise RuntimeError("Device not reachable after the reset, please connect again")
                api._drain_input_buffer(max_tries=3, wait_sec=0.1)
                self.num_errors = 0
                self._read_state()
                return "Reset done, device connected again"
            if name == "refresh":
                self._read_state()
                self.read_daq_info()
                return "State and DAQ information read again"
        raise ValueError(f"Unknown action: {name}")

    def echo_text(self, text: str) -> dict:
        with self.lock:
            api = self._require_idle()
            start = time.perf_counter()
            answer = api.echo(text)
            return {"answer": answer, "ok": answer == text, "ms": 1e3 * (time.perf_counter() - start)}

    def echo_value(self, value: int) -> dict:
        if not -8388608 <= value <= 8388607:
            raise ValueError("Value has to be between -8388608 and 8388607 (24 bit)")
        with self.lock:
            api = self._require_idle()
            start = time.perf_counter()
            answer = api.echo_value(value)
            return {"answer": answer, "ok": answer == value, "ms": 1e3 * (time.perf_counter() - start)}

    # ----- DAQ information
    def read_daq_info(self) -> dict:
        with self.lock:
            api = self._require_idle()
            info: dict = {"streams": [], "processing": None}
            num = api._get_number_daq_tasks()
            configs = [api.get_daq_characteristics(idx) for idx in range(num)]
            # registered for read_processing_results (the results are packets of a DAQ stream)
            api._register_daq_streams(configs)
            for idx, cfg in enumerate(configs):
                info["streams"].append(
                    {
                        "index": idx,
                        "head": f"0x{cfg.head_cmd:02X}",
                        "type": cfg.data_type.name,
                        "channels": cfg.num_channels,
                        "samples": cfg.num_samples,
                        "bytes_sample": cfg.bytes_sample,
                        "signed": cfg.is_signed,
                        "batch": cfg.send_batch,
                        "rate": cfg.sampling_rate,
                        "packet_bytes": cfg.num_bytes_total,
                        "crc": cfg.has_crc,
                    }
                )
            try:
                layout = api.get_processing_layout()
                info["processing"] = {
                    "in": [layout.in_channels, layout.in_samples, layout.in_bytes_value],
                    "out": [layout.out_channels, layout.out_samples, layout.out_bytes_value],
                }
            except Exception:
                api._processing_layout = None
            self.daq_info = info
            return info

    # ----- worker processes (DAQ, FPGA, twin)
    def _device_job(self) -> "Job | None":
        """The running job which holds the connection to the device"""
        for job in self.jobs.values():
            if job.uses_device and job.running:
                return job
        return None

    def _start_job(self, kind: str, options: dict, uses_device: bool) -> "Job":
        with self.lock:
            if kind in self.jobs and self.jobs[kind].running:
                raise RuntimeError(f"The {JOB_NAMES[kind]} is already running")
            if uses_device:
                api = self._require_idle()
                api.close()  # the worker opens its own connection (USB port and TCP socket are exclusive)
            config = {"kind": kind, "settings": self.settings, "options": options}
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(config)],
                cwd=BASE_DIR,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            job = Job(kind=kind, proc=proc, options=options, uses_device=uses_device)
            self.jobs[kind] = job
        threading.Thread(target=self._watch_job, args=(job,), daemon=True).start()
        return job

    def _watch_job(self, job: "Job") -> None:
        """Forwards the output of the worker into the log and connects again when it ends"""
        prefix = {"daq": "DAQ", "fpga": "FPGA", "twin": "Twin"}[job.kind]
        assert job.proc.stdout is not None
        for line in job.proc.stdout:
            line = line.rstrip()
            if not line or "%|" in line:  # skip empty lines and progress bars of tqdm
                continue
            if line.startswith("PROGRESS "):
                _, done, total, *desc = line.split(" ")
                job.progress = {"done": int(done), "total": int(total), "desc": " ".join(desc)}
                continue
            if line.startswith("RESULT "):
                job.result.update(json.loads(line[7:]))
                continue
            if line.startswith("METRIC "):
                job.metrics.update(json.loads(line[7:]))
                continue
            if LSL_LOG.search(line):  # messages of liblsl: only errors
                if (
                    "ERR|" not in line or "re-connecting" in line
                ):  # the inlets lose the outlets at the stop
                    continue
                self.add_log(f"{prefix} (LSL): " + line.split("|", 1)[-1].strip()[:300], "warning")
                continue
            if line.startswith("INFO "):
                level = "info"
            elif line.startswith("WARNING "):
                level = "warning"
            elif "ERROR" in line or "Traceback" in line or "Error" in line:
                level = "critical"
            else:
                level = "info"
            self.add_log(f"{prefix}: " + line[:300], level)
        code = job.proc.wait()
        job.exit_code = code
        job.ended = time.time()
        self.add_log(
            f"{JOB_NAMES[job.kind]} ended" + ("" if code == 0 else f" (exit code {code})"),
            "info" if code == 0 else "critical",
        )
        if not job.uses_device:
            return
        with self.lock:
            if self.api is None:
                return
            for _ in range(20):
                try:
                    self.api.open()
                    self.api._drain_input_buffer(max_tries=3, wait_sec=0.1)
                    self.num_errors = 0
                    self._read_state()
                    self.add_log("Connected again")
                    return
                except Exception:
                    time.sleep(0.5)
            self.lost = True
            self.add_log(
                f"Not connected again after the {JOB_NAMES[job.kind]}, please connect again", "critical"
            )

    def stop_job(self, kind: str, quiet: bool = False) -> None:
        job = self.jobs.get(kind)
        if job is None or not job.running:
            return
        if kind == "fpga":  # stopping in the middle of flashing leaves a broken bitstream
            raise RuntimeError("The FPGA job cannot be stopped, please wait until it ends")
        try:
            assert job.proc.stdin is not None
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

    def stop_all_jobs(self) -> None:
        for kind, job in list(self.jobs.items()):
            if not job.running:
                continue
            if kind == "fpga":
                job.proc.wait()
            else:
                self.stop_job(kind, quiet=True)

    def start_daq(self, options: dict) -> dict:
        layout_names = (load_layout().get("stream_names") or []) if LAYOUT_FILE.exists() else []
        streams = (self.daq_info or {}).get("streams", [])
        if layout_names and len(layout_names) != len(streams):
            raise ValueError(
                f"The DAQ layout names {len(layout_names)} streams, the device has {len(streams)}: "
                "please adapt the stream names in the tab DAQ layout"
            )
        options["stream_names"] = layout_names
        system = [s["index"] for s in streams if s["type"] == "SYSTEM"]
        self.system_stream_name = (
            (layout_names[system[0]] if layout_names else SYSTEM_STREAM_NAME) if system else ""
        )
        job = self._start_job("daq", options, uses_device=True)
        if self.system_stream_name:
            threading.Thread(target=self._system_stream_loop, args=(job.proc,), daemon=True).start()
        names = (
            ("plot", "plot"),
            ("record", "recording"),
            ("process", "processing"),
            ("c_reader", "C reader"),
        )
        parts = [f"{options['rate']:g} Hz"] + [name for key, name in names if options[key]]
        self.add_log("DAQ started (" + ", ".join(parts) + ")", "good")
        return options

    def start_fpga(self, options: dict) -> dict:
        self._start_job("fpga", options, uses_device=True)
        self.add_log(f"FPGA: {FPGA_ACTIONS[options['action']]} started", "good")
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

    def _system_stream_loop(self, proc: subprocess.Popen) -> None:
        """Reads the system state from the LSL stream of the system stream while the DAQ runs (the firmware sends it as
        own DAQ stream, so it does not mix with the other DAQ packets like an answer of GET_SYSTEM_STATE would)"""
        try:
            import pylsl
        except ImportError:
            return
        name = self.system_stream_name
        inlet = None
        deadline = time.time() + 20.0
        while proc.poll() is None and inlet is None:
            infos = pylsl.resolve_byprop("name", name, timeout=1.0)
            # several devices or computers can publish a stream with this name: the one of this computer is used
            local = [info for info in infos if info.hostname() == socket.gethostname()]
            if infos:
                inlet = pylsl.StreamInlet((local or infos)[0])
            elif time.time() > deadline:
                self.add_log(f'No LSL stream "{name}" found (firmware without system stream?)', "warning")
                return
        try:
            while inlet is not None and proc.poll() is None:
                sample, timestamp = inlet.pull_sample(timeout=1.0)
                if sample is not None:
                    self._apply_system_sample(sample, timestamp)
        except Exception as err:
            self.add_log(f'LSL stream "{name}": {err}', "warning")
        finally:
            if inlet is not None:
                inlet.close_stream()

    def _apply_system_sample(self, sample: list, timestamp: float) -> None:
        """Channels of the system stream: state, clock [10 kHz], pins, raw value of the temperature sensor"""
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
        self.state = {
            **state,
            "system": system,
            "pins": pin_text,
            "clock_khz": 10 * clock,
            "temp": round(convert_rp2_temp_value(temp_raw), 2),
            "runtime": float(timestamp),  # timestamp of the device in seconds since the start
            "time": time.time(),
            "source": "lsl",
        }

    # ----- status for the dashboard
    def status(self) -> dict:
        builds = find_build_hashes()
        match = None
        if self.state is not None:
            match = [b["folder"] for b in builds if b["hash"] == self.state["firmware_hash"]]
        busy = self._device_job()
        daq = self.jobs.get("daq")
        return {
            "connected": self.api is not None,
            "lost": self.lost,
            "settings": self.settings,
            "target": describe_target(self.settings) if self.settings and self.api else "",
            "state": self.state,
            "state_error": self.state_error,
            "led_on": self.led_on,
            "busy": busy.kind if busy else "",
            "daq_running": bool(daq and daq.running),
            "daq_options": daq.options if daq else {},
            "daq_duration": time.time() - daq.started if daq and daq.running else 0.0,
            "jobs": {kind: job.as_dict() for kind, job in self.jobs.items()},
            "daq_info": self.daq_info,
            "builds": builds,
            "build_match": match,
            "log": list(self.log)[-40:],
        }


# ---------------------------------------------------------------- HTTP
SESSION: Session


class Handler(BaseHTTPRequestHandler):
    server_version = "DeviceDashboard/1.0"

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send_json(self, data, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self, limit: int) -> bytes:
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length > limit:
            raise ValueError("Request too large")
        return self.rfile.read(length)

    def _read_json(self) -> dict:
        data = json.loads(self._read_body(1_000_000) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("JSON object expected")
        return data

    def _check_origin(self, content_type: str = "application/json") -> bool:
        """Only requests from the dashboard itself (protects against other web pages in the browser)"""
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        if origin is not None and urlparse(origin).netloc != host:
            self._send_json({"error": "Foreign origin"}, 403)
            return False
        if self.headers.get("Content-Type", "").split(";")[0].strip() != content_type:
            self._send_json({"error": f"Content-Type {content_type} expected"}, 415)
            return False
        return True

    def do_GET(self) -> None:
        url = urlparse(self.path)
        try:
            if url.path in ("/", "/index.html"):
                body = HTML_FILE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == "/api/status":
                self._send_json(SESSION.status())
            elif url.path == "/api/devices":
                self._send_json({"usb": list_usb_devices(), "profiles": load_profiles()})
            elif url.path == "/api/layout":
                self._send_json({**load_layout(), "path": str(LAYOUT_FILE)})
            elif url.path == "/api/layout/default":
                self._send_json(default_layout())
            elif url.path == "/api/fpga/files":
                self._send_json({"files": list_bitstreams(), "build_dir": str(FPGA_BUILD_DIR)})
            elif url.path == "/api/twin/functions":
                self._send_json({"functions": describe_twin_functions(), "path": str(twin_config_file())})
            else:
                self._send_json({"error": "Not found"}, 404)
        except Exception as err:
            self._send_json({"error": str(err) or err.__class__.__name__}, 500)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/fpga/upload":
            if not self._check_origin("application/octet-stream"):
                return
            try:
                name = urlparse(self.path).query.removeprefix("name=")
                from urllib.parse import unquote

                info = save_upload(unquote(name), self._read_body(MAX_UPLOAD_BYTES))
                SESSION.add_log(f"Bitstream {info['name']} uploaded ({info['size'] / 1024:.0f} kB)")
                return self._send_json({"ok": True, "file": info})
            except Exception as err:
                return self._send_json({"error": str(err)}, 400)
        if not self._check_origin():
            return
        try:
            data = self._read_json()
            if path == "/api/connect":
                settings, errors = validate_settings(data)
                if errors:
                    return self._send_json({"errors": errors}, 400)
                SESSION.connect(settings)
                return self._send_json({"ok": True})
            if path == "/api/disconnect":
                SESSION.disconnect()
                return self._send_json({"ok": True})
            if path == "/api/profiles/save":
                settings, errors = validate_settings(data)
                if not settings["name"]:
                    errors["name"] = "Name is missing"
                if errors:
                    return self._send_json({"errors": errors}, 400)
                profiles = [p for p in load_profiles() if p["name"] != settings["name"]]
                profiles.append(settings)
                profiles.sort(key=lambda p: p["name"].lower())
                save_profiles(profiles)
                SESSION.add_log(f'Profile "{settings["name"]}" saved')
                return self._send_json({"ok": True, "profiles": profiles})
            if path == "/api/profiles/delete":
                name = str(data.get("name", ""))
                profiles = [p for p in load_profiles() if p["name"] != name]
                save_profiles(profiles)
                SESSION.add_log(f'Profile "{name}" deleted')
                return self._send_json({"ok": True, "profiles": profiles})
            if path == "/api/action":
                return self._send_json(
                    {"ok": True, "message": SESSION.run(SESSION.action, str(data.get("name", "")))}
                )
            if path == "/api/echo":
                if "value" in data:
                    return self._send_json(SESSION.run(SESSION.echo_value, int(data["value"])))
                text = str(data.get("text", ""))
                if not text:
                    raise ValueError("Text is missing")
                return self._send_json(SESSION.run(SESSION.echo_text, text))
            if path == "/api/daq/start":
                options = SESSION.run(SESSION.start_daq, validate_daq(data))
                return self._send_json({"ok": True, "options": options})
            if path == "/api/daq/stop":
                SESSION.stop_job("daq")
                return self._send_json({"ok": True})
            if path == "/api/layout":
                layout = validate_layout(data)
                save_layout(layout)
                SESSION.add_log(f"DAQ layout saved ({LAYOUT_FILE.name})")
                return self._send_json({"ok": True, "layout": layout})
            if path == "/api/fpga/run":
                return self._send_json(
                    {"ok": True, "options": SESSION.run(SESSION.start_fpga, validate_fpga(data))}
                )
            if path == "/api/twin/start":
                return self._send_json(
                    {"ok": True, "options": SESSION.run(SESSION.start_twin, validate_twin(data))}
                )
            if path == "/api/twin/stop":
                SESSION.stop_job("twin")
                return self._send_json({"ok": True})
            return self._send_json({"error": "Not found"}, 404)
        except Exception as err:
            message = str(err) or err.__class__.__name__
            SESSION.add_log(message, "critical")
            return self._send_json({"error": message}, 500)


def main() -> None:
    global SESSION
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--http-port", type=int, default=8081, help="Port of the dashboard (default 8081)"
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser")
    parser.add_argument("--worker", metavar="JSON", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        sys.exit(run_worker(json.loads(args.worker)))

    SESSION = Session()
    server = ThreadingHTTPServer(("127.0.0.1", args.http_port), Handler)
    url = f"http://localhost:{args.http_port}"
    print(f"Dashboard: {url}  (stop with Ctrl+C)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        SESSION.disconnect(quiet=True)
        server.server_close()


if __name__ == "__main__":
    main()

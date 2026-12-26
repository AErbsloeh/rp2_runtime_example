"""Project files and validation of the input of the dashboard"""

import importlib
import inspect
import json
import re
import tempfile
from pathlib import Path

from serial.tools import list_ports

from api._basics.helper import get_path_to_project
from api._basics.interfaces.interface_selector import InterfaceSelector
from api._basics.interfaces.interface_serial import InterfaceSerial
from api.device_api import DeviceAPI

from .fpga_access import parse_values

PROJECT_DIR = get_path_to_project()
PROFILE_FILE = PROJECT_DIR / "run_api.json"
LAYOUT_FILE = PROJECT_DIR / "plot_config.json"
UPLOAD_DIR = Path(tempfile.gettempdir()) / "rp2_dashboard_bitstreams"
BUILD_DIR = PROJECT_DIR.parent / "1_fpga" / "build"
TWIN_MODULE = "examples.twin_config"
RESERVED_STREAM_NAMES = ("filt", "util")
PG_COLORS = {"r": "#ff0000", "g": "#00ff00", "b": "#0000ff", "c": "#00ffff", "m": "#ff00ff", "y": "#ffff00",
             "k": "#000000", "w": "#ffffff"}  # fmt: skip
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_\-]+$")
COLOR_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")
PLOT_TYPES = {"data": "data over time", "histogram": "histogram of the sampling period",
              "period": "sampling period over time", "drift": "drift of the timestamps", "util": "utilization (CPU, RAM)"}  # fmt: skip
FPGA_ACTIONS = {"info": "reading the flash information", "flash": "flashing the bitstream",
                "check": "checking the flash", "start": "starting the FPGA", "power_off": "switching off the FPGA",
                "power_on": "switching on the FPGA power", "program_reset": "program reset of the FPGA", "logic_reset": "logic reset of the FPGA"}  # fmt: skip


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
    rate_message = "Sampling rate has to be a whole number from 1 to 9999 Hz"
    rate = number(data, "rate", 1000, 1, 9999, message=rate_message)
    if not rate.is_integer():
        raise ValueError(rate_message)
    options = {
        "rate": rate,
        "window": number(data, "window", 30, 1, 600, message="Window has to be between 1 and 600 s"),
        "folder": folder,
    }
    return options | {
        key: bool(data.get(key, key != "c_reader")) for key in ("plot", "record", "process", "c_reader")
    }


def default_layout() -> dict:
    """Layout of DeviceAPI._setup_default_plot_layout, which start_daq() writes if the file is missing"""
    api = DeviceAPI.__new__(DeviceAPI)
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


def list_bitstreams() -> list[dict]:
    """Bitstreams of 1_fpga/build and the uploaded ones"""
    files = [
        (p, prefix + p.name)
        for folder, prefix in ((BUILD_DIR, "1_fpga/build/"), (UPLOAD_DIR, ""))
        if folder.is_dir()
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in (".bit", ".bin")
    ]
    return [
        {"path": str(p), "name": name, "size": p.stat().st_size, "mtime": p.stat().st_mtime}
        for p, name in files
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


FPGA_ACCESS_ACTIONS = ("led_on", "led_off", "led_toggle", "duts", "header", "status", "stop", "run")


def validate_fpga_access(data: dict) -> dict:
    """Input of an access to the running FPGA design"""
    options: dict = {"name": str(data.get("name", ""))}
    if options["name"] not in FPGA_ACCESS_ACTIONS:
        raise ValueError(f"Unknown FPGA access: {options['name']}")
    if options["name"] in ("header", "status", "stop", "run"):
        options["dut"] = number(data, "dut", 0, 0, 62, int, "DUT has to be in [0, 62]")
    if options["name"] == "run":
        options["values"] = parse_values(str(data.get("values", "")))
        for key in ("adr_write", "adr_read"):
            options[key] = number(data, key, 0, 0, 63, int, "Address has to be in [0, 63]")
        options["num_outputs"] = None
        if str(data.get("num_outputs") or "").strip():
            message = "Number of outputs has to be in [1, 64] or empty for all"
            options["num_outputs"] = number(data, "num_outputs", 1, 1, 64, int, message)
        options["is_signed"] = bool(data.get("signed"))
        options["timeout"] = number(
            data, "timeout", 1, 0.01, 10, message="Timeout has to be in [0.01, 10] s"
        )
    return options


def load_twin_functions() -> tuple[dict, str]:
    """Functions of examples/twin_config.py ("Class.method" or "function" -> function) and the path of the file"""
    try:
        module = importlib.reload(importlib.import_module(TWIN_MODULE))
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

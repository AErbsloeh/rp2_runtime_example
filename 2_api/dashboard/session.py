"""Connection, state and jobs of the dashboard"""

import collections
import json
import re
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from elasticai.fpga_testing import InterfaceRunner

from api._basics.basic_api import SYSTEM_STREAM_NAME
from api._basics.helper import convert_pin_state, convert_rp2_temp_value, convert_system_state
from api.device_api import DeviceAPI

from . import fpga_access
from .settings import (
    FPGA_ACTIONS,
    LAYOUT_FILE,
    PLOT_TYPES,
    PROJECT_DIR,
    describe_target,
    device_kwargs,
    load_layout,
    number,
)

WORKER_SCRIPT = Path(__file__).resolve().parent.parent / "run_api.py"
STATE_INTERVAL = 1.0
MAX_ERRORS = 3
LSL_LOG = re.compile(r"\.cpp:\d+\s+(INFO|WARN|ERR)\|")
JOB_NAMES = {"daq": "DAQ", "fpga": "FPGA job", "twin": "Twin", "plot": "Plot"}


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
        self.jobs: dict[str, Job] = {}
        self.system_stream_name = ""
        self.log: collections.deque = collections.deque(maxlen=100)
        threading.Thread(target=self._state_loop, daemon=True).start()

    def add_log(self, text: str, level: str = "info") -> None:
        self.log.append({"time": time.time(), "text": text, "level": level})

    def connect(self, settings: dict) -> None:
        self.disconnect(quiet=True)
        with self.lock:
            self.api = DeviceAPI(**device_kwargs(settings))
            device = self.api._device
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
        except Exception as err:
            self.add_log(f"Cannot read the DAQ information: {err}", "warning")

    def disconnect(self, quiet: bool = False) -> None:
        self.stop_all_jobs(keep=("plot",))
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

    def fpga_access(self, options: dict) -> dict:
        """LED and DUTs of the running FPGA design"""
        with self.lock:
            api = self._require_idle()
            name = options["name"]
            if name.startswith("led_"):
                if name == "led_toggle":
                    api.fpga_toggle_led()
                else:
                    api.fpga_control_led(name == "led_on")
                message = "FPGA LED " + {"led_on": "on", "led_off": "off", "led_toggle": "toggled"}[name]
                self.add_log(message)
                return {"message": message}
            device = InterfaceRunner(
                api, bitwidth_data=api._protocol.bitwidth_data, bitwidth_adr=api._protocol.bitwidth_adr
            )
            if name == "duts":
                return {"duts": fpga_access.list_duts(device)}
            slot = options["dut"]
            if name == "header":
                header = fpga_access.read_header(device, slot)
                return {"header": fpga_access.describe_header(slot, header)}
            if name == "status":
                return {"status": fpga_access.read_status(device, slot)}
            if name == "stop":
                self.add_log(f"DUT {slot} stopped")
                return {"status": fpga_access.stop_dut(device, slot)}
            return fpga_access.run_dut(
                device,
                slot,
                values=options["values"],
                adr_write=options["adr_write"],
                adr_read=options["adr_read"],
                num_outputs=options["num_outputs"],
                is_signed=options["is_signed"],
                timeout=options["timeout"],
            )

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
        """State from the system stream while the DAQ runs"""
        import pylsl

        inlet, deadline = None, time.time() + 20.0
        while proc.poll() is None and inlet is None:
            infos = pylsl.resolve_byprop("name", self.system_stream_name, timeout=1.0)
            local = [info for info in infos if info.hostname() == socket.gethostname()]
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
            configs = api.get_daq_configs()
            api._register_daq_streams(configs)
            streams = [{"index": idx, "head": f"0x{c.head_cmd:02X}", "type": c.data_type.name, "channels": c.num_channels,
                        "samples": c.num_samples, "bytes_sample": c.bytes_sample, "signed": c.is_signed,
                        "batch": c.send_batch, "rate": c.sampling_rate, "packet_bytes": c.num_bytes_total} for idx, c in enumerate(configs)]  # fmt: skip
            processing = None
            try:
                p = api.get_processing_layout()
                processing = {"in": [p.in_channels, p.in_samples, p.in_bytes_value],
                              "out": [p.out_channels, p.out_samples, p.out_bytes_value]}  # fmt: skip
            except Exception:
                api._processing_layout = None
            self.daq_info = {"streams": streams, "processing": processing}
            return self.daq_info

    def _start_job(self, kind: str, options: dict, uses_device: bool) -> Job:
        with self.lock:
            if kind in self.jobs and self.jobs[kind].running:
                raise RuntimeError(f"The {JOB_NAMES[kind]} is already running")
            if uses_device:
                self._require_idle().close()
            config = json.dumps({"kind": kind, "settings": self.settings, "options": options})
            proc = subprocess.Popen([sys.executable, str(WORKER_SCRIPT), "--worker", config], cwd=PROJECT_DIR,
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
            elif LSL_LOG.search(line):
                if "ERR|" in line and "re-connecting" not in line:
                    self.add_log(f"{prefix} (LSL): " + line.split("|", 1)[-1].strip()[:300], "warning")
            elif line and "%|" not in line:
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
        if kind == "fpga":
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
        self.stop_job("plot", quiet=True)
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
            "state": self.state, "state_error": self.state_error, "led_on": self.led_on,
            "has_fpga": bool(self.api and self.api.has_fpga), "busy": busy.kind if busy else "",
            "daq_running": bool(daq and daq.running), "daq_options": daq.options if daq else {},
            "daq_duration": time.time() - daq.started if daq and daq.running else 0.0,
            "jobs": {kind: job.as_dict() for kind, job in self.jobs.items()}, "daq_info": self.daq_info,
            "log": list(self.log)[-40:],
        }  # fmt: skip

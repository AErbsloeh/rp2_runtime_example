"""run_api: dashboard for the device API (DeviceAPI) in the browser (http://localhost:8081)"""

import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from api._basics.interfaces.discovery import discover_devices

from .session import Session
from .settings import (
    LAYOUT_FILE,
    can_end_pipeline,
    default_layout,
    list_bitstreams,
    list_recordings,
    list_usb_devices,
    load_layout,
    load_profiles,
    load_twin_functions,
    recording_info,
    save_layout,
    save_profiles,
    save_upload,
    validate_daq,
    validate_fpga,
    validate_fpga_access,
    validate_layout,
    validate_plot,
    validate_settings,
    validate_twin,
)
from .workers import run_worker

HTML_FILE = Path(__file__).resolve().with_name("run_api.html")
MAX_UPLOAD_BYTES = 64 * 1024 * 1024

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


SHUTDOWN_DELAY_SEC = 3.0
SHUTDOWN = {"enabled": True, "server": None, "timer": None}


def cancel_shutdown() -> None:
    timer = SHUTDOWN["timer"]
    if timer is not None:
        timer.cancel()
        SHUTDOWN["timer"] = None


def request_shutdown(data: dict) -> dict:
    """Stops the dashboard at once (Quit) or shortly after the browser tab was closed"""
    if data.get("now") and SHUTDOWN["server"] is not None:
        threading.Timer(0.5, SHUTDOWN["server"].shutdown).start()
    elif SHUTDOWN["enabled"] and SHUTDOWN["server"] is not None:
        cancel_shutdown()
        SHUTDOWN["timer"] = threading.Timer(SHUTDOWN_DELAY_SEC, SHUTDOWN["server"].shutdown)
        SHUTDOWN["timer"].daemon = True
        SHUTDOWN["timer"].start()
    return {"ok": True}


def status(_query: dict) -> dict:
    cancel_shutdown()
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
    "/api/fpga/access": lambda d: {
        "ok": True,
        **SESSION.run(SESSION.fpga_access, validate_fpga_access(d)),
    },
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

    def log_message(self, fmt, *args):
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

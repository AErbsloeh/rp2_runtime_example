"""run_api: dashboard for the device API (DeviceAPI) in the browser (http://localhost:8081)

DAQ, twin and FPGA jobs run in own processes (--worker), as the Qt plot windows need the main thread.

Usage: uv run run_api.py [--http-port 8081] [--no-browser] [--keep-running]
"""

from dashboard.server import main

if __name__ == "__main__":
    main()

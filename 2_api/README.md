# Python API and Runtime for Custom DAQ Hardware
Host side of the RP2xxx runtime template. It talks to the firmware in `0_firmware`, acquires data from the device, publishes it as Lab Streaming Layer (LSL) streams, plots and records it. Optional building blocks cover FPGA boards and a digital twin of the measurement chain.

## Features
| Area                   | What you get                                                                                                                                              | Where                                                               |
|------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|
| Device control         | USB, TCP (WiFi or Ethernet) or UDP (Ethernet) connection, reset, state and pin readout, LED control, echo test                                                                        | `DeviceAPI`                                                         |
| Data acquisition       | Several DAQ streams of the firmware at once, sample or batch transfer, CRC check, package-loss detection, re-synchronisation, sampling rates below 10 kHz | `DeviceAPI.start_daq`                                               |
| Live streaming         | Each DAQ stream is published as LSL stream (`data0`, `data1`, ...), optionally a processed stream `filt`                                                  | `DeviceAPI.start_daq`                                               |
| C reader (optional)    | Reading, decoding and pushing the DAQ packets into LSL in a C thread (`api/_basics/daq/c_reader`), for high data rates                                                      | `DeviceAPI.start_daq(use_c_reader=True)`                            |
| Live plot              | PyQtGraph plot with freely arranged channels, configured in code or by a JSON file                                                                        | `setup_live_plotter`, `add_plot_channel`, `save/load_plotconfigs_*` |
| Recording and analysis | HDF5 recording incl. CPU/RAM utilisation of the host, reading and evaluating the files                                                                    | `DataAPI`, `examples/plot_data.py`                                  |
| FPGA (optional)        | Design templates, flashing of bitstreams, power/program/reset control, LED and data exchange over an SPI middleware                                       | `DeviceAPI`, `FlashFPGA`, `elasticai.fpga_testing`                  |
| Digital twin           | Software model of the measurement chain: processes an LSL stream, records it, plots input against output                                                  | `twin`                                                              |

## Installation Guide
For using this framework, the following software tools are necessary / recommended.
- `uv` package manager ([Link](https://docs.astral.sh/uv/), [Using](https://www.saaspegasus.com/guides/uv-deep-dive/))
- git ([Link](https://git-scm.com/downloads))
- PyCharm Community Version ([Link](https://www.jetbrains.com/de-de/pycharm/download/#section=windows))

We recommended to install all python packages for using this API with a virtual environment (venv). Therefore, we also recommend to `uv` package manager. `uv` is not a standard package installed on your OS. For this, you have to install it in your Terminal (Powershell on Windows) with the following line.
```
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```
Afterwards you can create the venv and installing all packages using this line.
```
uv sync (--refresh --upgrade)
```
In the last step, you activate the Python Environment of your venv. Python 3.13 or 3.14 is needed.

If you create a new repo and you want to use the functionalities of this Python tool. Then please initialise the project.toml using `uv` and write the following code into the terminal.
```
uv add "git+https://github.com/AErbsloeh/rp2_runtime_example.git#subdirectory=2_api"
```
The packages `api` and `twin` are installed. The package `elasticai-hw-measurements` is part of this environment, `DeviceAPI` uses its protocol of the FPGA (`VerilogProtocol`). The design templates and build scripts of the package are used in the folder `1_fpga` with its own environment, see [`1_fpga/README.md`](../1_fpga/README.md).

## Quick Start
Flash the firmware of `0_firmware` on the RP2xxx and run:
```python
from api import DeviceAPI, discover_devices

dut = DeviceAPI()                              # USB, the serial port is found by the VID of the RP2xxx
dut.start_daq(sampling_rate=1000.0, window_sec=10.0)   # blocks while the plot window is open
dut.stop_daq()
```
Further scripts are listed in [Examples](#examples).

## Folder Structure
| Folder or file of `api` | Content                                                                                       |
|-------------------------|-----------------------------------------------------------------------------------------------|
| `device_api.py`         | `DeviceAPI`: access to the device, its settings and the LSL streams and tasks of the DAQ      |
| `data_api.py`           | `DataAPI`: evaluation of the recordings                                                       |
| `definitions.py`        | commands, matching the firmware                                                               |
| `_basics/`              | basic functions which are used and not changed (device and RPC protocol)                      |
| `_basics/interfaces/`   | USB, TCP and UDP connection and the discovery of devices in the network                       |
| `_basics/daq/`          | LSL streams, live plot and C reader                                                           |
| `dev/`                  | for the development of the device, not needed to use it (`FlashFPGA`, reading of bitstreams)  |

## Device Control
The API has two layers: `BasicAPI` (`api/_basics/basic_api.py`) is generic and does not need changes: connection via USB, TCP or UDP, RPC protocol, system state, LED, reading and decoding of the DAQ packets, preparation of the DAQ and LSL stream descriptions, `stop_daq`/`wait_daq`/`do_reset` and the plot definitions (also from JSON). `DeviceBase` (`api/_basics/device_base.py`) builds on it with the functions of each device (data processing, FPGA, start of the DAQ). `DeviceAPI` (`api/device_api.py`) is the application-specific part which you adapt: the settings of the device, the LSL streams and tasks of `start_daq` (processing, recording), the processing function and the default plot layout.

The transports are exchangeable classes with the common base `Interface` (`api/_basics/interfaces/interface.py`): `InterfaceSerial` (USB, also Bluetooth SPP), `InterfaceTcp` and `InterfaceUdp` (both on `InterfaceNetwork`). All take `host`, `port`, `num_bytes_head`, `num_bytes_data` and `timeout`, have the same methods (`open`, `close`, `read`, `write`, `write_wfb`, `empty_buffer`, `fileno`, `timeout`, `convert`, ...) and the class methods `find_devices()` (serial ports of RP2 devices or addresses of the discovery) and `is_device_available(host)`. `host="auto"` takes the first device of `find_devices()`. `InterfaceSelector` (`api/_basics/interfaces/interface_selector.py`) selects the class by the name of the transport (`get_class`, `get_transports`) and creates the interface (`build`), `BasicAPI` only calls `InterfaceSelector.build(transport, host, port, ...)`. A new transport is a new subclass of `Interface` with its `TRANSPORT` name in `InterfaceSelector.get_classes()`. `do_reset()` waits with `is_device_available` until the device is back (USB port or answer of the discovery).

```python
dut = DeviceAPI()                                                       # USB, host="auto": first RP2 port (or e.g. host="COM3")
dut = DeviceAPI(transport="tcp", host="172.20.10.5", port=4242)        # TCP: WiFi (firmware backend wifi) or Ethernet (eth_tcp), "wifi" works too
dut = DeviceAPI(transport="udp", host="192.168.1.50", port=4242)       # UDP: Ethernet (firmware backend eth_udp), no protection against lost data
dut = DeviceAPI(transport="tcp", host="auto")                          # first device in the network with TCP (discovery, address and port from it)
discover_devices(transport="tcp")       # list of the devices in the network (DiscoveredDevice: host, port, transport, link, mac, board_id, name)

dut.echo("hello")        # communication test with a string
dut.echo_value(-1234)    # loopback of one signed 24 bit integer (returns the value from the device)
dut.process_data(-1234)  # puts one signed 24 bit integer into the first value of the input block and starts `run_sequential` of the firmware (no response, the result is part of the DAQ stream `data1`, read it with `dut.read_processing_results()`)
dut.apply_data(np.array([[1], [2]], dtype="<u2"))  # writes a whole input block (layout: `dut.get_processing_layout()`), each transmission has a counter
dut.process_data()  # hands the applied block to `run_sequential`
dut.get_state()          # system state, last error (`error`), active pins, firmware version and hash of the firmware sources (`firmware_hash`), unique board ID (`board_id`)
dut.toggle_led()         # also enable_led(), disable_led()
dut.do_reset()           # restart of the firmware
```
**Discovery in the network:** The Ethernet and WiFi transport of the firmware answer a UDP broadcast on port 4243 (`TRANSPORT_ETH_DISCOVERY_PORT`, `TRANSPORT_WIFI_DISCOVERY_PORT`, 0: off) with transport, address, port, MAC address, board ID and hostname. `discover_devices()` sends the request to the broadcast address of each network of the computer and collects the answers (default 1 s). With Ethernet, the W5500 needs socket 2 (1 kB) for it, so the data get at most 8 kB of its buffer.

Names of pins and states of your own firmware are added with `extend_pins_list` and `extend_states_list`. The commands are defined in `api/definitions.py` and correspond to the callbacks of the firmware (`0_firmware/callbacks`).

## Dashboard
`run_api.py` starts the dashboard, the main tool for the user: it uses the API in the browser (http://localhost:8081). The code is in `dashboard/`: `server.py` (HTTP), `session.py` (connection and jobs), `workers.py` (DAQ, FPGA, twin and plot processes), `settings.py` (input and project files) and `run_api.html` (page). It is part of the built package and installed there as command `run_api`.
```
uv run run_api.py                            # --http-port 8081, --no-browser, --keep-running
```
Start it in the project folder (the one with `pyproject.toml`, otherwise the working directory): the profiles (`run_api.json`) and the plot layout (`plot_config.json`) are kept there. The twin functions come from the module `examples.twin_config` (`examples/twin_config.py`).
The left side holds the tabs, the status of the device (state, last error, temperature, runtime since reset, read every second), the control (LED, reset, quit the dashboard) and the log.
- **Tab Settings:** after selecting USB, TCP or UDP, the overview lists the devices found: the serial ports (RP2 devices first) or the devices in the network (discovery, see below). A click takes the port or the address. "Search again" repeats the search. Devices are saved as profiles in `run_api.json` together with the timeout. The names of the pins and system states come from the API (`extend_pins_list`, `extend_states_list` in your `DeviceAPI`), the dashboard has no settings for them. A profile is loaded with "Load profile", the button "Connect" changes to "Disconnect" while connected.
- **Control:** LED, echo (an integer is sent with `echo_value`, everything else with `echo`), reset.
- **Tab Device info:** everything of `get_state()` (state, temperature, runtime since reset, system clock, firmware version, `firmware_hash`, `board_id`, active pins), the DAQ streams of the device (head, type, channels, samples, bytes, mode, rate, packet size, LSL name) and the layout of the processing blocks. "Refresh" reads them again (e.g. after a new firmware).
- **Tab DAQ:** start and stop of `start_daq()` with LSL, plot windows, recording, processing and C reader as options, the DAQ streams of the device with their LSL names (`stream_names` of `start_daq`) and the layout of the plots in `plot_config.json` (plot grid with titles, empty title = free place, and the channels with stream, channel index, name, unit, colour and plot). The DAQ uses the saved layout from the next start on. While the DAQ runs, the status comes from the system stream of the firmware.
- **Tab DAQ twin:** the digital twin of the package `twin` with a pipeline of the functions of `examples/twin_config.py`. "Loopback test with the device" runs the flow of `examples/run_twin.py` (test signal, `DeviceLoopback`, twin, `ErrorMonitor`, live plot) and shows the running MAE, "Twin on an LSL stream" processes a stream of the running DAQ (e.g. `data0`).
- **Tab Recordings:** the recordings (`*.h5`) of the DAQ in a folder of the project folder (default: the folder of the DAQ, `runs`), the newest first. A click shows the streams of the file (type, channels, rate, samples, duration, labels). "Plot" opens the plots of `examples/plot_data.py` for the selected streams in own matplotlib windows: data over time, histogram of the sampling period, sampling period over time, drift of the timestamps (both optional with logarithmic y axis) and the utilization (stream `util`). No device is needed, a new plot replaces the open windows.
- **Tab FPGA:** flashes a bitstream of `1_fpga/build` or an uploaded one (`*.bit`, `*.bin`) with `FlashFPGA` (vendor, start page, erase, check, start of the FPGA afterwards, progress bar), reads the flash information, starts the FPGA or does the single steps (power on and off, program and logic reset). It shows the running job also in the status card. "Test design" lists the DUTs of the design, writes the inputs of a DUT, starts it, waits until it is ready and shows its outputs and the clock cycles of the run. It also reads the header and the status of a DUT and stops it (`dashboard/fpga_access.py` with `InterfaceRunner`); the LED of the FPGA is switched at the top of this tab. Both need a declared FPGA (`_has_fpga`) and a started design. It needs a firmware with FPGA support.

DAQ, twin and FPGA jobs run in own Python processes (the plot windows need the main thread). While a job uses the device (DAQ, loopback test, FPGA), the dashboard releases the connection and connects again afterwards.

## Data Acquisition
`start_daq(sampling_rate, window_sec, do_plot, do_record, do_process, folder_name, stream_names, use_c_reader)` reads the DAQ streams of the firmware and starts the acquisition.
- **Several streams**: The firmware can provide multiple DAQ streams with own packet ids, channels and transfer modes (sample or batch). The transfer mode and the buffer sizes are fixed by the firmware at initialisation and cannot be changed through the API; they are read with `get_daq_characteristics`. Each one is published as own LSL stream: `data0`, `data1`, ... or the names in `stream_names`. A stream of the type `SYSTEM` is called `system` (channels `state`, `clock` in 10 kHz, `pins`, `temp_raw`, one sample per second), so the system state is available and recorded while the DAQ runs.
- **Robust transfer**: Packets of different streams may arrive in any order. The API checks tail byte and CRC, detects lost packets and re-synchronises after corrupt data. `stop_daq()` reports the number of losses.
- **Processing**: With `do_process=True` the first stream is processed and published as LSL stream `filt`. The function is an example in `device_api.py` and has to be adapted to your project.
- **C reader**: With `use_c_reader=True` the C thread of `api/_basics/daq/c_reader` reads the interface, decodes the packets and pushes them into the LSL streams (format `int32`) without the Python interpreter. The library is built with the system C compiler on first use (POSIX only, see `api/_basics/daq/c_reader/README.md`); the processing, recording and plot work as before. `stop_daq()` reports losses and skipped bytes of the C reader.
- **Waiting**: `wait_daq(seconds)` waits and raises errors of the threads (e.g. missing consumers or lost device). Without plot, the call of `start_daq` returns directly.

## Live Plot
The plot shows LSL channels in a grid of plots, the time axis is relative to now.
```python
dut.setup_live_plotter(plot_titles=[["Raw", "Filtered"]])               # grid of plots [row][column]
dut.add_plot_channel("data0", "CH0 Raw", "LSB", "r", (0, 0), 0)         # stream, name, unit, colour, position, channel
dut.add_plot_channel("filt", "CH0 Filtered", "LSB", "b", (0, 1), 0)
dut.save_plotconfigs_to_json("config.json")                             # and load_plotconfigs_from_json(...)
```
If no layout is defined in code, `start_daq(do_plot=True)` uses the file `plot_config.json` in the project folder (`2_api`). If the file does not exist, it is created from the internal template `_setup_default_plot_layout` in `api/device_api.py` (2x2 plots with `data0`, `data1` and `filt`) and applied. Change the file (names, units, colours, positions) to adapt the plot, it is used from the next start on. Delete it to get the default layout again (e.g. after the streams of the firmware changed).
Names, units and positions of the plot channels are also written into the metadata of the LSL streams and of the recording.
Mouse control of the plot window (all plots share the time axis):
- **Left mouse button, drag**: select a time range, all plots zoom into it. The plots are frozen, so the range does not move away.
- **Mouse wheel / middle mouse button**: zoom or move the time axis. The y-axis always fits the visible data.
- **Right click**: freeze all plots or continue with the live data (the data are still received and recorded while frozen).
- **Double click**: back to the whole time window with live data.

The context menu of PyQtGraph is disabled for this.

## Recording and Analysis
With `do_record=True` all streams (and the utilisation `util` of the host) are written into one HDF5 file in the folder `runs` of the project (`folder_name`). The `DataAPI` reads the files:
```python
from pathlib import Path
from api import DataAPI, get_path_to_project

data_api = DataAPI(Path(get_path_to_project()) / "runs")
data_api.select_file(-1)                  # newest file
data = data_api.get_data("data0")         # StreamRecording: time, data, sampling_rate, label, units, ...
```
`examples/plot_data.py` shows plots of the transient, the sampling time, its drift and the host utilisation.

## FPGA Support (optional)
The runtime can program and control an FPGA connected to the MCU (flash, power, program and reset lines, SPI middleware). Enabling it in the firmware and the design templates are described in [`../1_fpga/README.md`](../1_fpga/README.md). `DeviceAPI` offers everything to use a flashed FPGA (power, program and logic reset, LED, data transfer, DUTs), `FlashFPGA` (`from api.dev import FlashFPGA`) only writes, checks and erases the flash. The developer of the device declares the FPGA with `_has_fpga = True` in `DeviceAPI` (`api/device_api.py`). `examples/use_fpga.py` shows the complete workflow.

## Digital Twin
The package `twin` is a software model of the measurement chain behind the device (e.g. DAC → amplifier → filter → ADC). It receives the data of an LSL stream (from the `DeviceAPI`, e.g. `data0`, or any other source), sends it through a pipeline of your functions and publishes the result as new LSL stream.
```python
from twin import DigitalTwin, DigitalTwinConfig

config = DigitalTwinConfig(
    pipeline=[
        func_a, 
        func_b
    ],                                     # last function needs a np.ndarray return annotation
    lsl_layer_name_datasource="data0",     # LSL stream with the input data
    save_h5=True,
)
twin = DigitalTwin(config)
twin.start()
twin.plot(window_sec=10.0)                 # blocks until the window is closed (or twin.wait(seconds))
twin.stop()
```
- **Same infrastructure as the DeviceAPI**: The twin runs on the thread handler of the API, so LSL streams, recording and live plot are the ones of the API.
- **Pipeline**: Each function gets the chunk of the previous one as NumPy array `[samples, channels]`. The last function must be annotated with a NumPy return type (e.g. `-> np.ndarray[np.float32]`), which defines the data type of the output stream. The pipeline must not change the number of channels.
- **Output stream**: `DigitalTwinOutput` (`output_stream_name`) has the channels, metadata, sampling rate and timestamps of the input.
- **Recording**: With `save_h5=True` the output is recorded in `path2save` (default: `runs`) in the format of the DeviceAPI, so the `DataAPI` reads it. The attribute `process_pipeline` lists the pipeline functions.
- **Plot**: `plot()` shows the input in the first row and the output of the twin in the last row, each channel in own column. Further LSL streams with the same channels (e.g. data returned from the device) are added as rows in between with `plot(extra_streams=[("StreamName", "Label", "unit")])`.
- **Latency**: `num_samples` is the chunk size of one processing step, the latency is about `num_samples / sampling rate`.

For a running device, start the DAQ without own plot (`start_daq(..., do_plot=False)`) and start the twin in the same or in a second process.

`examples/run_twin.py` is the short example without a running DAQ. The pipeline is `FirmwareProcessing.run_sequential` of `examples/twin_config.py`, the model of `run_sequential` in `0_firmware/src/user_logic.c` (each byte of the value is shifted one bit to the right). Change the model together with the firmware. The flow is always the same: generator → `DeviceLoopback` (device) → twin → `ErrorMonitor` → live plot. `LoopbackTest(twin, process, read_results, signal, sampling_rate, realtime)` bundles these steps with `start()`, `plot()`, `stop()`, `mae` and `exception`, so the flag `REALTIME` is only given once. It is built from the helpers of the package `twin`:
- `LslGenerator(name, sampling_rate, func, realtime=True)` publishes test data as LSL stream, `func` maps the time in seconds to the values. With `realtime=False` it has no clock, a consumer requests the blocks with `push_block(n)` and the timestamps are the time of the signal.
- `DeviceLoopback(process, name_in, name_out, read_results=..., realtime=True, generator=None, block_samples=64)` sends the samples of an LSL stream one by one to the device and publishes the returned values as new stream (e.g. `process=DeviceAPI().process_data`, so the data are processed by `run_sequential(in, out)` in `0_firmware/src/user_logic.c`). The device sends the results with the DAQ stream of the processing output and not as response of `process_data()`. With `read_results=DeviceAPI().read_processing_results` the loopback reads this stream from the device and assigns the results in the order of sending to the timestamps of the source. It needs the same `DeviceAPI` object for both functions and must not be used while `start_daq` reads the device. Without `read_results` it publishes the return value of `process` (the sample is skipped on None, each sample is one round trip and the loopback logs the measured round trip time when it is stopped).
  - `realtime=True`: The samples are sent as they arrive in the stream, the results are published delayed by one block of the device (`num_samples` of `daq_out` in the firmware). The device must keep up with the source.
  - `realtime=False` (the functional test): The loopback needs the `generator` (with `realtime=False`) of the stream `name_in`. It requests a block of `block_samples` samples, sends it to the device, waits for all results and then requests the next block. So the stream is continuous until you stop it, runs as fast as the device answers and nothing is lost. The delay of the device does not matter. `block_samples` must be a multiple of the block size of the output stream, otherwise the loopback stops with a `TimeoutError` (available in `exception`, it is logged). The timestamps are the time of the signal, so the plot shows the time of the signal and not the wall clock.
- `ErrorMonitor(name_device, name_twin, name_out, realtime=True)` assigns the samples of the device and of the twin by their timestamps and publishes the running error (device minus twin) as LSL stream. Start it before the loopback. With `realtime=False` it reads larger chunks to keep up with the faster streams. Show the streams in the plot with `twin.plot(extra_streams=[("McuEcho", "MCU", "LSB")], error_streams=[("McuError", "Error", "LSB")], title_info=lambda: f"MAE: {monitor.mae:.2f}")`, the error is the last row and the title shows the runtime and the running mean absolute error (`monitor.mae`). It logs the number of compared samples and the largest error when it is stopped.

The live plot freezes if you zoom (right click: continue, double click: reset the zoom).

The models of the example are in `examples/twin_config.py`. Replace them by the models of your own hardware.

## Development Environment
The `devenv.nix` provides Python 3.13, `uv`, `ruff` and tasks (`devenv tasks run <name>`):
- `test:fast` (without hardware and simulation), `test:hardware`, `test:simulation`, `test:all`, `test:coverage`
- The script `run_tests_local` runs `check:local` (`test:fast` and the lint checks) and then `test:hardware` (without a connected board these tests are reported as `xfail`)
- `project:sync` and `package:build`
- The script `fix_linting` formats and checks the code (`ruff`, `alejandra`, `tombi`).

## Contributing
It is recommended that each new feature will be edited in a new branch. If the integration is done and all tests are run successfully, please create a pull request for merging it back into the main branch. 

## Benchmarks
After flashing the hardware with the template firmware, you can run a benchmark to define when the applied sampling rate will break the end-to-end data transfer. 
<p>
<img src="docu/sample_process.svg" width="500">
<img src="docu/batch_process.svg" width="500">
</p>
In this example, a sweep is done from 10 Hz to 7 kHz for sample data transmission (left) and batch data transmission (right). The coefficient is defined as ratio of the measured sampling rate from the timestamps vs. applied sampling rate. Ideally, it is one with less variation.
As expected, in sample mod, the data transmission is broken down when the sampling rate is above 1 kHz. The batch mod is not affected by this.

You can find the benchmark script in `examples/benchmark.py`.

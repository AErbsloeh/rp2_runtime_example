# FPGA Design Folder
This folder is the place for the design of the FPGA that is connected to the MCU: HDL sources, constraints, build scripts and the generated bitstreams. The firmware (`0_firmware`) and the Python API (`2_api`) program and control the FPGA: SPI flash of the FPGA, power, program and reset lines and an SPI middleware for data exchange.

## Enable the FPGA Support
The support has to be enabled on both sides:
1. **Firmware**: Enable `peri_fpga_flash` and `peri_fpga_logic` in `LINK_LIBS` of `../0_firmware/CMakeLists.txt` and uncomment the FPGA block in `hardware_io.h` and `hardware_io.c`. CMake then sets `ADD_FPGA_SUPPORT` and adds `callbacks/fpga_callbacks.c`.
2. **Python**: The developer of the device declares the FPGA once with `_has_fpga = True` in `DeviceAPI` (`2_api/api/device_api.py`), the property `has_fpga` shows it. Without it the FPGA functions of `DeviceAPI` and `FlashFPGA()` raise a `RuntimeError` and the tests with hardware are skipped.

## Setup
The package `elasticai-hw-measurements` delivers the design templates, the build scripts, the simulation and the test cases for the device. It is loaded from GitHub (see `pyproject.toml`). Run these commands once in this folder after cloning the repository:
```bash
uv sync
uv run python -c "from elasticai.fpga_testing import copy_oss_cad_scripts; copy_oss_cad_scripts()"
devenv shell
```
The second line creates the build scripts `scripts/*.mk` and `fpga.nix`, which are not part of the repository, and a `Makefile` if there is none. `make` and the build tools in the devenv shell need them, so run it before `devenv shell`. If the OSS CAD Suite is missing, install it in this shell with `download_oss_cad`.

A newer version of the package is loaded with:
```bash
uv lock --upgrade-package elasticai-hw-measurements && uv sync
```
Afterwards run `copy_oss_cad_scripts()` again to update the build scripts. An existing `fpga.nix` is kept, delete it before to get the new one. The folder `2_api` has its own environment, so update the package there as well.

## Creating the Design
Copy the template of your board, e.g. for the elasticAI.env5 (others: `TargetsDevice.ENV6_MINI`, `TargetsDevice.ARTY7`):
```bash
uv run python -c "from elasticai.fpga_testing.copy_design import TargetsDevice, copy_design_files; copy_design_files(TargetsDevice.ENV5)"
```

| File or folder | Content |
|----------------|---------|
| `designs`      | Top module, middleware, echo DUT and constraints |
| `tests`        | cocotb testbenches and their runner `<board>_test.py` |
| `<board>_device.py` | Host file for testing the design on the device |
| `Makefile`     | The device of the board is selected |

Use only one board, a second one is mixed with the files of the first one. Existing design files are overwritten by a further call. `uv run ruff check --fix` sorts the imports of the copied files for the linting of the workflow.

A further skeleton (e.g. of elasticAI.creator) is added to `test_dut.v` with `add_skeleton_to_design` of `elasticai.fpga_testing.on_device.skeleton`. The frame has to match `DeviceAPI._protocol` (command, address, data = 2, 6, 16 bit), so keep the default bitwidths.

## Building and Flashing the Bitstream
Set the device, `TOP` and `FREQ` in the `Makefile` and build the bitstream in the devenv shell:
```bash
make bitstream
```
The result is `build/TOP_MODULE.bin` (Lattice) or `build/TOP_MODULE.bit` (AMD). It is written into the flash of the FPGA with the tab FPGA of the dashboard or with `FlashFPGA`, see `examples/use_fpga.py` in `../2_api`.

## Testing the Design on the Device
The host file `<board>_device.py` connects `DeviceAPI` of the runtime with the test cases of `elasticai-hw-measurements`. It reads the header of all DUTs and runs the test case of each type (e.g. echo). First declare the FPGA in `DeviceAPI` (see above) and write the bitstream into the flash. Then start the file in the environment of `2_api`:
```bash
cd ../2_api
uv run python ../1_fpga/<board>_device.py
```
The plots and results are saved in `2_api/runs`. The test cases of networks and preprocessing are in elasticAI.creator and elasticAI.preprocessor, they are handed over with the argument `cases` of `run_embedded_test`, see the [README of fpga_testing](https://github.com/es-ude/elastic-ai.hw-measurements/blob/main/elasticai/fpga_testing/README.md#running-the-test-cases).

## Bitstream in the GitHub Workflow
The workflow `fpga.yml` builds the bitstream for the `DEVICE` of the `Makefile` (default: Lattice iCE40 UP5K). It creates the build scripts and a missing `Makefile` from the template.
- If the folder `designs` contains Verilog files (`*.v`), the workflow builds exactly this design. It needs the top module `TOP_MODULE` and the constraint file (`io.pcf`).
- If the folder `designs` is empty, the workflow copies the default design of the elasticAI.env6-mini (`copy_design_files(TargetsDevice.ENV6_MINI)`) and builds it.

## Simulation with cocotb and pytest
Verilog modules are simulated with [cocotb](https://www.cocotb.org/) and Icarus Verilog (`iverilog`, part of the devenv; otherwise install it or use the OSS CAD suite). The simulations are run by pytest through the fixture `cocotb_test_fixture` of `elasticai.fpga_testing`, which `conftest.py` enables via `pytest_plugins`.
```bash
uv run pytest -m simulation
```
A simulation consists of a cocotb testbench (`@cocotb.test()` with `@eai_testbench`) and a pytest function marked with `@pytest.mark.simulation`. It passes test data with `cocotb_test_fixture.write(...)`, sets the top module and the sources and starts the simulation with `run(params=..., defines=...)`; see `tests/data_register_test.py` as an example. Every parameter set of a test ends up in its own folder in `build_test/` (ignored by git) including the waveform files (`.vcd`).

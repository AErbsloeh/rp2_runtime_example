"""Access to the DUTs (device under test) of the running FPGA design for the tab FPGA of the dashboard"""

from elasticai.fpga_testing import ConfigurationDUT, InterfaceRunner, StatusDUT
from elasticai.fpga_testing.definitions import ConfigurationID

NUM_ADDRESSES = 64  # 6 bit address in the frame
MAX_CYCLES = 2**18 - 1  # Value of the cycle counter after an overflow
# These skeletons of elasticai.fpga_testing have their values at the upper bits of the data field, all others at the lower
UPPER_BITS = (ConfigurationID.Echo, ConfigurationID.RAM, ConfigurationID.MULT, ConfigurationID.MAC)


def parse_values(text: str) -> list[int]:
    """Integer values from a text, separated by comma, semicolon or white space (decimal or hexadecimal with 0x)"""
    values = []
    for word in text.replace(",", " ").replace(";", " ").split():
        try:
            values.append(int(word, 16 if "0x" in word.lower() else 10))
        except ValueError:
            raise ValueError(f"'{word}' is not an integer value") from None
    if not 0 < len(values) <= NUM_ADDRESSES:
        raise ValueError(f"Please enter 1 to {NUM_ADDRESSES} values")
    return values


def list_duts(device: InterfaceRunner) -> list[dict]:
    """Header of all DUTs in the design. Every DUT is selected once, which resets the one before"""
    return [describe_header(slot, header) for slot, header in device.get_dut_configs().items()]


def read_header(device: InterfaceRunner, slot: int) -> ConfigurationDUT:
    """Selecting the DUT and reading its header"""
    header = device.get_dut_config(slot)
    if not 0 <= slot < header.num_duts:
        raise ValueError(f"There is no DUT {slot}, the design has {header.num_duts} DUT(s)")
    return header


def read_status(device: InterfaceRunner, slot: int) -> dict:
    """Status and clock cycles of the last run. They are cleared, if another DUT was selected before"""
    header = read_header(device, slot)
    return describe_status(device.get_status(), header.clock_cycles)


def stop_dut(device: InterfaceRunner, slot: int) -> dict:
    """Stopping the DUT, which resets it"""
    read_header(device, slot)
    device.stop()
    return read_status(device, slot)


def run_dut(
    device: InterfaceRunner,
    slot: int,
    values: list[int],
    adr_write: int = 0,
    adr_read: int = 0,
    num_outputs: int | None = None,
    is_signed: bool = False,
    timeout: float = 1.0,
) -> dict:
    """Writing the inputs, starting the DUT, waiting until it is ready and reading its outputs
    :param device:      Connection to the FPGA
    :param slot:        Number of the DUT
    :param values:      Input values
    :param adr_write:   Address of the first input
    :param adr_read:    Address of the first output
    :param num_outputs: Number of outputs to read (None: all of the header)
    :param is_signed:   True if inputs and outputs are signed
    :param timeout:     Longest time of the run in seconds
    :return:            Dictionary with the outputs, their bitwidth, the status and the clock cycles
    """
    header = read_header(device, slot)
    if num_outputs is None:
        num_outputs = header.num_outputs
    _check_addresses(device, "inputs", adr_write, len(values), header.bitwidth_input)
    _check_addresses(device, "outputs", adr_read, num_outputs, header.bitwidth_output)

    _write_inputs(device, header, values, adr_write, is_signed)
    if header.dut_type != ConfigurationID.RAM:  # The RAM has no run
        device.start()
        try:
            status = device.wait_until_ready(timeout)
        except TimeoutError:
            raise RuntimeError(
                f"The DUT is still busy after {timeout:g} s. Wait and read the status or stop it"
            ) from None
        if not status.is_done:
            raise RuntimeError("The run has no result (some DUTs only have one after several inputs)")

    outputs = _read_outputs(device, header, num_outputs, adr_read, is_signed)
    return {"values": outputs, "bitwidth": header.bitwidth_output, "status": read_status(device, slot)}


def describe_header(slot: int, header: ConfigurationDUT) -> dict:
    return {"slot": slot, "dut_id": f"{header.dut_id:016X}", "type": header.get_dut_name, "num_duts": header.num_duts,
            "num_inputs": header.num_inputs, "bitwidth_input": header.bitwidth_input,
            "num_outputs": header.num_outputs, "bitwidth_output": header.bitwidth_output}  # fmt: skip


def describe_status(status: StatusDUT, clock_cycles: int) -> dict:
    return {"busy": status.is_busy, "done": status.is_done, "ready": status.is_mod_ready, "num_results": status.num_results,
            "clock_cycles": clock_cycles, "overflow": status.is_overflow or clock_cycles == MAX_CYCLES}  # fmt: skip


def _check_addresses(
    device: InterfaceRunner, name: str, start: int, num_values: int, bitwidth: int
) -> None:
    """A value which is wider than the data field takes several addresses"""
    last = start + num_values * device._protocol.words_per_value(bitwidth) - 1
    if last >= NUM_ADDRESSES:
        raise ValueError(
            f"The {name} need the addresses {start} to {last}, only 0 to {NUM_ADDRESSES - 1} are possible"
        )


def _write_inputs(
    device: InterfaceRunner, header: ConfigurationDUT, values: list[int], start: int, is_signed: bool
) -> None:
    bits = header.bitwidth_input or device._protocol.bitwidth_data
    lower, upper = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if is_signed else (0, 2**bits - 1)
    if wrong := [value for value in values if not lower <= value <= upper]:
        sign = "signed" if is_signed else "unsigned"
        raise ValueError(
            f"{wrong[0]} does not fit into {bits} bit {sign}, possible are {lower} to {upper}"
        )
    if header.dut_type in UPPER_BITS:
        scale = device._protocol.get_data_scaling_value(bits)
        device.write_data([(value % 2**bits) * scale for value in values], adr_start=start)
    else:
        device.write_data(values, adr_start=start, bitwidth=bits, is_signed=is_signed)


def _read_outputs(
    device: InterfaceRunner, header: ConfigurationDUT, num_values: int, start: int, is_signed: bool
) -> list[int]:
    bits = header.bitwidth_output or device._protocol.bitwidth_data
    if header.dut_type not in UPPER_BITS:
        return device.read_data(num_values, adr_start=start, bitwidth=bits, is_signed=is_signed)
    # The division of a negative value also removes the empty lower bits
    scale = device._protocol.get_data_scaling_value(bits)
    return [
        value // scale for value in device.read_data(num_values, adr_start=start, is_signed=is_signed)
    ]

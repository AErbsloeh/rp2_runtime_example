import pytest
from elasticai.fpga_testing import InterfaceRunner
from elasticai.fpga_testing.definitions import ConfigurationID

from dashboard import fpga_access
from dashboard.settings import validate_fpga_access


class FakeFPGA:
    """Model of middleware.v and test_dut.v, the answer comes with the next transmission"""

    is_active = True

    def __init__(self, *duts: dict) -> None:
        self.duts = duts
        self.sel, self.adr_sel, self.answer = 0, 0, 0
        self._reset()

    def _reset(self) -> None:
        self.memory, self.outputs, self.busy, self.done, self.results, self.cycles = (
            {},
            {},
            0,
            False,
            0,
            0,
        )

    def fpga_transfer_data(self, data: bytes) -> bytes:
        return b"".join(self._transfer(data[i : i + 3]) for i in range(0, len(data), 3))

    def _transfer(self, data: bytes) -> bytes:
        frame, reply = int.from_bytes(data, "big"), self.answer
        cmd, adr, value = frame >> 22, (frame >> 16) & 0x3F, frame & 0xFFFF
        dut = self.duts[self.sel - 1] if 0 < self.sel <= len(self.duts) else None
        output = 0
        if cmd == 0:
            if adr & 2 and self.sel != value >> 1:
                self.sel = value >> 1
                self._reset()
            if adr & 16:
                self._reset()
            if adr & 1 and dut and not self.busy:
                self.outputs = dut["run"](self.memory)
                self.busy, self.done, self.cycles = dut.get("polls", 0), bool(self.outputs), 42
                self.results += self.done
        elif cmd == 1:
            self.memory[adr] = value
        elif cmd == 2 and dut:
            output = (self.memory if dut["type"] == ConfigurationID.RAM else self.outputs).get(adr, 0)
        elif cmd == 3:
            output = (self._info(dut) >> (16 * adr)) & 0xFFFF
            if adr == 8 and self.busy:
                self.busy -= 1
        self.answer = (cmd << 22) | (adr << 16) | output
        return reply.to_bytes(3, "big")

    def _info(self, dut: dict | None) -> int:
        head = 0
        if dut:
            head = (0xABCD << 64) | (dut["type"] << 34) | (dut["num_in"] << 22) | (dut["num_out"] << 10)
            head |= (dut["bits_in"] << 5) | dut["bits_out"]
        status = (self.results << 16) | (self.done << 1) | bool(self.busy)
        return (status << 128) | (self.cycles << 44) | (len(self.duts) << 38) | head


def make_dut(
    dut_type: ConfigurationID, num_in: int, num_out: int, bits_in: int, bits_out: int, run, **kwargs
) -> dict:
    return {"type": dut_type, "num_in": num_in, "num_out": num_out, "bits_in": bits_in, "bits_out": bits_out,
            "run": run, **kwargs}  # fmt: skip


def signed(value: int, bits: int = 16) -> int:
    return value - 2**bits if value >> (bits - 1) else value


ECHO = make_dut(ConfigurationID.Echo, 1, 1, 16, 16, lambda memory: {0: memory[0]})
# 8 bit values at the upper bits, 16 bit result
MULT = make_dut(
    ConfigurationID.MULT, 2, 1, 8, 16, lambda m: {0: (signed(m[0]) >> 8) * (signed(m[1]) >> 8) & 0xFFFF}
)
# 8 bit values at the lower bits, two outputs with 20 bit in two words each
NETWORK = make_dut(
    ConfigurationID.NeuralNetworks, 3, 2, 8, 20, lambda m: {0: 0xFFFE, 1: 0xFFFF, 2: m[2], 3: 1}, polls=3
)
RAM = make_dut(ConfigurationID.RAM, 60, 60, 8, 8, lambda memory: {})


def test_list_of_duts() -> None:
    duts = fpga_access.list_duts(InterfaceRunner(FakeFPGA(ECHO, MULT, NETWORK)))
    assert [(dut["slot"], dut["type"]) for dut in duts] == [
        (1, "Echo"),
        (2, "MULT"),
        (3, "NeuralNetworks"),
    ]
    assert duts[1]["dut_id"] == "000000000000ABCD"


@pytest.mark.parametrize(
    "dut, values, is_signed, outputs",
    [
        (ECHO, [1234], False, [1234]),
        (ECHO, [-5], True, [-5]),
        (MULT, [-3, 100], True, [-300]),
        (NETWORK, [1, 2, 3], True, [-2, 0x10003]),
    ],
)
def test_run(dut: dict, values: list[int], is_signed: bool, outputs: list[int]) -> None:
    result = fpga_access.run_dut(InterfaceRunner(FakeFPGA(dut)), 1, values, is_signed=is_signed)
    assert result["values"] == outputs
    assert (result["status"]["done"], result["status"]["clock_cycles"]) == (True, 42)


def test_ram_is_read_without_a_run() -> None:
    result = fpga_access.run_dut(
        InterfaceRunner(FakeFPGA(RAM)), 1, [7, -8], adr_write=5, adr_read=5, num_outputs=2, is_signed=True
    )
    assert result["values"] == [7, -8]
    assert not result["status"]["done"]


def test_run_which_does_not_end_can_be_stopped() -> None:
    device = InterfaceRunner(FakeFPGA(NETWORK | {"polls": 10**9}))
    with pytest.raises(RuntimeError, match="still busy after 0.01 s"):
        fpga_access.run_dut(device, 1, [1, 2, 3], timeout=0.01)
    assert fpga_access.read_status(device, 1)["busy"]
    assert not fpga_access.stop_dut(device, 1)["busy"]


def test_run_without_result() -> None:
    dut = make_dut(ConfigurationID.Preprocessor, 1, 1, 12, 12, lambda memory: {})
    with pytest.raises(RuntimeError, match="no result"):
        fpga_access.run_dut(InterfaceRunner(FakeFPGA(dut)), 1, [1])


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"slot": 2, "values": [1]}, "There is no DUT 2"),
        ({"slot": 1, "values": [256]}, "does not fit into 8 bit"),
        ({"slot": 1, "values": [128], "is_signed": True}, "possible are -128 to 127"),
        ({"slot": 1, "values": [1, 2], "adr_write": 63}, "inputs need the addresses 63 to 64"),
        ({"slot": 1, "values": [1], "num_outputs": 33}, "outputs need the addresses 0 to 65"),
    ],
)
def test_wrong_input(arguments: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        fpga_access.run_dut(InterfaceRunner(FakeFPGA(NETWORK)), **arguments)


def test_validation() -> None:
    options = validate_fpga_access(
        {"name": "run", "dut": "1", "values": "1, -2;0x10", "num_outputs": "", "signed": True}
    )
    assert options["values"] == [1, -2, 16]
    assert (options["num_outputs"], options["is_signed"], options["timeout"]) == (None, True, 1.0)
    for wrong in (
        {"values": ""},
        {"values": "1.5"},
        {"values": "1", "timeout": 100},
        {"values": "1", "adr_read": 64},
    ):
        with pytest.raises(ValueError):
            validate_fpga_access({"name": "run"} | wrong)

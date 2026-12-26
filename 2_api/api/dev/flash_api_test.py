from logging import DEBUG, basicConfig
from random import randint
from types import SimpleNamespace

import pytest
from elasticai.fpga_testing import VerilogProtocol
from elasticai.fpga_testing.bin_build import BitstreamVendor

from api import DeviceAPI
from api.definitions import CommandsFPGA
from api.dev.flash_api import FlashFPGA

VENDOR = "amd"
PAYLOAD = b"\xff" * 32 + b"\x00\x00\x00\xbb\x11\x22\x00\x44" + b"\xaa\x99\x55\x66" + bytes(range(64))
HEADER = b"\x00\x09\x0f\xf0\x0f\xf0\x0f\xf0\x0f\xf0\x00\x01a\x00\x0adesign;UTF\x00"


@pytest.fixture
def fake_dut(monkeypatch):
    fake_dut = object.__new__(FlashFPGA)
    fake_dut._fpga_vendor = BitstreamVendor[VENDOR.upper()]
    written = []
    sets = SimpleNamespace(pagesize=256, num_pages=1024, blocksize=16)
    monkeypatch.setattr(fake_dut, "get_flash_infos", lambda: sets, raising=False)
    monkeypatch.setattr(fake_dut, "fpga_set_power_state", lambda state: None, raising=False)
    monkeypatch.setattr(fake_dut, "fpga_set_program_state", lambda state: None, raising=False)
    monkeypatch.setattr(fake_dut, "get_state", lambda: SimpleNamespace(pins=[]), raising=False)
    monkeypatch.setattr(fake_dut, "erase_flash_sector", lambda page, size: None, raising=False)
    monkeypatch.setattr(
        fake_dut,
        "_write_page_into_flash",
        lambda page, data, size, check: written.append((page, bytes(data))),
        raising=False,
    )
    fake_dut.written = written
    return fake_dut


class FakeMiddleware:
    """Model of middleware.v with the echo DUT, the answer comes with the next transmission"""

    def __init__(self) -> None:
        self.sel, self.din, self.dout, self.led = 0, 0, 0, False
        self.sent: list[int] = []
        self._answer = 0
        self.busy, self.done, self.results = False, False, 0
        self._head = (
            (0xFF29_6CC9_928B_93D7 << 64) | (1 << 38) | (1 << 34) | (1 << 22) | (1 << 10) | (16 << 5) | 16
        )

    def transfer(self, data: bytes) -> bytes:
        frame = int.from_bytes(data, "big")
        self.sent.append(frame)
        reply = self._answer
        cmd, adr, val = frame >> 22, (frame >> 16) & 0x3F, frame & 0xFFFF
        if cmd == 0:
            if adr & 2:
                if self.sel != val >> 1:  # a DUT which is not selected is in reset
                    self.dout, self.busy, self.done, self.results = 0, False, False, 0
                self.sel = val >> 1
            if adr & 1 and self.sel == 0 and not self.busy:
                self.dout, self.done = self.din, True
                self.results += 1
            if adr & 4:
                self.led = bool(val & 1)
            if adr & 8:
                self.led = not self.led
        elif cmd == 1:
            self.din = val
        out = (
            (self._info() >> (16 * (adr % 16))) & 0xFFFF
            if cmd == 3
            else (self.dout if self.sel == 0 else 0)
        )
        self._answer = (cmd << 22) | (adr << 16) | out
        return reply.to_bytes(3, "big")

    def _info(self) -> int:
        """Header (128 bit), status and number of results"""
        return self._head | (self.results << 132) | (self.done << 129) | (self.busy << 128)


@pytest.fixture
def fake_fpga(monkeypatch):
    monkeypatch.setattr(DeviceAPI, "_has_fpga", True)
    fpga = object.__new__(DeviceAPI)
    middleware = FakeMiddleware()
    monkeypatch.setattr(fpga, "fpga_send_frame", middleware.transfer, raising=False)
    fpga.middleware = middleware
    return fpga


def test_fpga_echo_dut_returns_the_written_data(fake_fpga):
    fake_fpga.fpga_select_dut(0)
    for value in (0, 1, 0xBEEF, 0xFFFF):
        fake_fpga.fpga_write_data(0, value)
        fake_fpga.fpga_start_test()
        assert fake_fpga.fpga_read_data(0) == value


def test_fpga_first_dut_is_selected_after_a_reset(fake_fpga):
    fake_fpga.fpga_write_data(0, 0xBEEF)
    fake_fpga.fpga_start_test()
    assert fake_fpga.fpga_read_data(0) == 0xBEEF


def test_fpga_header_of_the_echo_dut(fake_fpga):
    fake_fpga.fpga_select_dut(0)

    header = fake_fpga.fpga_read_header()

    assert (header.num_duts, header.get_dut_name) == (1, "Echo")
    assert (header.num_inputs, header.num_outputs) == (1, 1)
    assert (header.bitwidth_input, header.bitwidth_output) == (16, 16)
    assert header.dut_id == 0xFF29_6CC9_928B_93D7


def test_fpga_status_of_the_echo_dut(fake_fpga):
    fake_fpga.fpga_select_dut(0)
    assert not fake_fpga.fpga_get_status().is_done

    fake_fpga.fpga_start_test()
    fake_fpga.fpga_start_test()
    status = fake_fpga.fpga_wait_until_ready()
    assert (status.is_busy, status.is_done, status.num_results) == (False, True, 2)

    fake_fpga.fpga_select_dut(63)
    fake_fpga.fpga_select_dut(0)
    status = fake_fpga.fpga_get_status()
    assert (status.is_busy, status.is_done, status.num_results) == (False, False, 0)


def test_fpga_wait_until_ready_with_busy_dut(fake_fpga):
    fake_fpga.middleware.busy = True

    with pytest.raises(TimeoutError, match="busy"):
        fake_fpga.fpga_wait_until_ready(timeout=0.0)


def test_fpga_transfer_data_sends_one_frame_with_each_call(fake_fpga):
    frames = bytes(range(6))

    fake_fpga.fpga_transfer_data(frames)

    assert fake_fpga.middleware.sent == [0x000102, 0x030405]


def test_fpga_transfer_data_rejects_incomplete_frames(fake_fpga):
    with pytest.raises(ValueError, match="frames with 3 bytes"):
        fake_fpga.fpga_transfer_data(b"\x00\x01")


def test_fpga_answer_of_another_request_is_rejected(fake_fpga):
    fake_fpga.fpga_select_dut(0)
    original = fake_fpga.middleware.transfer
    fake_fpga.fpga_send_frame = lambda data: (
        b"\x00\x00\x00" if len(fake_fpga.middleware.sent) % 2 else original(data)
    )

    with pytest.raises(RuntimeError, match="Wrong answer"):
        fake_fpga.fpga_read_data(0)


def test_fpga_select_dut_checks_the_range(fake_fpga):
    with pytest.raises(OverflowError):
        fake_fpga.fpga_select_dut(-1)
    with pytest.raises(OverflowError):
        fake_fpga.fpga_select_dut(2**15)


def test_fpga_led_frames(fake_fpga, monkeypatch):
    fake_fpga.fpga_toggle_led()
    fake_fpga.fpga_control_led(True)

    assert fake_fpga.middleware.sent == [0x080000, 0x040001]


def _fpga_with_frames(monkeypatch, bitwidth_data: int) -> DeviceAPI:
    monkeypatch.setattr(DeviceAPI, "_has_fpga", True)
    fpga = object.__new__(DeviceAPI)
    fpga._protocol = VerilogProtocol(bitwidth_data=bitwidth_data, bitwidth_adr=6)
    return fpga


@pytest.mark.parametrize("bitwidth_data", [16, 8])
def test_fpga_send_frame_with_frames_up_to_the_transmission(monkeypatch, bitwidth_data):
    fpga = _fpga_with_frames(monkeypatch, bitwidth_data)
    num_bytes = fpga._protocol.num_bytes
    reply = bytes(range(0xA0, 0xA0 + num_bytes))
    received = []

    def transmission(head, data, size):
        mosi = data.to_bytes(fpga._num_bytes_data, byteorder="big")
        assert size == 1 + len(mosi)
        received.append(mosi[-num_bytes:])
        return reply + mosi[:-num_bytes]

    monkeypatch.setattr(fpga, "_write_with_feedback", transmission, raising=False)
    frame = bytes(range(1, num_bytes + 1))

    assert fpga.fpga_send_frame(frame) == reply
    assert received == [frame]


def test_fpga_send_frame_rejects_frames_longer_than_the_transmission(monkeypatch):
    fpga = _fpga_with_frames(monkeypatch, 24)

    with pytest.raises(ValueError, match="at most 3 bytes"):
        fpga.fpga_send_frame(fpga._protocol.empty())


def _stream(written: list) -> bytes:
    return b"".join(data for _, data in written)


def test_write_reads_the_bit_file_of_the_vendor(fake_dut, tmp_path):
    path = tmp_path / "design.bit"
    path.write_bytes(HEADER + PAYLOAD)

    fake_dut.write_bitstream_into_flash(path)

    assert _stream(fake_dut.written).startswith(PAYLOAD)
    assert HEADER not in _stream(fake_dut.written)


def test_write_uses_the_vendor_of_the_device(fake_dut, tmp_path):
    path = tmp_path / "design.bin"
    path.write_bytes(PAYLOAD)
    fake_dut._fpga_vendor = BitstreamVendor.LATTICE

    fake_dut.write_bitstream_into_flash(path)

    assert _stream(fake_dut.written).startswith(PAYLOAD)


def test_write_rejects_wrong_file_before_touching_the_flash(fake_dut, tmp_path):
    path = tmp_path / "design.cfg"
    path.write_text("D9 01 ED\n")
    fake_dut._fpga_vendor = BitstreamVendor.CCGM

    with pytest.raises(ValueError):
        fake_dut.write_bitstream_into_flash(path)
    assert fake_dut.written == []


def test_write_erases_each_64k_sector_once(fake_dut, tmp_path, monkeypatch):
    erased = []
    monkeypatch.setattr(
        fake_dut, "erase_flash_sector", lambda page, size: erased.append(page), raising=False
    )
    path = tmp_path / "design.bin"
    path.write_bytes(bytes(140_000))
    fake_dut._fpga_vendor = BitstreamVendor.LATTICE

    fake_dut.write_bitstream_into_flash(path, start_page=256)

    assert erased == [256, 512, 768]


def test_write_rejects_a_start_page_inside_a_sector(fake_dut, tmp_path):
    path = tmp_path / "design.bin"
    path.write_bytes(PAYLOAD)
    fake_dut._fpga_vendor = BitstreamVendor.LATTICE

    with pytest.raises(ValueError, match="start_page"):
        fake_dut.write_bitstream_into_flash(path, start_page=128)
    assert fake_dut.written == []


def test_check_uses_the_same_reader(fake_dut, tmp_path, monkeypatch):
    path = tmp_path / "design.bit"
    path.write_bytes(HEADER + PAYLOAD)
    pages = [PAYLOAD[i : i + 256].ljust(256, b"\xff") for i in range(0, len(PAYLOAD), 256)]
    monkeypatch.setattr(fake_dut, "_read_page_from_flash", lambda page, size: pages[page], raising=False)

    assert fake_dut.check_bitstream_from_flash(path, 0)


def test_check_compares_the_last_partial_page(fake_dut, tmp_path, monkeypatch):
    path = tmp_path / "design.bin"
    path.write_bytes(bytes(300))
    fake_dut._fpga_vendor = BitstreamVendor.LATTICE
    pages = [bytes(256), b"\x01" * 256]
    monkeypatch.setattr(fake_dut, "_read_page_from_flash", lambda page, size: pages[page], raising=False)

    assert not fake_dut.check_bitstream_from_flash(path)


def _page_writer() -> FlashFPGA:
    dut = object.__new__(FlashFPGA)
    dut._device = SimpleNamespace(convert=lambda head, data: data.to_bytes(3, "little") + bytes([head]))
    return dut


@pytest.mark.parametrize("answer", [(CommandsFPGA.FLASH_WRITE_DATA, 0), (0, 1)])
def test_write_page_rejects_a_failed_answer(monkeypatch, answer):
    dut = _page_writer()
    monkeypatch.setattr(dut, "_write_bytes", lambda data, size: bytes(answer), raising=False)

    with pytest.raises(ValueError, match="Write process"):
        dut._write_page_into_flash(0, bytes(256), 256)


def test_write_page_accepts_a_successful_answer(monkeypatch):
    dut = _page_writer()
    answer = bytes([CommandsFPGA.FLASH_WRITE_DATA, 1])
    monkeypatch.setattr(dut, "_write_bytes", lambda data, size: answer, raising=False)

    dut._write_page_into_flash(0, bytes(256), 256)


def test_build_pages_fills_the_last_page_and_appends_empty_pages():
    pages = FlashFPGA._build_pages(bytes(5), pagesize=4, num_ends=2)

    assert pages == [bytes(4), b"\x00\xff\xff\xff", b"\xff" * 4, b"\xff" * 4]


def test_erase_sector_polls_until_the_flash_is_done(monkeypatch):
    dut = object.__new__(FlashFPGA)
    answers = [bytes([0]), bytes([0]), bytes([1])]
    monkeypatch.setattr(dut, "_write_with_feedback", lambda head, size: answers.pop(0), raising=False)
    monkeypatch.setattr(dut, "_write_without_feedback", lambda head, data=0: None, raising=False)
    monkeypatch.setattr(dut, "get_state", lambda: SimpleNamespace(system="IDLE"), raising=False)
    monkeypatch.setattr("api.dev.flash_api.sleep", lambda seconds: None)

    dut.erase_flash_sector(0, 256)

    assert answers == []


def test_vendor_can_be_given_as_enum_or_as_lower_case_name(monkeypatch):
    monkeypatch.setattr("api.dev.flash_api.DeviceAPI.__init__", lambda self, *args, **kwargs: None)
    monkeypatch.setattr("api.dev.flash_api.FlashFPGA._FlashFPGA__init_fpga", lambda self: None)
    monkeypatch.setattr(
        "api.dev.flash_api.FlashFPGA.extend_states_list", lambda self, states: None, raising=False
    )
    monkeypatch.setattr("api.dev.flash_api.FlashFPGA.fpga_set_power_state", lambda self, state: None)
    monkeypatch.setattr("api.dev.flash_api.FlashFPGA.fpga_set_program_state", lambda self, state: None)
    monkeypatch.setattr(DeviceAPI, "_has_fpga", True)

    assert FlashFPGA("ccgm")._fpga_vendor == BitstreamVendor.CCGM
    assert FlashFPGA("AMD")._fpga_vendor == BitstreamVendor.AMD
    assert FlashFPGA(BitstreamVendor.LATTICE)._fpga_vendor == BitstreamVendor.LATTICE


def test_fpga_is_not_declared_by_default():
    assert object.__new__(DeviceAPI).has_fpga is False


def test_has_fpga_can_only_be_read():
    with pytest.raises(AttributeError):
        object.__new__(DeviceAPI).has_fpga = False


@pytest.mark.parametrize(
    "name, args",
    [
        ("fpga_set_power_state", (True,)),
        ("fpga_do_program_reset", ()),
        ("fpga_do_logic_reset", ()),
        ("fpga_toggle_led", ()),
        ("fpga_control_led", (True,)),
        ("fpga_send_frame", (b"\x00\x00\x00",)),
        ("fpga_transfer_data", (b"\x00\x00\x00",)),
        ("fpga_select_dut", (1,)),
        ("fpga_write_data", (0, 1)),
        ("fpga_start_test", ()),
        ("fpga_get_status", ()),
        ("fpga_wait_until_ready", ()),
        ("fpga_read_data", (0,)),
        ("fpga_read_header", ()),
    ],
)
def test_fpga_functions_require_declared_fpga(monkeypatch, name, args):
    monkeypatch.setattr(DeviceAPI, "_has_fpga", False)
    device = object.__new__(DeviceAPI)

    with pytest.raises(RuntimeError, match="has_fpga"):
        getattr(device, name)(*args)


def test_flash_fpga_requires_declared_fpga(monkeypatch):
    monkeypatch.setattr(DeviceAPI, "_has_fpga", False)

    with pytest.raises(RuntimeError, match="has_fpga"):
        FlashFPGA(vendor=VENDOR)


@pytest.fixture(scope="module")
def dut():
    if not DeviceAPI._has_fpga:
        pytest.skip("No FPGA declared (DeviceAPI._has_fpga is False)")
    FlashFPGA(vendor=VENDOR).do_reset()
    mcu_api = FlashFPGA(vendor=VENDOR, host="auto")
    mcu_api.open()
    yield mcu_api
    mcu_api.do_reset()


@pytest.mark.fpga
@pytest.mark.hardware
def test_num_bytes(dut: FlashFPGA):
    assert dut.total_num_bytes == dut._num_bytes_head + dut._num_bytes_data


@pytest.mark.fpga
@pytest.mark.hardware
def test_check_echo(dut: FlashFPGA):
    test_pattern = "TESTS"
    ret = dut.echo(test_pattern)
    assert ret == test_pattern
    assert len(ret) == len(test_pattern)


@pytest.mark.fpga
@pytest.mark.hardware
def test_check_power_state(dut: FlashFPGA):
    dut.fpga_set_power_state(False)
    assert "FPGA_PWR_EN" not in dut.get_state().pins

    dut.fpga_set_power_state(True)
    assert "FPGA_PWR_EN" in dut.get_state().pins

    dut.fpga_set_power_state(False)
    assert "FPGA_PWR_EN" not in dut.get_state().pins


@pytest.mark.fpga
@pytest.mark.hardware
def test_check_flash_infos(dut: FlashFPGA):
    result = dut.get_flash_infos()
    assert result.manu_id == 1
    assert result.dev_id == 24
    assert result.mem_type == 2
    assert result.capacity == 33554432
    assert result.status == 0
    assert result.pagesize == 256
    assert result.num_pages == 131072
    assert result.num_blocks == 1024


@pytest.mark.fpga
@pytest.mark.hardware
def test_check_starting_address_in_range(dut: FlashFPGA):
    for _ in range(100):
        a = randint(a=0, b=2**32 - 1)
        dut._set_flash_starting_address(a)
        assert dut._get_flash_starting_address() == a


@pytest.mark.fpga
@pytest.mark.hardware
def test_check_starting_address_out_of_range(dut: FlashFPGA):
    stimuli = [randint(a=-100, b=-1) for _ in range(10)]
    stimuli.extend([randint(a=2**32, b=2**32 + 100) for _ in range(10)])
    for val in stimuli:
        try:
            dut._set_flash_starting_address(val)
        except ValueError:
            assert True
        else:
            assert False


@pytest.mark.fpga
@pytest.mark.hardware
def test_read_page_from_flash(dut: FlashFPGA):
    page = 0
    page_size = dut.get_flash_infos().pagesize

    data = dut._read_page_from_flash(page, page_size)
    assert len(data) == page_size


if __name__ == "__main__":
    basicConfig(level=DEBUG)
    pytest.main([__file__])

from pathlib import Path
from time import sleep

from api import get_path_to_project
from api.dev import FlashFPGA


if __name__ == "__main__":
    do_flash = False
    do_erase = False
    FlashFPGA(vendor="amd").do_reset()
    dut = FlashFPGA(vendor="amd")

    if do_flash:
        path2stream = Path(get_path_to_project()).parent / "1_fpga" / "build"
        if not path2stream.exists():
            raise FileNotFoundError()
        file = [file for file in path2stream.glob("*.bit")][0]

        if do_erase:
            dut.erase_flash_all()
        dut.write_bitstream_into_flash(
            path2bitstream=file,
            start_page=0,
            do_check=True,
        )
        if not dut.check_bitstream_from_flash(file, 0):
            raise ValueError("Bitstream is not equal to the content of the FPGA flash!")

    dut.fpga_set_power_state(True)
    dut.fpga_do_program_reset()
    dut.fpga_do_logic_reset()
    sleep(2)
    print(dut.get_state())

    dut.fpga_select_dut(0)
    header = dut.fpga_read_header()
    print(f"DUT: {header.get_dut_name}, {header.bitwidth_input} bit in, {header.bitwidth_output} bit out")

    for idx in range(100):
        dut.fpga_toggle_led()
        sleep(0.1)
        value = (idx * 4097) & 0xFFFF
        dut.fpga_write_data(0, value)
        dut.fpga_start_test()
        result = dut.fpga_read_data(0)
        print(f"Write: {value}, Read: {result}")
        assert result == value

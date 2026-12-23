from pathlib import Path
from time import sleep

from api import FlashFPGA, get_path_to_project

# Needs DeviceAPI._has_fpga = True (api/mcu_api.py), the FPGA activated in the firmware (see 1_fpga/README.md)
# and a design of elasticai.fpga_testing in the FPGA

if __name__ == "__main__":
    do_flash = False
    do_erase = False
    FlashFPGA(vendor="amd").do_reset()
    dut = FlashFPGA(vendor="amd")  # switches the FPGA off (program mode)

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

    dut.set_fpga_power_state(True)
    dut.fpga_do_program_reset()  # leaves the program mode, the FPGA loads the bitstream from its flash
    dut.fpga_do_logic_reset()
    sleep(2)
    print(dut.get_state())

    # --- Design of elasticai.fpga_testing: echo DUT (DUT 1) behind the SPI middleware
    dut.fpga_select_dut(1)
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

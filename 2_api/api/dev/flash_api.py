from dataclasses import dataclass
from pathlib import Path
from time import sleep

import numpy as np
from elasticai.fpga_testing.bin_build import BitstreamReader, BitstreamVendor
from tqdm import tqdm

from .._basics.device_base import NO_FPGA_MESSAGE
from ..definitions import CommandsFPGA as Commands
from ..device_api import DeviceAPI

FLASH_SECTOR_BYTES = 64 * 1024


@dataclass(frozen=True)
class FlashInfos:
    """Information of the flash device
    Attributes:
        manu_id:    Manufacturer ID (0: the two ID commands of the flash give different values)
        dev_id:     Device ID
        mem_type:   Memory type of the JEDEC ID
        capacity:   Size of the flash in bytes
        status:     Value of the status registers
        pagesize:   Size of a page in bytes
        blocksize:  Size of a block in bytes
    """

    manu_id: int
    dev_id: int
    mem_type: int
    capacity: int
    status: int
    pagesize: int
    blocksize: int

    @property
    def num_pages(self) -> int:
        """Returning the number of pages in the flash device"""
        return self.capacity // self.pagesize

    @property
    def num_blocks(self) -> int:
        """Returning the number of blocks in the flash device"""
        return self.capacity // self.blocksize

    @property
    def num_pages_per_block(self) -> int:
        """Returning the number of pages in each block"""
        return self.blocksize // self.pagesize


class FlashFPGA(DeviceAPI):
    """Writing the bitstream into the flash of the FPGA"""

    _num_bytes_head: int
    _num_bytes_data: int
    _fpga_vendor: BitstreamVendor

    def __init__(
        self,
        vendor: BitstreamVendor | str,
        transport: str = "usb",
        host: str = "auto",
        port: int = 4242,
        timeout: float = 1.0,
    ) -> None:
        """:param vendor:      "amd", "lattice" or "ccgm", other parameters see BasicAPI"""
        if not self.has_fpga:
            raise RuntimeError(NO_FPGA_MESSAGE)

        super().__init__(transport=transport, host=host, port=port, timeout=timeout)
        if isinstance(vendor, str):
            self._fpga_vendor = BitstreamVendor[vendor.upper()]
        else:
            self._fpga_vendor = vendor
        self.extend_states_list(["FLASHING", "ERASE_FLASH"])

        self.__init_fpga()
        self.fpga_set_power_state(False)
        self.fpga_set_program_state(True)

    def __init_fpga(self):
        ret = self._write_with_feedback(Commands.FLASH_INIT)
        if ret[1] != 1:
            raise ValueError("Initialization of FPGA failed!")

    @property
    def _package_flash_info(self) -> np.dtype:
        return np.dtype(
            [
                ("manu", "u1"),
                ("device", "<u2"),
                ("jedec", "<u2"),
                ("status", "<u2"),
                ("pages", "<u2"),
                ("blocks", "<u2"),
            ]
        )

    def get_flash_infos(self) -> FlashInfos:
        """Getting the flash information from device
        :return:    Class FlashInfos with information about the flash
        """
        ret = self._write_with_feedback(Commands.FLASH_GET_INFOS, size=12)
        frame = np.frombuffer(ret, dtype=self._package_flash_info)[0]
        manu_id = int(frame["manu"]) if frame["manu"] == (frame["device"] & 0x00FF) else 0
        return FlashInfos(
            manu_id=manu_id,
            dev_id=int(frame["device"] >> 8),
            mem_type=int(frame["jedec"] & 0x00FF),
            capacity=2 ** (int(frame["jedec"] >> 8)),
            status=int(frame["status"]),
            pagesize=int(frame["pages"]),
            blocksize=int(frame["blocks"]),
        )

    def _wait_for_erase(self, interval: float) -> None:
        """Polling until the flash is erased"""
        done = False
        while not done:
            done = self._write_with_feedback(Commands.FLASH_CHECK_ERASE, size=2)[0] == 1
            sleep(interval)
        if self.get_state().system == "ERASE_FLASH":
            raise SystemError("System state is not correct!")

    def erase_flash_all(self) -> None:
        """Erasing all pages of the FPGA flash"""
        self._write_without_feedback(Commands.FLASH_START_ERASE_ALL)
        print("Start erasing the FPGA flash ...")
        self._wait_for_erase(0.25)
        print("Erasing the FPGA flash is done ...")

    def erase_flash_sector(self, page: int, bytes_page: int) -> None:
        """Erasing a sector of the FPGA flash
        :param page:        Integer with the number of the page to erase
        :param bytes_page:  Integer with the number of bytes in each page
        """
        self._set_flash_starting_address(page * bytes_page)
        self._write_without_feedback(Commands.FLASH_START_ERASE_SEC)
        self._wait_for_erase(0.1)

    def _get_flash_starting_address(self) -> int:
        """Returning the starting address of the flash
        :return:    Integer with the starting address of the flash (bytes)
        """
        ret = self._write_with_feedback(Commands.FLASH_GET_ADDR, size=5)
        return int(self._bytes_to_int(ret, signed=False))

    def _set_flash_starting_address(self, addr: int) -> None:
        """Setting the starting address of the flash
        :param addr:    Integer with the starting address of the flash (bytes)
        """
        if not 0 <= addr < 2**32:
            raise ValueError("Address is out of range! [0, 2^32)")

        self._write_without_feedback(Commands.FLASH_SET_ADDR_UPPER, (addr >> 16) & 0xFFFF)
        self._write_without_feedback(Commands.FLASH_SET_ADDR_LOWER, addr & 0xFFFF)

    def _read_page_from_flash(self, page: int, bytes_page: int) -> list[int]:
        """Reading one page of the flash"""
        self._set_flash_starting_address(page * bytes_page)

        data = self._write_with_feedback(Commands.FLASH_READ_DATA, size=bytes_page + 1)
        if len(data) != bytes_page:
            raise ValueError(f"Size of the readed data is not equal to byte_page ({bytes_page})")
        return list(data)

    def _write_page_into_flash(
        self, page: int, data: bytes, bytes_page: int, do_check: bool = False
    ) -> None:
        """Writing one page of the flash, do_check reads it back"""
        addr = page * bytes_page
        convert, n = self._device.convert, self._num_bytes_data
        frames = [
            convert(Commands.FLASH_SET_ADDR_UPPER, (addr >> 16) & 0xFFFF),
            convert(Commands.FLASH_SET_ADDR_LOWER, addr & 0xFFFF),
        ]
        frames += [
            convert(Commands.FLASH_WRITE_BUFFER, int.from_bytes(data[i : i + n].ljust(n, b"\x00"), "big"))
            for i in range(0, len(data), n)
        ]
        frames.append(convert(Commands.FLASH_WRITE_DATA, 0))

        ret = self._write_bytes(b"".join(frames), size=2)
        if ret[-1] != 1 or ret[0] != Commands.FLASH_WRITE_DATA:
            raise ValueError("Write process was not correct!")
        if do_check:
            data_check = bytes(self._read_page_from_flash(page, bytes_page))
            if data != data_check:
                raise ValueError(
                    f"Data are unequal!\nwrite: {data.hex(' ')}\n read: {data_check.hex(' ')}"
                )

    @staticmethod
    def _build_pages(bitstream: bytes, pagesize: int, num_ends: int) -> list[bytes]:
        """Pages of the bitstream, filled with 0xFF and followed by num_ends empty pages"""
        starts = range(0, len(bitstream), pagesize)
        pages = [bitstream[idx : idx + pagesize].ljust(pagesize, b"\xff") for idx in starts]
        return pages + [b"\xff" * pagesize] * num_ends

    def write_bitstream_into_flash(
        self,
        path2bitstream: Path,
        start_page: int = 0,
        do_check: bool = False,
    ) -> None:
        """Writing a bitstream file into the flash"""
        bitstream = BitstreamReader.read(vendor=self._fpga_vendor, path_to_bitstream_file=path2bitstream)
        sets = self.get_flash_infos()
        pages_per_sector = FLASH_SECTOR_BYTES // sets.pagesize
        if start_page % pages_per_sector:
            raise ValueError(f"start_page has to be a multiple of {pages_per_sector} (64 KB sectors)")
        bitstream_chunks = self._build_pages(bitstream, sets.pagesize, num_ends=4)

        if len(bitstream_chunks) > sets.num_pages:
            raise ValueError("Bitstream is too long!")

        self.fpga_set_power_state(False)
        self.fpga_set_program_state(True)
        if "PROGB" in self.get_state().pins:
            raise ValueError("FPGA is not in init mode!")

        for page, data in enumerate(
            tqdm(bitstream_chunks, desc="Flashing the bitstream into FPGA flash: ")
        ):
            sel_page = page + start_page
            if sel_page % pages_per_sector == 0:
                self.erase_flash_sector(sel_page, sets.pagesize)
            self._write_page_into_flash(sel_page, data, sets.pagesize, do_check)
        self.fpga_set_program_state(False)

    def check_bitstream_from_flash(self, path2bitstream: Path, start_page: int = 0) -> bool:
        """True if the flash contains the bitstream file"""
        bitstream = BitstreamReader.read(vendor=self._fpga_vendor, path_to_bitstream_file=path2bitstream)
        sets = self.get_flash_infos()
        data_rd = bytes()
        for page, data in enumerate(
            tqdm(
                range(-(-len(bitstream) // sets.pagesize)), desc="Checking the bitstream in FPGA flash: "
            )
        ):
            data_rd += bytes(self._read_page_from_flash(page + start_page, sets.pagesize))

        for i, (a, b) in enumerate(zip(bitstream, data_rd)):
            if a != b:
                print(f"Error @ byte {i}: expected=0x{a:02X}, get=0x{b:02X}")
                return False
        return True

    def fpga_set_program_state(self, state: bool) -> None:
        """Setting the program state of the FPGA
        :param state:    Boolean value with the state of the FPGA (true = active programming, false = init mode)
        """
        self._write_without_feedback(Commands.FPGA_PROGRAM_STATE, int(state))

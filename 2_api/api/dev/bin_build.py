from enum import IntEnum
from pathlib import Path


class BitstreamVendor(IntEnum):
    AMD = 0x00
    LATTICE = 0x01
    CCGM = 0x02


class BitstreamReader:
    """Reading bitstream files of different FPGA vendors as bytes"""

    AMD_PADDING = b"\xff" * 12
    AMD_SYNC_WORD = b"\xaa\x99\x55\x66"

    @staticmethod
    def _read_file(path_to_bitstream_file: Path | str, suffixes: tuple[str, ...], hint: str) -> bytes:
        path = Path(path_to_bitstream_file)
        if path.suffix.lower() not in suffixes:
            raise ValueError(
                f"Bitstream file must have the extension {' or '.join(suffixes)} ({hint}), got '{path.name}'"
            )
        data = path.read_bytes()
        if len(data) == 0:
            raise ValueError(f"Bitstream file '{path.name}' is empty")
        return data

    @classmethod
    def _read_amd(cls, path_to_bitstream_file: Path | str, remove_header: bool = True) -> bytes:
        """Reading an AMD bitstream (*.bit, *.bin)
        :param path_to_bitstream_file:  Path to the file
        :param remove_header:           Remove the header of a *.bit file
        """
        data = cls._read_file(path_to_bitstream_file, (".bin", ".bit"), "AMD Vivado")
        if not remove_header:
            return data

        pos_padding = data.find(cls.AMD_PADDING)
        if pos_padding == -1:
            raise ValueError("No padding words found, it is not a bitstream of an AMD FPGA")
        if data.find(cls.AMD_SYNC_WORD, pos_padding) == -1:
            raise ValueError("Sync word not found, it is not a bitstream of an AMD FPGA")
        return data[pos_padding:]

    @classmethod
    def _read_lattice(cls, path_to_bitstream_file: Path | str) -> bytes:
        """Reading a Lattice bitstream (*.bin)"""
        return cls._read_file(path_to_bitstream_file, (".bin",), "binary format of Lattice")

    @classmethod
    def _read_cologne_chip(cls, path_to_bitstream_file: Path | str) -> bytes:
        """Reading a Cologne Chip GateMate bitstream (*.bit of `gmpack --bit`, not *.cfg)"""
        return cls._read_file(
            path_to_bitstream_file, (".bit",), "binary format of GateMate, not the ASCII *.cfg"
        )

    @classmethod
    def read(cls, vendor: BitstreamVendor | str, path_to_bitstream_file: Path | str, **kwargs) -> bytes:
        """Reading a bitstream file as flash content
        :param vendor:                  BitstreamVendor or its name: "amd", "lattice" or "ccgm"
        :param path_to_bitstream_file:  AMD: *.bit or *.bin, Lattice: *.bin, GateMate: *.bit of `gmpack --bit`
        :param kwargs:                  AMD only: remove_header=False keeps the header of a *.bit file
        :return:                        Content of the flash
        """
        readers = {
            BitstreamVendor.AMD: cls._read_amd,
            BitstreamVendor.LATTICE: cls._read_lattice,
            BitstreamVendor.CCGM: cls._read_cologne_chip,
        }
        key = BitstreamVendor.__members__.get(vendor.upper()) if isinstance(vendor, str) else vendor
        if key not in readers:
            raise ValueError(f"Unknown FPGA vendor '{vendor}', use one of {list(BitstreamVendor)}")
        return readers[key](path_to_bitstream_file, **kwargs)

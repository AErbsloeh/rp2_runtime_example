from dataclasses import dataclass
from logging import Logger, getLogger
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class StreamRecording:
    """Recorded transient data"""

    sampling_rate: float
    num_channels: int
    time: np.ndarray
    data: np.ndarray
    type: str
    file: str
    units: list[str]
    label: list[str]
    layout: list[int]

    @property
    def get_sampling_rate(self) -> float:
        return float(1 / np.mean(np.diff(self.time)))

    @property
    def get_period_std(self) -> float:
        return float(np.std(np.diff(self.time)))


class DataAPI:
    __overview: list[Path]
    __logger: Logger
    __file: Path | None = None

    def __init__(self, path2data: Path | str) -> None:
        """Class for loading and processing the measured DAQ data
        :param path2data:   Path or string with path to the folder in which data is saved
        """
        path = Path(path2data)
        self.__logger = getLogger(__name__)
        self.__overview = sorted(
            (file.absolute() for file in path.glob("*.h5")), key=lambda file: file.name
        )

    @property
    def get_overview_files(self) -> list[Path]:
        """Returning a list with data files in the folder"""
        return list(self.__overview)

    @property
    def is_utilization_available(self) -> bool:
        """Returning True if utilization data is available, False otherwise"""
        try:
            self.get_utilization()
        except ValueError:
            return False
        else:
            return True

    @property
    def __selected(self) -> Path:
        if self.__file is None:
            raise ValueError("Please select a file first!")
        return self.__file

    def get_overview_datatypes(self) -> list[str]:
        """Get a list with available datatypes to load from file"""
        with h5py.File(self.__selected, "r") as f:
            return [key.removesuffix("_data") for key in f.keys() if key.endswith("_data")]

    def select_file(self, file_number: int) -> None:
        """Selecting file by number for processing
        :param file_number: Integer with number of the file
        """
        if not self.get_overview_files:
            raise ValueError(f"No files available at : {self.__overview}")
        num_files = len(self.get_overview_files)
        if not -num_files <= file_number < num_files:
            raise ValueError(f"Only {len(self.get_overview_files)} files are available")
        self.__file = self.get_overview_files[file_number]
        self.__logger.info(f"Read file: {self.__file}")

    def get_file_name(self) -> str:
        """Returning the data file name of the corresponding use case"""
        return self.__selected.name

    def get_path2file(self) -> str:
        """Returning the path to the data file"""
        return str(self.__selected)

    def __read_data_file(self, name: str) -> StreamRecording:
        with h5py.File(self.__selected, "r") as f:
            self.__logger.info(f"Datasets in file: {list(f.keys())}")
            self.__logger.info(f"Meta info: {list(f.attrs.keys())}")

            data = StreamRecording(
                sampling_rate=f[f"{name}_data"].attrs["sampling_rate"],
                num_channels=f[f"{name}_data"].attrs["channel_count"],
                time=np.array(f[f"{name}_time"][:]),
                data=np.transpose(f[f"{name}_data"][:]),
                type=f[f"{name}_data"].attrs["type"],
                file=str(self.__file),
                units=f[f"{name}_data"].attrs["unit"],
                label=f[f"{name}_data"].attrs["label"],
                layout=f[f"{name}_data"].attrs["layout"],
            )
        return data

    def get_data(self, name: str) -> StreamRecording:
        """Reading data content from file
        :param name:    Name of the dataset subset, available in the file
        :return:        Class RawRecording with information, timestamps and raw data
        """
        if name not in self.get_overview_datatypes():
            raise ValueError(f"Dataset with {name} is not available ({self.get_overview_datatypes()})")
        return self.__read_data_file(name)

    def get_utilization(self) -> StreamRecording:
        """Reading utilization content from file
        :return:        Class RawRecording with information, timestamps and raw data
        """
        return self.get_data("util")

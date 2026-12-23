from pathlib import Path

import h5py
import numpy as np
import pytest

from api import DataAPI


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    with h5py.File(tmp_path / "recording.h5", "w") as file:
        file.create_dataset("my_adc_time", data=np.arange(5.0))
        data = file.create_dataset("my_adc_data", data=np.zeros((5, 1)))
        data.attrs.update(
            {
                "sampling_rate": 1.0,
                "channel_count": 1,
                "type": "x",
                "unit": ["a"],
                "label": ["A"],
                "layout": ["0"],
            }
        )
    return tmp_path


def test_stream_name_with_underscore_can_be_read(folder):
    dut = DataAPI(folder)
    dut.select_file(-1)

    assert dut.get_overview_datatypes() == ["my_adc"]
    assert dut.get_data("my_adc").num_channels == 1


@pytest.mark.parametrize(
    "method, args", [("get_data", ("my_adc",)), ("get_file_name", ()), ("get_path2file", ())]
)
def test_reading_without_selected_file_is_rejected(folder, method, args):
    with pytest.raises(ValueError, match="select a file"):
        getattr(DataAPI(folder), method)(*args)


@pytest.mark.parametrize("number", [1, -2])
def test_select_file_rejects_numbers_out_of_range(folder, number):
    with pytest.raises(ValueError, match="files are available"):
        DataAPI(folder).select_file(number)

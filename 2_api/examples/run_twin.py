from logging import INFO, basicConfig

import numpy as np
from twin_config import FirmwareProcessing

from api import DeviceAPI
from twin import DigitalTwin, DigitalTwinConfig, LoopbackTest


def dac_codes(t: np.ndarray) -> np.ndarray:
    """Test signal as DAC codes: 5 Hz sine with a small 100 Hz part and an offset"""
    return 32768 + 4000 + 10000 * np.sin(2 * np.pi * 5 * t) + 2000 * np.sin(2 * np.pi * 100 * t)


if __name__ == "__main__":
    basicConfig(level=INFO)
    DeviceAPI().do_reset()
    REALTIME = False
    SAMPLING_RATE = 500.0

    twin = DigitalTwin(
        DigitalTwinConfig(
            pipeline=[FirmwareProcessing.run_sequential],
            lsl_layer_name_datasource="TestStream",
        )
    )
    device = DeviceAPI()
    test = LoopbackTest(
        twin,
        process=device.process_data,
        read_results=device.read_processing_results,
        signal=dac_codes,
        sampling_rate=SAMPLING_RATE,
        realtime=REALTIME,
    )

    test.start()
    test.plot(window_sec=10.0)
    test.stop()

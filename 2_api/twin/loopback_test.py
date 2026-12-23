from queue import Queue

import numpy as np

from twin import DigitalTwin, DigitalTwinConfig, LoopbackTest


def halve(data: np.ndarray) -> np.ndarray[np.int32]:
    return (data // 2).astype(np.int32)


def ramp(t: np.ndarray) -> np.ndarray:
    return np.arange(t.size) % 100


def test_loopback_compares_device_and_twin(tmp_path):
    results: Queue = Queue()

    def process(value: int) -> None:
        results.put([value // 2])

    def read_results() -> list[list[int]]:
        return [results.get() for _ in range(results.qsize())]

    twin = DigitalTwin(
        DigitalTwinConfig(pipeline=[halve], lsl_layer_name_datasource="LoopbackSource", save_h5=False)
    )
    dut = LoopbackTest(twin, process, read_results, ramp, sampling_rate=500.0, realtime=False)

    dut.start()
    try:
        twin.wait(3.0)
    finally:
        dut.stop()

    assert dut.exception is None
    assert dut.mae == 0.0
    assert dut._monitor._num_samples > 0

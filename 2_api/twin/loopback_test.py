from queue import Queue
from time import monotonic, sleep
from uuid import uuid4

import numpy as np

from twin import DigitalTwin, DigitalTwinConfig, LoopbackTest

MIN_SAMPLES = 500
ROUND_TRIP_SEC = 0.001
TIMEOUT_SEC = 30.0


def halve(data: np.ndarray) -> np.ndarray[np.int32]:
    return (data // 2).astype(np.int32)


def ramp(t: np.ndarray) -> np.ndarray:
    return np.arange(t.size) % 100


def test_loopback_compares_device_and_twin(tmp_path):
    results: Queue = Queue()

    def process(value: int) -> None:
        sleep(ROUND_TRIP_SEC)
        results.put([value // 2])

    def read_results() -> list[list[int]]:
        return [results.get() for _ in range(results.qsize())]

    source = f"LoopbackSource_{uuid4().hex[:8]}"
    twin = DigitalTwin(
        DigitalTwinConfig(pipeline=[halve], lsl_layer_name_datasource=source, save_h5=False)
    )
    dut = LoopbackTest(twin, process, read_results, ramp, sampling_rate=500.0, realtime=False)

    dut.start()
    try:
        deadline = monotonic() + TIMEOUT_SEC
        while (
            dut._monitor._num_samples < MIN_SAMPLES and dut.exception is None and monotonic() < deadline
        ):
            twin.wait(0.1)
    finally:
        dut.stop()

    exception, mae, num_samples = dut.exception, dut.mae, dut._monitor._num_samples
    del dut

    assert exception is None
    assert mae == 0.0
    assert num_samples >= MIN_SAMPLES

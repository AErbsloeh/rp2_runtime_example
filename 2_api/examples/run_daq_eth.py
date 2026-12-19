from logging import INFO, basicConfig
from time import sleep

from api import DeviceAPI

if __name__ == "__main__":
    basicConfig(level=INFO)

    # Ethernet with the W5500: firmware backend eth_tcp (transport="tcp") or eth_udp (transport="udp")
    dut = DeviceAPI(
        transport="tcp",
        host="192.168.1.50",
        port=4242,
        timeout=0.5,
    )

    is_running = False
    try:
        dut.start_daq(
            sampling_rate=500.0,
            do_plot=False,
            do_record=False,
            do_process=True,
        )
        is_running = True
        while True:
            sleep(1.)
    except KeyboardInterrupt:
        pass
    finally:
        if is_running:
            dut.stop_daq()
        dut.close()

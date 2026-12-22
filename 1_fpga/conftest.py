from shutil import rmtree

from elasticai.fpga_testing import get_path_to_project


pytest_plugins = ["elasticai.fpga_testing.simulation.cocotb_pytest"]


def pytest_sessionstart(session):
    rmtree(get_path_to_project() / "build_test", ignore_errors=True)

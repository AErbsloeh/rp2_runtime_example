import numpy as np


class EmptyPipeline:
    @staticmethod
    def no_changes(signal: np.ndarray) -> np.ndarray:
        """Return the input signal unchanged"""
        return signal


class FirmwareProcessing:
    @staticmethod
    def run_sequential(signal: np.ndarray, in_bytes_value: int = 2, out_bytes_value: int = 2) -> np.ndarray[np.int32]:
        """Model of `run_sequential` in `0_firmware/src/user_logic.c`, change both together

        Args:
            signal (np.ndarray): Input values (integer)
            in_bytes_value (int, optional): Bytes of one input value. Defaults to 2.
            out_bytes_value (int, optional): Bytes of one output value. Defaults to 2.
        """
        raw = np.asarray(signal).astype(np.int64) & ((1 << (8 * in_bytes_value)) - 1)
        result = np.zeros_like(raw)
        for idx in range(min(in_bytes_value, out_bytes_value)):
            result |= (((raw >> (8 * idx)) & 0xFF) >> 1) << (8 * idx)
        return result.astype(np.int32)

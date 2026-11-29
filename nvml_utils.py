"""NVML helpers. Needs the nvidia-ml-py package (imported as pynvml)."""
import ctypes
import threading
import time

import pynvml


def cuda_pci_bus_id(cuda_index=0):
    """PCI bus id of a CUDA device, so NVML reads the GPU that CUDA actually uses."""
    cuda = ctypes.CDLL("libcuda.so.1")
    dev = ctypes.c_int()
    buf = ctypes.create_string_buffer(32)
    for rc in (cuda.cuInit(0),
               cuda.cuDeviceGet(ctypes.byref(dev), cuda_index),
               cuda.cuDeviceGetPCIBusId(buf, len(buf), dev)):
        if rc != 0:
            raise RuntimeError(f"CUDA driver call failed with code {rc}")
    return buf.value


def gpu_handle():
    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetHandleByPciBusId(cuda_pci_bus_id())


def energy_mj(handle):
    """Cumulative GPU energy in millijoules since the driver was loaded."""
    return pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)


class PowerSampler:
    """Samples power (W) in a background thread, as a cross-check on the energy counter."""

    def __init__(self, handle, interval_s=0.02):
        self.handle, self.interval_s = handle, interval_s
        self.samples = []  # (time_s, watts)

    def _run(self):
        while not self._stop.is_set():
            watts = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000
            self.samples.append((time.perf_counter(), watts))
            time.sleep(self.interval_s)

    def __enter__(self):
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def mean_watts(self):
        if not self.samples:
            return float("nan")
        return sum(w for _, w in self.samples) / len(self.samples)

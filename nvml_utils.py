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


# Bits of NVML's "clocks throttle reasons" mask
THROTTLE_REASONS = {
    0x1: "gpu_idle", 0x2: "app_clocks_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
    0x10: "sync_boost", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake",
    0x100: "display_clock",
}


def throttle_names(mask):
    return "|".join(name for bit, name in THROTTLE_REASONS.items() if mask & bit) or "none"


def read_state(handle):
    """One snapshot of power, clocks, temperature and throttle reasons."""
    try:
        throttle = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
    except pynvml.NVMLError:
        throttle = None  # not supported or not permitted
    return {
        "power_w": pynvml.nvmlDeviceGetPowerUsage(handle) / 1000,
        "sm_clock_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
        "mem_clock_mhz": pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM),
        "temp_c": pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
        "throttle": throttle,
    }


class StateSampler:
    """Records read_state() over time in a background thread."""

    def __init__(self, handle, interval_s=0.05):
        self.handle, self.interval_s = handle, interval_s
        self.samples = []

    def _sample(self):
        state = read_state(self.handle)
        state["t_s"] = time.perf_counter() - self._start
        self.samples.append(state)

    def _run(self):
        while not self._stop.wait(self.interval_s):
            self._sample()

    def __enter__(self):
        self._start = time.perf_counter()
        self._stop = threading.Event()
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._sample()

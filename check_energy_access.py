"""Report which energy-related NVML readings this account can get on this node."""
import os
import socket

import pynvml

from nvml_utils import gpu_handle


def probe(label, fn):
    try:
        print(f"[ OK ] {label}: {fn()}")
    except Exception as e:  # report every failure and keep probing
        print(f"[FAIL] {label}: {type(e).__name__}: {e}")


def main():
    print("host:", socket.gethostname())
    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    h = gpu_handle()
    probe("driver version", pynvml.nvmlSystemGetDriverVersion)
    probe("GPU name", lambda: pynvml.nvmlDeviceGetName(h))
    probe("MIG mode (current, pending)", lambda: pynvml.nvmlDeviceGetMigMode(h))
    probe("power draw (mW)", lambda: pynvml.nvmlDeviceGetPowerUsage(h))
    probe("total energy counter (mJ)", lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(h))
    probe("enforced power limit (mW)", lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(h))
    probe("SM clock (MHz)", lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
    probe("memory clock (MHz)", lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM))
    probe("temperature (C)",
          lambda: pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
    probe("compute processes on this GPU",
          lambda: [p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)])


if __name__ == "__main__":
    main()

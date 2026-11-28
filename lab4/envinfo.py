"""Параметри середовища для звіту про затримку: CPU, прапорці SIMD, ОС, версії, живлення."""
from __future__ import annotations

import os
import platform
import subprocess
import sys


def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def cpu_flags() -> dict:
    """Прапорці AVX2 / AVX-512F / AVX512-VNNI / AVX-VNNI, що визначають INT8-ядра MLAS на x86.

    Визначаються лише на Linux (з /proc/cpuinfo). На Windows не визначаються: для машини, на якій
    виконано вимірювання (i5-13420H), прапорці наведено в README за специфікацією Intel.
    """
    flags = {"avx2": None, "avx512f": None, "avx512_vnni": None, "avx_vnni": None,
             "source": "not detected (see README: Intel specification)"}
    try:
        if sys.platform.startswith("linux"):
            fl = set()
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("flags"):
                    fl = set(line.split(":", 1)[1].split())
                    break
            flags.update(avx2="avx2" in fl, avx512f="avx512f" in fl, avx512_vnni="avx512_vnni" in fl,
                         avx_vnni="avx_vnni" in fl, source="/proc/cpuinfo")
    except Exception as e:
        flags["source"] = f"error: {e!r}"
    try:
        import torch
        flags["torch_cpu_capability"] = torch.backends.cpu.get_cpu_capability()
    except Exception:
        pass
    return flags


def os_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") as k:
                name = winreg.QueryValueEx(k, "ProductName")[0]
                build = winreg.QueryValueEx(k, "CurrentBuildNumber")[0]
                disp = winreg.QueryValueEx(k, "DisplayVersion")[0]
            if int(build) >= 22000:  # ProductName лишився «Windows 10 ...» і на Windows 11
                name = name.replace("Windows 10", "Windows 11")
            return f"{name} {disp} (build {build})"
        except Exception:
            pass
    return platform.platform()


def power_status() -> dict | None:
    """Чи підключено живлення (Windows: GetSystemPowerStatus)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        class SPS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                        ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        s = SPS()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
        return {"ac_power": s.ACLineStatus == 1, "battery_percent": int(s.BatteryLifePercent) & 0xFF}
    except Exception:
        return None


def env_info() -> dict:
    import numpy
    import onnx
    import onnxruntime
    import sklearn
    import torch
    import torchvision
    import PIL
    return {
        "cpu": cpu_name(),
        "cpu_flags": cpu_flags(),
        "logical_cpus": os.cpu_count(),
        "machine": platform.machine(),
        "os": os_name(),
        "platform": platform.platform(),
        "power": power_status(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": onnxruntime.__version__,
        "numpy": numpy.__version__,
        "scikit-learn": sklearn.__version__,
        "pillow": PIL.__version__,
        "ort_providers": ["CPUExecutionProvider"],
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "graph_optimization_level": "default (ORT_ENABLE_ALL)",
        "latency_batch_size": 1,
    }

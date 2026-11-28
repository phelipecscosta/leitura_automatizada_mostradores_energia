"""Descrição da máquina para a aba Execução (E115; ET8, T8.2).

O tempo por imagem só tem sentido junto com o hardware que o mediu. A descrição
usa só a biblioteca padrão: o nome do processador vem do registro do Windows, e a
memória, da API do Windows. Fora do Windows (testes, Docker), cai em valores
genéricos, sem falhar.
"""

from __future__ import annotations

import ctypes
import os
import platform
import sys

UNKNOWN_CPU = "processador não identificado"


def cpu_name() -> str:
    """Nome comercial do processador (ex.: 12th Gen Intel(R) Core(TM) i7-12700H)."""
    if sys.platform == "win32":
        try:
            import winreg
            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                name = winreg.QueryValueEx(handle, "ProcessorNameString")[0]
            return " ".join(str(name).split()) or UNKNOWN_CPU
        except OSError:
            pass
    return platform.processor() or UNKNOWN_CPU


def memory_gb() -> float | None:
    """Memória física total em GB; None se não for possível ler."""
    try:
        if sys.platform == "win32":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return status.ullTotalPhys / 1024**3
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (AttributeError, OSError, ValueError):
        return None


def describe_machine() -> str:
    """Texto da coluna Máquina: processador; núcleos lógicos; memória."""
    parts = [cpu_name(), f"{os.cpu_count() or 0} núcleos lógicos"]
    memory = memory_gb()
    if memory is not None:
        parts.append(f"{memory:.0f} GB de RAM".replace(".", ","))
    return "; ".join(parts)

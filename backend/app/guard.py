"""Предпазител за тежките отделни процеси (строенето на детайл в OpenCascade, пробите на сървъра): който поиска повече
памет или време от нужното, спира само себе си, вместо да остави без памет приложението и целия компютър (2026-12-25
една проба направи точно това)."""

import faulthandler
import os

_held: list = []


def limit(gb: float = 3.0, seconds: int = 0) -> bool:
    """Най-много gb GB памет за процеса и подпроцесите му (те спират заедно с него); след seconds секунди (0: без
    граница) показва къде е и спира. False: ограничението на паметта не е сложено."""
    if seconds:
        faulthandler.enable()
        faulthandler.dump_traceback_later(seconds, exit=True)
    size = int(gb * 2**30)
    if os.name != "nt":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (size * 2, size * 2))  # адресите са повече от заетата памет
        return True
    import ctypes
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", w.DWORD), ("c", ctypes.c_size_t),
                    ("d", ctypes.c_size_t), ("e", w.DWORD), ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("p", ctypes.c_size_t), ("q", ctypes.c_size_t)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = w.HANDLE
    k.GetCurrentProcess.restype = w.HANDLE
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    job = k.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x200 | 0x2000  # JOB_MEMORY и KILL_ON_JOB_CLOSE
    info.JobMemoryLimit = size
    _held.append(job)  # затворена, задачата спира процеса
    return bool(k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
                and k.AssignProcessToJobObject(job, k.GetCurrentProcess()))  # fmt: skip

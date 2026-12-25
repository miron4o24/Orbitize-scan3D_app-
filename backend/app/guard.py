"""Предпазител за паметта: сървърът държи и сайтове, поща и бази данни, затова нито една стъпка от обработката не бива
да стигне до последната свободна памет (2026-12-25 една проба направи точно това и всичко спря). Който поиска повече,
спира само себе си: обработката опитва по-пестеливия път (един AI модел наведнъж, по-малка мрежа)."""

import faulthandler
import os

RESERVE = 2.5  # GB: толкова остават свободни за всичко друго на компютъра
LEAST = 2.0  # GB: толкова стъпката получава винаги, дори свободната памет да е малко
_held: list = []


def free_gb() -> float:
    """Свободната памет в момента, GB."""
    if os.name != "nt":
        try:
            with open("/proc/meminfo") as f:
                return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 2**20
        except (OSError, StopIteration):
            return 8.0
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "free", "total_page", "free_page", "total_virtual",
                                              "free_virtual", "extended")]  # fmt: skip

    s = Status(dwLength=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.free / 2**30


def _kernel():
    import ctypes
    from ctypes import wintypes as w

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = w.HANDLE
    k.GetCurrentProcess.restype = w.HANDLE
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    k.CloseHandle.argtypes = [w.HANDLE]
    return k


def _limits():
    import ctypes
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", w.DWORD), ("c", ctypes.c_size_t),
                    ("d", ctypes.c_size_t), ("e", w.DWORD), ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcess", ctypes.c_size_t), ("PeakJob", ctypes.c_size_t)]

    return Extended()


def _job(size: int, process) -> int | None:
    """Задача (job object) на Windows с най-много `size` байта за процеса и подпроцесите му; затворена, ги спира."""
    import ctypes

    k, info = _kernel(), _limits()
    job = k.CreateJobObjectW(None, None)
    info.Basic.LimitFlags = 0x200 | 0x2000  # JOB_MEMORY и KILL_ON_JOB_CLOSE
    info.JobMemoryLimit = size
    ok = (k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
          and k.AssignProcessToJobObject(job, k.GetCurrentProcess() if process is None else process))  # fmt: skip
    if not ok:
        k.CloseHandle(job)
        return None
    return job


def limit(gb: float = 3.0, seconds: int = 0) -> bool:
    """Най-много gb GB памет за този процес и подпроцесите му (те спират заедно с него); след seconds секунди (0: без
    граница) показва къде е и спира. False: ограничението на паметта не е сложено."""
    if seconds:
        faulthandler.enable()
        faulthandler.dump_traceback_later(seconds, exit=True)
    size = int(gb * 2**30)
    if os.name != "nt":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (size * 2, size * 2))  # адресите са повече от заетата памет
        return True
    job = _job(size, None)
    if job is not None:
        _held.append(job)  # затворена, задачата спира процеса
    return job is not None


def peak() -> float | None:
    """Най-многото памет дотук (GB) за процеса и подпроцесите му след limit(); None: не се знае."""
    if os.name != "nt" or not _held:
        return None
    import ctypes

    info = _limits()
    ok = _kernel().QueryInformationJobObject(_held[-1], 9, ctypes.byref(info), ctypes.sizeof(info), None)
    return info.PeakJob / 2**30 if ok else None


class Hold:
    """Границата на паметта за стъпка, пусната като отделен процес: колкото е свободно в момента без RESERVE. Да се
    затвори, щом стъпката свърши (close); дотогава останалите ѝ подпроцеси също спират с нея."""

    def __init__(self, proc, gb: float | None = None):
        self.gb = max(LEAST, free_gb() - RESERVE) if gb is None else gb
        self.job = _job(int(self.gb * 2**30), int(proc._handle)) if os.name == "nt" else None

    def close(self) -> None:
        if self.job is not None:
            _kernel().CloseHandle(self.job)
            self.job = None

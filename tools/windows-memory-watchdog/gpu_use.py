"""Notices when another Windows program, such as a game, works the GPU, and tells ComfyUI.

ComfyUI runs in Docker and can't see Windows programs. Windows counts each program's GPU use, so the watchdog reads
that every 10 seconds (about 50 ms) and posts the program's name to ComfyUI, POST /spritestudio/gpu_use
(custom_nodes/comfyui_workflows_utils/gpu_use.py), or "" when nobody needs the GPU. Sprite Studio reads it there: it sends
the PC no jobs meanwhile, and puts a running one back in its queue. Nothing here stops a job or a program.

A program counts once it used gpu_use_percent of the GPU (default 25; 0 turns this off) in two readings running. It
stops counting QUIET_SECONDS after it last used QUIET_PERCENT, or when it still holds PAUSED_GB, like a game that is
paused, after PAUSED_SECONDS.
"""
import collections
import ctypes
import json
import re
import urllib.request

AGAIN_SECONDS = 45          # two readings this close together are "running": one run of the task ends, the next begins
QUIET_PERCENT = 10
QUIET_SECONDS = 60
PAUSED_GB = 1.0
PAUSED_SECONDS = 600
# not another program: ComfyUI's own VM, the desktop, and Ollama, whose short answers would stop jobs all day
IGNORED = {"vmwp", "vmmem", "vmmemwsl", "dwm", "csrss", "ollama", "ollama app", "llama-server", "ollama_llama_server"}
NOT_WORK = re.compile(r"copy|video|legacyoverlay|security|ofa|vr", re.I)       # engines a film or a recording uses
ENGINE = re.compile(r"pid_(\d+)_luid_(\w+?)_phys_(\d+_eng_\d+)_engtype_(.*)")
MEMORY = re.compile(r"pid_(\d+)_luid_(\w+?)_phys_")
GIB = 1024 ** 3


def programs(engines, memory, names):
    """{"program/pid": (percent, gb)} on the GPU that holds the most memory (not a second, built-in one). engines and memory:
    [(counter instance, value)]; names: {pid: program}. A process counts with its busiest engine, as in Task Manager, and by
    itself: a browser's other windows say nothing about the one that played a game."""
    held, load = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for instance, v in memory:
        m = MEMORY.match(instance)
        if m:
            held[m[2]][int(m[1])] += v
    if not held:
        return {}
    gpu = max(held, key=lambda g: sum(held[g].values()))
    for instance, v in engines:
        m = ENGINE.match(instance)
        if m and m[2] == gpu and not NOT_WORK.match(m[4]):
            load[int(m[1])][m[3]] += v
    out = {}
    for pid in set(held[gpu]) | set(load):
        name = names.get(pid)
        if name and name.lower() not in IGNORED:
            out[f"{name}/{pid}"] = max(load[pid].values(), default=0), held[gpu][pid] / GIB
    return out


def step(state, seen, now, start):
    """state: {"program", "last", "hot"} from the reading before ({} at first); seen: programs(); start: gpu_use_percent.
    -> the new state. "program" is the one that needs the GPU ("program/pid", title() is its name), or ""."""
    program, last, before = state.get("program", ""), state.get("last", 0), state.get("hot", {})
    if program:
        pct, gb = seen.get(program, (0, 0))
        last = now if pct >= QUIET_PERCENT else last
        if not 0 <= now - last < (PAUSED_SECONDS if gb >= PAUSED_GB else QUIET_SECONDS):
            program = ""
    hot = sorted((n for n, (pct, _) in seen.items() if pct >= start), key=lambda n: -seen[n][0])
    if not program:
        program = next((n for n in hot if 0 <= now - before.get(n, 0) <= AGAIN_SECONDS), "")
        last = now if program else 0
    return {"program": program, "last": last, "hot": {n: now for n in hot}}


def title(program):
    return program.rpartition("/")[0]


# ----------------------------------------------------------------- Windows
class _Value(ctypes.Structure):
    _fields_ = [("status", ctypes.c_uint32), ("number", ctypes.c_double)]


class _Item(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("value", _Value)]


class _Process(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("usage", ctypes.c_uint32), ("pid", ctypes.c_uint32), ("heap", ctypes.c_size_t),
                ("module", ctypes.c_uint32), ("threads", ctypes.c_uint32), ("parent", ctypes.c_uint32),
                ("priority", ctypes.c_long), ("flags", ctypes.c_uint32), ("exe", ctypes.c_wchar * 260)]


def process_names():
    """{pid: "Game"}: from the process list, which names programs that may not be opened too."""
    k = ctypes.WinDLL("kernel32")
    k.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    snap = k.CreateToolhelp32Snapshot(2, 0)
    if snap in (None, ctypes.c_void_p(-1).value):
        return {}
    p, out = _Process(size=ctypes.sizeof(_Process)), {}
    try:
        ok = k.Process32FirstW(ctypes.c_void_p(snap), ctypes.byref(p))
        while ok:
            out[p.pid] = re.sub(r"\.exe$", "", p.exe, flags=re.I)
            ok = k.Process32NextW(ctypes.c_void_p(snap), ctypes.byref(p))
    finally:
        k.CloseHandle(ctypes.c_void_p(snap))
    return out


class Counters:
    """Windows' GPU counters through pdh.dll. A percentage is the average since the read before, so the first is empty."""
    PATHS = (r"\GPU Engine(*)\Utilization Percentage", r"\GPU Process Memory(*)\Dedicated Usage")
    DOUBLE = 0x200 | 0x8000                    # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100

    def __init__(self):
        self.pdh, self.query, self.counters, self.primed = ctypes.WinDLL("pdh.dll"), ctypes.c_void_p(), [], False
        self._ok(self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.query)))
        for path in self.PATHS:
            c = ctypes.c_void_p()
            self._ok(self.pdh.PdhAddEnglishCounterW(self.query, path, None, ctypes.byref(c)))
            self.counters.append(c)

    @staticmethod
    def _ok(code):
        if code:
            raise OSError(f"GPU counters: PDH error {code & 0xFFFFFFFF:#x}")

    def _array(self, counter):
        size, count = ctypes.c_uint32(0), ctypes.c_uint32(0)
        self.pdh.PdhGetFormattedCounterArrayW(counter, self.DOUBLE, ctypes.byref(size), ctypes.byref(count), None)
        if not size.value:
            return []
        buf = ctypes.create_string_buffer(size.value)
        self._ok(self.pdh.PdhGetFormattedCounterArrayW(counter, self.DOUBLE, ctypes.byref(size), ctypes.byref(count), buf))
        items = ctypes.cast(buf, ctypes.POINTER(_Item))
        return [(items[i].name, items[i].value.number) for i in range(count.value) if items[i].value.status in (0, 1)]

    def read(self):
        """programs() now, or None for the first read."""
        self._ok(self.pdh.PdhCollectQueryData(self.query))
        if not self.primed:
            self.primed = True
            return None
        return programs(self._array(self.counters[0]), self._array(self.counters[1]), process_names())


def tell(comfy_url, program):
    """-> did ComfyUI take it? Not while it is off, or older than its route."""
    req = urllib.request.Request(comfy_url.rstrip("/") + "/spritestudio/gpu_use", data=json.dumps({"program": program}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=3):
            return True
    except OSError:
        return False

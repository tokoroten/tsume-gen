# Copyright (c) 2026 tokoroten
# SPDX-License-Identifier: MIT
"""A long-lived KomoringHeights ``tsume-batch`` process, spoken to by JSON lines on stdin / stdout.

KomoringHeights is a separate program under the GPL v3 and is not part of this repository (see README.md for the
build to use); :func:`check_binary` tells whether an executable is that build.

* started on the first question, at a low priority (on Windows without a console window);
* a watchdog per question: past the limit the process (our own child) is killed, the question answers
  ``{"verdict": "unknown", "watchdog": true}`` and the next question starts a new process;
* closed by writing ``end``, waiting up to 2 s, then killed and reaped; :func:`shutdown` ends them all (also at exit).

KH clears its table for every question unless it carries ``"keepTable": true``, and stops at an exact node count on
one thread, so an answer is a function of the row's questions so far, the table size and the build.
"""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import os
import subprocess
import threading
import time

CREATE_NO_WINDOW = 0x08000000
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
EXIT_WAIT = 2.0

#: The build the published runs were judged with (KomoringHeights f12d84ba576675a3afb9bbb862d3bda177e42273), released
#: at :data:`KH_RELEASE`: file name -> sha256.
KH_RELEASE = "https://github.com/tokoroten/KomoringHeights/releases/tag/tsume-f12d84ba"
KH_BINARIES = {
    "kh-tsume-f12d84ba-linux-x64-avx2": "b809dbdc1a2bc6227d735b5206689fc7b1cd3e56c431a7b446e08e7a4623eddc",
    "kh-tsume-f12d84ba-windows-x64-avx2.exe": "855f99bef3384a30bd6b17d56941255f3bb4a4df5a587e01c3017873308591bc",
}
KH_ENV = "TSUME_KH"

_REGISTRY: list = []
_REG_LOCK = threading.Lock()


class EngineError(RuntimeError):
    pass


def find_binary(path: str | None = None) -> str:
    """The KH executable: ``path``, else the environment variable ``TSUME_KH``."""
    path = path or os.environ.get(KH_ENV)
    if not path or not os.path.isfile(path):
        raise SystemExit("KomoringHeights not found (%s): download it from %s, then name it with --kh or %s"
                         % (path or "no path given", KH_RELEASE, KH_ENV))
    return os.path.abspath(path)


def check_binary(path: str, allow_other: bool = False) -> str:
    """The sha256 of the executable; another build than :data:`KH_BINARIES` is refused unless ``allow_other``."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    sha = h.hexdigest()
    if sha not in KH_BINARIES.values() and not allow_other:
        raise SystemExit("%s is not the released KomoringHeights build (sha256 %s); its answers may differ.  "
                         "--allow-other-kh uses it all the same" % (path, sha))
    return sha


def refuted(a: dict | None) -> bool:
    """A decided negative answer: ``nomate``, or ``notWithin`` under ``maxlen``, with no depth cutoff, no probe cap
    and no watchdog.  A cut-off answer is never read as a no."""
    return (bool(a) and a.get("verdict") in ("nomate", "notWithin") and not a.get("depthCutoff")
            and not a.get("probeCap") and not a.get("watchdog"))


class Engine:
    """One ``tsume-batch`` process with fixed arguments (``hash`` in MB, ``nodes`` per question)."""

    def __init__(self, exe: str, hash_mb: int, nodes: int, watchdog_s: float = 1800.0):
        self.exe = exe
        self.args = "tsume-batch hash=%d nodes=%d" % (hash_mb, nodes)
        self.watchdog_s = watchdog_s
        self.proc = None
        self.next_id = 1
        self.restarts = 0

    # -- process ------------------------------------------------------------------------------
    def _start(self):
        flags = 0
        if os.name == "nt":
            flags = CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS     # always below normal, no console
        extra = {}
        if os.name != "nt":
            extra["preexec_fn"] = lambda: os.nice(10)      # the POSIX counterpart of BELOW_NORMAL
        self.proc = subprocess.Popen([self.exe, self.args, ",", "quit"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=flags,
                                     bufsize=1, text=True, encoding="utf-8", errors="replace", **extra)
        with _REG_LOCK:
            _REGISTRY.append(self)

    def close(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            if p.stdin and not p.stdin.closed:
                p.stdin.write("end\n")
                p.stdin.flush()
                p.stdin.close()
        except OSError:
            pass
        t0 = time.monotonic()
        while p.poll() is None and time.monotonic() - t0 < EXIT_WAIT:
            time.sleep(0.02)
        if p.poll() is None:
            p.kill()            # our own child only
        p.wait()
        with _REG_LOCK:
            if self in _REGISTRY:
                _REGISTRY.remove(self)

    # -- questions ----------------------------------------------------------------------------
    def ask(self, question: dict, watchdog_s: float | None = None) -> dict:
        """One answer (a dict).  A dead process is restarted once; the watchdog answers unknown."""
        for attempt in (0, 1):
            if self.proc is None or self.proc.poll() is not None:
                if self.proc is not None:
                    self.restarts += 1
                    self.close()
                self._start()
            try:
                return self._ask(question, watchdog_s or self.watchdog_s)
            except (OSError, EngineError):
                self.close()
                self.restarts += 1      # the next attempt runs on a new process: its table is gone (RowRestart)
                if attempt:
                    raise
        raise EngineError("unreachable")

    def _ask(self, question: dict, limit: float) -> dict:
        qid = self.next_id
        self.next_id += 1
        q = dict(question, id=qid)
        p = self.proc
        fired = threading.Event()

        def bite():
            fired.set()
            try:
                p.kill()
            except OSError:
                pass

        timer = threading.Timer(limit, bite)
        timer.daemon = True
        timer.start()
        try:
            p.stdin.write(json.dumps(q, separators=(",", ":")) + "\n")
            p.stdin.flush()
            while True:
                line = p.stdout.readline()
                if not line:
                    if fired.is_set():
                        break
                    raise EngineError("the engine closed its output")
                line = line.strip()
                if not line.startswith("{"):
                    continue          # diagnostics, not answers
                try:
                    a = json.loads(line)
                except ValueError as e:
                    raise EngineError("malformed answer: " + line[:200]) from e
                if a.get("id") == qid:
                    return a
        except OSError:
            if not fired.is_set():
                raise
        finally:
            timer.cancel()
        # the watchdog fired: the process is dead, the next question starts another one
        self.close()
        return {"id": qid, "verdict": "unknown", "watchdog": True, "nodes": 0}


def shutdown():
    """End every engine this process started (idempotent)."""
    with _REG_LOCK:
        engines = list(_REGISTRY)
    for e in engines:
        e.close()


atexit.register(shutdown)


def lower_own_priority():
    """This process at BELOW_NORMAL (Windows) / nice 10 (elsewhere); its KH children too."""
    try:
        if os.name == "nt":
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(10)
    except (OSError, AttributeError):
        pass

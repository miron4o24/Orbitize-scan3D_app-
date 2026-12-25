"""Предпазителят за паметта (app/guard.py): стъпка от обработката не може да вземе последната памет на компютъра, на
който има и сайтове."""

import os
import subprocess
import sys

import pytest

from app import guard

windows = pytest.mark.skipif(os.name != "nt", reason="границата е за сървъра с Windows")
GREEDY = "import time; time.sleep(1); b = bytearray(1500 * 2**20); b[::4096] = b'x' * len(b[::4096]); print('took it')"


def test_free_memory_is_known():
    assert 0.1 < guard.free_gb() < 4096


def test_holding_a_step_never_breaks_it():
    p = subprocess.Popen([sys.executable, "-c", "print('ok')"], stdout=subprocess.PIPE)
    held = guard.Hold(p)
    assert held.gb >= guard.LEAST
    assert p.communicate(timeout=60)[0].strip() == b"ok" and p.returncode == 0
    held.close()
    held.close()  # два пъти не пречи


@windows
def test_a_greedy_step_stops_itself():
    p = subprocess.Popen([sys.executable, "-c", GREEDY], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    held = guard.Hold(p, 0.5)
    out, err = p.communicate(timeout=60)
    held.close()
    assert p.returncode != 0 and b"MemoryError" in err and b"took it" not in out


@windows
def test_what_a_step_left_running_stops_with_it():
    code = "import subprocess, sys; print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']).pid)"
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    held = guard.Hold(p)
    child = p.stdout.readline().strip().decode()  # без communicate: изходът е отворен и в останалия процес
    p.wait(30)
    held.close()
    alive = subprocess.run(["tasklist", "/FI", f"PID eq {child}"], capture_output=True, text=True).stdout
    assert child not in alive

"""
G064 - keep the laptop awake while a live run or a node agent is running.

With nobody touching the laptop, Windows goes to sleep after a few minutes and the whole cluster freezes
(found in the 5-minute rehearsal of 25 Dec: a 54 s hole in every log). This asks Windows to stay on, like
a video player does. It ends with the program; no power setting is changed. Closing the lid still sleeps.
"""

import os


def keep_awake():
    # call once from the main thread; does nothing on Linux / Mac
    if os.name != "nt":
        return False
    import ctypes
    CONTINUOUS, SYSTEM_REQUIRED, DISPLAY_REQUIRED = 0x80000000, 0x1, 0x2
    return ctypes.windll.kernel32.SetThreadExecutionState(
        ctypes.c_uint(CONTINUOUS | SYSTEM_REQUIRED | DISPLAY_REQUIRED)) != 0

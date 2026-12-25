"""
G064 - the settings in config.json, for every script:   from config import CONFIG

Change a value in config.json and restart the script. What each one means is explained next to the line
that uses it (search for the name, e.g. CONFIG["live"]["segment_windows"]). Settings the trained agents
depend on (training steps, penalties, measured speeds) stay in their scripts on purpose.
On the 4-laptop cluster, keep config.json the same on every laptop.
"""

import json
import os

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"), encoding="utf-8") as f:
    CONFIG = json.load(f)

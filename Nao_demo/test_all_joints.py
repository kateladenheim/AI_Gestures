#!/usr/bin/env python3
"""Write gesture_current.json to sweep all joints: max (1s), min (1s), home (1s).
This file is intended to be run from the project root and will write to the
`Nao_demo/gesture_current.json` file that the controller auto-reloads.
"""
import json
import pathlib
import time
from typing import Dict, List

BASE = pathlib.Path(__file__).resolve().parent
SETTINGS_PATH = BASE / "settings.json"
JOINT_INFO_DIR = BASE / "joint_info"
RUN_INFO_DIR = BASE / "run_info"

_SETTINGS = None
try:
    with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
        _SETTINGS = json.load(f)
except Exception:
    _SETTINGS = {}
    
ROBOT_NAME = str(_SETTINGS.get("robot_name", "nao")).lower()
META_PATH = JOINT_INFO_DIR / f"{ROBOT_NAME}_joint_meta.json"
GESTURE_PATH = RUN_INFO_DIR / "gesture_current.json"

DURATION_PER_POSE = 1.0  # seconds
DEFAULT_VELOCITY = 180.0  # deg/s


def load_meta(path: pathlib.Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_actions(meta: Dict) -> List[Dict]:
    joints = meta.get("joints", {})
    times = [0.0, DURATION_PER_POSE, DURATION_PER_POSE * 2]
    actions = []

    # For each joint, create three actions at t=0 (max), t=1 (min), t=2 (home)
    for name, info in joints.items():
        try:
            mn = float(info.get("min", 0.0))
            mx = float(info.get("max", 0.0))
            home = float(info.get("home", 0.0))
        except Exception:
            continue
        # Clamp and create actions
        actions.append({"t": times[0], "joint": name, "velocity": DEFAULT_VELOCITY, "position": mx})
        actions.append({"t": times[1], "joint": name, "velocity": DEFAULT_VELOCITY, "position": mn})
        actions.append({"t": times[2], "joint": name, "velocity": DEFAULT_VELOCITY, "position": home})
    return actions


def write_gesture(path: pathlib.Path, actions: List[Dict]):
    payload = {"units": "degrees", "actions": actions}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote gesture to {path}")


def main():
    meta = load_meta(META_PATH)
    actions = build_actions(meta)
    write_gesture(GESTURE_PATH, actions)

    # Optionally, wait so the script can be run as a blocking test (controller will execute)
    print("Gesture written. Sleeping 4 seconds to allow controller to pick up and run...")
    time.sleep(int(DURATION_PER_POSE * 3 + 1))


if __name__ == '__main__':
    main()

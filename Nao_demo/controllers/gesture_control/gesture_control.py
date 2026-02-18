#!/Users/kevinsabbe/Documents/AI_Gestures/.venv/bin/python
import os, json, math
from controller import Robot

DEG2RAD = math.pi / 180.0
SCRIPT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir))
SETTINGS_PATH = os.path.join(PROJECT_ROOT, "settings.json")
JOINT_INFO_DIR = os.path.join(PROJECT_ROOT, "joint_info")
RUN_INFO_DIR = os.path.join(PROJECT_ROOT, "run_info")

_SETTINGS = None
try:
    with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
        _SETTINGS = json.load(f)
except Exception:
    _SETTINGS = {}

ROBOT_NAME = str(_SETTINGS.get("robot_name", "nao")).lower()
GESTURE_FILE = os.path.join(RUN_INFO_DIR, "gesture_current.json")
META_PATH = os.path.join(JOINT_INFO_DIR, f"{ROBOT_NAME}_joint_meta.json")
EPS = 1e-3

class Robot_Controller(Robot):
    def __init__(self):
        super().__init__()
        self.timeStep = int(self.getBasicTimeStep()) if hasattr(self, "getBasicTimeStep") else 32
        self._motors = self._collect_motors()
        self._enable_position_sensors(self._motors)
        self._name_to_motor = {m.getName(): m for m in self._motors if hasattr(m, "getName")}
        self._limits_deg = self._read_joint_meta()  # optional; used only for clamping if present
        # Player state
        self._timeline = []
        self._start_time = None
        self._idx = 0
        self._active = False
        self._last_mtime = None

    # ---- devices
    def _collect_motors(self):
        motors = []
        try:
            count = self.getNumberOfDevices()
            for i in range(count):
                dev = self.getDeviceByIndex(i)
                if hasattr(dev, "setPosition") and hasattr(dev, "getMinPosition") and hasattr(dev, "getMaxPosition"):
                    motors.append(dev)
        except Exception:
            pass
        return motors

    def _enable_position_sensors(self, motors):
        for m in motors:
            try:
                ps = m.getPositionSensor()
                if ps: ps.enable(self.timeStep)
            except Exception:
                pass

    # ---- optional limits (for clamping)
    def _ensure_joint_meta_file(self) -> bool:
        if os.path.exists(META_PATH):
            return True
        return self._export_joint_meta(META_PATH)

    def _read_joint_meta(self):
        if not self._ensure_joint_meta_file():
            return {}
        meta_path = META_PATH
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        lims = {}
        for name, info in meta.get("joints", {}).items():
            try:
                lims[name] = {"min": float(info.get("min", -1e9)),
                              "max": float(info.get("max", +1e9))}
            except Exception:
                pass
        return lims

    def _ensure_sensors_enabled(self, motors):
        for m in motors:
            try:
                ps = m.getPositionSensor()
                if ps is not None:
                    ps.enable(self.timeStep)
            except Exception:
                pass

    def _snapshot_positions(self, motors):
        # Make sure we’ve stepped a few times so sensors have values.
        try:
            if self.getTime() == 0.0:
                for _ in range(3):
                    self.step(self.timeStep)
        except Exception:
            pass
        snapshot = {}
        for m in motors:
            try:
                name = m.getName()
            except Exception:
                name = None
            if not name:
                continue
            val = None
            try:
                ps = m.getPositionSensor()
                if ps is not None:
                    val = ps.getValue()
            except Exception:
                pass
            if val is None:
                try:
                    val = m.getTargetPosition()
                except Exception:
                    val = 0.0
            snapshot[name] = float(val)
        return snapshot

    def _export_joint_meta(self, path, *, degrees=True, pretty=True) -> bool:
        """Collect motor names with min/max/current home and write JSON."""
        motors = getattr(self, "_cached_motors", None)
        if motors is None:
            motors = self._collect_motors()
            self._cached_motors = motors
        if not motors:
            print("[WARN] No motors found; cannot create joint meta.")
            return False

        self._ensure_sensors_enabled(motors)
        home = self._snapshot_positions(motors)

        def r2d(x): return x * 180.0 / math.pi

        meta = {"units": "degrees" if degrees else "radians", "joints": {}}
        for m in motors:
            try:
                name = m.getName()
            except Exception:
                continue
            try:
                mn = m.getMinPosition()
            except Exception:
                mn = None
            try:
                mx = m.getMaxPosition()
            except Exception:
                mx = None
            h = home.get(name, 0.0)

            if degrees:
                mn_out = None if mn is None else round(r2d(float(mn)), 2)
                mx_out = None if mx is None else round(r2d(float(mx)), 2)
                h_out = round(r2d(float(h)), 2)
            else:
                mn_out = None if mn is None else round(float(mn), 2)
                mx_out = None if mx is None else round(float(mx), 2)
                h_out = round(float(h), 2)

            meta["joints"][name] = {
                "min": mn_out,
                "max": mx_out,
                "home": h_out,
            }

        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2 if pretty else None)
            print(f"[INFO] Wrote joint meta -> {path}")
            return True
        except Exception as ex:
            print(f"[WARN] Could not write joint meta to {path}: {ex}")
            return False

    def _clamp_deg(self, name, pos_deg):
        if name not in self._limits_deg:
            return pos_deg
        mn = self._limits_deg[name]["min"]; mx = self._limits_deg[name]["max"]
        if mn is None or mx is None: return pos_deg
        return max(mn, min(mx, pos_deg))

    # ---- gesture loading / auto-reload
    def _load_gesture_file(self):
        if not os.path.exists(GESTURE_FILE):
            return []
        with open(GESTURE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        actions = data.get("actions", [])
        by_t = {}
        for a in actions:
            try:
                t = float(a["t"])
                joint = str(a["joint"])
                vel = float(a.get("velocity", 180.0))    # deg/s default
                pos = float(a["position"])               # degrees absolute
            except Exception:
                continue
            by_t.setdefault(t, []).append({"joint": joint, "velocity_deg_s": vel, "position_deg": pos})
        times = sorted(by_t.keys())
        return [(t, by_t[t]) for t in times]

    def _reload_if_changed(self):
        try:
            mtime = os.path.getmtime(GESTURE_FILE)
        except Exception:
            return False
        if self._last_mtime is None or mtime > self._last_mtime:
            self._last_mtime = mtime
            self._timeline = self._load_gesture_file()
            self._start_time = self.getTime()
            self._idx = 0
            self._active = bool(self._timeline)
            print(f"[INFO] Reloaded {os.path.basename(GESTURE_FILE)} with {sum(len(b) for _,b in self._timeline)} actions.")
            return True
        return False

    # ---- actuation
    def _set_joint_deg(self, name, pos_deg, vel_deg_s=None):
        m = self._name_to_motor.get(name)
        if not m: return
        pos_deg = self._clamp_deg(name, pos_deg)
        if vel_deg_s is not None and hasattr(m, "setVelocity"):
            try: m.setVelocity(abs(vel_deg_s) * DEG2RAD)
            except Exception: pass
        try: m.setPosition(pos_deg * DEG2RAD)
        except Exception as e:
            print(f"[WARN] setPosition failed for {name}: {e}")


    # ---- main loop
    def run(self):
        # Initial quick check (so you can start with a file already present)
        self._reload_if_changed()
        while self.step(self.timeStep) != -1:
            # Hot-reload when the file changes
            self._reload_if_changed()

            if not self._active or not self._timeline:
                # still capture idle posture sparsely? skip
                continue

            elapsed = self.getTime() - self._start_time
            # Fire all batches whose time has come
            while self._idx < len(self._timeline):
                t, batch = self._timeline[self._idx]
                if elapsed + (self.timeStep * 0.001) + EPS >= t:
                    for action in batch:
                        self._set_joint_deg(action["joint"],
                                            action["position_deg"],
                                            vel_deg_s=action["velocity_deg_s"])
                    self._idx += 1
                else:
                    break

            # Auto-stop a short while after the last timestamp
            if self._idx >= len(self._timeline):
                last_t = self._timeline[-1][0]
                if elapsed > (last_t + 2.0):   # 2s tail
                    self._active = False
                    continue

def main():
    robot_controller = Robot_Controller()
    robot_controller.run()

if __name__ == "__main__":
    main()
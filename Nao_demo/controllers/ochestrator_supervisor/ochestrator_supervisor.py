#!/Users/kevinsabbe/Documents/AI_Gestures/.venv/bin/python
import os, json, math, time, shutil
from datetime import datetime
from controller import Supervisor

SCRIPT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir))
RUN_INFO_DIR = os.path.join(PROJECT_ROOT, "run_info")
GESTURE_FILE = os.path.join(RUN_INFO_DIR, "gesture_current.json")
RUN_REPORT   = os.path.join(RUN_INFO_DIR, "gesture_run_report.json")
MOVIE_PATH   = os.path.join(RUN_INFO_DIR, "gesture_run.mp4")
SETTINGS_PATH = os.path.join(PROJECT_ROOT, "settings.json")

_SETTINGS = None
try:
    with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
        _SETTINGS = json.load(f)
except Exception:
    _SETTINGS = {}

ROBOT_NAME = str(_SETTINGS.get("robot_name", "nao")).upper()
WIDTH, HEIGHT = 1280, 720
QUALITY, CODEC = 100, 0
ACCELERATION = 1
BUFFER_SEC = 1


class Orchestrator(Supervisor):
    def __init__(self):
        super().__init__()
        self.ts = int(self.getBasicTimeStep())
        self.robot = self.getFromDef(ROBOT_NAME)
        self._last_mtime = None
        # store initial pose so we can reset after each run
        self._initial_translation = None
        self._initial_rotation = None
        # warmup steps so devices init
        for _ in range(5): 
            self.step(self.ts)
        # capture initial pose after devices initialized
        if self.robot:
            try:
                self._initial_translation = list(self.robot.getPosition())
                self._initial_rotation = list(self.robot.getOrientation())
            except Exception:
                self._initial_translation = None
                self._initial_rotation = None

    def _read_json(self, path):
        with open(path, "r", encoding="utf-8") as f: 
            return json.load(f)

    def _collect_sensors(self):
        sensors = {}
        if not self.robot: 
            return sensors
        try:
            for i in range(self.robot.getNumberOfDevices()):
                dev = self.robot.getDeviceByIndex(i)
                if hasattr(dev, "getPositionSensor"):
                    ps = dev.getPositionSensor()
                    if ps:
                        ps.enable(self.ts)
                        sensors[dev.getName()] = ps
        except Exception:
            pass
        return sensors

    def _estimate_tail(self, batch, sensors):
        tail = 0.0
        for a in batch:
            j = a["joint"]; tgt = float(a["position"]); vel = max(1e-3, float(a.get("velocity", 180.0)))
            cur = 0.0
            ps = sensors.get(j)
            if ps: 
                cur = ps.getValue() * 180.0 / math.pi
            tail = max(tail, abs(tgt - cur) / vel)
        return tail

    def _compute_total(self, gesture):
        actions = gesture.get("actions", [])
        if not actions: 
            return 2.0
        by_t = {}
        for a in actions:
            by_t.setdefault(float(a["t"]), []).append(a)
        times = sorted(by_t.keys())
        last_t = times[-1]
        self.step(self.ts)  # one tick to refresh sensors
        tail = 3    # temporary manual entry
        return last_t + tail + BUFFER_SEC

    def _orientation_to_roll_pitch(self, node):
        R = node.getOrientation()
        r31, r32, r33 = R[6], R[7], R[8]
        pitch = math.asin(max(-1.0, min(1.0, -r31)))
        roll  = math.atan2(r32, r33)
        return roll, pitch

    def _fell(self):
        if not self.robot: 
            return False, 0.0
        tr = self.robot.getPosition()  # [x,y,z]
        r, p = self._orientation_to_roll_pitch(self.robot)
        tilt = max(abs(r), abs(p))
        fell = (tilt > math.radians(65)) or (tr[1] < 0.25)
        return fell, tr[1]

    def _wait_for_change(self):
        try:
            mtime = os.path.getmtime(GESTURE_FILE)
        except Exception:
            return False
        if self._last_mtime is None or mtime > self._last_mtime:
            self._last_mtime = mtime
            return True
        return False

    def run(self):
        print("[INFO] Supervisor watching for gesture changes...")
        while self.step(self.ts) != -1:
            if not self._wait_for_change():
                continue

            # Read gesture & compute duration
            gesture = self._read_json(GESTURE_FILE)
            total = self._compute_total(gesture)
            print(f"[INFO] New gesture detected. Recording for ~{total:.2f}s")

            # Start recording
            try:
                if os.path.exists(MOVIE_PATH): 
                    os.remove(MOVIE_PATH)
            except Exception:
                pass
            self.movieStartRecording(MOVIE_PATH, WIDTH, HEIGHT, CODEC, QUALITY, ACCELERATION, caption=False)
            start = self.getTime()
            fell = False; min_h = 1e9

            # Run until total time elapses
            while self.step(self.ts) != -1:
                now = self.getTime()
                f, h = self._fell()
                fell = fell or f
                min_h = min(min_h, h)
                if now - start >= total:
                    break

            self.movieStopRecording()
            while not self.movieIsReady():
                self.step(self.ts)

            # Save a timestamped copy so iterations aren't lost
            if os.path.exists(MOVIE_PATH):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                archive = os.path.join(RUN_INFO_DIR, f"gesture_run_{stamp}.mp4")
                shutil.copy2(MOVIE_PATH, archive)
                print(f"[INFO] Archived video to {archive}")

            with open(RUN_REPORT, "w", encoding="utf-8") as f:
                json.dump({
                    "total_seconds": total,
                    "fell": fell,
                    "min_height_m": float(min_h),
                }, f, indent=2)
            print("[INFO] Wrote movie and report. Waiting for next gesture...")
            # restore initial pose so robot is back upright for next iteration
            try:
                if self.robot and self._initial_translation is not None and self._initial_rotation is not None:
                    # set translation and rotation on the NAO node
                    self.robot.getField('translation').setSFVec3f(self._initial_translation)
                    self.robot.getField('rotation').setSFRotation(self._initial_rotation)
                    # step a few times to let physics settle
                    for _ in range(5):
                        self.step(self.ts)
            except Exception as e:
                print(f"[WARN] Failed to restore initial pose: {e}")


def main():
    robot = Orchestrator()
    robot.run()

if __name__ == "__main__":
    main()
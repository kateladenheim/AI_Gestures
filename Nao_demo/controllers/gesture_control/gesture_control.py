#!/Users/kevinsabbe/Documents/AI_Gestures/.venv/bin/python
import os, json, math
import time
import numpy as np
from controller import Robot

DEG2RAD = math.pi / 180.0
SCRIPT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir))
GESTURE_FILE = os.path.join(PROJECT_ROOT, "gesture_current.json")
META_PATH = os.path.join(PROJECT_ROOT, "nao_joint_meta.json")
EPS = 1e-3

class Nao(Robot):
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
        # Skeleton capture state
        self._skel_frames = []
        self._skel_started_at = None
        self._sim_out_dir = os.path.join(PROJECT_ROOT, "similarity", "outputs")
        try:
            os.makedirs(self._sim_out_dir, exist_ok=True)
        except Exception:
            pass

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
    def _read_joint_meta(self):
        meta_path = os.path.join(SCRIPT_DIR, "nao_joint_meta.json")
        if not os.path.exists(meta_path):
            return {}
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

    # ---- simple FK for BODY13
    @staticmethod
    def _rx(a):
        ca, sa = math.cos(a), math.sin(a)
        return np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]], dtype=float)
    @staticmethod
    def _ry(a):
        ca, sa = math.cos(a), math.sin(a)
        return np.array([[ca,0,sa],[0,1,0],[-sa,0,ca]], dtype=float)
    @staticmethod
    def _rz(a):
        ca, sa = math.cos(a), math.sin(a)
        return np.array([[ca,-sa,0],[sa,ca,0],[0,0,1]], dtype=float)

    def _read_joint_rad(self, name, default=0.0):
        m = self._name_to_motor.get(name)
        try:
            if not m: return default
            ps = m.getPositionSensor()
            if not ps: return default
            v = ps.getValue()
            if v is None: return default
            return float(v)
        except Exception:
            return default

    def _capture_skeleton_frame(self):
        # Nominal anthropometric constants for NAO (meters)
        SHOULDER_WIDTH = 0.18
        SHOULDER_H = 0.22
        UPPER_ARM = 0.105
        FOREARM = 0.056
        HIP_WIDTH = 0.10
        HIP_H = 0.10
        THIGH = 0.10
        SHANK = 0.103
        HEAD_H = SHOULDER_H + 0.10
        # Base frame: X left(+), Y up(+), Z forward(+)

        # Read joints (radians)
        r_sp = self._read_joint_rad('RShoulderPitch')
        r_sr = self._read_joint_rad('RShoulderRoll')
        r_er = self._read_joint_rad('RElbowRoll')
        r_wy = self._read_joint_rad('RWristYaw')
        l_sp = self._read_joint_rad('LShoulderPitch')
        l_sr = self._read_joint_rad('LShoulderRoll')
        l_er = self._read_joint_rad('LElbowRoll')
        l_wy = self._read_joint_rad('LWristYaw')

        r_hp = self._read_joint_rad('RHipPitch')
        r_kp = self._read_joint_rad('RKneePitch')
        r_ar = self._read_joint_rad('RAnkleRoll')
        r_ap = self._read_joint_rad('RAnklePitch')
        l_hp = self._read_joint_rad('LHipPitch')
        l_kp = self._read_joint_rad('LKneePitch')
        l_ar = self._read_joint_rad('LAnkleRoll')
        l_ap = self._read_joint_rad('LAnklePitch')

        # Head
        head = np.array([0.0, HEAD_H, 0.0], dtype=float)

        # Right arm
        r_sh_pos = np.array([+SHOULDER_WIDTH/2.0, SHOULDER_H, 0.0], dtype=float)
        R_sh = self._ry(r_sp) @ self._rx(r_sr)
        r_elbow = r_sh_pos + R_sh @ np.array([0.0, -UPPER_ARM, 0.0])
        R_fa = R_sh @ self._rz(r_er)
        r_wrist = r_elbow + R_fa @ np.array([0.0, -FOREARM, 0.0])

        # Left arm
        l_sh_pos = np.array([-SHOULDER_WIDTH/2.0, SHOULDER_H, 0.0], dtype=float)
        L_sh = self._ry(l_sp) @ self._rx(l_sr)
        l_elbow = l_sh_pos + L_sh @ np.array([0.0, -UPPER_ARM, 0.0])
        L_fa = L_sh @ self._rz(l_er)
        l_wrist = l_elbow + L_fa @ np.array([0.0, -FOREARM, 0.0])

        # Right leg (sagittal approximation)
        r_hip = np.array([+HIP_WIDTH/2.0, HIP_H, 0.0], dtype=float)
        R_th = self._ry(r_hp)
        r_knee = r_hip + R_th @ np.array([0.0, -THIGH, 0.0])
        R_shk = self._ry(r_hp + r_kp)
        r_ankle = r_knee + R_shk @ np.array([0.0, -SHANK, 0.0])

        # Left leg
        l_hip = np.array([-HIP_WIDTH/2.0, HIP_H, 0.0], dtype=float)
        L_th = self._ry(l_hp)
        l_knee = l_hip + L_th @ np.array([0.0, -THIGH, 0.0])
        L_shk = self._ry(l_hp + l_kp)
        l_ankle = l_knee + L_shk @ np.array([0.0, -SHANK, 0.0])

        body13 = [
            head,
            r_sh_pos, r_elbow, r_wrist,
            l_sh_pos, l_elbow, l_wrist,
            r_hip, r_knee, r_ankle,
            l_hip, l_knee, l_ankle,
        ]
        self._skel_frames.append(np.stack(body13).astype(np.float32))

    def _maybe_flush_skeleton(self):
        if not self._skel_frames:
            return
        ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        arr = np.stack(self._skel_frames).astype(np.float32)
        out = os.path.join(self._sim_out_dir, f"robot_skeleton_{ts}.npz")
        try:
            np.savez_compressed(
                out,
                positions=arr,
                joints=np.array([
                    'head',
                    'r_shoulder','r_elbow','r_wrist',
                    'l_shoulder','l_elbow','l_wrist',
                    'r_hip','r_knee','r_ankle',
                    'l_hip','l_knee','l_ankle',
                ]),
                world_coords=False,
                sim_hz=(1000.0 / float(self.timeStep) if self.timeStep > 0 else 0.0),
            )
            print(f"[INFO] Saved robot skeleton ({arr.shape[0]} frames) -> {out}")
        except Exception as e:
            print(f"[WARN] Failed to save robot skeleton: {e}")
        self._skel_frames = []
        self._skel_started_at = None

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
                    self._maybe_flush_skeleton()
                    continue

            # Capture one skeleton frame per step while active
            self._capture_skeleton_frame()

def main():
    nao = Nao()
    nao.run()

if __name__ == "__main__":
    main()
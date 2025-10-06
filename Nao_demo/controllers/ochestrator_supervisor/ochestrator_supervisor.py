#!/Users/kevinsabbe/Documents/AI_Gestures/.venv/bin/python
import os, json, math, time
import numpy as np
from controller import Supervisor

SCRIPT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir))
GESTURE_FILE = os.path.join(PROJECT_ROOT, "gesture_current.json")
RUN_REPORT   = os.path.join(PROJECT_ROOT, "gesture_run_report.json")
MOVIE_PATH   = os.path.join(PROJECT_ROOT, "gesture_run.mp4")

NAO_DEF = "NAO"   # set to your NAO's DEF name
WIDTH, HEIGHT = 1280, 720
QUALITY, CODEC = 100, 0
ACCELERATION = 1
BUFFER_SEC = 1

# Directory for saving ground-truth skeletons alongside similarity outputs
SIM_OUT_DIR = os.path.join(PROJECT_ROOT, "similarity", "outputs")
SIM_LOG_DIR = os.path.join(PROJECT_ROOT, "similarity", "logs")
try:
    os.makedirs(SIM_OUT_DIR, exist_ok=True)
except Exception:
    pass
try:
    os.makedirs(SIM_LOG_DIR, exist_ok=True)
except Exception:
    pass

# Canonical 13-joint set and name candidates to find NAO body parts
BODY13_KEYS = [
    "head",
    "r_shoulder", "r_elbow", "r_wrist",
    "l_shoulder", "l_elbow", "l_wrist",
    "r_hip", "r_knee", "r_ankle",
    "l_hip", "l_knee", "l_ankle",
]
BODY13_NAME_CANDIDATES = {
    "head": ["Head"],
    "r_shoulder": ["RShoulder", "RightShoulder"],
    "r_elbow": ["RElbow", "RightElbow"],
    "r_wrist": ["RWrist", "RHand", "RightWrist", "RightHand"],
    "l_shoulder": ["LShoulder", "LeftShoulder"],
    "l_elbow": ["LElbow", "LeftElbow"],
    "l_wrist": ["LWrist", "LHand", "LeftWrist", "LeftHand"],
    "r_hip": ["RHip", "RightHip"],
    "r_knee": ["RKnee", "RightKnee"],
    "r_ankle": ["RAnkle", "RightAnkle", "RFoot", "RightFoot"],
    "l_hip": ["LHip", "LeftHip"],
    "l_knee": ["LKnee", "LeftKnee"],
    "l_ankle": ["LAnkle", "LeftAnkle", "LFoot", "LeftFoot"],
}

def _get_node_name(node):
    try:
        f = node.getField('name')
        if f:
            return f.getSFString()
    except Exception:
        pass
    return ""

def _get_node_def(node):
    try:
        d = node.getDef()
        if d:
            return d
    except Exception:
        pass
    return ""

def _iter_descendants(node):
    stack = [node]
    while stack:
        cur = stack.pop()
        yield cur
        # Explore common structural fields: children (Solids), endPoint (Joints), device (Joints)
        try:
            fld = cur.getField('children')
            if fld:
                for i in range(fld.getCount()):
                    try:
                        child = fld.getMFNode(i)
                        if child:
                            stack.append(child)
                    except Exception:
                        continue
        except Exception:
            pass
        try:
            ep = cur.getField('endPoint')
            if ep:
                n = ep.getSFNode()
                if n:
                    stack.append(n)
        except Exception:
            pass
        try:
            dev = cur.getField('device')
            if dev:
                for i in range(dev.getCount()):
                    try:
                        child = dev.getMFNode(i)
                        if child:
                            stack.append(child)
                    except Exception:
                        continue
        except Exception:
            pass

def _collect_hinges_by_motor_name(root_node):
    """Traverse descendants, collect HingeJoint nodes keyed by contained RotationalMotor 'name'."""
    found = {}
    for n in _iter_descendants(root_node):
        try:
            tname = n.getTypeName()
            if tname not in ('HingeJoint', 'HingeJointWithBacklash', 'Joint'):
                continue
        except Exception:
            continue
        try:
            dev_field = n.getField('device')
            if not dev_field:
                continue
            count = dev_field.getCount()
            for i in range(count):
                try:
                    dev = dev_field.getMFNode(i)
                    if not dev:
                        continue
                    if dev.getTypeName() != 'RotationalMotor':
                        continue
                    nm_f = dev.getField('name')
                    if not nm_f:
                        continue
                    mname = nm_f.getSFString()
                    if mname:
                        found[mname] = n
                except Exception:
                    continue
        except Exception:
            continue
    return found

def _collect_hinges_by_motor_ancestry(root_node):
    """Find RotationalMotor nodes anywhere, then walk up parents to locate its HingeJoint ancestor.
    Returns dict: motor_name -> hinge_joint_node
    """
    mapping = {}
    for n in _iter_descendants(root_node):
        try:
            if n.getTypeName() != 'RotationalMotor':
                continue
        except Exception:
            continue
        # motor name
        mname = ""
        try:
            f = n.getField('name')
            if f:
                mname = f.getSFString()
        except Exception:
            pass
        if not mname:
            continue
        # ascend to hinge joint
        anc = n
        for _ in range(16):
            try:
                anc = anc.getParentNode()
            except Exception:
                anc = None
            if anc is None:
                break
            try:
                t = anc.getTypeName()
            except Exception:
                t = ""
            if t in ('HingeJoint', 'HingeJointWithBacklash'):
                mapping[mname] = anc
                break
    return mapping

def _first_solid_descendant(node):
    if node is None:
        return None
    # breadth-first search for first Solid
    q = [node]
    while q:
        cur = q.pop(0)
        try:
            if cur.getTypeName() == 'Solid':
                return cur
        except Exception:
            pass
        # enqueue children and endPoint
        try:
            fld = cur.getField('children')
            if fld:
                for i in range(fld.getCount()):
                    try:
                        ch = fld.getMFNode(i)
                        if ch: q.append(ch)
                    except Exception:
                        continue
        except Exception:
            pass
        try:
            ep = cur.getField('endPoint')
            if ep:
                n = ep.getSFNode()
                if n: q.append(n)
        except Exception:
            pass
    return None

def _discover_body13_nodes_via_joints(root_node):
    """Map BODY13 keys to endPoint Solids by looking up specific NAO joint motor names."""
    if not root_node:
        return {k: None for k in BODY13_KEYS}
    hinges = _collect_hinges_by_motor_name(root_node)
    if not hinges:
        hinges = _collect_hinges_by_motor_ancestry(root_node)
    # Mapping from body key -> NAO motor name to use for that anatomical point
    key_to_motor = {
        'head': 'HeadPitch',
        'r_shoulder': 'RShoulderPitch',  # shoulder link is after this joint in NAO tree
        'r_elbow': 'RElbowRoll',
        'r_wrist': 'RWristYaw',  # end effector side
        'l_shoulder': 'LShoulderPitch',
        'l_elbow': 'LElbowRoll',
        'l_wrist': 'LWristYaw',
        'r_hip': 'RHipYawPitch',  # closer to hip root
        'r_knee': 'RKneePitch',
        'r_ankle': 'RAnkleRoll',
        'l_hip': 'LHipYawPitch',
        'l_knee': 'LKneePitch',
        'l_ankle': 'LAnkleRoll',
    }
    out = {k: None for k in BODY13_KEYS}
    for key, mname in key_to_motor.items():
        try:
            hj = hinges.get(mname)
            if not hj:
                continue
            # Prefer the first Solid under endPoint; fallback to the endPoint itself
            ep_field = None
            try:
                ep_field = hj.getField('endPoint')
            except Exception:
                ep_field = None
            ep = None
            try:
                if ep_field:
                    ep = ep_field.getSFNode()
            except Exception:
                ep = None
            solid = _first_solid_descendant(ep) if ep is not None else None
            out[key] = solid if solid is not None else ep
        except Exception:
            continue
    return out

def _discover_body13_nodes(root_node):
    found = {k: None for k in BODY13_KEYS}
    if not root_node:
        return found
    lc_cands = {k: [s.lower() for s in BODY13_NAME_CANDIDATES[k]] for k in BODY13_KEYS}
    try:
        for n in _iter_descendants(root_node):
            try:
                if n.getTypeName() != 'Solid':
                    continue
            except Exception:
                continue
            nm = _get_node_name(n).lower()
            df = _get_node_def(n).lower()
            label = nm or df
            if not label:
                continue
            for key in BODY13_KEYS:
                if found[key] is not None:
                    continue
                for sub in lc_cands[key]:
                    if sub in label:
                        found[key] = n
                        break
        return found
    except Exception:
        return found


class Orchestrator(Supervisor):
    def __init__(self):
        super().__init__()
        self.ts = int(self.getBasicTimeStep())
        self.nao = self.getFromDef(NAO_DEF)
        self._last_mtime = None
        # store initial pose so we can reset after each run
        self._initial_translation = None
        self._initial_rotation = None
        # pose tracking state
        self._body_nodes = None
        self._pose_enabled = False
        self._skel_frames = []
        # warmup steps so devices init
        for _ in range(5): self.step(self.ts)
        # capture initial pose after devices initialized
        if self.nao:
            try:
                self._initial_translation = list(self.nao.getPosition())
                self._initial_rotation = list(self.nao.getOrientation())
            except Exception:
                self._initial_translation = None
                self._initial_rotation = None

    def _setup_body_nodes(self):
        # Try joint-based discovery first, fallback to name-based
        nodes = _discover_body13_nodes_via_joints(self.nao)
        # Fill any missing entries from name scan
        if any(v is None for v in nodes.values()):
            by_name = _discover_body13_nodes(self.nao)
            for k in BODY13_KEYS:
                if nodes.get(k) is None and by_name.get(k) is not None:
                    nodes[k] = by_name[k]
        # Log missing keys for quick visibility
        missing = [k for k in BODY13_KEYS if nodes.get(k) is None]
        if missing:
            print(f"[WARN] BODY13 nodes not found for: {', '.join(missing)}")
        return nodes

    def _collect_all_motors(self):
        names = []
        try:
            mapping = _collect_hinges_by_motor_name(self.nao)
            if not mapping:
                mapping = _collect_hinges_by_motor_ancestry(self.nao)
            names = sorted(list(mapping.keys()))
        except Exception:
            names = []
        return names

    def _collect_all_solids(self, limit=300):
        solids = []
        try:
            for n in _iter_descendants(self.nao):
                try:
                    if n.getTypeName() != 'Solid':
                        continue
                except Exception:
                    continue
                try:
                    nm = _get_node_name(n)
                    df = _get_node_def(n)
                    tp = n.getTypeName()
                except Exception:
                    nm, df, tp = "", "", ""
                solids.append({
                    "name": nm,
                    "def": df,
                    "type": tp,
                })
                if len(solids) >= limit:
                    break
        except Exception:
            pass
        return solids

    def _probe_node_pose(self, node):
        info = {"position": None, "pose_translation": None}
        if node is None:
            return info
        try:
            p = node.getPosition()
            if p and len(p) == 3:
                info["position"] = [float(p[0]), float(p[1]), float(p[2])]
        except Exception:
            pass
        try:
            M = node.getPose()
            if M and len(M) >= 12:
                info["pose_translation"] = [float(M[3]), float(M[7]), float(M[11])]
        except Exception:
            pass
        return info

    def _write_discovery_report(self, nodes):
        try:
            ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            out = os.path.join(SIM_LOG_DIR, f"body13_discovery_{ts}.json")
            data = {
                "timestamp": ts,
                "nao_def": NAO_DEF,
                "keys": {},
                "missing_keys": [k for k in BODY13_KEYS if nodes.get(k) is None],
                "motors": self._collect_all_motors(),
                "solids_sample": self._collect_all_solids(limit=300),
            }
            for k in BODY13_KEYS:
                n = nodes.get(k)
                if n is None:
                    data["keys"][k] = {"found": False}
                    continue
                try:
                    nm = _get_node_name(n)
                    df = _get_node_def(n)
                    tp = n.getTypeName()
                except Exception:
                    nm, df, tp = "", "", ""
                probe = self._probe_node_pose(n)
                data["keys"][k] = {
                    "found": True,
                    "name": nm,
                    "def": df,
                    "type": tp,
                    **probe,
                }
            with open(out, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
            print(f"[INFO] Wrote BODY13 discovery report: {out}")
        except Exception as e:
            print(f"[WARN] Failed to write BODY13 discovery report: {e}")

    def _enable_pose_tracking(self):
        if not self.nao:
            return
        if self._body_nodes is None:
            self._body_nodes = self._setup_body_nodes()
        enabled_count = 0
        for k in BODY13_KEYS:
            n = self._body_nodes.get(k)
            if n is None:
                continue
            try:
                # Stream absolute poses at controller timestep
                n.enablePoseTracking(self.ts)
                enabled_count += 1
            except Exception:
                # best-effort; will fallback to on-demand getPose
                continue
        self._pose_enabled = enabled_count > 0
        print(f"[INFO] Pose tracking requested for {enabled_count}/{len(BODY13_KEYS)} BODY13 nodes.", flush=True)
        # Always attempt to write the discovery report
        try:
            self._write_discovery_report(self._body_nodes)
        except Exception:
            print("[WARN] Failed to write BODY13 discovery report (unexpected error).", flush=True)

    def _disable_pose_tracking(self):
        try:
            if not self._body_nodes:
                return
            for k in BODY13_KEYS:
                n = self._body_nodes.get(k)
                if n is None:
                    continue
                try:
                    n.disablePoseTracking()
                except Exception:
                    pass
        finally:
            self._pose_enabled = False

    def _capture_body13_frame(self):
        if not self._body_nodes:
            self._body_nodes = self._setup_body_nodes()
        pts = []
        for k in BODY13_KEYS:
            n = self._body_nodes.get(k)
            if n is None:
                pts.append([0.0, 0.0, 0.0])
                continue
            try:
                M = n.getPose()  # 16 values: row-major 4x4
                if not M or len(M) < 12:
                    # fallback to separate API
                    T = n.getPosition()
                    pts.append([float(T[0]), float(T[1]), float(T[2])])
                else:
                    # indices 3,7,11 hold translation components
                    pts.append([float(M[3]), float(M[7]), float(M[11])])
            except Exception:
                try:
                    T = n.getPosition()
                    pts.append([float(T[0]), float(T[1]), float(T[2])])
                except Exception:
                    pts.append([0.0, 0.0, 0.0])
        self._skel_frames.append(pts)

    def _save_captured_skeleton(self):
        if not self._skel_frames:
            return ""
        try:
            arr = np.asarray(self._skel_frames, dtype=np.float32)
            # sanitize non-finite values
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            out_path = os.path.join(SIM_OUT_DIR, f"robot_skeleton_{ts}.npz")
            np.savez_compressed(
                out_path,
                positions=arr,
                joints=np.array(BODY13_KEYS),
                world_coords=True,
                source="supervisor_pose_tracking",
                sim_hz=(1000.0 / float(self.ts) if self.ts > 0 else 0.0),
            )
            print(f"[INFO] Saved robot FK skeleton from supervisor ({arr.shape[0]} frames) -> {out_path}")
            return out_path
        except Exception as e:
            print(f"[WARN] Failed to save supervisor skeleton: {e}")
            return ""
        finally:
            self._skel_frames = []

    def _read_json(self, path):
        with open(path, "r", encoding="utf-8") as f: return json.load(f)

    def _collect_sensors(self):
        sensors = {}
        if not self.nao: return sensors
        try:
            for i in range(self.nao.getNumberOfDevices()):
                dev = self.nao.getDeviceByIndex(i)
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
            if ps: cur = ps.getValue() * 180.0 / math.pi
            tail = max(tail, abs(tgt - cur) / vel)
        return tail

    def _compute_total(self, gesture):
        actions = gesture.get("actions", [])
        if not actions: return 2.0
        by_t = {}
        for a in actions:
            by_t.setdefault(float(a["t"]), []).append(a)
        times = sorted(by_t.keys())
        last_t = times[-1]
        sensors = self._collect_sensors()
        self.step(self.ts)  # one tick to refresh sensors
        tail = 3    #temporary manual entry
        return last_t + tail + BUFFER_SEC

    def _orientation_to_roll_pitch(self, node):
        R = node.getOrientation()
        r31, r32, r33 = R[6], R[7], R[8]
        pitch = math.asin(max(-1.0, min(1.0, -r31)))
        roll  = math.atan2(r32, r33)
        return roll, pitch

    def _fell(self):
        if not self.nao: return False, 0.0
        tr = self.nao.getPosition()  # [x,y,z]
        r, p = self._orientation_to_roll_pitch(self.nao)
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
                if os.path.exists(MOVIE_PATH): os.remove(MOVIE_PATH)
            except: pass
            self.movieStartRecording(MOVIE_PATH, WIDTH, HEIGHT, CODEC, QUALITY, ACCELERATION, caption=False)
            start = self.getTime()
            fell = False; min_h = 1e9
            # Initialize pose tracking and capture buffer
            self._skel_frames = []
            self._enable_pose_tracking()

            # Run until total time elapses
            while self.step(self.ts) != -1:
                now = self.getTime()
                f, h = self._fell()
                fell = fell or f
                min_h = min(min_h, h)
                # capture BODY13 world positions each step
                self._capture_body13_frame()
                if now - start >= total:
                    break

            self.movieStopRecording()
            while not self.movieIsReady():
                self.step(self.ts)
            # Save captured skeleton from supervisor pose tracking
            self._disable_pose_tracking()
            skel_path = self._save_captured_skeleton()
            if not skel_path:
                # Fallback to latest file in outputs (if any)
                try:
                    import glob
                    npz_list = sorted(glob.glob(os.path.join(SIM_OUT_DIR, "robot_skeleton_*.npz")))
                    if npz_list:
                        skel_path = npz_list[-1]
                        print(f"[INFO] Fallback to latest robot skeleton: {skel_path}")
                except Exception:
                    pass

            with open(RUN_REPORT, "w", encoding="utf-8") as f:
                json.dump({
                    "total_seconds": total,
                    "fell": fell,
                    "min_height_m": float(min_h),
                    "skeleton_npz": skel_path,
                    "skeleton_joints": BODY13_KEYS,
                }, f, indent=2)
            print(f"[INFO] Updated run report with skeleton path: {skel_path}")
            print(f"[INFO] Wrote movie and report. Waiting for next gesture...")
            # restore initial pose so robot is back upright for next iteration
            try:
                if self.nao and self._initial_translation is not None and self._initial_rotation is not None:
                    # set translation and rotation on the NAO node
                    self.nao.getField('translation').setSFVec3f(self._initial_translation)
                    self.nao.getField('rotation').setSFRotation(self._initial_rotation)
                    # step a few times to let physics settle
                    for _ in range(5):
                        self.step(self.ts)
            except Exception as e:
                print(f"[WARN] Failed to restore initial pose: {e}")
            
def main():
    nao = Orchestrator()
    nao.run()

if __name__ == "__main__":
    main()
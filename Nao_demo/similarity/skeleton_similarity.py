import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import traceback
import pathlib
from datetime import datetime

# Directory for logs
BASE_DIR = pathlib.Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    import mediapipe as mp
    _HAS_MEDIAPIPE = True
except Exception:
    _HAS_MEDIAPIPE = False

try:
    from fastdtw import fastdtw
    _HAS_FASTDTW = True
except Exception:
    _HAS_FASTDTW = False

try:
    from scipy.spatial.distance import cosine as scipy_cosine
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


@dataclass
class SkeletonSimilarityResult:
    score: float
    dtw_distance: float
    num_frames_ref: int
    num_frames_robot: int
    method: str = "skeleton_cosine"
    note: str = ""


def _read_video_frames(
    video_path: str,
    target_fps: int = 5,
    max_frames: int = 300,
    resize_to: Optional[Tuple[int, int]] = (256, 256)
) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0:
        src_fps = 30.0

    frame_interval = max(int(round(src_fps / target_fps)), 1)
    frames: List[np.ndarray] = []
    idx = 0
    read_count = 0

    while read_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_interval == 0:
            if resize_to is not None:
                frame = cv2.resize(frame, resize_to, interpolation=cv2.INTER_AREA)
            frames.append(frame)
            read_count += 1
        idx += 1

    cap.release()
    return frames


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance 1 - cos_sim(a,b). Falls back to manual if SciPy unavailable."""
    if a.ndim != 1:
        a = a.reshape(-1)
    if b.ndim != 1:
        b = b.reshape(-1)
    if 'scipy_cosine' in globals() and _HAS_SCIPY:
        try:
            return float(scipy_cosine(a, b))
        except Exception:
            pass
    an = float(np.linalg.norm(a))
    bn = float(np.linalg.norm(b))
    if an == 0.0 or bn == 0.0:
        return 1.0
    sim = float(np.dot(a, b) / ((an * bn) + 1e-8))
    if sim > 1.0:
        sim = 1.0
    elif sim < -1.0:
        sim = -1.0
    return 1.0 - sim


def _write_debug_log(prefix: str, info: str, ref_vec: Optional[List[np.ndarray]] = None, rob_vec: Optional[List[np.ndarray]] = None) -> str:
    """Write a debug log and optional small numpy dumps; returns the log file path."""
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S%fZ")
    fname = f"{prefix}_{ts}.log"
    path = LOG_DIR / fname
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"TimestampUTC: {ts}\n")
            f.write(info)
            f.write("\n")
        # Save small numpy samples (first 16 frames) to .npz for inspection
        if ref_vec is not None or rob_vec is not None:
            npz_name = path.with_suffix('.npz')
            sample_ref = None
            sample_rob = None
            if ref_vec is not None and len(ref_vec) > 0:
                sample_ref = np.stack([v for v in ref_vec[:min(16, len(ref_vec))]])
            if rob_vec is not None and len(rob_vec) > 0:
                sample_rob = np.stack([v for v in rob_vec[:min(16, len(rob_vec))]])
            # Save arrays if present
            if sample_ref is not None or sample_rob is not None:
                savez_kwargs = {}
                if sample_ref is not None:
                    savez_kwargs['ref_sample'] = sample_ref
                if sample_rob is not None:
                    savez_kwargs['rob_sample'] = sample_rob
                np.savez_compressed(npz_name, **savez_kwargs)
    except Exception:
        # Best-effort logging; avoid raising
        try:
            with open(path.with_suffix('.fail.log'), 'w', encoding='utf-8') as f:
                f.write('Failed to write debug log')
        except Exception:
            pass
    return str(path)


def _extract_pose_keypoints(frames: List[np.ndarray]) -> List[Optional[np.ndarray]]:
    if not _HAS_MEDIAPIPE:
        return [None for _ in frames]

    mp_pose = mp.solutions.pose
    results: List[Optional[np.ndarray]] = []
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        enable_segmentation=False,
        smooth_landmarks=True,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    ) as pose:
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            out = pose.process(rgb)
            if not out.pose_landmarks:
                results.append(None)
                continue
            # 33 landmarks, each with x,y,z,visibility
            lm = out.pose_landmarks.landmark
            arr = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
            results.append(arr)
    return results


def _extract_pose_keypoints_with_params(
    frames: List[np.ndarray],
    static_image_mode: bool = False,
    model_complexity: int = 2,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> List[Optional[np.ndarray]]:
    if not _HAS_MEDIAPIPE:
        return [None for _ in frames]
    mp_pose = mp.solutions.pose
    results: List[Optional[np.ndarray]] = []
    with mp_pose.Pose(
        static_image_mode=static_image_mode,
        model_complexity=model_complexity,
        enable_segmentation=False,
        smooth_landmarks=True,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as pose:
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            out = pose.process(rgb)
            if not out.pose_landmarks:
                results.append(None)
                continue
            lm = out.pose_landmarks.landmark
            arr = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
            results.append(arr)
    return results


def _normalize_skeleton(seq: List[Optional[np.ndarray]]) -> List[np.ndarray]:
    """Center at mid-hips and scale by shoulder-hip distance to be size-invariant."""
    normalized: List[np.ndarray] = []
    for kp in seq:
        if kp is None:
            normalized.append(np.zeros((33, 2), dtype=np.float32))
            continue
        # Select key indices for centering and scale
        # MediaPipe indices: 23=left_hip, 24=right_hip, 11=left_shoulder, 12=right_shoulder
        left_hip = kp[23, :2]
        right_hip = kp[24, :2]
        mid_hips = (left_hip + right_hip) / 2.0
        left_sh = kp[11, :2]
        right_sh = kp[12, :2]
        sh_mid = (left_sh + right_sh) / 2.0
        torso = np.linalg.norm(sh_mid - mid_hips) + 1e-6
        xy = kp[:, :2] - mid_hips  # center
        xy = xy / torso  # scale
        normalized.append(xy.astype(np.float32))
    return normalized


def _normalize_skeleton_3d(seq: List[Optional[np.ndarray]]) -> List[np.ndarray]:
    """Center at mid-hips and scale by shoulder-hip distance (2D-based) but keep xyz."""
    normalized: List[np.ndarray] = []
    for kp in seq:
        if kp is None:
            normalized.append(np.zeros((33, 3), dtype=np.float32))
            continue
        left_hip = kp[23, :3]
        right_hip = kp[24, :3]
        mid_hips = (left_hip + right_hip) / 2.0
        left_sh = kp[11, :3]
        right_sh = kp[12, :3]
        sh_mid = (left_sh + right_sh) / 2.0
        # Use 2D distance for scale robustness wrt unreliable z
        torso = np.linalg.norm((sh_mid - mid_hips)[:2]) + 1e-6
        xyz = kp[:, :3] - mid_hips  # center
        xyz = xyz / torso  # scale
        normalized.append(xyz.astype(np.float32))
    return normalized
def _normalize_skeleton_3d_with_indices(
    seq: List[Optional[np.ndarray]],
    left_hip_idx: int,
    right_hip_idx: int,
    left_shoulder_idx: int,
    right_shoulder_idx: int,
) -> List[np.ndarray]:
    """Generic 3D normalization for arbitrary joint layouts.
    Centers at mid-hips and scales by 2D torso length between shoulder mid and hip mid.
    """
    normalized: List[np.ndarray] = []
    for kp in seq:
        if kp is None or kp.size == 0:
            normalized.append(np.zeros((0, 3), dtype=np.float32))
            continue
        arr = kp.astype(np.float32)
        # Guard indices
        n = arr.shape[0]
        if not (0 <= left_hip_idx < n and 0 <= right_hip_idx < n and 0 <= left_shoulder_idx < n and 0 <= right_shoulder_idx < n):
            normalized.append(arr)
            continue
        left_hip = arr[left_hip_idx, :3]
        right_hip = arr[right_hip_idx, :3]
        mid_hips = (left_hip + right_hip) / 2.0
        left_sh = arr[left_shoulder_idx, :3]
        right_sh = arr[right_shoulder_idx, :3]
        sh_mid = (left_sh + right_sh) / 2.0
        torso = np.linalg.norm((sh_mid - mid_hips)[:2]) + 1e-6
        xyz = arr[:, :3] - mid_hips
        xyz = xyz / torso
        normalized.append(xyz.astype(np.float32))
    return normalized

BODY13_ORDER = [
    "head",
    "r_shoulder", "r_elbow", "r_wrist",
    "l_shoulder", "l_elbow", "l_wrist",
    "r_hip", "r_knee", "r_ankle",
    "l_hip", "l_knee", "l_ankle",
]

MEDIAPIPE_TO_BODY13 = {
    # MediaPipe indices
    "head": 0,             # nose as head proxy
    "r_shoulder": 12,
    "r_elbow": 14,
    "r_wrist": 16,
    "l_shoulder": 11,
    "l_elbow": 13,
    "l_wrist": 15,
    "r_hip": 24,
    "r_knee": 26,
    "r_ankle": 28,
    "l_hip": 23,
    "l_knee": 25,
    "l_ankle": 27,
}

def _slice_kp_to_body13(seq_xyz: List[Optional[np.ndarray]]) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for kp in seq_xyz:
        if kp is None or kp.size == 0:
            out.append(np.zeros((len(BODY13_ORDER), 3), dtype=np.float32))
            continue
        arr = kp.astype(np.float32)
        # Some frames may have shape (33,3). Index safely
        J = []
        for name in BODY13_ORDER:
            idx = MEDIAPIPE_TO_BODY13[name]
            if 0 <= idx < arr.shape[0]:
                J.append(arr[idx, :3])
            else:
                J.append(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        out.append(np.stack(J).astype(np.float32))
    return out



def _pa_mpjpe_distance(a_xyz: np.ndarray, b_xyz: np.ndarray) -> float:
    """Procrustes-Aligned MPJPE between two (N x 3) skeletons.
    Returns mean per-joint Euclidean distance after optimal similarity transform.
    """
    A = a_xyz.astype(np.float64)
    B = b_xyz.astype(np.float64)
    # Penalize invalid/empty frames to avoid artificial zero distances
    if not np.isfinite(A).any() or not np.isfinite(B).any():
        return 2.0
    if np.allclose(A, 0.0) or np.allclose(B, 0.0):
        return 2.0
    if A.shape != B.shape:
        n = min(A.shape[0], B.shape[0])
        A = A[:n]
        B = B[:n]
    # Center
    mu_A = A.mean(axis=0)
    mu_B = B.mean(axis=0)
    A0 = A - mu_A
    B0 = B - mu_B
    # Scale A to unit variance (optional), but we allow scale via s below
    var_A = np.sum(A0 ** 2)
    if var_A <= 1e-12:
        return 1.0
    # Compute rotation via SVD of covariance
    H = A0.T @ B0
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    # Correct reflection if needed
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    # Compute scale
    s = np.trace(np.diag(S)) / (var_A + 1e-12)
    # Transform A
    A_aligned = s * (A0 @ R)
    # MPJPE
    diff = A_aligned - B0
    mpjpe = float(np.mean(np.linalg.norm(diff, axis=1)))
    return mpjpe


def _flatten_frames(frames_xy: List[np.ndarray]) -> List[np.ndarray]:
    flat: List[np.ndarray] = []
    for f in frames_xy:
        flat.append(f.reshape(-1))  # 33*2 = 66
    return flat


def skeleton_similarity(
    reference_video_path: str,
    robot_video_path: str,
    target_fps: int = 5,
    max_frames: int = 300,
    metric: str = "cosine",
    robot_keypoints_path: Optional[str] = None,
) -> SkeletonSimilarityResult:
    if not _HAS_MEDIAPIPE:
        return SkeletonSimilarityResult(
            score=0.0,
            dtw_distance=0.0,
            num_frames_ref=0,
            num_frames_robot=0,
            note="mediapipe not installed"
        )

    ref_frames = _read_video_frames(reference_video_path, target_fps, max_frames)
    rob_frames = _read_video_frames(robot_video_path, target_fps, max_frames)
    if len(ref_frames) == 0:
        return SkeletonSimilarityResult(score=0.0, dtw_distance=0.0, num_frames_ref=len(ref_frames), num_frames_robot=0)

    ref_kp = _extract_pose_keypoints(ref_frames)
    # Fallback: if too few valid frames, retry with more permissive params
    try:
        valid_ref = sum(1 for k in ref_kp if k is not None)
        if valid_ref < max(3, int(0.2 * len(ref_kp))):
            ref_kp = _extract_pose_keypoints_with_params(
                ref_frames,
                static_image_mode=True,
                model_complexity=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
    except Exception:
        pass

    # Build sequences depending on robot source
    robot_npz_frames = 0
    if robot_keypoints_path:
        try:
            data = np.load(robot_keypoints_path, allow_pickle=True)
            positions = data.get('positions', None)  # shape (T,J,3)
            joints = data.get('joints', None)
            if positions is None:
                raise RuntimeError("positions not found in npz")
            robot_npz_frames = int(positions.shape[0])
            rob_seq3d = [positions[i].astype(np.float32) for i in range(positions.shape[0])]
            # Normalize using known indices in BODY13_ORDER
            try:
                l_hip = BODY13_ORDER.index('l_hip')
                r_hip = BODY13_ORDER.index('r_hip')
                l_sh = BODY13_ORDER.index('l_shoulder')
                r_sh = BODY13_ORDER.index('r_shoulder')
            except Exception:
                l_hip = 10; r_hip = 7; l_sh = 4; r_sh = 1
            rob_norm3d = _normalize_skeleton_3d_with_indices(rob_seq3d, l_hip, r_hip, l_sh, r_sh)
        except Exception:
            rob_kp = _extract_pose_keypoints(rob_frames)
            rob_norm3d = _normalize_skeleton_3d(rob_kp)
    else:
        rob_kp = _extract_pose_keypoints(rob_frames)
        rob_norm3d = _normalize_skeleton_3d(rob_kp)

    # Prepare reference sequences
    ref_norm2d = _normalize_skeleton(ref_kp)
    ref_vec = _flatten_frames(ref_norm2d)

    # For cosine metric, build 2D for robot as well
    if robot_keypoints_path:
        # derive 2D by dropping z from normalized 3D
        rob_norm2d = [r[:, :2] if r.size else np.zeros((0,2), dtype=np.float32) for r in rob_norm3d]
    else:
        rob_kp = _extract_pose_keypoints(rob_frames)
        rob_norm2d = _normalize_skeleton(rob_kp)
    rob_vec = _flatten_frames(rob_norm2d)

    # For PA-MPJPE, also prepare 3D normalized sequences for reference.
    if metric == "pampjpe":
        # Slice MediaPipe to BODY13 to match robot order when using ground truth.
        ref_norm3d_full = _normalize_skeleton_3d(ref_kp)
        ref_norm3d = ref_norm3d_full
        if robot_keypoints_path:
            ref_norm3d = _slice_kp_to_body13(ref_norm3d_full)
        # Debug: write small sample to log when robot_keypoints provided
        try:
            if robot_keypoints_path:
                valid_ref2 = sum(1 for arr in ref_norm3d if arr is not None and arr.size and not np.allclose(arr, 0.0))
                valid_rob2 = sum(1 for arr in rob_norm3d if arr is not None and arr.size and not np.allclose(arr, 0.0))
                info = (
                    f"ref_frames={len(ref_norm3d)} rob_frames={len(rob_norm3d)} robot_npz_frames={robot_npz_frames}\n"
                    f"valid_ref_frames={valid_ref2} valid_robot_frames={valid_rob2}\n"
                )
                _write_debug_log('pampjpe_input_overview', info)
        except Exception:
            pass

    if not _HAS_FASTDTW:
        # Simple resampled mean distance fallback
        n = min(len(ref_vec), len(rob_vec))
        if n == 0:
            return SkeletonSimilarityResult(score=0.0, dtw_distance=0.0, num_frames_ref=len(ref_frames), num_frames_robot=len(rob_frames), note="no overlap")
        idx_ref = np.linspace(0, len(ref_vec) - 1, num=n).astype(int)
        idx_rob = np.linspace(0, len(rob_vec) - 1, num=n).astype(int)
        if metric == "pampjpe":
            dists = [_pa_mpjpe_distance(ref_norm3d[i], rob_norm3d[j]) for i, j in zip(idx_ref, idx_rob)]
            mean_d = float(np.mean(dists)) if dists else 1.0
            # Map distance (approx [0, ~2]) -> score
            norm = min(1.0, max(0.0, mean_d / 2.0))
            score = float((1.0 - norm) * 100.0)
            return SkeletonSimilarityResult(score=score, dtw_distance=mean_d, num_frames_ref=len(ref_frames), num_frames_robot=len(rob_frames), method="skeleton_pampjpe", note="fallback mean pampjpe")
        else:
            dists = [_cosine_distance(ref_vec[i], rob_vec[j]) for i, j in zip(idx_ref, idx_rob)]
            mean_d = float(np.mean(dists)) if dists else 1.0
            # Map cosine distance [0,2] -> score [0,100]
            norm = min(1.0, max(0.0, mean_d / 2.0))
            score = float((1.0 - norm) * 100.0)
            return SkeletonSimilarityResult(score=score, dtw_distance=mean_d, num_frames_ref=len(ref_frames), num_frames_robot=len(rob_frames), method="skeleton_cosine", note="fallback mean cosine")

    # DTW distance with cosine metric (sum of per-step cosine distances)
    try:
        if metric == "pampjpe":
            # DTW with PA-MPJPE cost on 3D; operate directly on frame arrays
            dist, path = fastdtw(ref_norm3d, rob_norm3d, dist=lambda A, B: _pa_mpjpe_distance(A, B))
            path_len = max(1, len(path))
            avg_cost = float(dist) / float(path_len)
            norm = min(1.0, max(0.0, avg_cost / 2.0))
            score = float((1.0 - norm) * 100.0)
            return SkeletonSimilarityResult(score=score, dtw_distance=float(dist), num_frames_ref=len(ref_frames), num_frames_robot=len(rob_frames), method="skeleton_pampjpe", note="pampjpe_dtw")
        else:
            dist, path = fastdtw(ref_vec, rob_vec, dist=_cosine_distance)
            # Normalize by path length to obtain an average cosine distance in [0,2]
            path_len = max(1, len(path))
            avg_cost = float(dist) / float(path_len)
            norm = min(1.0, max(0.0, avg_cost / 2.0))
            score = float((1.0 - norm) * 100.0)
            return SkeletonSimilarityResult(score=score, dtw_distance=float(dist), num_frames_ref=len(ref_frames), num_frames_robot=len(rob_frames), method="skeleton_cosine", note="cosine_dtw")
    except Exception as e:
        # DTW failed for some inputs; fallback to simple resampled mean distance
        tb = traceback.format_exc()
        n = min(len(ref_vec), len(rob_vec))
        if n == 0:
            return SkeletonSimilarityResult(score=0.0, dtw_distance=0.0, num_frames_ref=len(ref_frames), num_frames_robot=len(rob_frames), note=f"dtw_failed: {e}")
        idx_ref = np.linspace(0, len(ref_vec) - 1, num=n).astype(int)
        idx_rob = np.linspace(0, len(rob_vec) - 1, num=n).astype(int)
        if metric == "pampjpe":
            dists = [_pa_mpjpe_distance(ref_norm3d[i], rob_norm3d[j]) for i, j in zip(idx_ref, idx_rob)]
            mean_d = float(np.mean(dists)) if dists else 1.0
            norm = min(1.0, max(0.0, mean_d / 2.0))
            score = float((1.0 - norm) * 100.0)
            info = f"DTW failed: {e}\nTraceback:\n{tb}\nref_len={len(ref_vec)} rob_len={len(rob_vec)} mean_fallback_pampjpe={mean_d:.6f}\n"
            logpath = _write_debug_log('dtw_failure_pampjpe', info)
            return SkeletonSimilarityResult(score=score, dtw_distance=mean_d, num_frames_ref=len(ref_frames), num_frames_robot=len(rob_frames), method="skeleton_pampjpe", note=f"dtw_failed_fallback_mean_pampjpe; log={logpath}")
        else:
            dists = [_cosine_distance(ref_vec[i], rob_vec[j]) for i, j in zip(idx_ref, idx_rob)]
            mean_d = float(np.mean(dists)) if dists else 1.0
            norm = min(1.0, max(0.0, mean_d / 2.0))
            score = float((1.0 - norm) * 100.0)
            info = f"DTW failed: {e}\nTraceback:\n{tb}\nref_len={len(ref_vec)} rob_len={len(rob_vec)} mean_fallback_cosine={mean_d:.6f}\n"
            logpath = _write_debug_log('dtw_failure_cosine', info, ref_vec=ref_vec, rob_vec=rob_vec)
            return SkeletonSimilarityResult(score=score, dtw_distance=mean_d, num_frames_ref=len(ref_frames), num_frames_robot=len(rob_frames), method="skeleton_cosine", note=f"dtw_failed_fallback_mean_cosine; log={logpath}")

    return SkeletonSimilarityResult(
        score=score,
        dtw_distance=float(dist),
        num_frames_ref=len(ref_frames),
        num_frames_robot=len(rob_frames),
        note="cosine_dtw"
    )


def _draw_skeleton(frame: np.ndarray, xy01: Optional[np.ndarray], color: Tuple[int, int, int]) -> np.ndarray:
    """Draw skeleton using MediaPipe's normalized xy in [0,1]."""
    img = frame.copy()
    h, w = img.shape[:2]
    if xy01 is None:
        cv2.putText(img, "no pose", (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)
        return img
    try:
        connections = None
        if _HAS_MEDIAPIPE:
            connections = list(mp.solutions.pose.POSE_CONNECTIONS)
    except Exception:
        connections = None
    # Ensure finite and within [0,1]
    xy = np.array(xy01[:, :2], dtype=np.float32)
    xy = np.nan_to_num(xy, nan=0.0, posinf=0.0, neginf=0.0)
    xy = np.clip(xy, 0.0, 1.0)
    pts = (xy * np.array([w, h], dtype=np.float32)).astype(int)
    # Draw bones first
    if connections is not None:
        for a, b in connections:
            if 0 <= a < pts.shape[0] and 0 <= b < pts.shape[0]:
                cv2.line(img, tuple(pts[a]), tuple(pts[b]), color, 2)
    # Draw joints
    for i in range(pts.shape[0]):
        cv2.circle(img, tuple(pts[i]), 3, color, -1)
    return img


def render_skeleton_comparison(
    reference_video_path: str,
    robot_video_path: str,
    out_path: Optional[str] = None,
    target_fps: int = 10,
    max_frames: int = 300,
    use_dtw: bool = True,
    metric: str = "pampjpe",
    robot_keypoints_path: Optional[str] = None,
) -> str:
    # Keep native resolution for better overlays
    ref_frames = _read_video_frames(reference_video_path, target_fps, max_frames, resize_to=None)
    rob_frames = _read_video_frames(robot_video_path, target_fps, max_frames, resize_to=None)
    if len(ref_frames) == 0 or len(rob_frames) == 0:
        raise RuntimeError("render_skeleton_comparison: empty frames for reference or robot video")

    ref_kp = _extract_pose_keypoints(ref_frames)
    rob_kp = _extract_pose_keypoints(rob_frames)
    # For alignment, use normalized sequences; for drawing, use raw 0-1 xy from MediaPipe.
    # Also zero-out face landmarks to declutter (keep head center approximated by nose or average of ears if needed).
    ref_norm2d = _normalize_skeleton(ref_kp)
    rob_norm2d = _normalize_skeleton(rob_kp)

    # Landmark indices to suppress (face-related). Keep only major body joints.
    face_indices = [0,1,2,3,4,5,6,7,8,9,10]  # nose, eyes, ears, mouth corners (0-10)
    def _suppress_face(kp_list):
        for k in range(len(kp_list)):
            if kp_list[k] is None:
                continue
            kp_list[k][face_indices, :2] = 0.0
        return kp_list
    ref_norm2d = _suppress_face(ref_norm2d)
    rob_norm2d = _suppress_face(rob_norm2d)
    # Also 3D for PA-MPJPE matching if selected
    if metric == "pampjpe":
        ref_norm3d = _normalize_skeleton_3d(ref_kp)
        rob_norm3d = _normalize_skeleton_3d(rob_kp)

    # Determine frame pairing
    if use_dtw and _HAS_FASTDTW:
        if metric == "pampjpe":
            try:
                _, path = fastdtw(ref_norm3d, rob_norm3d, dist=lambda A, B: _pa_mpjpe_distance(A, B))
                pairs = path
            except Exception:
                n = min(len(ref_norm2d), len(rob_norm2d))
                pairs = list(zip(np.linspace(0, len(ref_norm2d) - 1, num=n).astype(int), np.linspace(0, len(rob_norm2d) - 1, num=n).astype(int)))
        else:
            ref_vec = _flatten_frames(ref_norm2d)
            rob_vec = _flatten_frames(rob_norm2d)
            try:
                _, path = fastdtw(ref_vec, rob_vec, dist=_cosine_distance)
                pairs = path
            except Exception:
                n = min(len(ref_norm2d), len(rob_norm2d))
                pairs = list(zip(np.linspace(0, len(ref_norm2d) - 1, num=n).astype(int), np.linspace(0, len(rob_norm2d) - 1, num=n).astype(int)))
    else:
        n = min(len(ref_norm2d), len(rob_norm2d))
        pairs = list(zip(np.linspace(0, len(ref_norm2d) - 1, num=n).astype(int), np.linspace(0, len(rob_norm2d) - 1, num=n).astype(int)))

    # Prepare writer
    h, w = ref_frames[0].shape[:2]
    # enforce even dimensions for better codec compatibility
    if w % 2 != 0:
        w -= 1
        ref_frames = [f[:, :w] for f in ref_frames]
        rob_frames = [f[:, :w] for f in rob_frames]
    if h % 2 != 0:
        h -= 1
        ref_frames = [f[:h, :] for f in ref_frames]
        rob_frames = [f[:h, :] for f in rob_frames]
    # Resolve robot ground-truth skeleton path if not provided
    robot_npz_path = robot_keypoints_path
    if not robot_npz_path:
        try:
            proj_root = BASE_DIR.parent
            rr = proj_root / "gesture_run_report.json"
            if rr.exists():
                import json as _json
                report = _json.loads(rr.read_text())
                robot_npz_path = report.get("skeleton_npz")
        except Exception:
            robot_npz_path = robot_keypoints_path
    if not robot_npz_path:
        try:
            # fallback to most recent skeleton in outputs
            cand = sorted(OUT_DIR.glob("robot_skeleton_*.npz"), key=lambda p: p.stat().st_mtime)
            if cand:
                robot_npz_path = str(cand[-1])
        except Exception:
            pass

    # If we will render ground-truth robot skeleton separately, allocate a 3rd panel
    has_robot_gt = bool(robot_npz_path) and pathlib.Path(str(robot_npz_path)).exists()
    canvas_w = w * (3 if has_robot_gt else 2)
    canvas_h = h
    # Prefer mp4v for Mac compatibility, then avc1
    fourcc_primary = cv2.VideoWriter_fourcc(*'mp4v')
    fourcc_secondary = cv2.VideoWriter_fourcc(*'avc1')
    if out_path is None:
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S%fZ")
        out_file = OUT_DIR / f"skeleton_compare_{ts}.mp4"
    else:
        out_file = pathlib.Path(out_path)
    writer = cv2.VideoWriter(str(out_file), fourcc_primary, float(target_fps), (canvas_w, canvas_h))
    if not writer.isOpened():
        # try secondary codec
        writer.release()
        writer = cv2.VideoWriter(str(out_file), fourcc_secondary, float(target_fps), (canvas_w, canvas_h))
    if not writer.isOpened():
        # final fallback to MJPG AVI
        avi_path = out_file.with_suffix('.avi')
        fourcc_avi = cv2.VideoWriter_fourcc(*'MJPG')
        writer.release()
        writer = cv2.VideoWriter(str(avi_path), fourcc_avi, float(target_fps), (canvas_w, canvas_h))
        out_file = avi_path
    # annotate codec used
    cv2.rectangle(np.zeros((10,10,3),dtype=np.uint8),(0,0),(1,1),(0,0,0),-1)  # no-op to keep imports used

    # Optional: prepare robot ground-truth skeleton frames scaled to 0..1
    gt_xy01: Optional[List[np.ndarray]] = None
    gt_T = 0
    if has_robot_gt:
        try:
            data = np.load(str(robot_npz_path), allow_pickle=True)
            positions = data.get('positions', None)  # (T,J,3)
            if positions is not None and positions.shape[0] > 0:
                gt_T = int(positions.shape[0])
                # Normalize per-frame to fit 0..1 with padding
                xy_list: List[np.ndarray] = []
                for t in range(gt_T):
                    xyz = positions[t].astype(np.float32)
                    # sanitize NaNs/infs
                    xyz = np.nan_to_num(xyz, nan=0.0, posinf=0.0, neginf=0.0)
                    xy = xyz[:, :2]
                    # Fit to [0,1] with 10% padding preserving aspect, using nan-safe ops
                    min_xy = np.min(xy, axis=0)
                    max_xy = np.max(xy, axis=0)
                    span = max(1e-6, float(np.max(max_xy - min_xy)))
                    xy0 = (xy - min_xy) / span
                    pad = 0.1
                    xy01 = np.clip(xy0 * (1.0 - 2*pad) + pad, 0.0, 1.0)
                    # if degenerate (all same), place in center line
                    if not np.isfinite(xy01).all() or np.allclose(xy01, xy01[0]):
                        xy01 = np.tile(np.array([[0.5, 0.5]], dtype=np.float32), (xy.shape[0], 1))
                    xy_list.append(xy01.astype(np.float32))
                gt_xy01 = xy_list
        except Exception:
            gt_xy01 = None

    # Simple resampler to align gt frames to robot video timeline
    def _resample_idx(n_src: int, n_tgt: int) -> List[int]:
        if n_src <= 0 or n_tgt <= 0:
            return []
        if n_src == n_tgt:
            return list(range(n_src))
        idx = np.linspace(0, n_src - 1, num=n_tgt)
        return [int(round(i)) for i in idx]

    # Render frames
    for i, j in pairs:
        rf = ref_frames[i]
        rb = rob_frames[j]
        # Draw only body/limb joints; zero face joints for clarity
        rxy_raw = None if ref_kp[i] is None else ref_kp[i][:, :2].copy()
        bxy_raw = None if rob_kp[j] is None else rob_kp[j][:, :2].copy()
        if rxy_raw is not None:
            rxy_raw[face_indices, :] = 0.0
        if bxy_raw is not None:
            bxy_raw[face_indices, :] = 0.0
        rf_draw = _draw_skeleton(rf, rxy_raw, (0, 255, 0))
        rb_draw = _draw_skeleton(rb, bxy_raw, (0, 128, 255))
        # Ensure both halves are exactly (h, w)
        if rf_draw.shape[0] != h or rf_draw.shape[1] != w:
            rf_draw = cv2.resize(rf_draw, (w, h), interpolation=cv2.INTER_AREA)
        if rb_draw.shape[0] != h or rb_draw.shape[1] != w:
            rb_draw = cv2.resize(rb_draw, (w, h), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        # Left: reference overlay
        canvas[:, :w] = rf_draw
        # Middle: robot overlay
        canvas[:, w:2*w] = rb_draw
        # Right: robot ground-truth skeleton (if provided)
        if has_robot_gt and gt_xy01 is not None and gt_T > 0:
            # choose gt frame aligned to robot video index j
            res_idx = _resample_idx(gt_T, len(rob_frames))
            if len(res_idx) == len(rob_frames):
                gt_idx = res_idx[j]
            else:
                gt_idx = min(j, gt_T - 1)
            ske = gt_xy01[gt_idx]
            # draw on blank panel
            panel = np.zeros((h, w, 3), dtype=np.uint8)
            # draw bones with simple BODY13 connectivity
            connections = [
                (0,1),(0,4),    # head to shoulders
                (1,2),(2,3),    # right arm
                (4,5),(5,6),    # left arm
                (7,8),(8,9),    # right leg
                (10,11),(11,12),# left leg
                (1,7),(4,10),   # shoulder to hip
            ]
            ske = np.nan_to_num(ske, nan=0.5, posinf=0.5, neginf=0.5)
            pts = (np.clip(ske, 0.0, 1.0) * np.array([w, h], dtype=np.float32)).astype(int)
            for a,b in connections:
                if 0 <= a < pts.shape[0] and 0 <= b < pts.shape[0]:
                    cv2.line(panel, tuple(pts[a]), tuple(pts[b]), (255, 200, 0), 2)
            for p in pts:
                cv2.circle(panel, tuple(p), 3, (0, 255, 255), -1)
            canvas[:, 2*w:3*w] = panel
        cv2.putText(canvas, f"ref:{i} rob:{j} {out_file.suffix}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
        writer.write(canvas)

    # Flush and verify file size
    writer.release()
    try:
        if out_file.exists() and out_file.stat().st_size < 1024:
            # Try AVI fallback if mp4 looks too small
            avi_path = out_file.with_suffix('.avi')
            fourcc_avi = cv2.VideoWriter_fourcc(*'MJPG')
            writer = cv2.VideoWriter(str(avi_path), fourcc_avi, float(target_fps), (canvas_w, canvas_h))
            for i, j in pairs:
                rf = ref_frames[i]
                rb = rob_frames[j]
                rxy_raw = None if ref_kp[i] is None else ref_kp[i][:, :2].copy()
                bxy_raw = None if rob_kp[j] is None else rob_kp[j][:, :2].copy()
                if rxy_raw is not None:
                    rxy_raw[face_indices, :] = 0.0
                if bxy_raw is not None:
                    bxy_raw[face_indices, :] = 0.0
                rf_draw = _draw_skeleton(rf, rxy_raw, (0, 255, 0))
                rb_draw = _draw_skeleton(rb, bxy_raw, (0, 128, 255))
                if rf_draw.shape[0] != h or rf_draw.shape[1] != w:
                    rf_draw = cv2.resize(rf_draw, (w, h), interpolation=cv2.INTER_AREA)
                if rb_draw.shape[0] != h or rb_draw.shape[1] != w:
                    rb_draw = cv2.resize(rb_draw, (w, h), interpolation=cv2.INTER_AREA)
                canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
                canvas[:, :w] = rf_draw
                canvas[:, w:] = rb_draw
                cv2.putText(canvas, f"ref:{i} rob:{j} AVI", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
                writer.write(canvas)
            writer.release()
            out_file = avi_path
    except Exception:
        pass
    return str(out_file)




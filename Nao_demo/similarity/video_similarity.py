import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import pathlib
from datetime import datetime

try:
    from skimage.metrics import structural_similarity as ssim
    _HAS_SKIMAGE = True
except Exception:
    _HAS_SKIMAGE = False


@dataclass
class VideoSimilarityResult:
    score: float
    mean_ssim: float
    mean_hist_corr: float
    num_pairs: int
    method: str = "direct"


def _read_video_frames(
    video_path: str,
    target_fps: int = 5,
    max_frames: int = 300,
    resize_to: Tuple[int, int] = (256, 256)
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
            frame = cv2.resize(frame, resize_to, interpolation=cv2.INTER_AREA)
            frames.append(frame)
            read_count += 1
        idx += 1

    cap.release()
    return frames


def _resample_frame_indices(n_src: int, n_tgt: int) -> List[int]:
    if n_src == 0 or n_tgt == 0:
        return []
    if n_src == n_tgt:
        return list(range(n_src))
    indices = np.linspace(0, n_src - 1, num=n_tgt)
    return [int(round(i)) for i in indices]


def _compute_frame_ssim(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    if not _HAS_SKIMAGE:
        # Fallback: normalized MSE mapped to [0,1]
        err = np.mean((gray_a.astype(np.float32) - gray_b.astype(np.float32)) ** 2)
        denom = (255.0 ** 2)
        nmse = min(1.0, err / denom)
        return max(0.0, 1.0 - nmse)
    score = ssim(gray_a, gray_b, data_range=255)
    # Clip for safety
    return float(np.clip(score, 0.0, 1.0))


def _hist_corr(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    # HSV histograms are more robust to lighting changes
    ha = cv2.cvtColor(frame_a, cv2.COLOR_BGR2HSV)
    hb = cv2.cvtColor(frame_b, cv2.COLOR_BGR2HSV)
    hist_a = cv2.calcHist([ha], [0, 1], None, [32, 32], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hb], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a)
    cv2.normalize(hist_b, hist_b)
    corr = cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL)
    return float(np.clip(corr, -1.0, 1.0))


def video_similarity(
    reference_video_path: str,
    robot_video_path: str,
    target_fps: int = 5,
    max_frames: int = 300
) -> VideoSimilarityResult:
    ref_frames = _read_video_frames(reference_video_path, target_fps, max_frames)
    rob_frames = _read_video_frames(robot_video_path, target_fps, max_frames)
    if len(ref_frames) == 0 or len(rob_frames) == 0:
        return VideoSimilarityResult(score=0.0, mean_ssim=0.0, mean_hist_corr=0.0, num_pairs=0)

    # Resample the longer sequence to the length of the shorter one for 1:1 comparison
    n_pairs = min(len(ref_frames), len(rob_frames))
    ref_idx = _resample_frame_indices(len(ref_frames), n_pairs)
    rob_idx = _resample_frame_indices(len(rob_frames), n_pairs)

    ssim_scores: List[float] = []
    hist_scores: List[float] = []

    for i in range(n_pairs):
        fa = ref_frames[ref_idx[i]]
        fb = rob_frames[rob_idx[i]]
        ga = cv2.cvtColor(fa, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY)
        ssim_scores.append(_compute_frame_ssim(ga, gb))
        hist_scores.append(_hist_corr(fa, fb))

    mean_ssim = float(np.mean(ssim_scores)) if ssim_scores else 0.0
    # Map hist correlation [-1,1] -> [0,1]
    mean_hist = float((np.mean(hist_scores) + 1.0) * 0.5) if hist_scores else 0.0

    # Weighted blend; SSIM stronger than hist
    blended = 0.7 * mean_ssim + 0.3 * mean_hist
    score_0_100 = float(np.clip(blended, 0.0, 1.0) * 100.0)

    return VideoSimilarityResult(
        score=score_0_100,
        mean_ssim=mean_ssim,
        mean_hist_corr=float(np.mean(hist_scores)) if hist_scores else 0.0,
        num_pairs=n_pairs,
    )


# Visualization output directory
BASE_DIR = pathlib.Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def render_video_comparison(
    reference_video_path: str,
    robot_video_path: str,
    out_path: Optional[str] = None,
    target_fps: int = 5,
    max_frames: int = 300
) -> str:
    ref_frames = _read_video_frames(reference_video_path, target_fps, max_frames)
    rob_frames = _read_video_frames(robot_video_path, target_fps, max_frames)
    if len(ref_frames) == 0 or len(rob_frames) == 0:
        raise RuntimeError("render_video_comparison: empty frames for reference or robot video")

    n_pairs = min(len(ref_frames), len(rob_frames))
    ref_idx = _resample_frame_indices(len(ref_frames), n_pairs)
    rob_idx = _resample_frame_indices(len(rob_frames), n_pairs)

    h, w = ref_frames[0].shape[:2]
    if w % 2 != 0:
        w -= 1
        ref_frames = [f[:, :w] for f in ref_frames]
        rob_frames = [f[:, :w] for f in rob_frames]
    if h % 2 != 0:
        h -= 1
        ref_frames = [f[:h, :] for f in ref_frames]
        rob_frames = [f[:h, :] for f in rob_frames]
    canvas_w = w * 2
    canvas_h = h
    fourcc_primary = cv2.VideoWriter_fourcc(*'mp4v')
    fourcc_secondary = cv2.VideoWriter_fourcc(*'avc1')
    if out_path is None:
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S%fZ")
        out_file = OUT_DIR / f"video_compare_{ts}.mp4"
    else:
        out_file = pathlib.Path(out_path)
    writer = cv2.VideoWriter(str(out_file), fourcc_primary, float(target_fps), (canvas_w, canvas_h))
    if not writer.isOpened():
        writer.release()
        writer = cv2.VideoWriter(str(out_file), fourcc_secondary, float(target_fps), (canvas_w, canvas_h))
    if not writer.isOpened():
        avi_path = out_file.with_suffix('.avi')
        fourcc_avi = cv2.VideoWriter_fourcc(*'MJPG')
        writer.release()
        writer = cv2.VideoWriter(str(avi_path), fourcc_avi, float(target_fps), (canvas_w, canvas_h))
        out_file = avi_path

    ssim_vals = []
    hist_vals = []
    for i in range(n_pairs):
        fa = ref_frames[ref_idx[i]]
        fb = rob_frames[rob_idx[i]]
        ga = cv2.cvtColor(fa, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(fb, cv2.COLOR_BGR2GRAY)
        s = _compute_frame_ssim(ga, gb)
        hcorr = _hist_corr(fa, fb)
        ssim_vals.append(s)
        hist_vals.append(hcorr)

        left = fa.copy()
        right = fb.copy()
        if left.shape[0] != h or left.shape[1] != w:
            left = cv2.resize(left, (w, h), interpolation=cv2.INTER_AREA)
        if right.shape[0] != h or right.shape[1] != w:
            right = cv2.resize(right, (w, h), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        canvas[:, :w] = left
        canvas[:, w:] = right
        avg_ssim = float(np.mean(ssim_vals))
        avg_hist = float(np.mean(hist_vals))
        blend = 0.7 * avg_ssim + 0.3 * ((avg_hist + 1.0) * 0.5)
        score = float(np.clip(blend, 0.0, 1.0) * 100.0)
        cv2.putText(canvas, f"pair {i+1}/{n_pairs} SSIM={s:.3f} avg={avg_ssim:.3f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"HISTcorr={hcorr:.3f} avg={(avg_hist):.3f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"running score={score:.1f} {out_file.suffix}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 1, cv2.LINE_AA)
        writer.write(canvas)

    writer.release()
    return str(out_file)




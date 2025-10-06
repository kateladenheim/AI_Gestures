# -*- coding: utf-8 -*-
import os
import json
import time
import pathlib
from typing import List, Dict, Optional, Tuple

# --- Google Gemini (modern SDK) ---
from google import genai
from google.genai import types

# Similarity modules (direct video and skeleton-based)
try:
    from similarity import (
        video_similarity as compute_video_similarity,
        skeleton_similarity as compute_skeleton_similarity,
        render_skeleton_comparison,
        render_video_comparison,
    )
    _HAS_SIMILARITY = True
except Exception:
    try:
        from .similarity import (
            video_similarity as compute_video_similarity,
            skeleton_similarity as compute_skeleton_similarity,
            render_skeleton_comparison,
            render_video_comparison,
        )
        _HAS_SIMILARITY = True
    except Exception:
        _HAS_SIMILARITY = False

# -------------------------
# Project paths (project root)
# -------------------------
BASE_DIR = pathlib.Path(__file__).resolve().parent

JOINT_META   = BASE_DIR / "nao_joint_meta.json"      # joint limits and home (degrees)
GESTURE_JSON = BASE_DIR / "gesture_current.json"     # controller watches and auto-plays
RUN_REPORT   = BASE_DIR / "gesture_run_report.json"  # written by Supervisor
RUN_VIDEO    = BASE_DIR / "gesture_run.mp4"          # recorded by Supervisor

# -------------------------
# Config
# -------------------------
MODEL = "gemini-2.5-pro"
MAX_ITERS = 3
WAIT_TIMEOUT_SECONDS = 200  # safety timeout waiting for report/video

# -------------------------
# Schema (Structured Output) - Gemini-compatible (no additionalProperties)
# -------------------------
def gesture_schema(joint_names: List[str]) -> Dict:
    return {
        "type": "object",
        "properties": {
            "units": {"type": "string", "enum": ["degrees", "radians"]},
            "actions": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "t": {"type": "number", "minimum": 0.0},
                        "joint": {"type": "string", "enum": joint_names},
                        "velocity": {"type": "number", "minimum": 0.0},
                        "position": {"type": "number"},
                    },
                    "required": ["t", "joint", "velocity", "position"]
                }
            }
        },
        "required": ["units", "actions"]
    }

# -------------------------
# Utilities
# -------------------------
def load_meta() -> Dict:
    with open(JOINT_META, "r", encoding="utf-8") as f:
        return json.load(f)

def joint_enum(meta: Dict) -> List[str]:
    return sorted(meta.get("joints", {}).keys())

def limits_text(meta: Dict) -> str:
    lines = []
    for name, data in meta.get("joints", {}).items():
        mn, mx, mh = data.get("min"), data.get("max"), data.get("home")
        if isinstance(mn, (int, float)) and isinstance(mx, (int, float)):
            lines.append(f"{name}: [min: {mn:.3f}, max: {mx:.3f}, home: {mh:.3f}]")
    return "\n".join(lines)

def write_gesture_file(gesture: Dict) -> float:
    gesture["units"] = "degrees"
    with open(GESTURE_JSON, "w", encoding="utf-8") as f:
        json.dump(gesture, f, indent=2)
    return GESTURE_JSON.stat().st_mtime

def wait_for_run(mtime_after_write: float, timeout: int = WAIT_TIMEOUT_SECONDS) -> Tuple[Dict, pathlib.Path]:
    t0 = time.time()
    while True:
        if RUN_REPORT.exists() and RUN_VIDEO.exists():
            rep_m = RUN_REPORT.stat().st_mtime
            vid_m = RUN_VIDEO.stat().st_mtime
            if rep_m >= mtime_after_write and vid_m >= mtime_after_write:
                time.sleep(0.5)
                with open(RUN_REPORT, "r", encoding="utf-8") as f:
                    report = json.load(f)
                return report, RUN_VIDEO
        if time.time() - t0 > timeout:
            raise TimeoutError("Timed out waiting for Webots to record and write the run report.")
        time.sleep(0.5)

def system_instruction(meta: Dict, request: str, video: bool = False) -> str:
    return f"""You generate realistic looking gestures for a simulated robot. Your goal is to make gestures that look human like, easily recognizable, and near perfect to expectations of the user request.

More info about the Robot and joints:
- Robot: SoftBank NAO (simulated).
- Positive degrees are clockwise; negative are counterclockwise (user convention).
- Each action is absolute 'position' (deg) at time 't' (sec) with 'velocity' (deg/s).

Available Joints, Limits, and Home Angles (degrees):
{limits_text(meta)}

Constraints:
- Stay equal to or within joint limits
- Home angles are the robot standing upright with the arms to it's sides
- Use only joints available
- Keep balance; avoid extreme compound poses likely to topple.
- Multiple actions can share the same 't'.
- Use 'degrees' as units.

Output:
- Return ONLY valid JSON matching the schema. No prose, no comments.
- Think about the differences with pitch, roll, yaw with each joint. Especially for the shoulder and elbow joints and you tend to accidentally use yaw when it should be roll or vice versa.
- Motions should be smooth, natural, and look like a human is performing the gesture.
- This gesture should be immediately recognizable as the user requested.
- If provided a reference video, imitate the motion as closely as possible (imitation should be almost exactly the same)

The user was prompted to provide you a gesture to make for the robot to perform. Please make the gesture the user requested.
{"The user provided a reference video to imitate. Please imitate the motion as closely as possible (imitation should be almost exactly the same)" if video else f"User Gesture Request: {request}"}
"""

# Similarity score for iteration 1
def _compute_similarity(reference_video_path: Optional[pathlib.Path], robot_video_path: Optional[pathlib.Path], method: str) -> Tuple[float, str]:
    if (not reference_video_path) or (not robot_video_path) or (not reference_video_path.exists()) or (not robot_video_path.exists()):
        return 0.0, "No reference or robot video available for similarity."
    if not _HAS_SIMILARITY:
        return 0.0, "Similarity modules not available."
    try:
        # Try loading skeleton path from last run report if available
        robot_keypoints_path = None
        run_report_path = RUN_REPORT
        if run_report_path.exists():
            try:
                report = json.loads(run_report_path.read_text())
                robot_keypoints_path = report.get("skeleton_npz") or None
            except Exception:
                robot_keypoints_path = None
        if method == "skeleton":
            # Use cosine-DTW; MediaPipe for human, ground-truth for robot if present
            res = compute_skeleton_similarity(str(reference_video_path), str(robot_video_path), metric="cosine", robot_keypoints_path=robot_keypoints_path)
            score = float(getattr(res, 'score', 0.0))
            dtw_d = float(getattr(res, 'dtw_distance', 0.0))
            nref = int(getattr(res, 'num_frames_ref', 0))
            nrob = int(getattr(res, 'num_frames_robot', 0))
            note = str(getattr(res, 'note', ''))
            # Also render a side-by-side skeleton comparison video for inspection
            try:
                render_path = render_skeleton_comparison(
                    str(reference_video_path),
                    str(robot_video_path),
                    metric="cosine",
                    robot_keypoints_path=robot_keypoints_path,
                )
            except Exception as e:
                render_path = f"render_failed: {e}"
            return score, f"skeleton score={score:.1f}/100, dtw_distance={dtw_d:.3f}, frames ref={nref}, robot={nrob}, note={note}, vis={render_path}"
        elif method == "pampjpe":
            res = compute_skeleton_similarity(str(reference_video_path), str(robot_video_path), metric="pampjpe", robot_keypoints_path=robot_keypoints_path)
            score = float(getattr(res, 'score', 0.0))
            dtw_d = float(getattr(res, 'dtw_distance', 0.0))
            nref = int(getattr(res, 'num_frames_ref', 0))
            nrob = int(getattr(res, 'num_frames_robot', 0))
            note = str(getattr(res, 'note', ''))
            try:
                render_path = render_skeleton_comparison(
                    str(reference_video_path),
                    str(robot_video_path),
                    metric="pampjpe",
                    robot_keypoints_path=robot_keypoints_path,
                )
            except Exception as e:
                render_path = f"render_failed: {e}"
            return score, f"pampjpe score={score:.1f}/100, dtw={dtw_d:.3f}, frames ref={nref}, robot={nrob}, note={note}, vis={render_path}"
        else:
            res = compute_video_similarity(str(reference_video_path), str(robot_video_path))
            score = float(getattr(res, 'score', 0.0))
            mssim = float(getattr(res, 'mean_ssim', 0.0))
            mh = float(getattr(res, 'mean_hist_corr', 0.0))
            pairs = int(getattr(res, 'num_pairs', 0))
            try:
                render_path = render_video_comparison(str(reference_video_path), str(robot_video_path))
            except Exception as e:
                render_path = f"render_failed: {e}"
            return score, f"direct score={score:.1f}/100, mean_ssim={mssim:.3f}, mean_hist_corr={mh:.3f}, pairs={pairs}, vis={render_path}"
    except Exception as e:
        return 0.0, f"Similarity computation failed: {e}"

# -------------------------
# Gemini calls (modern usage without file uploads)
# -------------------------
def generate_gesture_json(
    chat,
    sys_instr: str,
    ref_video_bytes: Optional[bytes] = None,
    ref_video_fps: int = 5,
) -> Dict:
    # Load joint metadata and create condensed joint info
    meta = load_meta()
    
    parts = []
    if ref_video_bytes is not None:
        parts.append(
            types.Part(
                inline_data=types.Blob(
                    data=ref_video_bytes,
                    mime_type='video/mp4'),
                video_metadata=types.VideoMetadata(fps=ref_video_fps)
            )
        )
        parts.append(types.Part.from_text(text="This is the reference video to imitate."))
    parts.append(types.Part.from_text(text=sys_instr))
    
    # Try without complex schema first
    try:
        response = chat.send_message(
            message=parts,
        )
    except Exception as e:
        print("Failed to get json response with complex schema")
        response = chat.send_message(
            message=parts,
        )
    
    # Extract JSON from response
    response_text = response.text.strip()
    
    # Try to find JSON in the response
    if response_text.startswith('```json'):
        response_text = response_text[7:-3].strip()
    elif response_text.startswith('```'):
        response_text = response_text[3:-3].strip()
    
    try:
        gesture = json.loads(response_text)
    except json.JSONDecodeError:
        print("Warning: Failed to parse JSON response, starting with empty gesture")
        gesture = {"units": "degrees", "actions": []}
    return gesture

def upload_file(client: genai.Client, path: pathlib.Path):
    if not path.exists():
        return None
    myfile = client.files.upload(file=str(path))
    while not myfile.state or myfile.state.name != "ACTIVE":
        print("Processing video...")
        print("File state:", myfile.state)
        time.sleep(3)
        myfile = client.files.get(name=myfile.name)
    return myfile


def refine_gesture_json(
    chat,
    goal_text: str,
    report: Dict,
    video_bytes: bytes,
    user_feedback: bool,
    similarity_text: str = ""
) -> Dict:
    fell = report.get("fell", False)
    secs = report.get("total_seconds")
    
    # Simplified refinement prompt with safety guidance
    feedback_text = "Robot did not fall, now focus on refining the gestures and avoiding collisions" if not fell else "The robot fell over!! Please focus on maintaining balance for the gesture"
    simple_critique = f"""REFINE this NAO robot gesture for the user prompted gesture and any feedback provided
    
User Prompted Gesture: {goal_text}

Previous attempt: {feedback_text}, Duration: {secs}s

Double check to see if the robot collided with itself in the video as this should be avoided.
The gesture should not be the same between each run!!!!!

REFINEMENT GUIDELINES:
{"- See why to robot fell and fix the balance, or make it run slower or smoother" if fell else "Make some improvements for a better gesture"}
- Use the video to review if the gesture looks right, if it looks perfect then you may keep it the same (generally keep improving)
- Think about if this is how a person would complete this motion, or if there is more to refine.

THIS GESTURE SHOULD BE EXTREMELY CLEAR AND LOOK EXACTLY LIKE A PERSON PERFORMING THE GESTURE. Feel free to use online information to make sure it looks as it should!
Continue to return the new json."""
    
    
    if user_feedback:
        feedback_text = input("What feedback do you have for the gesture: ")
        simple_critique = f"The user provided feedback on the latest gesture run: {feedback_text}\n\n{simple_critique}"

    # --------------------------------
    # With similarity scoring
    # --------------------------------

    if similarity_text:
        simple_critique = f"""Please refine the gesture to be more similar to the reference video.
        {"Since the robot fell, see why to robot fell and fix the balance, or make it run slower or smoother" if fell else "Look back at the reference video, and the current gesture to maximize the similarity score."}
        
        \nSimilarity feedback: {similarity_text}"""

    parts=[
            types.Part(
                inline_data=types.Blob(
                    data=video_bytes,
                    mime_type='video/mp4'),
                video_metadata=types.VideoMetadata(fps=5)
            ),
            types.Part(text=simple_critique)
        ]

    # Use same simplified approach as generate_gesture_json
    try:
        response = chat.send_message(parts)
    except Exception as e:
        print(f"Warning: Refinement JSON mode failed ({e}), try again")
        response = chat.send_message(parts)
        
    for part in response.candidates[0].content.parts:
        if not part.text:
            continue
        if part.thought:
            print("Thought summary:")
            print(part.text)
            print()
    
    # Extract and parse JSON
    response_text = response.text.strip()
    if response_text.startswith('```json'):
        response_text = response_text[7:-3].strip()
    elif response_text.startswith('```'):
        response_text = response_text[3:-3].strip()
    
    try:
        gesture = json.loads(response_text)
    except json.JSONDecodeError:
        print("Warning: Failed to parse refinement JSON, maintaining previous gesture")
        gesture = {"units": "degrees", "actions": []}
    
    return gesture

# -------------------------
# Main loop
# -------------------------
def main():
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    #api_key = PLACE_API_KEY_HERE
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY in the environment.")
    client = genai.Client(api_key=api_key)

    if not JOINT_META.exists():
        raise SystemExit(f"Missing {JOINT_META.name} in project root.")
    meta = load_meta()
    schema = gesture_schema(joint_enum(meta))
    
    chat = client.chats.create(model=MODEL, config=types.GenerateContentConfig(
                responseMimeType="application/json",
                response_schema=schema,
                thinking_config=types.ThinkingConfig(thinking_budget=-1, include_thoughts=True)
                #thinking_config=types.ThinkingConfig(thinking_budget=0)
            ))

    print("Would you like to provide user feedback with each iteration? (y/n)")
    user_feedback = input("> ").strip()
    if user_feedback == "y":
        user_feedback = True
    else:
        user_feedback = False
    
    # Optional reference video
    print("If you want the robot to copy a video, paste the absolute path now (or leave blank):")
    ref_path_input = input("> ").strip()
    reference_video_path: Optional[pathlib.Path] = None
    ref_video_bytes: Optional[bytes] = None
    if ref_path_input:
        reference_video_path = pathlib.Path(ref_path_input).expanduser()
        try:
            reference_video_path = reference_video_path.resolve()
        except Exception:
            pass
        if reference_video_path.exists():
            try:
                ref_video_bytes = open(reference_video_path, 'rb').read()
                print(f"Loaded reference video: {reference_video_path}")
            except Exception as e:
                print(f"Failed to read reference video: {e}")
                reference_video_path = None
                ref_video_bytes = None
        else:
            print("Reference video not found; proceeding without it.")
            reference_video_path = None
            ref_video_bytes = None

    goal = "Wave hello"
    similarity_method = "direct"
    if reference_video_path is not None:
        print("Choose similarity method: 'direct' (default), 'skeleton' or 'pampjpe':")
        m = input("> ").strip().lower()
        if m in ("direct", "skeleton", "pampjpe"):
            similarity_method = m
    else:      
        print("Describe the gesture you want (e.g., 'Wave hello'): ")
        goal = input("> ").strip()
    sys_instr = system_instruction(meta, goal, reference_video_path is not None)
        
    print(f"\n=== Iteration 1/{MAX_ITERS} ===")
    gesture = generate_gesture_json(chat, sys_instr, ref_video_bytes=ref_video_bytes)
    
    print(f"Received {len(gesture.get('actions', []))} actions.")
    write_mtime = write_gesture_file(gesture)
    print(f"Wrote {GESTURE_JSON.name}; waiting for run...")
    report, video_path = wait_for_run(write_mtime)
    print(f"Run complete. Fell={report.get('fell')} Duration={report.get('total_seconds')}s")
    video_bytes = open(video_path, 'rb').read()
    
    sim_score, sim_text = _compute_similarity(reference_video_path, video_path, similarity_method)
    if reference_video_path is not None:
        print(f"Similarity (iteration 1): {sim_score:.1f}/100 | {sim_text}")
        
    for it in range(2, MAX_ITERS+1):
        print(f"\n=== Iteration {it}/{MAX_ITERS} ===")
        refined = refine_gesture_json(
            chat, goal, report, video_bytes, user_feedback,
            similarity_text=(f"{sim_score:.1f}/100 | {sim_text}" if reference_video_path is not None else "")
        )
        print(f"Received {len(refined.get('actions', []))} actions.")

        # Write refined gesture then run
        gesture = refined
        write_mtime = write_gesture_file(gesture)
        print(f"Wrote {GESTURE_JSON.name}; waiting for run...")
        report, video_path = wait_for_run(write_mtime)
        print(f"Run complete. Fell={report.get('fell')} Duration={report.get('total_seconds')}s")
        video_bytes = open(video_path, 'rb').read()
        sim_score, sim_text = _compute_similarity(reference_video_path, video_path, similarity_method)
        if reference_video_path is not None:
            print(f"Similarity (iteration {it}): {sim_score:.1f}/100 | {sim_text}")
            
        if sim_score > 98:
            print("Similarity score is too high, stopping.")
            break

    print("\nLoop complete.")
    return

if __name__ == "__main__":
    main()
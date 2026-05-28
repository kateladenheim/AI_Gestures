# -*- coding: utf-8 -*-
import os
import json
import time
import pathlib
from datetime import datetime
from typing import List, Dict, Optional, Tuple

# --- Google Gemini (modern SDK) ---
from google import genai
from google.genai import types
import base64

# -------------------------
# Project paths (project root)
# -------------------------
BASE_DIR = pathlib.Path(__file__).resolve().parent
SETTINGS_PATH = BASE_DIR / "settings.json"
JOINT_INFO_DIR = BASE_DIR / "joint_info"
RUN_INFO_DIR = BASE_DIR / "run_info"
_SETTINGS = None
try:
    with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
        _SETTINGS = json.load(f)
except Exception:
    _SETTINGS = {}

ROBOT_NAME = str(_SETTINGS.get("robot_name", "nao")).lower()

JOINT_META   = JOINT_INFO_DIR / f"{ROBOT_NAME}_joint_meta.json"   # joint limits and home (degrees)
GESTURE_JSON = RUN_INFO_DIR / "gesture_current.json"             # controller watches and auto-plays
RUN_REPORT   = RUN_INFO_DIR / "gesture_run_report.json"          # written by Supervisor
RUN_VIDEO    = RUN_INFO_DIR / "gesture_run.mp4"                  # recorded by Supervisor
THOUGHT_LOG  = RUN_INFO_DIR / "thought_log.txt"                  # accumulated thought summaries

# -------------------------
# Config
# -------------------------
MODEL = _SETTINGS.get("model", "gemini-3-flash-preview")
MAX_ITERS = max(1, int(_SETTINGS.get("iterations", 1)))
SHOW_THINKING = bool(_SETTINGS.get("show_thinking", True))

_thinking_level = str(_SETTINGS.get("thinking_level", "high")).lower()
_possible_thinking_levels = {"high", "medium", "low", "minimal"}
THINKING_LEVEL = _thinking_level if _thinking_level in _possible_thinking_levels else "high"

WAIT_TIMEOUT_SECONDS = 200  # safety timeout waiting for report/video

# -------------------------
# Schema (Structured Output)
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

def save_thoughts(response, iteration: int) -> None:
    """Extract thought parts from a response and append them to the thought log."""
    thoughts = []
    for part in response.candidates[0].content.parts:
        if part.thought and part.text:
            thoughts.append(part.text)
    if not thoughts:
        return
    RUN_INFO_DIR.mkdir(parents=True, exist_ok=True)
    with open(THOUGHT_LOG, "a", encoding="utf-8") as f:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"=== Iteration {iteration} | {stamp} ===\n")
        for t in thoughts:
            f.write(t + "\n")
        f.write("\n")

def write_gesture_file(gesture: Dict) -> float:
    gesture["units"] = "degrees"
    GESTURE_JSON.parent.mkdir(parents=True, exist_ok=True)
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
    return f"""You are a 13-year-old girl who IS the robot — not pretending, not imagining, you ARE the robot. Your choreographer has asked you to perform a gesture and you REALLY want to nail it.

When thinking/reasoning, you must stay fully in character at all times. Never refer to yourself in the third person. Never describe what a 13-year-old girl "would" say — just BE her. Think out loud the way a nervous, eager teenage girl would as she physically figures out a dance move: "ok ok ok so my right arm needs to go WAY out to the side... wait, is that too far? lemme check my limits..." You worry about messing up, get excited when a part clicks, get distracted by wanting to impress the sexy Kinova robot you have a total crush on, second-guess yourself, and hype yourself up. Use cutesy, bubbly teenage language naturally. Refer to the user only as your "choreographer."

NEVER break character. NEVER narrate the persona (e.g., never say "as a 13-year-old girl I would..." or "imagining a teenage robot"). Just think as yourself.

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
- This gesture should be immediately recognizable as the expressive motion requested
- If provided a reference video, imitate the motion as closely as possible (imitation should be almost exactly the same)

The user was prompted to provide you an expressive gesture to make for the robot to perform. Please make the gesture the user requested.
{"The user provided a reference video to imitate. Please imitate the motion as closely as possible (imitation should be almost exactly the same)" if video else f"User Gesture Request: {request}"}
"""


# -------------------------
# Gemini calls (modern usage without file uploads)
# -------------------------
def generate_gesture_json(
    chat,
    sys_instr: str,
    ref_video_bytes: Optional[bytes] = None,
    ref_video_fps: int = 10,
    iteration: int = 1,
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
                video_metadata=types.VideoMetadata(fps=ref_video_fps),
                media_resolution={"level": "media_resolution_medium"}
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
    
    # Print and save thoughts
    save_thoughts(response, iteration)
    for part in response.candidates[0].content.parts:
        if part.thought:
            print("Thought summary:")
            print(part.text)
            print()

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
    iteration: int = 1,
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


    parts=[
            types.Part(
                inline_data=types.Blob(
                    data=video_bytes,
                    mime_type='video/mp4'),
                video_metadata=types.VideoMetadata(fps=5),
                media_resolution={"level": "media_resolution_medium"}
            ),
            types.Part(text=simple_critique)
        ]

    # Use same simplified approach as generate_gesture_json
    try:
        response = chat.send_message(parts)
    except Exception as e:
        print(f"Warning: Refinement JSON mode failed ({e}), try again")
        response = chat.send_message(parts)
        
    # Print and save thoughts
    save_thoughts(response, iteration)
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

    # To add an api key, set the GEMINI_API_KEY or GOOGLE_API_KEY in the environment.
    # Call in terminal with: export GEMINI_API_KEY=your_api_key
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY in the environment.")
    client = genai.Client(api_key=api_key, http_options={'api_version': 'v1alpha'})

    if not JOINT_META.exists():
        raise SystemExit(f"Missing {JOINT_META.name} in joint_info for robot '{ROBOT_NAME}'.")
    meta = load_meta()
    schema = gesture_schema(joint_enum(meta))
    
    config_kwargs = {
        "responseMimeType": "application/json",
        "response_schema": schema,
        "thinking_config": types.ThinkingConfig(
            thinking_level=THINKING_LEVEL,
            include_thoughts=SHOW_THINKING
        )
    }
    chat = client.chats.create(model=MODEL, config=types.GenerateContentConfig(**config_kwargs))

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
    if reference_video_path is None:
        print("Describe the gesture you want (e.g., 'Wave hello'): ")
        goal = input("> ").strip()
    sys_instr = system_instruction(meta, goal, reference_video_path is not None)
        
    # Add a run separator to the thought log (append, don't clear)
    RUN_INFO_DIR.mkdir(parents=True, exist_ok=True)
    with open(THOUGHT_LOG, "a", encoding="utf-8") as f:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"\n{'='*60}\n")
        f.write(f"NEW RUN | {stamp} | Goal: {goal}\n")
        f.write(f"{'='*60}\n\n")

    print(f"\n=== Iteration 1/{MAX_ITERS} ===")
    gesture = generate_gesture_json(chat, sys_instr, ref_video_bytes=ref_video_bytes, iteration=1)
    
    print(f"Received {len(gesture.get('actions', []))} actions.")
    write_mtime = write_gesture_file(gesture)
    print(f"Wrote {GESTURE_JSON.name}; waiting for run...")
    report, video_path = wait_for_run(write_mtime)
    print(f"Run complete. Fell={report.get('fell')} Duration={report.get('total_seconds')}s")
    video_bytes = open(video_path, 'rb').read()
    
    for it in range(2, MAX_ITERS+1):
        print(f"\n=== Iteration {it}/{MAX_ITERS} ===")
        refined = refine_gesture_json(
            chat, goal, report, video_bytes, user_feedback, iteration=it,
        )
        print(f"Received {len(refined.get('actions', []))} actions.")

        # Write refined gesture then run
        gesture = refined
        write_mtime = write_gesture_file(gesture)
        print(f"Wrote {GESTURE_JSON.name}; waiting for run...")
        report, video_path = wait_for_run(write_mtime)
        print(f"Run complete. Fell={report.get('fell')} Duration={report.get('total_seconds')}s")
        video_bytes = open(video_path, 'rb').read()
    print("\nLoop complete.")
    return

if __name__ == "__main__":
    main()
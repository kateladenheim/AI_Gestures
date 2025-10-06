# llm_loop.py
import os, json, time, pathlib, mimetypes
from typing import List, Dict
from schemas import gesture_schema
from google import genai
from google.genai import types

BASE_DIR = pathlib.Path(__file__).resolve().parent
JOINT_META = BASE_DIR / "nao_joint_meta.json"
GESTURE_JSON = BASE_DIR / "gesture_current.json"
RUN_REPORT = BASE_DIR / "gesture_run_report.json"
RUN_VIDEO  = BASE_DIR / "gesture_run.mp4"
HOME_IMAGE = BASE_DIR / "nao_home.png"   # optional, if you have it

MODEL = "gemini-2.5-flash"
MAX_ITERS = 4

def load_meta():
    with open(JOINT_META, "r", encoding="utf-8") as f:
        return json.load(f)

def joint_enum(meta) -> List[str]:
    return sorted(list(meta.get("joints", {}).keys()))

def limits_text(meta) -> str:
    # Compact constraints for prompt
    lines = []
    for n, d in meta.get("joints", {}).items():
        mn, mx = d.get("min"), d.get("max")
        if mn is None or mx is None: continue
        lines.append(f"{n}: [{mn:.3f}, {mx:.3f}] deg")
    return "\n".join(lines)

def upload_if_exists(client, path: pathlib.Path):
    if not path.exists(): return None
    mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    return client.files.upload(file=str(path), mime_type=mime)

def build_system_prompt(meta) -> str:
    return f"""You are generating NAO robot gestures for Webots.

Robot & joints:
- Robot: SoftBank NAO in Webots, right-handed joint names (e.g., RShoulderPitch, RShoulderRoll, RElbowYaw, RElbowRoll, RWristYaw, RPhalanx1..8).
- Positive degrees: clockwise; negative: counterclockwise (user convention).
- Each action is absolute target 'position' (deg), applied at time 't' (sec), with 'velocity' (deg/s).

Joint limits (degrees):
{limits_text(meta)}

Constraints:
- Stay strictly within joint limits above (the simulator may clamp, but you must target safe values).
- Keep balance: avoid extreme compound poses that cause the robot to fall.
- If a lateral “hello” is desired with arm to the side: RShoulderRoll abducts the arm; RShoulderPitch rotates the arm plane; RElbowRoll flexes; RElbowYaw twists the forearm; RWristYaw twists the hand.
- Hands fully open can be represented as RHand=1.0 / LHand=1.0 OR all RPhalanx*/LPhalanx* = 0.
- Multiple actions can share the same 't' to move simultaneously.

Output:
- Return **only** the JSON matching the provided schema (no prose).
- Prefer 'units': 'degrees'.
"""

def build_user_prompt(goal_text: str, prior_feedback: str|None=None) -> str:
    fb = f"\nPrevious run feedback:\n{prior_feedback}\n" if prior_feedback else ""
    return f"""Goal gesture (high-level): {goal_text}
Please produce a complete gesture script achieving this, readable by our controller.
{fb}
"""

def parse_report() -> Dict:
    if not RUN_REPORT.exists(): return {}
    with open(RUN_REPORT, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY in your environment.")

    meta = load_meta()
    schema = gesture_schema(joint_enum(meta))
    client = genai.Client(api_key=api_key)

    print("Describe the gesture you want (e.g., 'High arm side wave, elbow yaw left-right, palm up, hands open'):")
    goal = input("> ").strip()

    prior_feedback = None
    for it in range(1, MAX_ITERS + 1):
        print(f"\n=== Iteration {it}/{MAX_ITERS} ===")

        # Optional image upload (home pose picture)
        img_ref = upload_if_exists(client, HOME_IMAGE)

        # Request structured JSON from Gemini
        resp = client.models.generate_content(
            model=MODEL,
            contents=[
                types.Content(role="user", parts=[
                    types.Part.from_text(build_system_prompt(meta)),
                    types.Part.from_text(build_user_prompt(goal, prior_feedback)),
                    *( [types.Part.from_uri(uri=img_ref.uri, mime_type=img_ref.mime_type)] if img_ref else [] )
                ])
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.6
            )
        )
        gesture = json.loads(resp.text)
        # Force degrees (your controller expects degrees)
        gesture["units"] = "degrees"

        # Write gesture for the NAO controller to consume
        with open(GESTURE_JSON, "w", encoding="utf-8") as f:
            json.dump(gesture, f, indent=2)
        print(f"Wrote {GESTURE_JSON.name} with {len(gesture['actions'])} actions.")

        # ---- Run the sim and record ----
        # The Supervisor auto-records when the world runs.
        # You can keep Webots running; just hit Reset/Play, or have it already running and polling this file.
        print(">> Switch to Webots and Play (Supervisor will record). Waiting for report/video...")
        # Poll for completion (Supervisor writes both upon completion)
        t0 = time.time()
        while True:
            if RUN_REPORT.exists() and RUN_VIDEO.exists():
                # Give filesystem a heartbeat
                time.sleep(0.5)
                break
            if time.time() - t0 > 600:
                raise SystemExit("Timeout waiting for Webots run to finish.")
            time.sleep(0.5)

        report = parse_report()
        fell = report.get("fell", False)
        total_seconds = report.get("total_seconds", None)

        # Upload movie for critique
        movie_ref = upload_if_exists(client, RUN_VIDEO)

        # Ask Gemini to refine with the run evidence
        critique_prompt = f"""Evaluate the last gesture against the goal: "{goal}".
Robot fell: {fell}. Total seconds (Supervisor): {total_seconds}.
Refine the gesture to be safer/more natural and closer to the goal if needed.
Return only the full replacement JSON (same schema)."""

        resp2 = client.models.generate_content(
            model=MODEL,
            contents=[
                types.Content(role="user", parts=[
                    types.Part.from_text(build_system_prompt(meta)),
                    types.Part.from_text(critique_prompt),
                    *( [types.Part.from_uri(uri=movie_ref.uri, mime_type=movie_ref.mime_type)] if movie_ref else [] )
                ])
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.5
            )
        )
        new_json = json.loads(resp2.text)

        # Basic early-stop: if the output didn't change and no fall, consider satisfied
        if (not fell) and new_json == gesture:
            print("Model is satisfied with the gesture. Stopping.")
            break

        # Otherwise, write the refinement and continue
        with open(GESTURE_JSON, "w", encoding="utf-8") as f:
            json.dump(new_json, f, indent=2)
        print("Refined gesture written; rerun Webots to test the new version.")
        prior_feedback = f"Fell={fell}. Duration={total_seconds}. See movie."

    print("Loop complete.")

if __name__ == "__main__":
    main()
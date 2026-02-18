# AI Gestures (Webots)

## Repository layout

- `Nao_demo/` main demo and Webots project
- `xacro_to_urdf.py` xacro → URDF helper
- `urdftowebot.py` URDF → PROTO helper

Key folders inside `Nao_demo/`:

- `worlds/` Webots world files (open `nao_demo.wbt`)
- `controllers/` Webots robot/supervisor controllers
- `run_info/` runtime outputs (gesture JSON, report, video)
- `protos/` robot PROTOs and meshes

## Webots setup

1. Download and install Webots from https://cyberbotics.com/ (recommended: R2025a to match the world file header).
2. Open the world: `Nao_demo/worlds/nao_demo.wbt`.
3. The world references controllers by name (`gesture_control` and `ochestrator_supervisor`) and should auto-run once the simulation starts.

## Python environment (3.12.x)

1. Create and activate a venv:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set your Gemini API key (required by `Nao_demo/llm_loop.py`):
   ```bash
   export GEMINI_API_KEY=your_api_key
   # or
   export GOOGLE_API_KEY=your_api_key
   ```
4. If you execute controllers/scripts directly, update their shebangs to point at your venv Python (example: `#!/full/path/to/.venv/bin/python`). Recommended files: `Nao_demo/controllers/gesture_control/gesture_control.py`, `Nao_demo/controllers/ochestrator_supervisor/ochestrator_supervisor.py`, `Nao_demo/llm_loop.py`, and `Nao_demo/test_all_joints.py`.

## Settings configuration (`Nao_demo/settings.json`)

The LLM loop reads settings from `Nao_demo/settings.json`:

- `iterations`: how many refinement passes to run (set to `1` for a single pass).
- `model`: Gemini model name used for gesture generation.
- `show_thinking`: whether to surface model reasoning in the console output.
- `thinking_level`: verbosity of reasoning output (`high`, `medium`, `low`, `minimal`).
- `robot_name`: which robot metadata to load (e.g., `nao`, `kinova`, `sami`).

Before the first run of `llm_loop.py`, confirm `model`, `iterations`, and `robot_name` are set for your desired experiment.

## Run the gesture pipeline

1. Start Webots and open `Nao_demo/worlds/nao_demo.wbt`.
2. Make sure the robot you are wanting to use is in the world. If you would like to switch the robot:
   - Select the "+" symbol at the top left of the Webots simulator
   - Select "PROTO nodes (Current Project)" then your robot of choice
   - In the world tree shown on the left side of the page, you can change the translation of the robot to correctly orient it.
   - In the world tree, select the robot -> controller, then below the tree click the select button -> gesture_control
   - Move the camera to show the whole robot and save the world!
2. In another terminal, run:
   ```bash
   cd Nao_demo
   python llm_loop.py
   ```
3. Follow the prompts to provide a gesture description and optional reference video.

The prompts include:

- Whether you want to provide feedback each iteration (`y/n`). If enabled, the loop asks for your critique after each run.
- An optional absolute path to a reference video for imitation (leave blank to skip).
- If no reference video is provided, a text prompt describing the gesture you want (e.g., "Wave hello").

Outputs are written to `Nao_demo/run_info/`:

- `gesture_current.json` generated gesture data (watched by the controller)
- `gesture_run.mp4` recorded video
- `gesture_run_report.json` execution report

## Robot import pipeline (xacro → URDF → PROTO)

This repo includes helper scripts for bringing a new robot into Webots.

### 1) Convert xacro to URDF

Edit and run `xacro_to_urdf.py`:
```python
doc = XacroDoc.from_file("MY_XACRO_PATH.xacro")
doc.to_urdf_file("MY_OUTPUT_PATH.urdf")
```

### 2) Convert URDF to PROTO

Edit and run `urdftowebot.py`:
```python
convertUrdfFile(
  input="MY_URDF_PATH.urdf",
  output="MY_OUTPUT_PATH.proto",
  robot_name="MY_ROBOT_NAME"
)
```

### 3) Place the PROTO and meshes

1. Copy the generated PROTO into `Nao_demo/protos/`.
2. Put mesh files in a dedicated folder under `Nao_demo/protos/` (examples: `sami_meshes/`, `kinova_meshes/`).
3. Update mesh URLs inside the PROTO to point to those folders using relative paths, e.g.:
   ```proto
   url "sami_meshes/right_forearm_link_1.stl"
   url "kinova_meshes/bracelet_with_vision_link.STL"
   ```

You can see real examples in `Nao_demo/protos/sami_fix.proto` and `Nao_demo/protos/kinova.proto`.

### 4) Add the robot to the world

Open `Nao_demo/worlds/nao_demo.wbt` in Webots and insert your new PROTO from the project tree. If you want to switch controllers, update the `controller` field to match the controller you plan to use.

When adding a new robot, run `Nao_demo/test_all_joints.py` once to verify all motors can move through their ranges.

## Joint metadata and gesture outputs

The model is guided by joint metadata so it knows each motor name and its limits. For NAO, this lives in `Nao_demo/joint_info/nao_joint_meta.json` and includes:

- `units`: expected units for positions (degrees).
- `joints`: a map of motor name → `{min, max, home}`.

The model outputs gestures as a time-ordered list of actions in `gesture_current.json`. Each action specifies:

- `t`: timestamp in seconds
- `joint`: motor name
- `velocity`: target velocity
- `position`: target angle (in `units`)

See `Kinova_demo/gesture_current.json` for an example action list, and use the joint metadata file to ensure joint names and ranges match your robot.

## Troubleshooting

- **Robot fails to load or crashes on import**: try removing or commenting out `boundingObject` nodes in the generated PROTO. This is a common fix for invalid or overly complex collision meshes (see `Nao_demo/protos/kinova.proto` for examples of `boundingObject` usage).
- **Controller not running**: confirm the controller names in the world file match the folder names under `Nao_demo/controllers/`.
- **Missing meshes**: ensure the mesh URLs in the PROTO use paths relative to `Nao_demo/protos/`, and that the mesh files exist at those paths.
# schemas.py
import json

def gesture_schema(joint_names):
    """
    JSON Schema for structured output. Enforces array of actions with:
      t (seconds), joint (enum of known NAO joints), velocity (deg/s), position (deg)
      units: "degrees" or "radians" (we expect "degrees" for your controller).
    Note: We can't enforce per-joint min/max in the schema, so we pass limits in the prompt.
    """
    return {
      "type": "object",
      "additionalProperties": False,
      "properties": {
        "units": {
          "type": "string",
          "enum": ["degrees", "radians"],
          "description": "Units for all positions and velocities. Use 'degrees'."
        },
        "actions": {
          "type": "array",
          "minItems": 1,
          "items": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
              "t":        {"type": "number", "minimum": 0},
              "joint":    {"type": "string", "enum": joint_names},
              "velocity": {"type": "number", "minimum": 0, "description": "deg/s if units=degrees"},
              "position": {"type": "number", "description": "Absolute joint angle; degrees if units=degrees"}
            },
            "required": ["t", "joint", "velocity", "position"]
          }
        }
      },
      "required": ["units", "actions"]
    }

def to_json(obj): return json.dumps(obj, indent=2)
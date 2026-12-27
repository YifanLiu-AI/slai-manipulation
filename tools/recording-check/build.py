"""Build offline examples and a portable inspector from the actual LeRobot writers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from slai_mi.datasets.lerobot_v3.configured import ConfiguredDatasetContract
from slai_mi.datasets.lerobot_v3.contract import (
    LEROBOT_CODEBASE_VERSION,
    STANDARD_FEATURES,
)
from slai_mi.datasets.lerobot_v3.schema import FPS, INPUT_SCHEMA, lerobot_features
from slai_mi.input_schema import enabled_cameras, load_input_schema

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def examples():
    """Use synthetic counts and field declarations only. No recorded data is read."""
    wrist_schema = load_input_schema(ROOT / "configs/input_schemas/ur5e_wrist_8dof.yaml")
    wrist = ConfiguredDatasetContract(wrist_schema)
    records = {}
    camera_roles = {}
    for name, robot_type, fps, features, schema in (
        ("wuji", "ur5_wuji_hand1", FPS, lerobot_features(), INPUT_SCHEMA),
        ("wrist", wrist.robot_type, wrist.fps, wrist.features(), wrist_schema),
    ):
        records[name] = {
            "codebase_version": LEROBOT_CODEBASE_VERSION,
            "robot_type": robot_type,
            "fps": fps,
            "total_episodes": 2,
            "total_frames": fps * 12,
            "total_tasks": 1,
            "features": {**features, **STANDARD_FEATURES},
        }
        camera_roles[name] = [
            {
                "role": camera["role"],
                "key": camera["dataset_key"],
                "policy": camera["policy_key"],
            }
            for camera in enabled_cameras(schema)
        ]
    return records, camera_roles


def inline_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")


def build():
    records, cameras = examples()
    for name, data in records.items():
        yield (
            ROOT / "examples" / "recordings" / name / "meta" / "info.json",
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        )
    yield (
        HERE / "references.json",
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
    )
    page = (HERE / "viewer.html").read_text("utf-8")
    pieces = {
        "/* STYLE */": (HERE / "viewer.css").read_text("utf-8"),
        "/* CORE */": (HERE / "compare.mjs").read_text("utf-8"),
        "/* REFERENCE */": inline_json(records),
        "/* CAMERAS */": inline_json(cameras),
        "/* INTERFACE */": (HERE / "viewer.mjs").read_text("utf-8"),
    }
    for marker, content in pieces.items():
        if page.count(marker) != 1 or "</script" in content.lower() or "</style" in content.lower():
            raise ValueError(f"Invalid HTML template or inline content for {marker}")
        page = page.replace(marker, content)
    yield ROOT / "RecordingCheck.html", page


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing files")
    args = parser.parse_args()
    outdated = []
    for path, content in build():
        name = path.relative_to(ROOT).as_posix()
        if args.check:
            if not path.is_file() or path.read_text("utf-8") != content:
                outdated.append(name)
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(content, encoding="utf-8", newline="\n")
            print(name)
    if outdated:
        print("Rebuild with uv run --locked python tools/recording-check/build.py")
        print("Out of date:", ", ".join(outdated))
        return 1
    if args.check:
        print(
            "Both examples, the CLI references and RecordingCheck.html match the LeRobot writers."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

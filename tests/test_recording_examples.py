"""Cross-check the shared offline examples against the repository's recording code."""

import json
from pathlib import Path

import pytest
import yaml

from slai_mi.datasets.lerobot_v3.configured import ConfiguredDatasetContract
from slai_mi.datasets.lerobot_v3.contract import _validate_metadata
from slai_mi.input_schema import load_input_schema

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/recordings"


def load_example(profile):
    return json.loads((EXAMPLES / profile / "meta/info.json").read_text("utf-8"))


def test_wuji_example_passes_native_metadata_checks():
    info = _validate_metadata(EXAMPLES / "wuji")
    names = info["features"]["observation.state"]["names"]
    assert names[-2:] == ["wrist_pitch_joint.position", "wrist_yaw_joint.position"]
    assert names[6].startswith("wuji.")


def test_wrist_example_has_all_writer_features_in_order():
    dataset = load_example("wrist")
    schema = load_input_schema(ROOT / "configs/input_schemas/ur5e_wrist_8dof.yaml")
    writer = ConfiguredDatasetContract(schema)
    assert dataset["robot_type"] == writer.robot_type
    assert dataset["fps"] == writer.fps
    for key, spec in writer.features().items():
        actual = dataset["features"][key]
        assert actual["dtype"] == spec["dtype"]
        assert actual["shape"] == list(spec["shape"])
        assert actual["names"] == spec["names"]
    assert dataset["features"]["observation.state"]["names"][6:] == [
        "wrist.fe.position",
        "wrist.ru.position",
    ]


@pytest.mark.parametrize(
    ("profile", "strategy", "physical_dof"),
    [
        ("wrist", "ur5e_wrist_8dof_collection", 8),
        ("wuji", "ur5e_wujihand_26dof_collection", 26),
    ],
)
def test_strategy_distinguishes_physical_channels_from_recorded_columns(
    profile, strategy, physical_dof
):
    path = ROOT / f"configs/strategies/{strategy}.yaml"
    config = yaml.safe_load(path.read_text("utf-8"))
    assert config["strategy"]["physical_dof"] == physical_dof
    features = load_example(profile)["features"]
    for key in ("observation.state", "action"):
        assert features[key]["shape"] == [config["dataset"]["recorded_dof"]]

"""Real-to-real contracts, with no device connection, checkpoint loading or training."""

import json
from unittest.mock import Mock

import pytest
import yaml

from slai_mi import inference
from slai_mi.apps import collect_real, deploy_real, deploy_real_jax, pi05, teleop_real
from slai_mi.apps._common import load_yaml
from slai_mi.devices.spacemouse import spnav


@pytest.mark.parametrize("entry", [teleop_real, collect_real])
def test_real_cli_is_lazy_and_confirms_before_resolving_adapter(entry, monkeypatch):
    def forbidden(*args):
        pytest.fail("Adapter lookup before explicit confirmation")

    monkeypatch.setattr(entry, "adapter_plugin_spec", forbidden)
    assert entry.main([]) == 0
    with pytest.raises(SystemExit, match="Real hardware remains disabled"):
        entry.main(["--execute-real"])


def test_native_mouse_library_only_loads_when_needed(monkeypatch):
    library = Mock()
    library.spnav_open.return_value = 0
    library.spnav_poll_event.return_value = 0
    loader = Mock(return_value=library)
    monkeypatch.setattr(spnav, "CDLL", loader)
    spnav._library.cache_clear()
    try:
        assert teleop_real.main([]) == 0
        assert collect_real.main([]) == 0
        loader.assert_not_called()
        spnav.open_connection()
        assert spnav.poll_event() is None
        spnav.close_connection()
        loader.assert_called_once_with("libspnav.so")
        library.spnav_close.assert_called_once()
    finally:
        spnav._library.cache_clear()


@pytest.mark.parametrize("smoke", [False, True])
def test_training_order_and_smoke_scope(tmp_path, monkeypatch, smoke):
    commands = []

    def record(cmd, check):
        assert check
        commands.append(cmd)

    monkeypatch.setattr(pi05.subprocess, "run", record)
    config = tmp_path / "pipeline.yaml"
    pi05._run_training_stages(config, smoke=smoke)
    assert [cmd[3] for cmd in commands] == ["convert", "norm", "config", "train"]
    for cmd in commands:
        assert cmd[4:7] == ["--config", str(config), "--execute"]
        assert ("--smoke" in cmd) == (smoke and cmd[3] in {"config", "train"})


def test_collection_to_inference_and_deployment_plans(tmp_path, capsys):
    assert collect_real.main(["--task", "configs/tasks/block_into_box.yaml"]) == 0
    capture = json.loads(capsys.readouterr().out)
    assert capture["mode"] == "dry-run"
    source = tmp_path / (capture["task"] + "-fixture")
    config, _ = pi05._all_config(load_yaml("configs/pi05.yaml"), source, "integration")
    config["training"].update(
        smoke_output_dir=str(tmp_path / "smoke"), training_output_dir=str(tmp_path / "full")
    )
    with pytest.raises(RuntimeError, match="no checkpoint"):
        pi05._inference_config(config, smoke=True)
    for step in ("9", "10"):
        (tmp_path / "smoke" / "checkpoints" / step / "pretrained_model").mkdir(parents=True)
    artifact = pi05._inference_config(config, smoke=True)
    assert artifact["checkpoint"].endswith("/10/pretrained_model")
    assert artifact["target"] == "offline"
    assert artifact["dataset"]["root"].endswith("integration_native_v30")
    assert artifact["deployment"]["task_prompt"] == config["policy"]["task_prompt"]
    path = tmp_path / "inference.yaml"
    path.write_text(yaml.safe_dump(artifact))
    for entry in (inference, deploy_real):
        assert entry.main(["--config", str(path)]) == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["mode"] == "dry-run"
        assert plan["checkpoint"] == artifact["checkpoint"]
    assert plan["max_steps"] == 0


def test_wrist_deployment_uses_separate_jax_plan(capsys):
    assert (
        deploy_real_jax.main(["--config", "configs/inference_pi05_wrist8d_jax_smoke10.yaml"]) == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "dry-run"
    assert 1 <= plan["steps"] <= 15

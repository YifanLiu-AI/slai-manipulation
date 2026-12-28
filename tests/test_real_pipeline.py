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


@pytest.mark.parametrize("smoke", [False, True])
def test_all_respects_training_budget_and_view_paths(tmp_path, monkeypatch, capsys, smoke):
    """Exercise both the preview and the config that would reach the trainer."""
    from slai_mi.training.lerobot_pi05 import build_lerobot_train_config

    project_path = pi05.project_path

    def isolated_path(path):
        if str(path).startswith("outputs/"):
            return tmp_path / path
        return project_path(path)

    monkeypatch.setattr(pi05, "project_path", isolated_path)
    runner = Mock()
    monkeypatch.setattr(pi05.subprocess, "run", runner)
    argv = [
        "all",
        "--source",
        str(tmp_path / "capture"),
        "--run-id",
        "small",
        "--target",
        str(tmp_path / "physical"),
        "--native-v21",
        str(tmp_path / "v21"),
        "--native-v30",
        str(tmp_path / "v30"),
        "--experiment",
        "budget-check",
        "--steps",
        "10",
        "--batch-size",
        "2",
        "--max-frames",
        "120",
    ]
    if smoke:
        argv.append("--smoke")
    generated = tmp_path / "outputs/pi05/small/pipeline.yaml"
    assert pi05.main(argv) == 0
    plan = json.loads(capsys.readouterr().out)
    expected = (1, 1) if smoke else (10, 2)
    assert (plan["steps"], plan["batch_size"]) == expected
    assert plan["max_frames"] == 120
    assert plan["config"] == str(generated)
    assert plan["experiment"] == "budget-check"
    assert not generated.parent.exists()
    runner.assert_not_called()

    output = generated.parent / ("smoke" if smoke else "full")
    model = output / "checkpoints" / str(expected[0]) / "pretrained_model"
    model.mkdir(parents=True)
    assert pi05.main([*argv, "--execute"]) == 0
    settings = pi05._settings(load_yaml(generated))
    recipe = build_lerobot_train_config(settings, smoke=smoke, output_dir=output)
    assert (recipe["steps"], recipe["batch_size"]) == expected
    assert recipe["job_name"] == "budget-check"
    assert settings["converted"] == tmp_path / "physical"
    assert settings["native_v21"] == tmp_path / "v21"
    assert settings["native_v30"] == tmp_path / "v30"
    inference_config = load_yaml(generated.with_name("inference.yaml"))
    assert inference_config["checkpoint"] == str(model)
    assert inference_config["dataset"]["root"] == str(tmp_path / "v30")
    commands = [entry.args[0] for entry in runner.call_args_list]
    assert [cmd[3] for cmd in commands] == ["convert", "norm", "config", "train"]
    for cmd in commands:
        assert cmd[4:7] == ["--config", str(generated), "--execute"]
        extra = ["--max-frames", "120"] if cmd[3] == "norm" else []
        if smoke and cmd[3] in {"config", "train"}:
            extra = ["--smoke"]
        assert cmd[7:] == extra

    with pytest.raises(SystemExit, match="already exists"):
        pi05.main([*argv, "--execute"])
    assert runner.call_count == 4


def test_norm_keeps_frame_limit_when_switching_interpreters(monkeypatch):
    monkeypatch.delenv("SLAI_PI05_REEXEC", raising=False)
    runner = Mock()
    monkeypatch.setattr(pi05.subprocess, "run", runner)
    argv = ["norm", "--execute", "--max-frames", "120"]
    assert pi05.main(argv) == 0
    assert runner.call_args.args[0][3:] == argv
    assert runner.call_args.kwargs["env"]["SLAI_PI05_REEXEC"] == "1"


@pytest.mark.parametrize("flag", ["--steps", "--max-frames", "--batch-size"])
def test_invalid_budget_does_not_launch_a_pipeline(monkeypatch, flag):
    runner = Mock()
    monkeypatch.setattr(pi05.subprocess, "run", runner)
    with pytest.raises(SystemExit) as exc:
        pi05.main(["all", "--execute", flag, "0"])
    assert exc.value.code == 2
    runner.assert_not_called()


@pytest.mark.parametrize("run_id", [".", ".."])
def test_run_id_must_identify_a_subdirectory(tmp_path, run_id):
    with pytest.raises(ValueError, match="run-id"):
        pi05._all_config(load_yaml("configs/pi05.yaml"), tmp_path, run_id)

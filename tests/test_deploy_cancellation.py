"""Inject the signal handler's event at device boundaries, without hardware or a model."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from slai_mi.apps import deploy_real as real
from slai_mi.apps import deploy_real_jax as jax
from slai_mi.policies import pi05_lerobot
from slai_mi.site_adapter import RealPolicyBridge


class StopProbe:
    def __init__(self, stage, occurrence=1):
        self.stage = stage
        self.occurrence = occurrence
        self.events = []

    @contextmanager
    def listen(self, stop):
        self.stop = stop
        yield

    def record(self, stage, result=None):
        self.events.append(stage)
        if stage == self.stage and self.events.count(stage) == self.occurrence:
            self.stop.set()
            self.events.append("stop")
        return result

    def write_twist(self, twist, *, acceleration, duration_s):
        assert acceleration == 0.5
        assert duration_s == pytest.approx(1 / 15)
        self.record("move" if np.any(twist) else "zero")


@pytest.mark.parametrize(
    ("stage", "occurrence", "armed", "moves", "hands"),
    [
        ("camera", 1, False, 0, 0),
        ("read", 2, False, 0, 0),  # The first reads validate the home position.
        ("positions", 2, False, 0, 0),
        ("observation", 1, False, 0, 0),
        ("infer", 1, False, 0, 0),
        ("select", 1, False, 0, 0),
        ("prepare", 1, False, 0, 0),
        ("arm", 1, True, 0, 0),
        ("read", 3, True, 0, 0),  # The policy bridge reads the pose again.
        ("move", 1, True, 1, 0),
        ("zero", 1, True, 1, 1),  # The pre-inference hold on the second step.
        ("infer", 2, True, 1, 1),
    ],
)
def test_lerobot_cancellation(monkeypatch, stage, occurrence, armed, moves, hands):
    probe = StopProbe(stage, occurrence)
    pose = {"tcp_pose": np.zeros(6), "joints": np.zeros(6)}
    session = Mock(
        supervisor=SimpleNamespace(armed=False),
        ur5_home_joints=np.zeros(6),
        wuji_home_joints=np.zeros(20),
        speed_settings=SimpleNamespace(translation=0.02, rotation=0.1),
        max_offset_m=0.1,
        max_rotation_rad=0.1,
        ur5_acceleration=0.5,
        control_period_s=1 / 15,
    )

    @contextmanager
    def lease(*, arm):
        assert not arm
        try:
            yield session
        finally:
            probe.record("release")

    @contextmanager
    def cameras(_hardware):
        try:
            yield SimpleNamespace(read=lambda **kw: probe.record("camera", {}))
        finally:
            probe.record("camera-close")

    def arm():
        session.supervisor.armed = True
        probe.record("arm")

    session.lease = lease
    session.arm = arm
    session.prepare_ur5_control = lambda: probe.record("prepare")
    session.read_ur5_state = lambda: probe.record("read", pose)
    session.read_wuji_positions = lambda: probe.record("positions", np.zeros(20))
    session.write_ur5_twist = probe.write_twist
    session.write_wuji_positions = lambda q: probe.record("hand")

    class Prediction:
        def __getitem__(self, index):
            return probe.record("select", np.full((1, 26), 0.001)[index])

    policy = SimpleNamespace(torch=None, infer=lambda batch: probe.record("infer", Prediction()))
    config = {"checkpoint": "fake", "dataset": {"root": "fake"}}
    task = {"task": {"instruction": "test"}}
    monkeypatch.setattr(real, "load_yaml", Mock(side_effect=[config, {}, task]))
    monkeypatch.setattr(real, "reexec_with_python", Mock(return_value=None))
    monkeypatch.setattr(real, "validate_real_hardware_config", Mock())
    monkeypatch.setattr(real, "StationSession", Mock(return_value=session))
    monkeypatch.setattr(real, "_cameras", cameras)
    monkeypatch.setattr(real, "_observation", lambda *args: probe.record("observation", {}))
    monkeypatch.setattr(real, "_SignalStop", probe.listen)
    monkeypatch.setattr(pi05_lerobot, "PI05Policy", Mock(return_value=policy))

    assert (
        real.main(
            [
                "--config",
                "fake",
                "--max-steps",
                "2",
                "--execute-real",
                "--confirm",
                "I_UNDERSTAND_REAL_ROBOT_MOTION",
            ]
        )
        == 0
    )
    events = probe.events
    assert events.count("arm") == int(armed)
    assert events.count("move") == moves
    assert events.count("hand") == hands
    assert events[events.index("stop") + 1 :] == (
        (["zero"] if armed else []) + ["release", "camera-close"]
    )


def test_already_cancelled_bridge_does_not_touch_the_session():
    session = Mock()
    bridge = RealPolicyBridge(session, None)
    stop = threading.Event()
    stop.set()
    assert bridge.apply(np.zeros(26), stop_event=stop) is None
    assert not session.mock_calls


@pytest.mark.parametrize(
    ("stage", "occurrence", "moves", "wrists"),
    [
        ("read", 3, 0, 0),  # After two preflight reads.
        ("dispatch", 1, 0, 0),
        ("move", 1, 1, 0),
        ("wrist", 1, 1, 1),
    ],
)
def test_jax_cancellation(monkeypatch, stage, occurrence, moves, wrists):
    probe = StopProbe(stage, occurrence)
    pose = {"tcp_pose": np.zeros(6), "tcp_speed": np.zeros(6)}
    driver = Mock()
    driver.read_state = lambda: probe.record("read", pose)
    driver.write_twist = probe.write_twist
    supervisor = Mock(armed=False)
    supervisor.arm = lambda: setattr(supervisor, "armed", True)
    supervisor.stop = lambda: probe.record("release")

    def dispatch(name, fn, *, check_after):
        assert name == "ur5" and not check_after
        if "stop" not in probe.events:
            probe.record("dispatch")
        fn()

    supervisor.call_with_peer_heartbeats = dispatch
    wrist = Mock()
    wrist.write = lambda q, period: probe.record("wrist", q)
    wrist.close = lambda: probe.record("wrist-close")
    hardware = {"ur5": {"host": "fake.invalid", "driver_python": "fake"}}
    task = {"control_profile_ref": "fake"}
    profile = {
        "motion": {
            "control_hz": 15,
            "translation_speed": 0.02,
            "rotation_speed": 0.1,
            "wrist_3_jog_speed": 0.1,
            "max_offset_mm": 10,
            "max_rotation_deg": 5,
            "acceleration": 0.5,
        }
    }
    monkeypatch.setattr(jax, "load_yaml", Mock(side_effect=[hardware, task, profile]))
    monkeypatch.setattr(jax, "UR5DriverProcess", Mock(return_value=driver))
    monkeypatch.setattr(jax, "HardwareProcessSupervisor", Mock(return_value=supervisor))
    monkeypatch.setattr(jax, "_WristOutput", Mock(return_value=wrist))
    monkeypatch.setattr(jax, "_SignalStop", probe.listen)
    result = {"actions": np.full((2, 8), 0.001), "observation": {"ur": {"tcp": np.zeros(6)}}}
    jax._execute(SimpleNamespace(hardware_config="fake", task="fake"), {}, result, 2)
    events = probe.events
    assert events.count("move") == moves
    assert events.count("wrist") == wrists
    assert events[events.index("stop") + 1 :] == ["zero", "read", "wrist-close", "release"]

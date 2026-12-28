"""Shared preflight for teleoperation and recording. No device initialization."""

from __future__ import annotations

from argparse import Namespace
from typing import Any

from slai_mi.runtime import StrategyProfile, StrategyProfileError, load_strategy_profile

from ._common import require_real_robot_confirmation


def prepare_station(
    args: Namespace, app: str, hardware: dict[str, Any], task: dict[str, Any], *, error_label: str
) -> tuple[StrategyProfile, dict[str, Any]]:
    """Confirm execution and validate the complete station before filtering devices."""
    require_real_robot_confirmation(args.execute_real, args.confirm)
    try:
        strategy = load_strategy_profile(args.strategy)
        strategy.validate_for(app, hardware=hardware, task=task, execute=args.execute_real)
        return strategy, strategy.configure_hardware(hardware)
    except StrategyProfileError as exc:
        raise SystemExit(f"{error_label} strategy failed: {exc}") from exc

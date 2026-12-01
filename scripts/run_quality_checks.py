"""Run local quality checks without leaving child processes behind."""

from __future__ import annotations

import argparse
import atexit
import os
import shutil
import signal
import subprocess
from collections.abc import Sequence

_active_process: subprocess.Popen[object] | None = None


def _tool_command(tool: str, arguments: Sequence[str]) -> list[str]:
    executable = shutil.which(tool)
    if executable is None:
        raise RuntimeError(f"{tool} is not installed in the active environment")
    return [executable, *arguments]


def _terminate_active_process() -> None:
    global _active_process
    process = _active_process
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    finally:
        _active_process = None


def _handle_signal(signum: int, _frame: object) -> None:
    _terminate_active_process()
    raise SystemExit(128 + signum)


def _run(command: Sequence[str], *, timeout_seconds: int) -> None:
    global _active_process
    print("running:", " ".join(command), flush=True)
    _active_process = subprocess.Popen(command, start_new_session=True)
    try:
        return_code = _active_process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as error:
        _terminate_active_process()
        raise RuntimeError(
            f"check exceeded its {timeout_seconds}-second limit and was terminated"
        ) from error
    finally:
        if _active_process is not None and _active_process.poll() is not None:
            _active_process = None
    if return_code:
        raise SystemExit(return_code)


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "checks",
        nargs="*",
        choices=("lint", "types", "tests"),
        default=None,
        help="Checks to run; defaults to lint, types and tests.",
    )
    parser.add_argument(
        "--type-timeout-seconds",
        type=int,
        default=300,
        help="Hard limit for Pyright; the project should finish far below this.",
    )
    args = parser.parse_args()
    if args.type_timeout_seconds < 1:
        parser.error("--type-timeout-seconds must be positive")

    checks = {
        "lint": (_tool_command("ruff", ("check", ".")), 120),
        "types": (_tool_command("pyright", ()), args.type_timeout_seconds),
        "tests": (_tool_command("pytest", ()), 600),
    }
    selected_checks = args.checks or ("lint", "types", "tests")
    for name in selected_checks:
        command, timeout_seconds = checks[name]
        _run(command, timeout_seconds=timeout_seconds)
    return 0


if __name__ == "__main__":
    atexit.register(_terminate_active_process)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    raise SystemExit(_main())

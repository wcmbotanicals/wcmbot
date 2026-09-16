"""Deployment guards (Wave 4): what the HF Spaces CPU install relies on.

The Space installs only the core deps (``requirements.txt``) and the release
sync runs on a bare runner, so two properties must hold beyond "the tests pass
in the dev env" (which has torch installed):

* the app boots and solves without importing any optional extra — checked in
  a fresh interpreter, since this process's ``sys.modules`` is polluted by
  other tests;
* the sync workflow's version step needs no project dependencies at all.

A clean core-deps-only install run of the non-browser suite lives in CI
(``.github/workflows/test.yml``, ``core-deps`` job).
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPTIONAL_MODULES = ("torch", "rembg", "onnxruntime")
RUNTIME_DEPS = ("numpy", "cv2", "gradio")


def _run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_app_boot_and_solve_import_no_optional_extras():
    case = "media/pieces/grass_puzzle/grass_piece_1.jpg"
    result = _run(
        f"""
import sys
from wcmbot.app.callbacks import AppRuntime, solve
from wcmbot.app.main import build_app, build_arg_parser
from wcmbot.templates import load_template_registry

build_app(build_arg_parser().parse_args([]))
runtime = AppRuntime(registry=load_template_registry())
(out,) = list(solve(runtime, {case!r}, "grass_puzzle", 0, False, True))
assert out[0].pieces[0].match is not None, "solve produced no match"
print(sorted(m for m in {OPTIONAL_MODULES!r} if m in sys.modules))
"""
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_hf_sync_version_step_needs_no_runtime_deps():
    workflow = (ROOT / ".github" / "workflows" / "hfsync.yml").read_text()
    match = re.search(r'VERSION=\$\(python -c "([^"]+)"\)', workflow)
    assert match, "hfsync.yml no longer resolves VERSION via `python -c`"
    blocked = ", ".join(f"{name!r}: None" for name in RUNTIME_DEPS)
    # A None entry in sys.modules makes that import raise ImportError.
    result = _run(f"import sys; sys.modules.update({{{blocked}}}); {match.group(1)}")
    assert result.returncode == 0, result.stderr
    # Any PEP 440 version: a shallow tagless checkout (CI) yields "0+unknown";
    # the sync job fetches full history, so it resolves the pushed tag.
    assert re.fullmatch(r"\d+(\.\d+)*(\+[\w.]+)?", result.stdout.strip())


def test_requirements_txt_mirrors_pyproject_dependencies():
    # The Space installs requirements.txt; pip/uv installs pyproject. One list,
    # spelled twice — keep the spellings identical (floors included).
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    reqs = [line for line in lines if line and not line.startswith("#")]
    assert sorted(reqs) == sorted(project["dependencies"])

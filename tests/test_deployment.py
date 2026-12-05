"""Deployment guards: what the HF Spaces CPU install relies on.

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

import csv
import json
import os
import re
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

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


def test_piece_fixtures_are_exactly_the_regression_corpus():
    expected: set[str] = set()
    with (ROOT / "eval" / "data" / "singles.csv").open(newline="") as handle:
        for case in csv.DictReader(handle):
            expected.add(f"media/pieces/{case['template_id']}/{case['piece']}")

    multipiece = json.loads(
        (ROOT / "eval" / "data" / "multipiece_expected.json").read_text()
    )
    expected.update(
        f"media/pieces/{multipiece['template_id']}/{name}"
        for name in multipiece["grids"]
    )
    # Tracked files, not the working tree: untracked OS debris (.DS_Store)
    # is neither shipped nor part of the corpus.
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "media/pieces"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    actual = {path for path in tracked.split("\0") if path}
    assert actual == expected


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


def test_hf_sync_does_not_execute_network_installer_with_secret_scope():
    workflow = (ROOT / ".github" / "workflows" / "hfsync.yml").read_text()
    assert "curl" not in workflow
    assert "raw.githubusercontent.com" not in workflow
    assert workflow.count("HF_TOKEN:") == 1
    assert workflow.index("HF_TOKEN:") > workflow.index("Push to Hugging Face Space")


def test_hf_sync_stores_binary_media_through_xet():
    # The Hub rejects binary files pushed as plain Git blobs ("Your push was
    # rejected because it contains binary files"), whatever their size; a
    # workflow rewrite once dropped Xet and would have failed the next release.
    workflow = (ROOT / ".github" / "workflows" / "hfsync.yml").read_text()
    assert "hf upload" in workflow
    assert "git push" not in workflow


def test_hf_sync_snapshot_tracks_every_binary_with_lfs(tmp_path):
    # The upload replaces the Space's .gitattributes with the snapshot's. The
    # Hub stores binaries as LFS/Xet pointers and the Space's checkout only
    # materializes paths tracked with filter=lfs, so an untracked binary
    # deploys as a pointer file (v0.10.0 crashed loading grass_puzzle.png).
    workflow = (ROOT / ".github" / "workflows" / "hfsync.yml").read_text()
    appended = re.findall(r"printf '%s\\n' '([^']+)' >> \.gitattributes", workflow)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    subprocess.run(["git", "init", "-q", str(snapshot)], check=True)
    (snapshot / ".gitattributes").write_text(
        (ROOT / ".gitattributes").read_text() + "".join(f"{r}\n" for r in appended)
    )
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode()
    binaries = []
    for path in filter(None, tracked.split("\0")):
        data = (ROOT / path).read_bytes()
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            binaries.append(path)
            continue
        if b"\0" in data:
            binaries.append(path)
    assert "media/templates/grass_puzzle.png" in binaries
    attrs = subprocess.run(
        ["git", "-c", "core.attributesFile=", "check-attr", "filter", "--", *binaries],
        cwd=snapshot,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    untracked = [line for line in attrs if not line.endswith(": filter: lfs")]
    assert not untracked, untracked


def test_wheel_contains_runtime_media(tmp_path):
    # Building needs the build backend, which the Space install (core deps
    # only — CI's core-deps job) does not have; the dev job runs this.
    pytest.importorskip("setuptools", reason="wheel builds need setuptools")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from setuptools import build_meta; "
            "build_meta.build_wheel(sys.argv[1])",
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    (wheel,) = tmp_path.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        extracted = tmp_path / "extracted"
        archive.extractall(extracted)
    for asset in (
        "media/muspan_logo.png",
        "media/templates/templates.json",
        "media/templates/grass_puzzle.png",
        "media/templates/maze_puzzle.png",
        "media/templates/santa_farm.png",
        "media/surveys/santa_farm/drone_photo_1.jpg",
        "media/surveys/santa_farm/drone_photo_2.jpg",
        "media/surveys/santa_farm/drone_photo_3.jpg",
    ):
        assert f"wcmbot/_runtime/{asset}" in names, asset
    env = {**os.environ, "PYTHONPATH": str(extracted)}
    smoke = subprocess.run(
        [
            sys.executable,
            "-c",
            "from wcmbot.app.ads import MUSPAN_LOGO_DATA_URI; "
            "from wcmbot.templates import load_template_registry; "
            "r=load_template_registry(); "
            "assert all(s.template_path.is_file() for s in r.templates.values()); "
            "assert all(p.is_file() for s in r.templates.values() "
            "for p in s.example_photos); "
            "assert MUSPAN_LOGO_DATA_URI.startswith('data:image/png;base64,')",
        ],
        cwd=extracted,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert smoke.returncode == 0, smoke.stderr


def test_docker_context_excludes_local_and_nonruntime_data():
    rules = [
        line
        for line in (ROOT / ".dockerignore").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert rules[0] == "**"
    assert {rule for rule in rules if rule.startswith("!")} == {
        "!Dockerfile",
        "!MANIFEST.in",
        "!LICENSE",
        "!README.md",
        "!app.py",
        "!pyproject.toml",
        "!requirements.txt",
        "!setup.py",
        "!versioneer.py",
        "!wcmbot/",
        "!wcmbot/**",
        "!media/",
        "!media/muspan_logo.png",
        "!media/templates/",
        "!media/templates/templates.json",
        "!media/templates/grass_puzzle.png",
        "!media/templates/maze_puzzle.png",
        "!media/templates/santa_farm.png",
        "!media/surveys/",
        "!media/surveys/santa_farm/",
        "!media/surveys/santa_farm/drone_photo_1.jpg",
        "!media/surveys/santa_farm/drone_photo_2.jpg",
        "!media/surveys/santa_farm/drone_photo_3.jpg",
    }
    assert set(rules) - {rule for rule in rules if rule.startswith("!")} == {
        "**",
        "**/__pycache__/",
        "**/*.py[cod]",
    }


def test_requirements_txt_mirrors_pyproject_dependencies():
    # The Space installs requirements.txt; pip/uv installs pyproject. One list,
    # spelled twice — keep the spellings identical (floors included).
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    reqs = [line for line in lines if line and not line.startswith("#")]
    assert sorted(reqs) == sorted(project["dependencies"])

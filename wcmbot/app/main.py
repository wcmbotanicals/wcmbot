"""App entry point: ``python -m wcmbot.app.main`` (or the root ``app.py`` shim
for HuggingFace Spaces).

CLI flags are the only tuning channel (no env vars): ``--accessible`` binds
the LAN, ``--gpu`` selects the Torch backend — the parity-checked GPU seam,
which is currently *slower* than the OpenCV CPU path (measured:
2.5 s/piece on MPS vs 0.8 s CPU); it exists for future GPU deployments.
"""

from __future__ import annotations

import argparse

import gradio as gr
import pillow_heif

from ..templates import load_template_registry
from .callbacks import MAX_UPLOAD_BYTES, AppRuntime
from .interface import STATE_SESSION_CAPACITY, build_interface


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the WCMBot Gradio app.")
    parser.add_argument(
        "--accessible",
        action="store_true",
        help="Make the app accessible over the local network (bind 0.0.0.0).",
    )
    parser.add_argument(
        "--templates",
        nargs="+",
        metavar="ID",
        help=(
            "Offer only these registry templates (by id), e.g. "
            "`--templates santa_farm` for a survey-only app. Default: every "
            "registered template."
        ),
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help=(
            "Use the Torch correlation backend (CUDA/MPS). Parity-checked "
            "against the OpenCV CPU reference but measured slower on current "
            "hardware — this is the GPU seam, not a speed switch."
        ),
    )
    return parser


def _assert_torch_accel_available() -> None:
    """Fail fast (and clearly) at launch when --gpu cannot work, instead of at
    the first solve."""
    try:
        import torch  # noqa: PLC0415 - optional dependency, only under --gpu
    except ImportError as exc:
        raise SystemExit(
            "--gpu requires torch; install the optional 'gpu' extra "
            '(uv sync --extra gpu / pip install -e ".[gpu]").'
        ) from exc
    if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        raise SystemExit("--gpu requested but no CUDA/MPS device is available.")


def build_app(args: argparse.Namespace) -> gr.Blocks:
    """The app ``main`` launches, assembled from parsed CLI args (the browser
    smoke boots exactly this, minus the blocking launch)."""
    # Gradio opens every upload with Pillow before the solve sees its path;
    # without the HEIF opener an iPhone HEIC photo dies there as a bare
    # "Error". The solve itself decodes it via ``imaging.load_bgr``.
    pillow_heif.register_heif_opener()
    extra_overrides: dict[str, object] | None = None
    if args.gpu:
        _assert_torch_accel_available()
        extra_overrides = {"backend": "torch"}
    registry = load_template_registry()
    if args.templates:
        registry = registry.subset(args.templates)
    runtime = AppRuntime(registry=registry, extra_overrides=extra_overrides)
    return build_interface(runtime)


def launch_kwargs(args: argparse.Namespace) -> dict[str, object]:
    """``Blocks.launch`` keyword arguments for parsed CLI args (Gradio 6: the
    theme is a launch parameter)."""
    kwargs: dict[str, object] = {
        "theme": gr.themes.Soft(),
        "max_file_size": MAX_UPLOAD_BYTES,
        "max_threads": 4,
        "state_session_capacity": STATE_SESSION_CAPACITY,
        "show_error": False,
        "enable_monitoring": False,
    }
    if args.accessible:
        kwargs["server_name"] = "0.0.0.0"
    return kwargs


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    build_app(args).launch(**launch_kwargs(args))


if __name__ == "__main__":
    main()

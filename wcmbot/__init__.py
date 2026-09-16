"""wcmbot — match a jigsaw-piece photo to its (row, col, rotation) in a template.

Public API re-exports (signatures evolve freely; see ``pipeline``). Importing
the package pulls in the core deps (numpy, OpenCV); only the optional extras
(torch, rembg) import lazily, at their config-selected call sites — so a
core-deps install (the HF Space) never needs them (tests/test_deployment.py).
"""

from . import _version
from .config import (
    GridCalibration,
    MatcherConfig,
    SegmentationConfig,
    build_matcher_config,
)
from .payload import Match, MatchPayload, PreparedTemplate, format_match_summary
from .pipeline import (
    find_piece,
    find_piece_in_template,
    prepare_template,
)
from .templates import (
    TemplateRegistry,
    TemplateSpec,
    config_for_spec,
    load_template_registry,
)
from .viz import render_primary_views

__version__ = _version.get_versions()["version"]

__all__ = [
    "__version__",
    "MatcherConfig",
    "SegmentationConfig",
    "GridCalibration",
    "build_matcher_config",
    "Match",
    "MatchPayload",
    "PreparedTemplate",
    "format_match_summary",
    "prepare_template",
    "find_piece",
    "find_piece_in_template",
    "render_primary_views",
    "TemplateRegistry",
    "TemplateSpec",
    "config_for_spec",
    "load_template_registry",
]

"""wcmbot — match a jigsaw-piece photo to its (row, col, rotation) in a template.

Public API re-exports (stable signatures so the app + gate stay simple). Heavy
submodules import lazily within ``pipeline``/``matching`` to keep import light on
HF CPU.
"""

from . import _version
from .config import MatcherConfig, SegmentationConfig, build_matcher_config
from .payload import Match, MatchPayload, format_match_summary
from .pipeline import (
    find_piece_in_template,
    find_piece_in_template_bgr,
    render_primary_views,
)
from .templates import (
    TemplateRegistry,
    TemplateSpec,
    config_for_spec,
    load_template_registry,
)

__version__ = _version.get_versions()["version"]

__all__ = [
    "__version__",
    "MatcherConfig",
    "SegmentationConfig",
    "build_matcher_config",
    "Match",
    "MatchPayload",
    "format_match_summary",
    "find_piece_in_template",
    "find_piece_in_template_bgr",
    "render_primary_views",
    "TemplateRegistry",
    "TemplateSpec",
    "config_for_spec",
    "load_template_registry",
]

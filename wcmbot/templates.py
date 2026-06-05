"""Template registry.

Ported from the legacy ``template_settings.py`` (clean code, reused as-is), but
abstracted so runtime/arbitrary uploads can slot in later: anything that yields a
``TemplateSpec`` works, the JSON file is just the default source.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import MatcherConfig, build_matcher_config

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_CONFIG_PATH = BASE_DIR / "media" / "templates" / "templates.json"


@dataclass(frozen=True, slots=True)
class TemplateSpec:
    template_id: str
    label: str
    template_path: Path
    rows: int
    cols: int
    crop_x: int = 0
    crop_y: int = 0
    default_rotation: int = 0
    # Wave-3 app UI default only. The pipeline/harness no longer take an
    # ``auto_align`` param (deskew is intrinsic to ``normalize``), so this is a
    # UI-state vestige pending the Wave-3 deskew-control redesign.
    auto_align_default: bool = True
    export_width_cm: float = 66.0
    piece_dirs: tuple[Path, ...] = field(default_factory=tuple)
    matcher_overrides: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TemplateRegistry:
    templates: dict[str, TemplateSpec]
    default_template_id: str

    def choices(self) -> list[tuple[str, str]]:
        return [(spec.label, spec.template_id) for spec in self.templates.values()]

    def get(self, template_id: str) -> TemplateSpec:
        return self.templates.get(template_id, self.templates[self.default_template_id])


def _resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path


def load_template_registry(
    config_path: Path = TEMPLATE_CONFIG_PATH,
) -> TemplateRegistry:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Template config not found at {config_path}. "
            "Please add a templates.json file."
        )
    data = json.loads(config_path.read_text(encoding="utf-8"))
    default_id = data.get("default_template")
    templates_data = data.get("templates", [])
    if not templates_data:
        raise ValueError("Template config must include a non-empty templates list.")

    templates: dict[str, TemplateSpec] = {}
    for entry in templates_data:
        template_id = entry["id"]
        templates[template_id] = TemplateSpec(
            template_id=template_id,
            label=entry.get("label", template_id),
            template_path=_resolve_path(entry["template_path"]),
            rows=int(entry["rows"]),
            cols=int(entry["cols"]),
            crop_x=int(entry.get("crop_x", 0)),
            crop_y=int(entry.get("crop_y", 0)),
            default_rotation=int(entry.get("default_rotation", 0)),
            auto_align_default=bool(entry.get("auto_align_default", True)),
            export_width_cm=float(entry.get("export_width_cm", 66.0)),
            piece_dirs=tuple(_resolve_path(p) for p in entry.get("piece_dirs", [])),
            matcher_overrides=entry.get("matcher_overrides", {}) or {},
        )

    if default_id is None or default_id not in templates:
        default_id = templates_data[0]["id"]

    return TemplateRegistry(templates=templates, default_template_id=default_id)


def config_for_spec(spec: TemplateSpec) -> MatcherConfig:
    """Build the ``MatcherConfig`` for a template spec (grid + border crop +
    per-template overrides). The single registry->config builder — the app, the
    eval harness, and the gate tests all call this instead of re-spelling the
    ``{rows, cols, crop_x, crop_y, **overrides}`` merge.
    """
    return build_matcher_config(
        {
            "rows": spec.rows,
            "cols": spec.cols,
            "crop_x": spec.crop_x,
            "crop_y": spec.crop_y,
            **spec.matcher_overrides,
        }
    )

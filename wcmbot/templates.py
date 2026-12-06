"""Template registry.

Abstracted so runtime/arbitrary uploads can slot in later: anything that yields a
``TemplateSpec`` works, the JSON file is just the default source.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import MatcherConfig, build_matcher_config
from .geometry import TEMPLATE_ROTATIONS
from .survey import SurveyConfig

# "jigsaw": a puzzle template with a piece grid. "survey": an overhead map on which
# close-up photos are placed (see ``wcmbot.survey``); it has no grid and declares
# ground resolutions.
TEMPLATE_KINDS = ("jigsaw", "survey")

_SOURCE_BASE_DIR = Path(__file__).resolve().parent.parent
# Source/editable installs keep assets beside the checkout. setup.py copies
# the four runtime assets under the package for relocatable wheel installs.
_WHEEL_BASE_DIR = Path(__file__).resolve().parent / "_runtime"
BASE_DIR = (
    _SOURCE_BASE_DIR
    if (_SOURCE_BASE_DIR / "media" / "templates" / "templates.json").is_file()
    else _WHEEL_BASE_DIR
)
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
    export_width_cm: float = 66.0
    piece_dirs: tuple[Path, ...] = field(default_factory=tuple)
    matcher_overrides: dict[str, object] = field(default_factory=dict)
    kind: str = "jigsaw"
    # Survey templates only: metres per pixel of the map and of the photos placed on it
    # (the photos' as one value, or a (min, max) range for different flying heights).
    gsd_m_per_px: float | None = None
    photo_gsd_m_per_px: float | tuple[float, float] | None = None
    example_photos: tuple[Path, ...] = field(default_factory=tuple)

    @property
    def survey(self) -> SurveyConfig:
        """The survey config of a survey template (raises for a jigsaw template)."""
        if self.kind != "survey":
            raise ValueError(f"Template {self.template_id!r} is not a survey template")
        assert self.gsd_m_per_px is not None and self.photo_gsd_m_per_px is not None
        return SurveyConfig(
            gsd_m_per_px=self.gsd_m_per_px, photo_gsd_m_per_px=self.photo_gsd_m_per_px
        )


@dataclass(frozen=True, slots=True)
class TemplateRegistry:
    templates: dict[str, TemplateSpec]
    default_template_id: str

    def choices(self) -> list[tuple[str, str]]:
        return [(spec.label, spec.template_id) for spec in self.templates.values()]

    def get(self, template_id: str) -> TemplateSpec:
        """Look up a template by id. Unknown ids raise — silently substituting
        the default template would be a hidden fallback (no-fallbacks principle)."""
        try:
            return self.templates[template_id]
        except KeyError:
            raise KeyError(
                f"Unknown template id: {template_id!r} "
                f"(registered: {sorted(self.templates)})"
            ) from None

    def subset(self, template_ids: list[str] | tuple[str, ...]) -> TemplateRegistry:
        """A registry offering only ``template_ids`` (in that order).

        The default is kept if offered, otherwise the first id becomes the default.
        Unknown ids raise."""
        if not template_ids:
            raise ValueError("subset needs at least one template id")
        templates = {tid: self.get(tid) for tid in template_ids}
        default = (
            self.default_template_id
            if self.default_template_id in templates
            else next(iter(templates))
        )
        return TemplateRegistry(templates=templates, default_template_id=default)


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
        default_rotation = int(entry.get("default_rotation", 0))
        if default_rotation not in TEMPLATE_ROTATIONS:
            raise ValueError(
                f"Template {template_id!r}: default_rotation must be one of "
                f"{TEMPLATE_ROTATIONS}, got {default_rotation}"
            )
        kind = entry.get("kind", "jigsaw")
        if kind not in TEMPLATE_KINDS:
            raise ValueError(
                f"Template {template_id!r}: kind must be one of {TEMPLATE_KINDS}, "
                f"got {kind!r}"
            )
        survey_fields: dict[str, object] = {}
        if kind == "survey":
            if default_rotation != 0:
                raise ValueError(
                    f"Survey template {template_id!r}: default_rotation must be 0"
                )
            for key in ("gsd_m_per_px", "photo_gsd_m_per_px"):
                if key not in entry:
                    raise ValueError(
                        f"Survey template {template_id!r} must declare {key}"
                    )
                value = entry[key]
                survey_fields[key] = tuple(value) if isinstance(value, list) else value
            # Validate the values once, at load, and keep them as normalised there.
            survey_cfg = SurveyConfig(**survey_fields)
            survey_fields["gsd_m_per_px"] = survey_cfg.gsd_m_per_px
            survey_fields["photo_gsd_m_per_px"] = survey_cfg.photo_gsd_m_per_px
            survey_fields["example_photos"] = tuple(
                _resolve_path(p) for p in entry.get("example_photos", [])
            )
        templates[template_id] = TemplateSpec(
            template_id=template_id,
            label=entry.get("label", template_id),
            template_path=_resolve_path(entry["template_path"]),
            # A survey map has no piece grid: register it as a single cell.
            rows=int(entry["rows"]) if kind == "jigsaw" else int(entry.get("rows", 1)),
            cols=int(entry["cols"]) if kind == "jigsaw" else int(entry.get("cols", 1)),
            crop_x=int(entry.get("crop_x", 0)),
            crop_y=int(entry.get("crop_y", 0)),
            default_rotation=default_rotation,
            export_width_cm=float(entry.get("export_width_cm", 66.0)),
            piece_dirs=tuple(_resolve_path(p) for p in entry.get("piece_dirs", [])),
            matcher_overrides=entry.get("matcher_overrides", {}) or {},
            kind=kind,
            **survey_fields,
        )

    if default_id is None or default_id not in templates:
        raise ValueError(
            f"Template config default_template={default_id!r} is missing or not a "
            f"registered template id (registered: {sorted(templates)}) — fix the "
            "config; the registry does not silently substitute another template."
        )

    return TemplateRegistry(templates=templates, default_template_id=default_id)


def config_for_spec(
    spec: TemplateSpec, extra_overrides: dict[str, object] | None = None
) -> MatcherConfig:
    """Build the ``MatcherConfig`` for a template spec (grid + border crop +
    per-template overrides). The single registry->config builder — the app, the
    eval harness, and the gate tests all call this instead of re-spelling the
    ``{rows, cols, crop_x, crop_y, **overrides}`` merge. ``extra_overrides``
    layer on top of the spec's (the harness's sweep channel); unknown
    keys raise as usual.
    """
    return build_matcher_config(
        {
            "rows": spec.rows,
            "cols": spec.cols,
            "crop_x": spec.crop_x,
            "crop_y": spec.crop_y,
            **spec.matcher_overrides,
            **(extra_overrides or {}),
        }
    )

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(slots=True)
class BuildSettings:
    batch_size: int = 32
    fixed_window_words: int = 220
    fixed_overlap_words: int = 40
    structural_max_section_words: int = 260
    structural_overlap_words: int = 30

    def to_dict(self) -> dict[str, int]:
        return {
            "batch_size": self.batch_size,
            "fixed_window_words": self.fixed_window_words,
            "fixed_overlap_words": self.fixed_overlap_words,
            "structural_max_section_words": self.structural_max_section_words,
            "structural_overlap_words": self.structural_overlap_words,
        }


def build_settings_from_mapping(
    payload: Mapping[str, Any] | None,
    *,
    defaults: BuildSettings | None = None,
) -> BuildSettings:
    defaults = defaults or BuildSettings()
    payload = payload or {}
    return BuildSettings(
        batch_size=_coerce_int(payload.get("batch_size", defaults.batch_size), "batch_size"),
        fixed_window_words=_coerce_int(
            payload.get("fixed_window_words", defaults.fixed_window_words),
            "fixed_window_words",
        ),
        fixed_overlap_words=_coerce_int(
            payload.get("fixed_overlap_words", defaults.fixed_overlap_words),
            "fixed_overlap_words",
        ),
        structural_max_section_words=_coerce_int(
            payload.get("structural_max_section_words", defaults.structural_max_section_words),
            "structural_max_section_words",
        ),
        structural_overlap_words=_coerce_int(
            payload.get("structural_overlap_words", defaults.structural_overlap_words),
            "structural_overlap_words",
        ),
    )


def validate_build_settings(settings: BuildSettings) -> None:
    checks = [
        ("batch_size", settings.batch_size > 0, "batch_size must be greater than 0"),
        (
            "fixed_window_words",
            settings.fixed_window_words > 0,
            "fixed_window_words must be greater than 0",
        ),
        (
            "fixed_overlap_words",
            settings.fixed_overlap_words >= 0,
            "fixed_overlap_words must be greater than or equal to 0",
        ),
        (
            "fixed_overlap_words",
            settings.fixed_overlap_words < settings.fixed_window_words,
            "fixed_overlap_words must be smaller than fixed_window_words",
        ),
        (
            "structural_max_section_words",
            settings.structural_max_section_words > 0,
            "structural_max_section_words must be greater than 0",
        ),
        (
            "structural_overlap_words",
            settings.structural_overlap_words >= 0,
            "structural_overlap_words must be greater than or equal to 0",
        ),
        (
            "structural_overlap_words",
            settings.structural_overlap_words < settings.structural_max_section_words,
            "structural_overlap_words must be smaller than structural_max_section_words",
        ),
    ]
    for field_name, condition, message in checks:
        if not condition:
            raise ValueError(f"{field_name}: {message}")


def _coerce_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError(f"{field_name} must be an integer")

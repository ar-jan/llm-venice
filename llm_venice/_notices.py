"""Shared notice types and rendering helpers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from .results import ModelDeprecation


NoticeLevel = Literal["info", "warning"]


@dataclass(frozen=True)
class VeniceNotice:
    """Structured non-fatal notice returned to callers."""

    level: NoticeLevel
    message: str


def render_notice(notice: VeniceNotice) -> str:
    """Render a notice as user-facing text."""
    return f"{notice.level.capitalize()}: {notice.message}"


def render_notices(notices: Sequence[VeniceNotice]) -> list[str]:
    """Render multiple notices as user-facing text."""
    return [render_notice(notice) for notice in notices]


def deprecation_message(
    name: str, deprecation: ModelDeprecation, *, replacement_prefix: str = ""
) -> str:
    """Format a model deprecation warning from Venice response headers."""
    if deprecation.deprecated:
        message = f"{name} is deprecated"
        if deprecation.date:
            message += f" ({deprecation.date})"
    elif deprecation.date:
        message = f"{name} is scheduled for deprecation on {deprecation.date}"
    elif deprecation.warning:
        message = f"{name} is scheduled for deprecation"
    else:
        message = f"{name} is deprecated"
    if deprecation.warning:
        message += f": {deprecation.warning}"
    if deprecation.replacement:
        replacement = deprecation.replacement.removeprefix("venice/")
        message += f"; use {replacement_prefix}{replacement} instead"
    return message


def catalog_deprecation_message(
    name: str, model_spec: Any, *, replacement_prefix: str = ""
) -> str | None:
    """Format a model deprecation warning from a cached catalog ``model_spec``."""
    deprecation = (
        cast(Mapping[str, Any], model_spec).get("deprecation")
        if isinstance(model_spec, Mapping)
        else None
    )
    if not isinstance(deprecation, Mapping) or not deprecation:
        return None
    message = f"{name} is deprecated"
    replacement: Any = cast(Mapping[str, Any], deprecation).get("replacementModelId")
    if isinstance(replacement, str) and replacement:
        message += f"; use {replacement_prefix}{replacement.removeprefix('venice/')} instead"
    return message

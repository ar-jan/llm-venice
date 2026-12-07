"""Shared notice types and rendering helpers."""

from dataclasses import dataclass
from typing import Literal, Sequence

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

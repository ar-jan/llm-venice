"""CLI helpers for non-fatal notices."""

from collections.abc import Sequence

import click

from llm_venice._notices import VeniceNotice, catalog_deprecation_message, render_notice
from llm_venice.cli.output import clean_text
from llm_venice.types import ModelInfo


def emit_cli_notices(notices: Sequence[VeniceNotice]) -> None:
    """Emit non-fatal notices to stderr via Click."""
    for notice in notices:
        click.echo(render_notice(notice), err=True)


def catalog_model_notices(entry: ModelInfo, expected_type: str) -> list[VeniceNotice]:
    """Return advisory notices for a cached catalog entry's type and deprecation."""
    notices: list[VeniceNotice] = []
    display_id = clean_text(entry["id"], single_line=True)
    if entry["type"] != expected_type:
        notices.append(
            VeniceNotice(
                "warning",
                f"{display_id} is listed as type "
                f"{clean_text(entry['type'], single_line=True)!r} in the catalog, "
                f"not {expected_type!r}",
            )
        )
    deprecation = catalog_deprecation_message(display_id, entry.get("model_spec"))
    if deprecation is not None:
        notices.append(VeniceNotice("warning", clean_text(deprecation, single_line=True)))
    return notices

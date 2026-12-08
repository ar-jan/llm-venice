"""Shared CLI error helpers."""

from collections.abc import Mapping
import re
from typing import NoReturn

import click
from pydantic import ValidationError


def handle_cli_error(error: Exception) -> NoReturn:
    """Convert known errors into a ClickException with a clean message."""
    raise click.ClickException(str(error)) from error


def usage_error(exc: ValidationError, flags: Mapping[str, str] | None = None) -> click.UsageError:
    """Name each invalid field by its flag (``flags``, else ``--field-name``).

    A check across several options has no field, so its message is shown with the
    field names in ``flags`` replaced by their flags.
    """
    mapping = flags or {}
    messages = []
    for error in exc.errors():
        detail = str(error.get("ctx", {}).get("error") or error["msg"])
        if not error["loc"]:
            for field, flag in mapping.items():
                detail = re.sub(rf"\b{re.escape(field)}\b", flag, detail)
            messages.append(detail)
            continue
        field = str(error["loc"][0])
        flag = mapping.get(field, f"--{field.replace('_', '-')}")
        messages.append(f"Invalid value for {flag}: {detail}")
    return click.UsageError("\n".join(messages))

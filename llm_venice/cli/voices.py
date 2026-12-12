"""Voice cloning command for Venice CLI."""

import json
from pathlib import Path
from typing import Any, cast

import click
from pydantic import ValidationError

from llm_venice._endpoints import detect_audio_container
from llm_venice._notices import VeniceNotice
from llm_venice.catalog import load_catalog
from llm_venice.client import VeniceClient
from llm_venice.errors import VeniceError
from llm_venice.models._common import normalize_model_id
from llm_venice.cli.errors import handle_cli_error, usage_error
from llm_venice.cli.notices import emit_cli_notices
from llm_venice.cli.output import clean_text


def _check_voice_clone_catalog(model_id: str, audio_file: Path) -> list[VeniceNotice]:
    """Check catalog voice_cloning metadata when present; return advisory notices."""
    catalog = load_catalog() or []
    entry = next((item for item in catalog if item.get("id") == model_id), None)
    if entry is None:
        return []
    notices: list[VeniceNotice] = []
    safe_model = clean_text(model_id, single_line=True)
    model_type = entry.get("type")
    if model_type != "tts":
        notices.append(
            VeniceNotice(
                "warning",
                f"{safe_model} is listed as type "
                f"{clean_text(str(model_type), single_line=True)!r} in the catalog, not 'tts'",
            )
        )
    raw_spec: Any = entry.get("model_spec")
    spec: dict[str, Any] = cast(dict[str, Any], raw_spec) if isinstance(raw_spec, dict) else {}
    deprecation = spec.get("deprecation")
    if isinstance(deprecation, dict) and deprecation:
        message = f"{safe_model} is deprecated"
        replacement: Any = cast(dict[str, Any], deprecation).get("replacementModelId")
        if isinstance(replacement, str) and replacement:
            message += (
                f"; use {clean_text(normalize_model_id(replacement), single_line=True)} instead"
            )
        notices.append(VeniceNotice("warning", message))

    voice_cloning: Any = spec.get("voice_cloning")
    if isinstance(voice_cloning, dict):
        vc = cast(dict[str, Any], voice_cloning)
        raw_formats: Any = vc.get("accepted_formats")
        if isinstance(raw_formats, list) and raw_formats:
            accepted = [
                str(fmt).lower()
                for fmt in cast(list[Any], raw_formats)
                if isinstance(fmt, str) and fmt
            ]
            ext = audio_file.suffix.lower()
            prefix = b""
            if not ext:
                try:
                    with audio_file.open("rb") as handle:
                        prefix = handle.read(16)
                except OSError:
                    prefix = b""
            container = detect_audio_container(audio_file.name, prefix)
            if container and accepted and container not in accepted:
                label = ext or container
                allowed = ", ".join(clean_text(fmt, single_line=True) for fmt in accepted)
                raise click.UsageError(
                    f"{safe_model} does not accept {label!r} audio samples for voice cloning; "
                    f"accepted formats: {allowed}"
                )
    elif model_type == "tts":
        notices.append(
            VeniceNotice(
                "warning",
                f"{safe_model} does not advertise voice cloning support in the cached catalog",
            )
        )
    return notices


def create_voice_clone_command():
    """
    Create the voice-clone command.

    Returns:
        Click command for cloning a voice from an audio sample
    """

    @click.command(name="voice-clone")
    @click.argument(
        "audio_file", type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path)
    )
    @click.option(
        "-m",
        "--model",
        required=True,
        help="TTS model ID to pair the cloned voice with (e.g. tts-chatterbox-hd)",
    )
    @click.option("--json", "as_json", is_flag=True, help="Output the JSON response")
    def voice_clone(audio_file, model, as_json):
        """Clone a voice from an audio sample and print its handle.

        Uses Venice's /audio/voices endpoint and returns a vv_<id> voice handle
        that works as --voice with `llm venice tts` or `-o voice` on the same
        TTS model. Handles expire automatically after the model's retention
        window (currently 7 days). Each request is billed.

        \b
        Example:
          VOICE=$(llm venice voice-clone sample.wav -m tts-chatterbox-hd)
          llm venice tts "Hello in my voice" -m tts-chatterbox-hd --voice "$VOICE" -o out.mp3
        """
        model_id = normalize_model_id(model)
        notices = _check_voice_clone_catalog(model_id, audio_file)
        emit_cli_notices(notices)
        try:
            with VeniceClient() as client:
                result = client.create_voice(audio_file, model=model_id)
        except ValidationError as exc:
            raise usage_error(exc, {"model": "--model"}) from exc
        except (VeniceError, ValueError, OSError) as e:
            handle_cli_error(e)
        if as_json:
            click.echo(json.dumps(result, indent=2))
        else:
            click.echo(clean_text(result["id"], single_line=True))

    return voice_clone

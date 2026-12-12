"""Audio transcription (STT/ASR) command for Venice CLI."""

import json
from pathlib import Path
from typing import Any, cast, get_args

import click
from pydantic import ValidationError

from llm_venice._endpoints import DEFAULT_TRANSCRIPTION_MODEL
from llm_venice._notices import VeniceNotice
from llm_venice.catalog import load_catalog
from llm_venice.client import VeniceClient
from llm_venice.errors import VeniceError
from llm_venice.models._common import normalize_model_id
from llm_venice.cli.errors import handle_cli_error, usage_error
from llm_venice.cli.notices import emit_cli_notices
from llm_venice.cli.output import clean_text
from llm_venice.types import TranscriptionFormat


def _resolve_asr_model(requested: str | None) -> tuple[str, list[VeniceNotice]]:
    """Pick the ASR model ID and gather any catalog warnings for it."""
    catalog = load_catalog() or []
    notices: list[VeniceNotice] = []
    if requested is not None:
        model_id = normalize_model_id(requested)
        entry = next((item for item in catalog if item.get("id") == model_id), None)
    else:
        entry = next(
            (
                item
                for item in catalog
                if item.get("type") == "asr"
                and (item.get("model_spec") or {}).get("offline") is not True
            ),
            None,
        )
        model_id = entry["id"] if entry is not None else DEFAULT_TRANSCRIPTION_MODEL

    if entry is not None:
        model_type = entry.get("type")
        if model_type != "asr":
            notices.append(
                VeniceNotice(
                    "warning",
                    f"{clean_text(model_id, single_line=True)} is listed as type "
                    f"{clean_text(str(model_type), single_line=True)!r} in the catalog, not 'asr'",
                )
            )
        spec = entry.get("model_spec")
        deprecation = spec.get("deprecation") if isinstance(spec, dict) else None
        if isinstance(deprecation, dict) and deprecation:
            message = f"{clean_text(model_id, single_line=True)} is deprecated"
            replacement: Any = cast(dict[str, Any], deprecation).get("replacementModelId")
            if isinstance(replacement, str) and replacement:
                message += (
                    f"; use {clean_text(normalize_model_id(replacement), single_line=True)} instead"
                )
            notices.append(VeniceNotice("warning", message))
    return model_id, notices


def create_transcribe_command():
    """
    Create the transcribe command.

    Returns:
        Click command for transcribing audio files
    """

    @click.command(name="transcribe")
    @click.argument(
        "audio_file", type=click.Path(exists=True, dir_okay=False, readable=True, path_type=Path)
    )
    @click.option(
        "-m",
        "--model",
        help=(
            "ASR model ID (catalog type 'asr'); defaults to the first online ASR model "
            f"or {DEFAULT_TRANSCRIPTION_MODEL}"
        ),
    )
    @click.option(
        "--language",
        help="ISO 639-1 language hint (e.g. 'en', 'es'); auto-detected when omitted",
    )
    @click.option(
        "--timestamps",
        is_flag=True,
        default=None,
        help="Request word/segment timestamps (selects --format json when --format is omitted)",
    )
    @click.option(
        "--format",
        "response_format",
        type=click.Choice(get_args(TranscriptionFormat)),
        default=None,
        help="text prints the transcript (default); json adds duration and timestamps",
    )
    def transcribe(audio_file, model, language, timestamps, response_format):
        """Transcribe an audio file to text with Venice.

        Uses Venice's /audio/transcriptions endpoint, supporting WAV, FLAC, M4A,
        AAC, MP4, MP3, OGG and WebM audio. Each request is billed by audio duration.

        \b
        Example:
          llm venice transcribe meeting.wav
          llm venice transcribe note.m4a -m openai/whisper-large-v3 --language en --timestamps
        """
        if timestamps and response_format == "text":
            raise click.UsageError("--timestamps requires --format json")
        effective_format = response_format or ("json" if timestamps else "text")
        model_id, notices = _resolve_asr_model(model)
        emit_cli_notices(notices)
        flags = {
            "model": "--model",
            "language": "--language",
            "response_format": "--format",
        }
        try:
            with VeniceClient() as client:
                result = client.transcribe_audio(
                    audio_file,
                    model=model_id,
                    response_format=effective_format,
                    timestamps=timestamps,
                    language=language,
                )
        except ValidationError as exc:
            raise usage_error(exc, flags) from exc
        except (VeniceError, ValueError, OSError) as e:
            handle_cli_error(e)
        if isinstance(result, str):
            cleaned = clean_text(result, strip=False)
            click.echo(cleaned, nl=bool(cleaned) and not cleaned.endswith("\n"))
        else:
            click.echo(json.dumps(result, indent=2))

    return transcribe

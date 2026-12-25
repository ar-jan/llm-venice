"""Voice cloning command for Venice CLI."""

import json
from pathlib import Path

import click
from pydantic import ValidationError

from llm_venice._endpoints import AUDIO_SNIFF_BYTES, detect_audio_container
from llm_venice._notices import VeniceNotice
from llm_venice.catalog import load_catalog
from llm_venice.client import VeniceClient
from llm_venice.errors import VeniceError
from llm_venice.models._common import normalize_model_id
from llm_venice.cli.errors import handle_cli_error, usage_error
from llm_venice.cli.notices import catalog_model_notices, emit_cli_notices
from llm_venice.cli.output import clean_text


def _read_magic_prefix(audio_file: Path) -> bytes:
    """Read enough leading bytes to sniff audio headers on regular files."""
    if not audio_file.is_file():
        return b""
    try:
        with audio_file.open("rb") as handle:
            return handle.read(AUDIO_SNIFF_BYTES)
    except OSError:
        return b""


def _validate_sample_format(model_id: str, audio_file: Path, raw_formats: object) -> None:
    """Reject unsupported sample formats when the catalog publishes accepted_formats."""
    if not isinstance(raw_formats, list):
        return
    accepted = [fmt.lower() for fmt in raw_formats if isinstance(fmt, str) and fmt]
    if not accepted:
        return
    ext = audio_file.suffix.lower()
    prefix = b"" if ext else _read_magic_prefix(audio_file)
    container = detect_audio_container(audio_file.name, prefix)
    accepted_containers = {detect_audio_container(f"sample.{fmt}") or fmt for fmt in accepted}
    if container and container not in accepted_containers:
        label = ext or container
        allowed = ", ".join(clean_text(fmt, single_line=True) for fmt in accepted)
        raise click.UsageError(
            f"{clean_text(model_id, single_line=True)} does not accept {label!r} "
            f"audio samples for voice cloning; accepted formats: {allowed}"
        )


def _check_voice_clone_catalog(model_id: str, audio_file: Path) -> list[VeniceNotice]:
    """Validate sample format against catalog metadata and return advisory notices."""
    catalog = load_catalog() or []
    entry = next((item for item in catalog if item["id"] == model_id), None)
    if entry is None:
        return []

    notices = catalog_model_notices(entry, "tts")
    voice_cloning = (entry.get("model_spec") or {}).get("voice_cloning")
    if isinstance(voice_cloning, dict):
        _validate_sample_format(model_id, audio_file, voice_cloning.get("accepted_formats"))
    elif entry["type"] == "tts":
        safe_model = clean_text(model_id, single_line=True)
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
            raise usage_error(exc) from exc
        except (VeniceError, ValueError, OSError) as e:
            handle_cli_error(e)
        if as_json:
            click.echo(json.dumps(result, indent=2))
        else:
            click.echo(clean_text(result["id"], single_line=True))

    return voice_clone

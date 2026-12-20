"""Audio transcription (STT/ASR) through /audio/transcriptions: contract, clients and CLI."""

import asyncio
import io
import json
from pathlib import Path

import httpx2
import pytest
from llm.cli import cli
from pydantic import ValidationError
from typing_extensions import assert_type

from llm_venice._endpoints import (
    DEFAULT_TRANSCRIPTION_MODEL,
    TranscriptionInput,
    audio_part,
    parse_transcription,
)
from llm_venice.client import AsyncVeniceClient, VeniceClient, _audio_file
from llm_venice.errors import VeniceResponseError
from llm_venice.models import register_venice_models
from llm_venice.types import (
    TranscriptionCharTimestamp,
    TranscriptionResponse,
    TranscriptionSegmentTimestamp,
    TranscriptionTimestamps,
    TranscriptionWordTimestamp,
)

URL = "https://api.venice.ai/api/v1/audio/transcriptions"
FIXTURE = Path(__file__).parent / "fixtures/openapi.json"
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20
FLAC = b"fLaC\x00\x00\x00\x22" + b"\x00" * 16
OGG = b"OggS\x00\x02" + b"\x00" * 20
MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 16
MP3_SYNC = b"\xff\xfb\x90\x00" + b"\x00" * 16
AAC_ADTS = b"\xff\xf1\x50\x80" + b"\x00" * 16
M4A = b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 16
WEBM = b"\x1a\x45\xdf\xa3" + b"\x00" * 16
TRANSCRIPT = {
    "text": "Hello Venice",
    "duration": 1.25,
    "timestamps": {
        "word": [{"word": "Hello", "start": 0.0, "end": 0.5}],
        "segment": [{"text": "Hello Venice", "start": 0.0, "end": 1.25}],
    },
}


def _form_fields(parts):
    return {name: value[0][2] for name, value in parts.items() if name != "file"}


def invoke(is_async, *args, **kwargs):
    if is_async:

        async def run():
            async with AsyncVeniceClient(key="test") as client:
                return await client.transcribe_audio(*args, **kwargs)

        return asyncio.run(run())
    with VeniceClient(key="test") as client:
        return client.transcribe_audio(*args, **kwargs)


@pytest.mark.parametrize(
    "filename,expected_type",
    [
        ("clip.wav", "audio/wav"),
        ("clip.wave", "audio/wav"),
        ("clip.flac", "audio/flac"),
        ("clip.m4a", "audio/mp4"),
        ("clip.aac", "audio/aac"),
        ("clip.mp4", "audio/mp4"),
        ("clip.mp3", "audio/mpeg"),
        ("clip.ogg", "audio/ogg"),
        ("clip.oga", "audio/ogg"),
        ("clip.webm", "audio/webm"),
    ],
)
def test_named_audio_is_labelled_by_extension(filename, expected_type):
    assert audio_part(filename, b"bytes") == (filename, b"bytes", expected_type)


@pytest.mark.parametrize(
    "content,expected_name,expected_type",
    [
        (WAV, "audio.wav", "audio/wav"),
        (FLAC, "audio.flac", "audio/flac"),
        (OGG, "audio.ogg", "audio/ogg"),
        (b"OggS\x00\x02" + b"OpusHead" + b"\x00" * 12, "audio.ogg", "audio/ogg"),
        (MP3, "audio.mp3", "audio/mpeg"),
        (MP3_SYNC, "audio.mp3", "audio/mpeg"),
        (AAC_ADTS, "audio.aac", "audio/aac"),
        (M4A, "audio.m4a", "audio/mp4"),
        (WEBM, "audio.webm", "audio/webm"),
        (b"\x01\x02\x03\x04", "audio", "application/octet-stream"),
    ],
)
def test_unnamed_audio_is_sniffed_from_bytes(content, expected_name, expected_type):
    assert audio_part("audio", content) == (expected_name, content, expected_type)


def test_audio_part_ignores_dots_in_parent_directory():
    assert audio_part("v1.0/audio", WAV) == ("v1.0/audio.wav", WAV, "audio/wav")


def test_audio_files_keep_name_and_cursor(tmp_path):
    path = tmp_path / "meeting.m4a"
    path.write_bytes(M4A)
    assert _audio_file(path, None) == ("meeting.m4a", M4A, "audio/mp4")
    assert _audio_file(str(path), "renamed.wav") == ("renamed.wav", M4A, "audio/wav")
    assert _audio_file(WAV, None) == ("audio.wav", WAV, "audio/wav")
    assert _audio_file(WAV, "clip.ogg") == ("clip.ogg", WAV, "audio/ogg")
    with path.open("rb") as handle:
        handle.read(4)
        assert _audio_file(handle, None) == ("meeting.m4a", M4A[4:], "audio/mp4")
        assert not handle.closed
    assert _audio_file(io.BytesIO(FLAC), None) == ("audio.flac", FLAC, "audio/flac")
    with path.open("r", encoding="latin-1") as text_mode:
        with pytest.raises(TypeError, match="binary mode"):
            _audio_file(text_mode, None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "inputs",
    [
        {"model": ""},
        {"model": 1},
        {"filename": ""},
        {"response_format": "srt"},
        {"timestamps": "true"},
        {"language": ""},
        {"language": 42},
        {"other": 1},
    ],
)
def test_options_are_validated(inputs):
    with pytest.raises(ValidationError):
        TranscriptionInput.model_validate(inputs)


def test_request_and_response_match_dated_fixture():
    fixture = json.loads(FIXTURE.read_text())
    schema = fixture["schemas"]["CreateTranscriptionRequestSchema"]
    props = schema["properties"]
    assert set(props) == {"file", "model", "response_format", "timestamps", "language"}
    assert props["model"]["default"] == DEFAULT_TRANSCRIPTION_MODEL
    assert set(props["response_format"]["enum"]) == {"json", "text"}

    resource = fixture["resources"]["POST /audio/transcriptions"]
    assert "multipart/form-data" in resource["requestBody"]["content"]
    content = resource["response"]["content"]
    resp_schema = content["application/json"]["schema"]
    assert set(TranscriptionResponse.__annotations__) == set(resp_schema["properties"])
    assert TranscriptionResponse.__required_keys__ <= set(resp_schema["required"])
    ts_props = resp_schema["properties"]["timestamps"]["properties"]
    assert set(TranscriptionTimestamps.__annotations__) == set(ts_props)
    assert set(TranscriptionWordTimestamp.__annotations__) == set(
        ts_props["word"]["items"]["properties"]
    )
    assert set(TranscriptionSegmentTimestamp.__annotations__) == set(
        ts_props["segment"]["items"]["properties"]
    )
    assert set(TranscriptionCharTimestamp.__annotations__) == set(
        ts_props["char"]["items"]["properties"]
    )
    assert content["text/plain"]["schema"]["type"] == "string"


def test_parse_transcription_responses():
    request = httpx2.Request("POST", URL)
    plain = httpx2.Response(
        200, text="Hello", headers={"content-type": "text/plain"}, request=request
    )
    assert parse_transcription(plain, "text") == "Hello"
    as_json = httpx2.Response(200, json=TRANSCRIPT, request=request)
    with pytest.raises(VeniceResponseError, match="expected plain text but received JSON"):
        parse_transcription(as_json, "text")
    assert parse_transcription(as_json, "json") == TRANSCRIPT
    minimal = {"text": "", "future_field": 1}
    assert (
        parse_transcription(httpx2.Response(200, json=minimal, request=request), "json") == minimal
    )
    for body in ({"duration": 1.0}, {"text": None}, ["text"]):
        with pytest.raises(VeniceResponseError):
            parse_transcription(httpx2.Response(200, json=body, request=request), "json")


@pytest.mark.parametrize("is_async", [False, True])
def test_client_sends_file_and_options(is_async, httpx2_mock, multipart_parts, tmp_path):
    path = tmp_path / "meeting.wav"
    path.write_bytes(WAV)
    httpx2_mock.add_response(method="POST", url=URL, json=TRANSCRIPT)
    result = invoke(
        is_async,
        path,
        model="openai/whisper-large-v3",
        timestamps=True,
        language="en",
    )
    assert result == TRANSCRIPT
    parts = multipart_parts()
    assert parts["file"] == [("meeting.wav", "audio/wav", WAV)]
    assert _form_fields(parts) == {
        "model": b"openai/whisper-large-v3",
        "response_format": b"json",
        "timestamps": b"true",
        "language": b"en",
    }
    assert httpx2_mock.get_request().headers["authorization"] == "Bearer test"


@pytest.mark.parametrize("is_async", [False, True])
def test_client_defaults_model_and_returns_plain_text(is_async, httpx2_mock, multipart_parts):
    httpx2_mock.add_response(url=URL, text="Hello world.", headers={"content-type": "text/plain"})
    result = invoke(is_async, FLAC, filename="note.flac", response_format="text")
    assert result == "Hello world."
    parts = multipart_parts()
    assert parts["file"] == [("note.flac", "audio/flac", FLAC)]
    assert _form_fields(parts) == {
        "model": DEFAULT_TRANSCRIPTION_MODEL.encode(),
        "response_format": b"text",
    }


def test_response_format_selects_return_type(httpx2_mock):
    httpx2_mock.add_response(url=URL, json=TRANSCRIPT)
    httpx2_mock.add_response(url=URL, text="Hello", headers={"content-type": "text/plain"})
    with VeniceClient(key="test") as client:
        assert_type(client.transcribe_audio(WAV), TranscriptionResponse)
        assert_type(client.transcribe_audio(WAV, response_format="text"), str)


def test_asr_models_stay_out_of_register_models(hermetic_venice_catalog):
    hermetic_venice_catalog(
        [
            {"id": "nvidia/parakeet-tdt-0.6b-v3", "type": "asr", "model_spec": {}},
            {"id": "plain-text", "type": "text", "model_spec": {"capabilities": {}}},
        ]
    )
    registered = []
    register_venice_models(lambda model, async_model=None, aliases=None: registered.append(model))
    assert [m.model_id for m in registered] == ["venice/plain-text"]


def test_cli_transcribe_text_default_and_json(
    cli_runner, httpx2_mock, mock_venice_api_key, multipart_parts, hermetic_venice_catalog, tmp_path
):
    hermetic_venice_catalog(
        [{"id": "openai/whisper-large-v3", "type": "asr", "model_spec": {"offline": False}}]
    )
    clip = tmp_path / "voice.wav"
    clip.write_bytes(WAV)
    httpx2_mock.add_response(
        url=URL, text="Hello\x1b[31m world.", headers={"content-type": "text/plain"}
    )
    result = cli_runner.invoke(cli, ["venice", "transcribe", str(clip)])
    assert result.exit_code == 0, result.output
    assert result.stdout == "Hello[31m world.\n"
    assert _form_fields(multipart_parts()) == {
        "model": b"openai/whisper-large-v3",
        "response_format": b"text",
    }

    httpx2_mock.add_response(url=URL, json=TRANSCRIPT)
    result = cli_runner.invoke(
        cli,
        [
            "venice",
            "transcribe",
            str(clip),
            "-m",
            "venice/elevenlabs/scribe-v2",
            "--language",
            "en",
            "--timestamps",
            "--format",
            "json",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == TRANSCRIPT
    assert _form_fields(multipart_parts()) == {
        "model": b"elevenlabs/scribe-v2",
        "response_format": b"json",
        "timestamps": b"true",
        "language": b"en",
    }


def test_cli_transcribe_timestamps_format_rules(
    cli_runner, httpx2_mock, mock_venice_api_key, multipart_parts, hermetic_venice_catalog, tmp_path
):
    hermetic_venice_catalog(
        [{"id": "openai/whisper-large-v3", "type": "asr", "model_spec": {"offline": False}}]
    )
    clip = tmp_path / "voice.wav"
    clip.write_bytes(WAV)

    httpx2_mock.add_response(url=URL, json=TRANSCRIPT)
    ts_only = cli_runner.invoke(cli, ["venice", "transcribe", str(clip), "--timestamps"])
    assert ts_only.exit_code == 0, ts_only.output
    assert json.loads(ts_only.stdout) == TRANSCRIPT
    assert _form_fields(multipart_parts()) == {
        "model": b"openai/whisper-large-v3",
        "response_format": b"json",
        "timestamps": b"true",
    }

    conflict = cli_runner.invoke(
        cli, ["venice", "transcribe", str(clip), "--timestamps", "--format", "text"]
    )
    assert conflict.exit_code == 2
    assert "--timestamps requires --format json" in conflict.output


def test_cli_transcribe_warns_on_deprecated_and_non_asr_models(
    cli_runner, httpx2_mock, mock_venice_api_key, hermetic_venice_catalog, tmp_path
):
    hermetic_venice_catalog(
        [
            {
                "id": "old-asr",
                "type": "asr",
                "model_spec": {"deprecation": {"replacementModelId": "new-asr"}},
            },
            {"id": "qwen-chat", "type": "text", "model_spec": {}},
        ]
    )
    clip = tmp_path / "clip.wav"
    clip.write_bytes(WAV)

    httpx2_mock.add_response(url=URL, text="ok", headers={"content-type": "text/plain"})
    dep = cli_runner.invoke(cli, ["venice", "transcribe", str(clip), "-m", "old-asr"])
    assert dep.exit_code == 0, dep.output
    assert dep.stdout == "ok\n"
    assert "old-asr is deprecated; use new-asr instead" in dep.stderr

    httpx2_mock.add_response(url=URL, text="ok", headers={"content-type": "text/plain"})
    wrong_type = cli_runner.invoke(cli, ["venice", "transcribe", str(clip), "-m", "qwen-chat"])
    assert wrong_type.exit_code == 0, wrong_type.output
    assert "qwen-chat is listed as type 'text' in the catalog, not 'asr'" in wrong_type.stderr


def test_cli_transcribe_errors(cli_runner, httpx2_mock, mock_venice_api_key, tmp_path):
    clip = tmp_path / "empty.wav"
    clip.write_bytes(WAV)
    httpx2_mock.add_response(url=URL, status_code=422, json={"error": "Zero-length audio"})
    result = cli_runner.invoke(cli, ["venice", "transcribe", str(clip)])
    assert result.exit_code == 1
    assert result.output == (
        "Error: Transcribing audio failed: Venice API returned 422 Unprocessable Content"
        " - Zero-length audio\n"
    )

"""Voice cloning through /audio/voices: contract, clients and CLI."""

import asyncio
import io
import json
from pathlib import Path

import httpx2
import pytest
from llm.cli import cli
from pydantic import ValidationError

from llm_venice._endpoints import VoiceCloneInput, detect_audio_container, parse_cloned_voice
from llm_venice.cli.voices import _read_magic_prefix
from llm_venice.client import AsyncVeniceClient, VeniceClient
from llm_venice.errors import VeniceResponseError
from llm_venice.types import ClonedVoice

URL = "https://api.venice.ai/api/v1/audio/voices"
FIXTURE = Path(__file__).parent / "fixtures/openapi.json"
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20
M4A = b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 16
OGG = b"OggS\x00\x02" + b"\x00" * 20
CLONED = {"id": "vv_voice_abc123", "model": "tts-chatterbox-hd"}


def invoke(is_async, *args, **kwargs):
    if is_async:

        async def run():
            async with AsyncVeniceClient(key="test") as client:
                return await client.create_voice(*args, **kwargs)

        return asyncio.run(run())
    with VeniceClient(key="test") as client:
        return client.create_voice(*args, **kwargs)


@pytest.mark.parametrize(
    "filename,prefix,expected",
    [
        ("sample.wav", b"", "wav"),
        ("sample.wave", b"", "wav"),
        ("sample.WAV", b"", "wav"),
        ("sample.flac", b"", "flac"),
        ("sample.m4a", b"", "mp4"),
        ("sample.mp4", b"", "mp4"),
        ("sample.aac", b"", "aac"),
        ("sample.mp3", b"", "mp3"),
        ("sample.ogg", b"", "ogg"),
        ("sample.oga", b"", "ogg"),
        ("sample.opus", b"", "ogg"),
        ("sample.webm", b"", "webm"),
        ("sample.aiff", b"", "aiff"),
        ("sample", WAV, "wav"),
        ("sample", M4A, "mp4"),
        ("sample", OGG, "ogg"),
        ("sample", b"OggS\x00\x02" + b"OpusHead" + b"\x00" * 12, "ogg"),
        ("v1.0/sample", WAV, "wav"),
        ("sample", b"\x01\x02\x03\x04", None),
    ],
)
def test_detect_audio_container(filename, prefix, expected):
    assert detect_audio_container(filename, prefix) == expected


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"model": ""},
        {"model": 1},
        {"model": "tts-chatterbox-hd", "filename": ""},
        {"model": "tts-chatterbox-hd", "filename": 123},
        {"model": "tts-chatterbox-hd", "extra": True},
    ],
)
def test_options_are_validated(inputs):
    with pytest.raises(ValidationError):
        VoiceCloneInput.model_validate(inputs)


def test_request_and_response_match_dated_fixture():
    fixture = json.loads(FIXTURE.read_text())
    schema = fixture["schemas"]["CreateClonedVoiceRequestSchema"]
    assert set(schema["properties"]) == {"file", "model"}

    resource = fixture["resources"]["POST /audio/voices"]
    assert "multipart/form-data" in resource["requestBody"]["content"]
    resp_schema = resource["response"]["content"]["application/json"]["schema"]
    assert set(ClonedVoice.__annotations__) == set(resp_schema["properties"])
    assert ClonedVoice.__required_keys__ == set(resp_schema["required"])


def test_parse_cloned_voice_responses():
    request = httpx2.Request("POST", URL)
    ok = httpx2.Response(200, json=CLONED, request=request)
    assert parse_cloned_voice(ok) == CLONED
    extended = {**CLONED, "expires_at": "2026-12-18T00:00:00Z"}
    assert parse_cloned_voice(httpx2.Response(200, json=extended, request=request)) == extended
    for body in ({"id": "vv_1"}, {"model": "tts-chatterbox-hd"}, {"id": None, "model": "m"}, []):
        with pytest.raises(VeniceResponseError):
            parse_cloned_voice(httpx2.Response(200, json=body, request=request))


@pytest.mark.parametrize("is_async", [False, True])
def test_client_uploads_audio_and_returns_handle(is_async, httpx2_mock, multipart_parts, tmp_path):
    sample = tmp_path / "sample.wav"
    sample.write_bytes(WAV)
    httpx2_mock.add_response(method="POST", url=URL, json=CLONED)
    result = invoke(is_async, sample, model="tts-chatterbox-hd")
    assert result == CLONED
    parts = multipart_parts()
    assert parts["file"] == [("sample.wav", "audio/wav", WAV)]
    assert parts["model"] == [(None, "text/plain", b"tts-chatterbox-hd")]
    assert httpx2_mock.get_request().headers["authorization"] == "Bearer test"


@pytest.mark.parametrize("is_async", [False, True])
def test_client_accepts_bytes_and_file_objects(is_async, httpx2_mock, multipart_parts):
    httpx2_mock.add_response(method="POST", url=URL, json=CLONED)
    assert invoke(is_async, WAV, model="tts-chatterbox-hd") == CLONED
    assert multipart_parts()["file"] == [("audio.wav", "audio/wav", WAV)]

    buf = io.BytesIO(M4A)
    httpx2_mock.add_response(method="POST", url=URL, json=CLONED)
    assert invoke(is_async, buf, model="tts-chatterbox-hd", filename="voice.m4a") == CLONED
    assert multipart_parts()["file"] == [("voice.m4a", "audio/mp4", M4A)]
    assert not buf.closed


def test_cli_voice_clone_prints_handle_and_json(
    cli_runner, httpx2_mock, mock_venice_api_key, multipart_parts, hermetic_venice_catalog, tmp_path
):
    hermetic_venice_catalog(
        [
            {
                "id": "tts-chatterbox-hd",
                "type": "tts",
                "model_spec": {
                    "voice_cloning": {
                        "mode": "zero_shot",
                        "accepted_formats": ["mp3", "wav", "flac", "mp4"],
                        "min_sample_seconds": 5,
                        "retention_days": 7,
                    }
                },
            }
        ]
    )
    sample = tmp_path / "voice.m4a"
    sample.write_bytes(M4A)

    httpx2_mock.add_response(url=URL, json=CLONED)
    result = cli_runner.invoke(
        cli, ["venice", "voice-clone", str(sample), "-m", "venice/tts-chatterbox-hd"]
    )
    assert result.exit_code == 0, result.output
    assert result.stdout == "vv_voice_abc123\n"
    assert multipart_parts()["model"][0][2] == b"tts-chatterbox-hd"

    httpx2_mock.add_response(url=URL, json=CLONED)
    as_json = cli_runner.invoke(
        cli, ["venice", "voice-clone", str(sample), "-m", "tts-chatterbox-hd", "--json"]
    )
    assert as_json.exit_code == 0, as_json.output
    assert json.loads(as_json.stdout) == CLONED


def test_cli_voice_clone_validates_accepted_formats(
    cli_runner,
    httpx2_mock,
    mock_venice_api_key,
    multipart_parts,
    hermetic_venice_catalog,
    tmp_path,
    monkeypatch,
):
    hermetic_venice_catalog(
        [
            {
                "id": "tts-chatterbox-hd",
                "type": "tts",
                "model_spec": {
                    "voice_cloning": {
                        "mode": "zero_shot",
                        "accepted_formats": ["mp3", "wav", "flac", "mp4"],
                    }
                },
            },
            {
                "id": "tts-m4a-alias",
                "type": "tts",
                "model_spec": {
                    "voice_cloning": {
                        "mode": "zero_shot",
                        "accepted_formats": ["mp3", "wav", "m4a"],
                    }
                },
            },
        ]
    )
    ogg = tmp_path / "sample.ogg"
    ogg.write_bytes(OGG)
    bad_fmt = cli_runner.invoke(cli, ["venice", "voice-clone", str(ogg), "-m", "tts-chatterbox-hd"])
    assert bad_fmt.exit_code == 2
    assert "does not accept '.ogg'" in bad_fmt.output
    assert "mp3, wav, flac, mp4" in bad_fmt.output

    extensionless_ogg = tmp_path / "sample_ogg"
    extensionless_ogg.write_bytes(OGG)
    bad_extless = cli_runner.invoke(
        cli, ["venice", "voice-clone", str(extensionless_ogg), "-m", "tts-chatterbox-hd"]
    )
    assert bad_extless.exit_code == 2
    assert "does not accept 'ogg'" in bad_extless.output
    assert not httpx2_mock.get_requests()

    extensionless_wav = tmp_path / "sample_wav"
    extensionless_wav.write_bytes(WAV)
    httpx2_mock.add_response(url=URL, json=CLONED)
    ok_extless = cli_runner.invoke(
        cli, ["venice", "voice-clone", str(extensionless_wav), "-m", "tts-chatterbox-hd"]
    )
    assert ok_extless.exit_code == 0, ok_extless.output
    assert ok_extless.stdout == "vv_voice_abc123\n"
    assert multipart_parts()["file"] == [("sample_wav.wav", "audio/wav", WAV)]

    # Catalog entries listing "m4a" instead of "mp4" still accept named and extensionless M4A.
    m4a_named = tmp_path / "sample.m4a"
    m4a_named.write_bytes(M4A)
    m4a_extless = tmp_path / "sample_m4a"
    m4a_extless.write_bytes(M4A)
    for sample in (m4a_named, m4a_extless):
        httpx2_mock.add_response(url=URL, json={"id": "vv_m4a", "model": "tts-m4a-alias"})
        res = cli_runner.invoke(cli, ["venice", "voice-clone", str(sample), "-m", "tts-m4a-alias"])
        assert res.exit_code == 0, res.output
        assert res.stdout == "vv_m4a\n"

    # Non-regular files (such as FIFOs or process substitutions) are not pre-read when sniffing.
    opened = False

    def fail_open(self, *args, **kwargs):
        nonlocal opened
        opened = True
        raise AssertionError("should not open non-regular files")

    monkeypatch.setattr(Path, "is_file", lambda self: False)
    monkeypatch.setattr(Path, "open", fail_open)
    assert _read_magic_prefix(extensionless_wav) == b""
    assert not opened


def test_cli_voice_clone_catalog_warnings(
    cli_runner, httpx2_mock, mock_venice_api_key, hermetic_venice_catalog, tmp_path
):
    hermetic_venice_catalog(
        [
            {
                "id": "tts-minimax-speech-02-hd",
                "type": "tts",
                "model_spec": {"voice_cloning": None},
            },
            {
                "id": "old-tts",
                "type": "tts",
                "model_spec": {
                    "deprecation": {"replacementModelId": "tts-chatterbox-hd"},
                    "voice_cloning": {"accepted_formats": ["wav"]},
                },
            },
            {"id": "qwen-chat", "type": "text", "model_spec": {}},
        ]
    )
    wav = tmp_path / "sample.wav"
    wav.write_bytes(WAV)

    # Limited-access model with voice_cloning=None warns but still sends the request.
    httpx2_mock.add_response(
        url=URL, json={"id": "vv_minimax", "model": "tts-minimax-speech-02-hd"}
    )
    limited = cli_runner.invoke(
        cli, ["venice", "voice-clone", str(wav), "-m", "tts-minimax-speech-02-hd"]
    )
    assert limited.exit_code == 0, limited.output
    assert limited.stdout == "vv_minimax\n"
    assert "does not advertise voice cloning support" in limited.stderr

    # Deprecated model warns with replacement.
    httpx2_mock.add_response(url=URL, json={"id": "vv_old", "model": "old-tts"})
    dep = cli_runner.invoke(cli, ["venice", "voice-clone", str(wav), "-m", "old-tts"])
    assert dep.exit_code == 0, dep.output
    assert "old-tts is deprecated; use tts-chatterbox-hd instead" in dep.stderr

    # Non-tts model warns.
    httpx2_mock.add_response(url=URL, json={"id": "vv_x", "model": "qwen-chat"})
    wrong = cli_runner.invoke(cli, ["venice", "voice-clone", str(wav), "-m", "qwen-chat"])
    assert wrong.exit_code == 0, wrong.output
    assert "qwen-chat is listed as type 'text' in the catalog, not 'tts'" in wrong.stderr


def test_cli_voice_clone_errors(cli_runner, httpx2_mock, mock_venice_api_key, tmp_path):
    wav = tmp_path / "short.wav"
    wav.write_bytes(WAV)

    empty_model = cli_runner.invoke(cli, ["venice", "voice-clone", str(wav), "-m", ""])
    assert empty_model.exit_code == 2
    assert "Invalid value for --model:" in empty_model.output

    httpx2_mock.add_response(
        url=URL, status_code=400, json={"error": "Audio sample is shorter than 5 seconds"}
    )
    result = cli_runner.invoke(cli, ["venice", "voice-clone", str(wav), "-m", "tts-chatterbox-hd"])
    assert result.exit_code == 1
    assert result.output == (
        "Error: Cloning voice failed: Venice API returned 400 Bad Request"
        " - Audio sample is shorter than 5 seconds\n"
    )

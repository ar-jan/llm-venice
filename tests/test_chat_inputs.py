"""Chat attachments beyond llm's own: more audio formats, and video."""

import asyncio
import base64
import json
from typing import Any

import llm
import pytest

from llm_venice import AsyncVeniceChat, VeniceChat
from llm_venice.models import register_venice_models
from llm_venice.models._common import attachment_limits
from llm_venice.models.chat import AUDIO_FORMATS, VIDEO_TYPES

CHAT_URL = "https://api.venice.ai/api/v1/chat/completions"
FLAC = b"fLaC\x00\x00\x00\x22" + b"\x00" * 64
MP4 = b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2avc1mp41" + b"\x00" * 40
MPEG_PS = b"\x00\x00\x01\xba\x44\x00\x04\x00\x04\x01" + b"\x00" * 60
OGG = b"OggS\x00\x02" + b"\x00" * 22 + b"\x01vorbis" + b"\x00" * 40
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def completion(text="ok"):
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def stream_body(text="ok"):
    chunks = [
        {
            "id": "x",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}}],
        }
    ]
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def make(is_async=False, **kwargs):
    return (AsyncVeniceChat if is_async else VeniceChat)("venice/test-model", **kwargs)


def execute(model, *attachments, stream=False, **kwargs):
    if isinstance(model, AsyncVeniceChat):

        async def go():
            response = model.prompt(
                "describe", attachments=list(attachments), stream=stream, **kwargs
            )
            return await response.text(), response

        return asyncio.run(go())
    response = model.prompt("describe", attachments=list(attachments), stream=stream, **kwargs)
    return response.text(), response


def run(model, *attachments, **kwargs):
    return execute(model, *attachments, **kwargs)[0]


def sent_content(request_json):
    return request_json()["messages"][-1]["content"]


def b64(data):
    return base64.b64encode(data).decode()


@pytest.mark.parametrize("is_async", [False, True])
def test_media_types_follow_the_capabilities(is_async):
    assert make(is_async).attachment_types == {"application/pdf"}
    assert make(is_async, pdf=False).attachment_types == set()
    no_pdf_vision = make(is_async, vision=True, pdf=False)
    assert "image/png" in no_pdf_vision.attachment_types
    assert "application/pdf" not in no_pdf_vision.attachment_types
    audio = make(is_async, audio=True)
    assert audio.attachment_types == set(AUDIO_FORMATS) | {"application/pdf"}
    video = make(is_async, video=True, vision=True)
    assert set(VIDEO_TYPES) <= video.attachment_types
    assert not set(AUDIO_FORMATS) & video.attachment_types
    assert "image/png" in video.attachment_types
    assert "application/pdf" in video.attachment_types


@pytest.mark.parametrize("is_async", [False, True])
def test_non_vision_chat_sends_pdf_as_file_block(
    is_async, httpx2_mock, mock_venice_api_key, request_json
):
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion())
    pdf_bytes = b"%PDF-1.4\n%test\n"
    pdf = llm.Attachment(content=pdf_bytes, type="application/pdf")
    run(make(is_async, vision=False), pdf)
    text, file_part = sent_content(request_json)
    assert text == {"type": "text", "text": "describe"}
    assert file_part == {
        "type": "file",
        "file": {
            "filename": f"{pdf.id()}.pdf",
            "file_data": f"data:application/pdf;base64,{b64(pdf_bytes)}",
        },
    }


def test_registration_enables_pdf_on_non_vision_text_models(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_USER_PATH", str(tmp_path))
    (tmp_path / "venice_models.json").write_text(
        json.dumps([{"id": "plain-text", "type": "text", "model_spec": {"capabilities": {}}}])
    )
    monkeypatch.setattr(llm, "get_key", lambda *_, **__: None)
    models = []
    register_venice_models(
        lambda model, async_model=None, aliases=None: models.extend((model, async_model))
    )
    assert len(models) == 2
    for model in models:
        assert model.attachment_types == {"application/pdf"}


def test_registration_reads_video_input(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_USER_PATH", str(tmp_path))
    capabilities = {"supportsVideoInput": True, "supportsAudioInput": True}
    (tmp_path / "venice_models.json").write_text(
        json.dumps([{"id": "av", "type": "text", "model_spec": {"capabilities": capabilities}}])
    )
    monkeypatch.setattr(llm, "get_key", lambda *_, **__: None)
    models = []
    register_venice_models(
        lambda model, async_model=None, aliases=None: models.extend((model, async_model))
    )
    for model in models:
        assert set(VIDEO_TYPES) | set(AUDIO_FORMATS) <= model.attachment_types


@pytest.mark.parametrize(
    "attachment,format_",
    [
        (llm.Attachment(content=FLAC), "flac"),
        (llm.Attachment(content=OGG), "ogg"),
        (llm.Attachment(content=b"audio", type="audio/mp4"), "m4a"),
        (llm.Attachment(content=b"audio", type="audio/aac"), "aac"),
        (llm.Attachment(content=b"audio", type="audio/x-aiff"), "aiff"),
        (llm.Attachment(content=b"audio", type="audio/wav"), "wav"),
        (llm.Attachment(content=b"audio", type="audio/mpeg"), "mp3"),
    ],
)
def test_audio_is_sent_in_its_format(
    attachment, format_, httpx2_mock, mock_venice_api_key, request_json
):
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion())
    run(make(audio=True), attachment)
    text, audio = sent_content(request_json)
    assert text == {"type": "text", "text": "describe"}
    assert audio == {
        "type": "input_audio",
        "input_audio": {"data": attachment.base64_content(), "format": format_},
    }


def test_remote_ogg_loads_audio_bytes(httpx2_mock, mock_venice_api_key, request_json):
    url = "https://example.com/tone.ogg"
    httpx2_mock.add_response(method="GET", url=url, content=OGG)
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion())
    run(make(audio=True), llm.Attachment(url=url, type="application/ogg"))
    assert sent_content(request_json)[-1]["input_audio"] == {"format": "ogg", "data": b64(OGG)}


def test_video_is_rejected_on_responses_route(httpx2_mock, mock_venice_api_key):
    with pytest.raises(llm.ModelError, match="video/mp4.*use Chat Completions"):
        run(make(video=True), llm.Attachment(content=MP4), responses_api="compat")
    assert not httpx2_mock.get_requests()


def test_video_is_sent_as_video_url(httpx2_mock, mock_venice_api_key, request_json):
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion())
    url = "https://example.com/clip.webm"
    run(
        make(video=True),
        llm.Attachment(content=MP4),
        llm.Attachment(content=MPEG_PS),
        llm.Attachment(url=url, type="video/webm"),
    )
    _, mp4, mpeg, remote = sent_content(request_json)
    assert mp4 == {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64(MP4)}"}}
    # llm detects an MPEG program stream as video/dvd; Venice takes video/mpeg.
    assert mpeg["video_url"]["url"] == f"data:video/mpeg;base64,{b64(MPEG_PS)}"
    assert remote == {"type": "video_url", "video_url": {"url": url}}


def test_mixed_attachments_keep_their_order(httpx2_mock, mock_venice_api_key, request_json):
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion())
    png = llm.Attachment(content=PNG)
    run(
        make(vision=True, audio=True, video=True),
        llm.Attachment(content=MP4),
        png,
        llm.Attachment(content=FLAC),
    )
    _, video, image, audio = sent_content(request_json)
    assert video["type"] == "video_url"
    assert image == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{png.base64_content()}"},
    }
    assert audio["input_audio"]["format"] == "flac"


def test_earlier_turns_are_sent_the_same_way(httpx2_mock, mock_venice_api_key, request_json):
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion("first"))
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion("second"))
    conversation = make(audio=True, video=True).conversation()
    conversation.prompt("one", attachments=[llm.Attachment(content=FLAC)], stream=False).text()
    conversation.prompt("two", stream=False).text()
    first_turn = request_json()["messages"][0]["content"]
    assert first_turn[1]["input_audio"]["format"] == "flac"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_video_data_urls_are_redacted_in_prompt_json(
    is_async, stream, httpx2_mock, mock_venice_api_key, request_json
):
    if stream:
        httpx2_mock.add_response(
            method="POST",
            url=CHAT_URL,
            content=stream_body(),
            headers={"content-type": "text/event-stream"},
        )
    else:
        httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion())
    remote_url = "https://example.com/clip.webm"
    _, response = execute(
        make(is_async, video=True),
        llm.Attachment(content=MP4),
        llm.Attachment(url=remote_url, type="video/webm"),
        stream=stream,
        cache_control="5m",
    )
    # The wire request carries the real base64 data URL.
    _, wire_local, wire_remote = sent_content(request_json)
    assert wire_local["video_url"]["url"] == f"data:video/mp4;base64,{b64(MP4)}"
    assert wire_remote["video_url"]["url"] == remote_url
    # Stored prompt_json redacts inline data URLs while keeping remote URLs and cache_control.
    prompt_json: Any = response._prompt_json
    assert isinstance(prompt_json, dict)
    _, logged_local, logged_remote = prompt_json["messages"][-1]["content"]
    assert logged_local == {"type": "video_url", "video_url": {"url": "data:..."}}
    assert logged_remote == {
        "type": "video_url",
        "video_url": {"url": remote_url},
        "cache_control": {"type": "ephemeral", "ttl": "5m"},
    }


def test_max_images_and_max_videos_limits(httpx2_mock, mock_venice_api_key, monkeypatch):
    spec = {
        "capabilities": {
            "supportsVision": True,
            "supportsMultipleImages": True,
            "maxImages": 2,
            "supportsVideoInput": True,
            "maxVideos": 2,
        }
    }
    model = make(vision=True, audio=True, video=True, model_spec=spec)
    # Two images + two videos + audio + PDF all fit within the limits.
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion())
    run(
        model,
        llm.Attachment(content=PNG),
        llm.Attachment(content=PNG),
        llm.Attachment(content=MP4),
        llm.Attachment(content=MP4),
        llm.Attachment(content=FLAC),
        llm.Attachment(content=b"%PDF-1.4\n", type="application/pdf"),
    )
    assert len(httpx2_mock.get_requests()) == 1

    # Refused before base64 encoding or HTTP (on Chat Completions and /responses).
    a1 = llm.Attachment(content=PNG, type="image/png")
    monkeypatch.setattr(a1, "base64_content", lambda: pytest.fail("should not encode"))
    with pytest.raises(llm.ModelError, match=r"at most 2 images per request \(got 3\)"):
        run(model, a1, llm.Attachment(content=PNG), llm.Attachment(content=PNG))
    with pytest.raises(llm.ModelError, match=r"at most 2 images per request \(got 3\)"):
        run(
            model,
            a1,
            llm.Attachment(content=PNG),
            llm.Attachment(content=PNG),
            responses_api="auto",
        )
    with pytest.raises(llm.ModelError, match=r"at most 2 videos per request \(got 3\)"):
        run(
            model,
            llm.Attachment(content=MP4),
            llm.Attachment(content=MP4),
            llm.Attachment(content=MP4),
        )
    assert len(httpx2_mock.get_requests()) == 1


def test_attachment_limits_apply_across_conversation_turns(httpx2_mock, mock_venice_api_key):
    spec = {
        "capabilities": {
            "supportsVision": True,
            "supportsMultipleImages": False,
            "supportsVideoInput": True,
            "maxVideos": 1,
        }
    }
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion("first"))
    images_conv = make(vision=True, model_spec=spec).conversation()
    images_conv.prompt("one", attachments=[llm.Attachment(content=PNG)], stream=False).text()
    with pytest.raises(llm.ModelError, match=r"at most 1 image per request \(got 2\)"):
        images_conv.prompt("two", attachments=[llm.Attachment(content=PNG)], stream=False).text()

    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion("first"))
    videos_conv = make(video=True, model_spec=spec).conversation()
    videos_conv.prompt("one", attachments=[llm.Attachment(content=MP4)], stream=False).text()
    with pytest.raises(llm.ModelError, match=r"at most 1 video per request \(got 2\)"):
        videos_conv.prompt("two", attachments=[llm.Attachment(content=MP4)], stream=False).text()
    assert len(httpx2_mock.get_requests()) == 2


def test_missing_or_malformed_attachment_limits_are_ignored(httpx2_mock, mock_venice_api_key):
    for spec in (
        {},
        {"capabilities": "invalid"},
        {"capabilities": {"maxImages": True, "maxVideos": False}},
        {"capabilities": {"maxImages": 0, "maxVideos": -1}},
        {"capabilities": {"maxImages": "1", "maxVideos": 1.5}},
    ):
        assert attachment_limits(spec) == (None, None)

    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=completion())
    run(
        make(
            vision=True,
            video=True,
            model_spec={"capabilities": {"maxImages": True, "maxVideos": 0}},
        ),
        llm.Attachment(content=PNG),
        llm.Attachment(content=PNG),
        llm.Attachment(content=MP4),
        llm.Attachment(content=MP4),
    )
    assert len(httpx2_mock.get_requests()) == 1

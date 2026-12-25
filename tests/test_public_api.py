"""Validate the shipped package and a downstream consumer outside the checkout."""

import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import build
from installer import install
from installer.destinations import SchemeDictionaryDestination
from installer.sources import WheelFile
import pytest

import llm_venice

LEGACY = [
    "fetch_models",
    "persist_models",
    "list_characters",
    "persist_characters",
    "list_api_keys",
    "get_rate_limits",
    "get_rate_limits_log",
    "create_api_key",
    "delete_api_key",
    "perform_image_upscale",
    "write_upscaled_image",
    "UpscaleResult",
    "generate_image_result",
    "save_image_result",
    "ImageGenerationResult",
    "generate_speech_result",
    "save_speech_result",
    "stream_speech_result",
    "SpeechGenerationResult",
    "SpeechStreamResult",
    "VeniceNotice",
    "VeniceChatOptions",
    "VeniceImageOptions",
    "VeniceSpeechOptions",
]


def test_public_exports_and_removed_modules():
    for name in llm_venice.__all__:
        assert getattr(llm_venice, name) is not None
    for name in LEGACY:
        assert not hasattr(llm_venice, name), name
    for module in ["llm_venice.api", "llm_venice.api.refresh", "llm_venice.notices"]:
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(module)
    assert "register_models" not in llm_venice.__all__
    assert callable(llm_venice.register_models)
    assert callable(llm_venice.register_commands)


@pytest.fixture(scope="module")
def installed_wheel(tmp_path_factory):
    root = Path(__file__).parents[1]
    work = tmp_path_factory.mktemp("wheel-consumer")
    source = work / "source"
    source.mkdir()
    for filename in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(root / filename, source / filename)
    shutil.copytree(
        root / "llm_venice",
        source / "llm_venice",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    wheel = Path(build.ProjectBuilder(str(source)).build("wheel", str(work / "dist")))
    with ZipFile(wheel) as archive:
        names = archive.namelist()
        assert "llm_venice/py.typed" in names
        assert not any(
            name.startswith("llm_venice/api/") or "sync-conflict" in name for name in names
        )
        assert "llm_venice/notices.py" not in names
    target = work / "installed"
    scheme = {key: str(target) for key in ("purelib", "platlib", "headers", "scripts", "data")}
    destination = SchemeDictionaryDestination(scheme, sys.executable, "posix")
    with WheelFile.open(wheel) as wheel_file:
        install(wheel_file, destination, additional_metadata={})
    return work, target


def test_installed_wheel_runtime_and_plugin_imports(installed_wheel):
    work, target = installed_wheel
    code = f"""
import sys
sys.path.insert(0, {str(target)!r})
import llm_venice as v
from pathlib import Path
assert Path(v.__file__).is_relative_to({str(target)!r})
for name in v.__all__:
    assert getattr(v, name) is not None
for name in {LEGACY!r}:
    assert not hasattr(v, name), name
from llm_venice.types import ModelInfo
from llm_venice.catalog import save_catalog, catalog_path
assert v.ImageParams(image_format='webp').image_format == 'webp'
assert v.VeniceWebSearch and v.VeniceXSearch
import llm
assert llm.get_tools()['venice_augment_search_exa'].implementation is v.venice_augment_search_exa
assert v.VeniceSpeech.Options().response_format == 'mp3'
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], cwd=work, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_installed_wheel_consumer_types(installed_wheel):
    pyright = shutil.which("pyright")
    if not pyright:
        pytest.skip("consumer type check requires the dev extra")
    work, target = installed_wheel
    config = {
        "include": ["consumer.py"],
        "extraPaths": [str(target)],
        "typeCheckingMode": "strict",
        "pythonVersion": "3.11",
    }
    (work / "pyrightconfig.json").write_text(json.dumps(config))
    (work / "consumer.py").write_text("""from pathlib import Path
from typing_extensions import assert_type
import llm
from llm.parts import StreamEvent
from llm_venice import (
    VeniceClient, AsyncVeniceClient, ImageParams, SpeechParams,
    ImageResult, ImageEditResult, GeneratedImage, ModelDeprecation,
    SpeechResult, SpeechStream, AsyncSpeechStream,
    UsageHistoryCsv, VeniceEmbeddingModel, VeniceResponses, AsyncVeniceResponses,
    load_catalog, refresh_catalog,
    VeniceError, VeniceAPIError, ContentViolationError, AuthenticationError,
    RateLimitError, VeniceConnectionError, VeniceResponseError, MissingKeyError,
    VeniceWebSearch, VeniceXSearch,
    venice_augment_search, venice_augment_search_brave, venice_augment_search_google,
    venice_augment_search_exa, venice_augment_scrape,
)
from llm_venice.types import (
    ModelInfo, Character, CharacterReviewPage, ClonedVoice, ApiKey, CreatedApiKey,
    RateLimits, RateLimitLogEntry, BillingBalance, UsageAnalytics, UsageHistoryPage,
    AugmentSearchResponse, AugmentSearchResult, AugmentScrapeResponse,
    AugmentTextParserResponse, EmbeddingResponse, TranscriptionResponse,
)
from llm_venice.catalog import save_catalog, catalog_path

def use(client: VeniceClient) -> None:
    assert_type(client.list_models(), list[ModelInfo])
    assert_type(client.list_model_traits(type="image"), dict[str, str])
    assert_type(client.get_model_compatibility_mapping(), dict[str, str])
    assert_type(client.list_models()[0]["id"], str)
    assert_type(client.list_models()[0].get("created"), int | None)
    assert_type(client.list_characters(adult=False), list[Character])
    assert_type(client.get_character("alan-watts"), Character)
    assert_type(client.list_character_reviews("alan-watts", page=1, page_size=20), CharacterReviewPage)
    assert_type(client.list_api_keys(), list[ApiKey])
    assert_type(client.get_api_key("key-id"), ApiKey)
    assert_type(client.create_api_key(key_type="ADMIN"), CreatedApiKey)
    assert_type(
        client.update_api_key("key-id", description="updated", limit_usd=None, ip_allowlist=[]),
        ApiKey,
    )
    assert_type(client.delete_api_key("key-id"), None)
    assert_type(client.get_billing_balance(), BillingBalance)
    assert_type(client.list_usage_history(), UsageHistoryPage)
    assert_type(client.export_usage_history(), UsageHistoryCsv)
    assert_type(client.get_usage_analytics(), UsageAnalytics)
    assert_type(client.get_rate_limits(), RateLimits)
    assert_type(client.get_rate_limits_log(), list[RateLimitLogEntry])
    assert_type(client.augment_search("query", limit=5, provider="exa"), AugmentSearchResponse)
    assert_type(client.augment_search("query")["results"], list[AugmentSearchResult])
    assert_type(client.augment_scrape("https://example.com"), AugmentScrapeResponse)
    assert_type(client.augment_parse_text(b"%PDF-1.4"), AugmentTextParserResponse)
    assert_type(
        client.augment_parse_text(b"%PDF-1.4", filename="doc.pdf", response_format="json"),
        AugmentTextParserResponse,
    )
    assert_type(
        client.augment_parse_text(b"%PDF-1.4", filename="doc.pdf", response_format="text"),
        str,
    )
    assert_type(client.create_embeddings("embed-model", "hello", dimensions=256), EmbeddingResponse)
    assert_type(client.create_embeddings("embed-model", ["a", "b"], encoding_format="base64"), EmbeddingResponse)
    assert_type(venice_augment_search("query", provider="google"), AugmentSearchResponse)
    assert_type(venice_augment_search_brave("query", limit=3), AugmentSearchResponse)
    assert_type(venice_augment_search_google("query"), AugmentSearchResponse)
    assert_type(venice_augment_search_exa("query", limit=3), AugmentSearchResponse)
    assert_type(venice_augment_scrape("https://example.com"), AugmentScrapeResponse)
    result: AugmentSearchResult = {
        "title": "Search result", "url": "https://example.com", "content": None, "date": None,
    }
    assert_type(result.get("content", ""), str | None)
    assert_type(result.get("date", ""), str | None)
    assert_type(client.generate_image("model", "hello", ImageParams(image_format="webp")), ImageResult)
    assert_type(client.generate_speech("model", "hello", SpeechParams(voice="custom")), SpeechResult)
    assert_type(client.transcribe_audio(b"audio"), TranscriptionResponse)
    assert_type(
        client.transcribe_audio(b"audio", model="openai/whisper-large-v3", response_format="json", timestamps=True, language="en"),
        TranscriptionResponse,
    )
    assert_type(
        client.transcribe_audio(b"audio", filename="clip.wav", response_format="text"),
        str,
    )
    assert_type(client.create_voice(b"audio", model="tts-chatterbox-hd"), ClonedVoice)
    assert_type(
        client.create_voice(b"audio", model="tts-chatterbox-hd", filename="sample.wav"),
        ClonedVoice,
    )
    assert_type(client.upscale_image(b"image"), GeneratedImage)
    assert_type(client.list_image_styles(), list[str])
    assert_type(client.remove_image_background(b"image"), GeneratedImage)
    assert_type(
        client.edit_image(b"image", "hello", aspect_ratio="16:9", extra_body={"future": True}),
        ImageEditResult,
    )
    assert_type(
        client.multi_edit_image([b"image"], "hello", quality="high", extra_body={"future": 1}),
        ImageEditResult,
    )
    with client.stream_speech("model", "hello") as stream:
        assert_type(stream, SpeechStream)
        assert_type(stream.save("audio.wav"), Path)
    assert_type(load_catalog(), list[ModelInfo] | None)
    assert_type(refresh_catalog(client), list[ModelInfo])
    assert_type(save_catalog(client.list_models()), Path)
    assert_type(catalog_path(), Path)

async def use_async(client: AsyncVeniceClient) -> None:
    assert_type(await client.list_models(), list[ModelInfo])
    assert_type(await client.list_model_traits(), dict[str, str])
    assert_type(await client.get_model_compatibility_mapping(), dict[str, str])
    assert_type(await client.list_characters(adult=False), list[Character])
    assert_type(await client.get_character("alan-watts"), Character)
    assert_type(await client.list_character_reviews("alan-watts"), CharacterReviewPage)
    assert_type(await client.list_api_keys(), list[ApiKey])
    assert_type(await client.get_api_key("key-id"), ApiKey)
    assert_type(await client.create_api_key(key_type="INFERENCE"), CreatedApiKey)
    assert_type(await client.update_api_key("key-id", limit_diem=5.0), ApiKey)
    assert_type(await client.delete_api_key("key-id"), None)
    assert_type(await client.get_billing_balance(), BillingBalance)
    assert_type(await client.list_usage_history(), UsageHistoryPage)
    assert_type(await client.export_usage_history(), UsageHistoryCsv)
    assert_type(await client.get_usage_analytics(), UsageAnalytics)
    assert_type(await client.get_rate_limits(), RateLimits)
    assert_type(await client.get_rate_limits_log(), list[RateLimitLogEntry])
    assert_type(await client.list_image_styles(), list[str])
    assert_type(await client.generate_image("model", "hello"), ImageResult)
    assert_type(await client.upscale_image(b"image"), GeneratedImage)
    assert_type(await client.remove_image_background(b"image"), GeneratedImage)
    assert_type(
        await client.edit_image(b"image", "hello", extra_body={"future": True}),
        ImageEditResult,
    )
    assert_type(
        await client.multi_edit_image([b"image"], "hello", extra_body={"future": 1}),
        ImageEditResult,
    )
    assert_type(await client.generate_speech("model", "hello"), SpeechResult)
    assert_type(await client.transcribe_audio(b"audio"), TranscriptionResponse)
    assert_type(
        await client.transcribe_audio(b"audio", response_format="json", timestamps=True),
        TranscriptionResponse,
    )
    assert_type(await client.transcribe_audio(b"audio", response_format="text"), str)
    assert_type(await client.create_voice(b"audio", model="tts-chatterbox-hd"), ClonedVoice)
    assert_type(await client.augment_search("query"), AugmentSearchResponse)
    assert_type(await client.augment_scrape("https://example.com"), AugmentScrapeResponse)
    assert_type(await client.augment_parse_text(b"%PDF-1.4"), AugmentTextParserResponse)
    assert_type(
        await client.augment_parse_text(b"%PDF-1.4", response_format="json"),
        AugmentTextParserResponse,
    )
    assert_type(
        await client.augment_parse_text(b"%PDF-1.4", response_format="text"),
        str,
    )
    assert_type(await client.create_embeddings("embed-model", ["a", "b"]), EmbeddingResponse)
    async with client.stream_speech("model", "hello") as stream:
        assert_type(stream, AsyncSpeechStream)
        assert_type(await stream.save("out.wav"), Path)
    async with client.stream_speech("model", "hello") as stream:
        async for chunk in stream.aiter_bytes():
            assert_type(chunk, bytes)
    async with AsyncVeniceClient(key="key") as owned:
        assert_type(owned, AsyncVeniceClient)

async def check_events(prompt: llm.Prompt, response: llm.Response, async_response: llm.AsyncResponse) -> None:
    for event in VeniceResponses("model").execute(prompt, True, response):
        assert_type(event, str | StreamEvent)
    async for event in AsyncVeniceResponses("model").execute(prompt, True, async_response):
        assert_type(event, str | StreamEvent)

def exported_symbols() -> tuple[
    type[VeniceError],
    type[VeniceAPIError],
    type[ContentViolationError],
    type[AuthenticationError],
    type[RateLimitError],
    type[VeniceConnectionError],
    type[VeniceResponseError],
    type[MissingKeyError],
    ModelDeprecation,
    VeniceEmbeddingModel,
    VeniceWebSearch,
    VeniceXSearch,
    VeniceResponses,
    AsyncVeniceResponses,
]:
    deprecation = ModelDeprecation(deprecated=True, warning="soon", date=None, replacement="new")
    assert_type(deprecation, ModelDeprecation)
    embedding = VeniceEmbeddingModel("text-embedding-bge-m3", dimensions=256)
    assert_type(embedding, VeniceEmbeddingModel)
    responses = VeniceResponses("model", supports_web_search=True, model_spec={})
    async_responses = AsyncVeniceResponses("model", supports_web_search=True, model_spec={})
    assert_type(responses, VeniceResponses)
    assert_type(async_responses, AsyncVeniceResponses)
    return (
        VeniceError,
        VeniceAPIError,
        ContentViolationError,
        AuthenticationError,
        RateLimitError,
        VeniceConnectionError,
        VeniceResponseError,
        MissingKeyError,
        deprecation,
        embedding,
        VeniceWebSearch(),
        VeniceXSearch(),
        responses,
        async_responses,
    )
""")
    result = subprocess.run(
        [pyright, "--pythonpath", sys.executable, "--project", str(work / "pyrightconfig.json")],
        cwd=work,
        env={**os.environ, "PYTHONPATH": str(target)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr

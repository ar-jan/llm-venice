"""Manual API smoke tests; image generation needs an additional explicit opt-in."""

import asyncio
import os
import struct
import zlib

import pytest

from llm_venice import (
    AsyncVeniceClient,
    AuthenticationError,
    VeniceClient,
    VeniceResponses,
    refresh_catalog,
)

pytestmark = pytest.mark.integration

_REQUIRE_IMAGES = pytest.mark.skipif(
    os.environ.get("LLM_VENICE_TEST_IMAGES") != "1",
    reason="Set LLM_VENICE_TEST_IMAGES=1 to opt into paid image endpoints",
)


def _tiny_png() -> bytes:
    """Minimal valid 16x16 solid-blue PNG for live edit/background-remove tests."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    width = height = 16
    raw = b"".join(b"\x00" + b"\x20\x60\xd0" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def test_catalog_characters_and_limits(venice_api_key, tmp_path):
    with VeniceClient(key=venice_api_key) as client:
        assert refresh_catalog(client, tmp_path / "catalog.json")
        characters = client.list_characters(limit=5)
        assert isinstance(characters, list)
        if characters:
            slug = characters[0]["slug"]
            detail = client.get_character(slug)
            assert detail["slug"] == slug
            reviews = client.list_character_reviews(slug, page=1, page_size=5)
            assert isinstance(reviews["data"], list)
            assert "pagination" in reviews and "summary" in reviews
        assert "accessPermitted" in client.get_rate_limits()


def test_model_traits_compatibility_and_image_styles(venice_api_key):
    with VeniceClient(key=venice_api_key) as client:
        traits = client.list_model_traits()
        assert traits and all(isinstance(v, str) for v in traits.values())
        compat = client.get_model_compatibility_mapping()
        assert compat and all(isinstance(v, str) for v in compat.values())
        styles = client.list_image_styles()
        assert styles and all(isinstance(s, str) for s in styles)


def test_create_embeddings(venice_api_key):
    with VeniceClient(key=venice_api_key) as client:
        models = client.list_models(type="embedding")
        model = next(m for m in models if not m.get("model_spec", {}).get("offline"))["id"]
        response = client.create_embeddings(model, ["hello", "world"])
    assert len(response["data"]) == 2
    assert [item["index"] for item in response["data"]] == [0, 1]
    assert all(
        isinstance(item["embedding"], list) and item["embedding"] for item in response["data"]
    )


def test_augment_scrape_and_parse_text(venice_api_key):
    with VeniceClient(key=venice_api_key) as client:
        scraped = client.augment_scrape("https://example.com")
        assert scraped["url"]
        assert scraped["content"]

        parsed = client.augment_parse_text(b"Hello from Venice text parser.", filename="note.txt")
        assert "Hello from Venice text parser." in parsed["text"]
        assert parsed.get("tokens", 0) > 0

        plain = client.augment_parse_text(
            b"Plain text response check.", filename="note.txt", response_format="text"
        )
        assert "Plain text response check." in plain


def test_responses_endpoint(venice_api_key):
    with VeniceClient(key=venice_api_key) as client:
        models = [
            m
            for m in client.list_models(type="text")
            if not m.get("model_spec", {}).get("offline")
            and not (m.get("model_spec", {}).get("capabilities") or {}).get("supportsE2EE")
        ]
    # Prefer a non-reasoning model so a small token cap is not spent entirely on thinking.
    model_entry = next(
        (
            m
            for m in models
            if not (m.get("model_spec", {}).get("capabilities") or {}).get("supportsReasoning")
        ),
        models[0],
    )
    model = VeniceResponses(
        model_entry["id"],
        key=venice_api_key,
        model_spec=model_entry.get("model_spec"),
    )
    response = model.prompt("Reply with OK", stream=False, max_tokens=64, responses_api="auto")
    assert response.text()
    assert isinstance(response.response_json, dict)
    assert response.response_json.get("venice_headers", {}).get("x-venice-responses-lane") in {
        "native",
        "compat",
    }


def test_admin_billing_and_api_keys(venice_api_key):
    with VeniceClient(key=venice_api_key) as client:
        try:
            balance = client.get_billing_balance()
        except AuthenticationError:
            pytest.skip("Billing and API key management tests require an ADMIN key")
        assert "balances" in balance
        history = client.list_usage_history(page_size=10)
        assert isinstance(history["data"], list)
        analytics = client.get_usage_analytics(lookback="7d")
        assert isinstance(analytics, dict)
        keys = client.list_api_keys()
        assert isinstance(keys, list)
        if keys:
            detail = client.get_api_key(keys[0]["id"])
            assert detail["id"] == keys[0]["id"]


def test_short_speech_sync_and_async(venice_api_key):
    with VeniceClient(key=venice_api_key) as client:
        models = client.list_models(type="tts")
        model = next(m for m in models if not m.get("model_spec", {}).get("offline"))["id"]
        result = client.generate_speech(model, "Hello.")
        assert result.data and result.format

    async def run():
        async with AsyncVeniceClient(key=venice_api_key) as client:
            async with client.stream_speech(model, "Hello.") as stream:
                assert b"".join([chunk async for chunk in stream.aiter_bytes()])

    asyncio.run(run())


@pytest.mark.parametrize("provider", ["brave", "google", "exa"])
def test_augment_search_providers(venice_api_key, provider):
    with VeniceClient(key=venice_api_key) as client:
        response = client.augment_search("Venice AI private inference", limit=2, provider=provider)
    assert isinstance(response["query"], str)
    assert 0 < len(response["results"]) <= 2
    assert all(result["url"] for result in response["results"])


@_REQUIRE_IMAGES
def test_paid_image_generation(venice_api_key):
    with VeniceClient(key=venice_api_key) as client:
        models = client.list_models(type="image")
        model = next(m for m in models if not m.get("model_spec", {}).get("offline"))["id"]
        result = client.generate_image(model, "A red apple on a plain white table")
        assert result.images or result.content_violation or result.content_policy_violation_count


@_REQUIRE_IMAGES
def test_paid_image_edit_and_background_remove(venice_api_key):
    sample = _tiny_png()
    with VeniceClient(key=venice_api_key) as client:
        nobg = client.remove_image_background(sample)
        assert nobg.data and nobg.format == "png"
        edited = client.edit_image(sample, "Make it bright green")
        assert edited.image.data and edited.image.format

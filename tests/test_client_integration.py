"""Manual API smoke tests; image generation needs an additional explicit opt-in."""

import asyncio
import os

import pytest

from llm_venice import (
    AsyncVeniceClient,
    AuthenticationError,
    VeniceClient,
    VeniceResponses,
    refresh_catalog,
)
from llm_venice.types import ModelCapabilities, ModelInfo

pytestmark = pytest.mark.integration

_REQUIRE_IMAGES = pytest.mark.skipif(
    os.environ.get("LLM_VENICE_TEST_IMAGES") != "1",
    reason="Set LLM_VENICE_TEST_IMAGES=1 to opt into paid image endpoints",
)


@pytest.fixture
def venice_client(venice_api_key):
    with VeniceClient(key=venice_api_key) as client:
        yield client


def _capabilities(model: ModelInfo) -> ModelCapabilities:
    return (model.get("model_spec") or {}).get("capabilities") or {}


def _online_models(client: VeniceClient, model_type: str) -> list[ModelInfo]:
    models = [
        model
        for model in client.list_models(type=model_type)
        if not (model.get("model_spec") or {}).get("offline")
    ]
    assert models, f"No online {model_type} models available"
    return models


def test_catalog_characters_and_limits(venice_client, tmp_path):
    assert refresh_catalog(venice_client, tmp_path / "catalog.json")
    characters = venice_client.list_characters(limit=5)
    assert isinstance(characters, list)
    if characters:
        slug = characters[0]["slug"]
        detail = venice_client.get_character(slug)
        assert detail["slug"] == slug
        reviews = venice_client.list_character_reviews(slug, page=1, page_size=5)
        assert isinstance(reviews["data"], list)
        assert "pagination" in reviews and "summary" in reviews
    assert "accessPermitted" in venice_client.get_rate_limits()


def test_model_traits_compatibility_and_image_styles(venice_client):
    traits = venice_client.list_model_traits()
    assert traits and all(isinstance(v, str) for v in traits.values())
    compat = venice_client.get_model_compatibility_mapping()
    assert compat and all(isinstance(v, str) for v in compat.values())
    styles = venice_client.list_image_styles()
    assert styles and all(isinstance(s, str) for s in styles)


def test_create_embeddings(venice_client):
    model = _online_models(venice_client, "embedding")[0]["id"]
    response = venice_client.create_embeddings(model, ["hello", "world"])
    assert len(response["data"]) == 2
    assert [item["index"] for item in response["data"]] == [0, 1]
    assert all(
        isinstance(item["embedding"], list) and item["embedding"] for item in response["data"]
    )


def test_augment_scrape_and_parse_text(venice_client):
    scraped = venice_client.augment_scrape("https://example.com")
    assert scraped["url"]
    assert scraped["content"]

    parsed = venice_client.augment_parse_text(
        b"Hello from Venice text parser.", filename="note.txt"
    )
    assert "Hello from Venice text parser." in parsed["text"]
    assert parsed.get("tokens", 0) > 0

    plain = venice_client.augment_parse_text(
        b"Plain text response check.", filename="note.txt", response_format="text"
    )
    assert "Plain text response check." in plain


def test_responses_endpoint(venice_client, venice_api_key):
    models = [
        model
        for model in _online_models(venice_client, "text")
        if not _capabilities(model).get("supportsE2EE")
    ]
    assert models, "No online non-E2EE text models available"
    # Prefer a non-reasoning model so a small token cap is not spent entirely on thinking.
    model_entry = next(
        (model for model in models if not _capabilities(model).get("supportsReasoning")),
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


def test_admin_billing_and_api_keys(venice_client):
    try:
        balance = venice_client.get_billing_balance()
    except AuthenticationError:
        pytest.skip("Billing and API key management tests require an ADMIN key")
    assert "balances" in balance
    history = venice_client.list_usage_history(page_size=10)
    assert isinstance(history["data"], list)
    analytics = venice_client.get_usage_analytics(lookback="7d")
    assert isinstance(analytics, dict)
    keys = venice_client.list_api_keys()
    assert isinstance(keys, list)
    if keys:
        detail = venice_client.get_api_key(keys[0]["id"])
        assert detail["id"] == keys[0]["id"]


def test_short_speech_sync_and_async(venice_client, venice_api_key):
    model = _online_models(venice_client, "tts")[0]["id"]
    result = venice_client.generate_speech(model, "Hello.")
    assert result.data and result.format

    async def run():
        async with AsyncVeniceClient(key=venice_api_key) as client:
            async with client.stream_speech(model, "Hello.") as stream:
                assert b"".join([chunk async for chunk in stream.aiter_bytes()])

    asyncio.run(run())


@pytest.mark.parametrize("provider", ["brave", "google", "exa"])
def test_augment_search_providers(venice_client, provider):
    response = venice_client.augment_search(
        "Venice AI private inference", limit=2, provider=provider
    )
    assert isinstance(response["query"], str)
    assert 0 < len(response["results"]) <= 2
    assert all(result["url"] for result in response["results"])


@_REQUIRE_IMAGES
def test_paid_image_generation(venice_client):
    model = _online_models(venice_client, "image")[0]["id"]
    result = venice_client.generate_image(model, "A red apple on a plain white table")
    assert result.images or result.content_violation or result.content_policy_violation_count


@_REQUIRE_IMAGES
def test_paid_image_edit_and_background_remove(venice_client, solid_png):
    sample = solid_png(size=128)
    nobg = venice_client.remove_image_background(sample)
    assert nobg.data and nobg.format == "png"
    edited = venice_client.edit_image(sample, "Make it bright green")
    assert edited.image.data and edited.image.format

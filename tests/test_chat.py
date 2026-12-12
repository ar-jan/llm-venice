"""Tests for VeniceChat model functionality"""

import asyncio
from itertools import zip_longest
import json

import llm
import pytest
from pydantic import BaseModel, ValidationError
from llm import Prompt, Response
from llm.default_plugins.openai_models import AsyncChat, Chat
from llm_venice import AsyncVeniceChat, VeniceChat

VeniceChatOptions = VeniceChat.Options
API_BASE = "https://api.venice.ai/api/v1"
CHAT_URL = f"{API_BASE}/chat/completions"


def test_venice_chat_options_fields():
    """Test that Venice-specific option fields work correctly."""
    # Test venice_parameters fields
    options = VeniceChatOptions(
        strip_thinking_response=True,
        disable_thinking=False,
        include_venice_system_prompt=True,
        character_slug="alan-watts",
    )
    assert options.strip_thinking_response is True
    assert options.disable_thinking is False
    assert options.include_venice_system_prompt is True
    assert options.character_slug == "alan-watts"

    # Test top-level Venice parameters
    options = VeniceChatOptions(
        min_p=0.05,
        top_k=40,
        repetition_penalty=1.1,
    )
    assert options.min_p == 0.05
    assert options.top_k == 40
    assert options.repetition_penalty == 1.1

    # Test web search validation
    options = VeniceChatOptions(enable_web_search="auto")
    assert options.enable_web_search == "auto"

    # Invalid web search value
    with pytest.raises(ValidationError) as exc_info:
        VeniceChatOptions(enable_web_search="invalid")
    assert "enable_web_search must be one of" in str(exc_info.value)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("kwargs", [{}, {"model_name": None}])
def test_direct_construction_sends_unprefixed_model(
    is_async, kwargs, httpx2_mock, request_json, mock_venice_api_key
):
    """Without a model_name, the API receives model_id minus the plugin prefix."""
    httpx2_mock.add_response(
        method="POST",
        url="https://api.venice.ai/api/v1/chat/completions",
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "llama-3.3-70b",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )
    cls = AsyncVeniceChat if is_async else VeniceChat
    chat = cls(model_id="llama-3.3-70b", api_base="https://api.venice.ai/api/v1", **kwargs)
    assert chat.model_id == "venice/llama-3.3-70b"
    assert chat.model_name == "llama-3.3-70b"

    async def run_async():
        return await chat.prompt("hi", stream=False).text()  # type: ignore[union-attr]

    text = asyncio.run(run_async()) if is_async else chat.prompt("hi", stream=False).text()
    assert text == "ok"
    assert request_json()["model"] == "llama-3.3-70b"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("kwargs", [{}, {"api_base": None}])
def test_direct_construction_defaults_to_venice_base_url(is_async, kwargs, monkeypatch):
    """A chat model built without api_base must never fall back to OpenAI."""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    cls = AsyncVeniceChat if is_async else VeniceChat
    chat = cls(model_id="llama-3.3-70b", **kwargs)

    client = chat.get_client("fake-venice-api-key", async_=is_async)

    assert chat.api_base == "https://api.venice.ai/api/v1"
    assert str(client.base_url) == "https://api.venice.ai/api/v1/"


@pytest.mark.parametrize("is_async", [False, True])
def test_direct_construction_keeps_explicit_base_url(is_async):
    cls = AsyncVeniceChat if is_async else VeniceChat
    chat = cls(model_id="llama-3.3-70b", api_base="https://proxy.example/v1")

    client = chat.get_client("fake-venice-api-key", async_=is_async)

    assert str(client.base_url) == "https://proxy.example/v1/"


@pytest.mark.parametrize("is_async", [False, True])
def test_direct_construction_without_base_url_sends_to_venice(
    is_async, httpx2_mock, mock_venice_api_key
):
    httpx2_mock.add_response(
        method="POST",
        url="https://api.venice.ai/api/v1/chat/completions",
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "llama-3.3-70b",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )
    cls = AsyncVeniceChat if is_async else VeniceChat
    chat = cls(model_id="llama-3.3-70b")

    async def run_async():
        return await chat.prompt("hi", stream=False).text()  # type: ignore[union-attr]

    text = asyncio.run(run_async()) if is_async else chat.prompt("hi", stream=False).text()

    assert text == "ok"
    request = httpx2_mock.get_requests()[-1]
    assert request.headers["authorization"] == f"Bearer {mock_venice_api_key}"


def test_venice_chat_build_kwargs_json_schema():
    """Test that build_kwargs modifies JSON schema responses correctly.

    When a prompt has a schema, the parent class creates a response_format
    with type='json_schema'. VeniceChat modifies this to add
    strict=True and additionalProperties=False.
    """
    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
    )

    # Create a schema for json_schema response format
    test_schema = {"type": "object", "properties": {"test": {"type": "string"}}}

    # Create a prompt instance with a schema
    # This will make the parent's build_kwargs add response_format
    prompt = Prompt(
        prompt="Generate a test object",
        model=chat,
        schema=test_schema,
    )

    kwargs = chat.build_kwargs(prompt, stream=False)

    # Verify the parent class created the response_format
    assert "response_format" in kwargs
    assert kwargs["response_format"]["type"] == "json_schema"

    # Verify VeniceChat modifications
    json_schema = kwargs["response_format"]["json_schema"]
    assert json_schema["strict"] is True
    assert json_schema["schema"]["additionalProperties"] is False

    # Verify the original schema content is preserved
    assert json_schema["schema"]["type"] == "object"
    assert "test" in json_schema["schema"]["properties"]


def test_build_kwargs_recursively_sets_additional_properties():
    """Nested objects, arrays of objects and $defs all get additionalProperties: false."""
    import copy

    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
    )
    test_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "address": {
                "type": "object",
                "properties": {"street": {"type": "string"}},
            },
            "tags": {
                "type": "array",
                "items": {"type": "object", "properties": {"id": {"type": "integer"}}},
            },
            "items": {"type": "array", "items": {"$ref": "#/$defs/item"}},
        },
        "$defs": {"item": {"type": "object", "properties": {"sku": {"type": "string"}}}},
    }
    original_schema = copy.deepcopy(test_schema)

    prompt = Prompt(prompt="Generate a test object", model=chat, schema=test_schema)
    kwargs = chat.build_kwargs(prompt, stream=False)

    schema = kwargs["response_format"]["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["address"]["additionalProperties"] is False
    assert schema["properties"]["tags"]["items"]["additionalProperties"] is False
    assert schema["$defs"]["item"]["additionalProperties"] is False

    # The caller's schema is never mutated
    assert test_schema == original_schema


@pytest.mark.parametrize(
    "schema, paths",
    [
        (
            {
                "anyOf": [
                    {"type": "object", "properties": {"a": {"type": "string"}}},
                    {"type": "string"},
                ]
            },
            [("anyOf", 0)],
        ),
        (
            {
                "oneOf": [
                    {"type": "object", "properties": {"a": {"type": "string"}}},
                    {"type": "integer"},
                ]
            },
            [("oneOf", 0)],
        ),
        (
            {
                "allOf": [
                    {"type": "object", "properties": {"a": {"type": "string"}}},
                    {"type": "object", "properties": {"b": {"type": "integer"}}},
                ]
            },
            [("allOf", 0), ("allOf", 1)],
        ),
        (
            {
                "type": "array",
                "prefixItems": [
                    {"type": "object", "properties": {"a": {"type": "string"}}},
                    {"type": "object", "properties": {"b": {"type": "integer"}}},
                ],
            },
            [("prefixItems", 0), ("prefixItems", 1)],
        ),
        (
            {
                "if": {"type": "object", "properties": {"kind": {"type": "string"}}},
                "then": {"type": "object", "properties": {"a": {"type": "string"}}},
                "else": {"type": "object", "properties": {"b": {"type": "string"}}},
            },
            [("if",), ("then",), ("else",)],
        ),
        (
            {"type": ["object", "null"], "properties": {"a": {"type": "string"}}},
            [()],
        ),
        (
            {"properties": {"a": {"type": "string"}}},
            [()],
        ),
    ],
)
def test_build_kwargs_closes_every_object_schema(schema, paths):
    """Combinators, conditionals, prefixItems and implicit objects are closed."""
    import copy

    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
    )
    original_schema = copy.deepcopy(schema)
    prompt = Prompt(prompt="Generate a test object", model=chat, schema=schema)

    kwargs = chat.build_kwargs(prompt, stream=False)

    strict_schema = kwargs["response_format"]["json_schema"]["schema"]
    for path in paths:
        node = strict_schema
        for key in path:
            node = node[key]
        assert node["additionalProperties"] is False, f"{path} was not closed"

    assert schema == original_schema


def test_build_kwargs_leaves_object_without_properties_closed():
    """An object schema with no declared properties is closed too."""
    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
    )
    prompt = Prompt(
        prompt="Generate a test object",
        model=chat,
        schema={"type": "object", "properties": {"meta": {"type": "object"}}},
    )

    kwargs = chat.build_kwargs(prompt, stream=False)

    schema = kwargs["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["meta"]["additionalProperties"] is False


@pytest.mark.parametrize(
    "schema, path",
    [
        (
            {
                "type": "object",
                "properties": {"counts": {"additionalProperties": {"type": "integer"}}},
            },
            "$.properties.counts",
        ),
        ({"type": "object", "additionalProperties": True}, "$"),
        ({"type": "object", "additionalProperties": {}}, "$"),
        ({"type": "object", "patternProperties": {"^x-": {"type": "string"}}}, "$"),
        ({"type": "object", "unevaluatedProperties": {"type": "integer"}}, "$"),
        (
            {
                "type": "object",
                "properties": {"meta": {"type": "object", "unevaluatedProperties": True}},
            },
            "$.properties.meta",
        ),
        (
            {
                "type": "array",
                "items": {"type": "object", "additionalProperties": {"type": "string"}},
            },
            "$.items",
        ),
        (
            {
                "$ref": "#/$defs/Item",
                "$defs": {"Item": {"type": "object", "additionalProperties": True}},
            },
            "$.$defs.Item",
        ),
        (
            {"anyOf": [{"type": "string"}, {"type": "object", "additionalProperties": True}]},
            "$.anyOf[1]",
        ),
    ],
)
def test_build_kwargs_rejects_maps_strict_mode_cannot_express(schema, path):
    """Closing a map would make it always empty, so fail with the offending path."""
    chat = VeniceChat(model_id="venice/test-model")
    prompt = Prompt(prompt="Generate a test object", model=chat, schema=schema)

    with pytest.raises(llm.ModelError, match="cannot express an object with arbitrary keys") as exc:
        chat.build_kwargs(prompt, stream=False)

    assert f"at {path}." in str(exc.value)


def test_pydantic_dict_field_fails_before_request(httpx2_mock, mock_venice_api_key):
    class Inventory(BaseModel):
        counts: dict[str, int]

    chat = VeniceChat(model_id="venice/test-model", supports_schema=True)

    with pytest.raises(llm.ModelError, match=r"at \$\.properties\.counts\."):
        chat.prompt("Count the fruit", schema=Inventory, stream=False).text()

    assert httpx2_mock.get_requests() == []


def test_build_kwargs_drops_empty_pattern_properties():
    """An empty patternProperties matches no keys, so closing the object keeps its meaning."""
    chat = VeniceChat(model_id="venice/test-model")
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "patternProperties": {},
        "unevaluatedProperties": False,
    }
    prompt = Prompt(prompt="Generate a test object", model=chat, schema=schema)

    sent = chat.build_kwargs(prompt, stream=False)["response_format"]["json_schema"]["schema"]

    assert sent == {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "unevaluatedProperties": False,
        "additionalProperties": False,
    }
    assert schema["patternProperties"] == {}


def test_build_kwargs_accepts_explicitly_closed_objects():
    chat = VeniceChat(model_id="venice/test-model")
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "additionalProperties": False,
    }
    prompt = Prompt(prompt="Generate a test object", model=chat, schema=schema)

    kwargs = chat.build_kwargs(prompt, stream=False)

    assert kwargs["response_format"]["json_schema"]["schema"]["additionalProperties"] is False


def test_web_search_off_on_model_without_web_search():
    """`enable_web_search` of 'off' must not trigger the capability guard."""
    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
        supports_web_search=False,
    )
    options = VeniceChatOptions(enable_web_search="off")
    prompt = Prompt(prompt="Test", model=chat, options=options)

    kwargs = chat.build_kwargs(prompt, stream=False)

    assert kwargs["extra_body"]["venice_parameters"]["enable_web_search"] == "off"


def test_web_search_off_still_rejects_citations():
    """Citations still require 'on' or 'auto', so 'off' is rejected."""
    import llm

    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
        supports_web_search=True,
    )
    options = VeniceChatOptions(enable_web_search="off", enable_web_citations=True)
    prompt = Prompt(prompt="Test", model=chat, options=options)

    with pytest.raises(llm.ModelError, match="enable_web_search must be set to 'on' or 'auto'"):
        chat.build_kwargs(prompt, stream=False)


def test_reasoning_effort_and_prompt_cache_reach_request():
    """B10 options are sent at the top level of the request body."""
    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
    )
    options = VeniceChatOptions(
        reasoning_effort="high",
        prompt_cache_key="session-123",
        prompt_cache_retention="24h",
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)

    kwargs = chat.build_kwargs(prompt, stream=False)

    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["prompt_cache_key"] == "session-123"
    assert kwargs["prompt_cache_retention"] == "24h"
    assert "extra_body" not in kwargs


def test_models_list_options_includes_chat_request_options(cli_runner, hermetic_venice_model):
    """`llm models --options` advertises the B10 options."""
    from llm import cli as llm_cli

    hermetic_venice_model()

    result = cli_runner.invoke(llm_cli.cli, ["models", "--options", "-q", "venice"])

    assert result.exit_code == 0, result.output
    assert "reasoning_effort: str" in result.output
    assert "Reasoning effort for models that support it" in result.output
    assert "prompt_cache_key: str" in result.output
    assert "Key used to group related requests for prompt caching." in result.output
    assert "prompt_cache_retention: str" in result.output
    assert "Prompt cache retention: 'default', 'extended' or '24h'." in result.output
    for line in ("reasoning: dict", "verbosity: str", "fallbacks: array", "anon_user_id: str"):
        assert line in result.output
    assert "Detail level for image attachments" in result.output
    assert "'original'" in result.output
    assert "enable_x_search: bool" in result.output
    assert "Enable xAI native web and X/Twitter search" in result.output


def test_async_venice_chat_parity_with_sync_build_kwargs():
    """Ensure async Venice chat builds identical kwargs to the sync model."""
    # Enable web search to exercise Venice-specific validation paths
    sync_chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
        supports_web_search=True,
    )
    async_chat = AsyncVeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
        supports_web_search=True,
    )

    options = VeniceChatOptions(
        min_p=0.05,
        strip_thinking_response=True,
        enable_web_search="on",
        enable_web_scraping=True,
    )
    prompt_sync = Prompt(prompt="Test", model=sync_chat, options=options)
    prompt_async = Prompt(prompt="Test", model=async_chat, options=options)

    kwargs_sync_stream = sync_chat.build_kwargs(prompt_sync, stream=True)
    kwargs_async_stream = async_chat.build_kwargs(prompt_async, stream=True)
    kwargs_sync_nonstream = sync_chat.build_kwargs(prompt_sync, stream=False)
    kwargs_async_nonstream = async_chat.build_kwargs(prompt_async, stream=False)

    assert kwargs_sync_stream == kwargs_async_stream
    assert kwargs_sync_nonstream == kwargs_async_nonstream


def test_cli_help_restores_llm_command_docs(cli_runner, mock_venice_api_key):
    """The prompt/chat commands are llm's own, so their help text is intact."""
    from llm import cli as llm_cli

    result = cli_runner.invoke(llm_cli.cli, ["prompt", "--help"])
    assert result.exit_code == 0
    assert "Documentation: https://llm.datasette.io/en/stable/usage.html" in result.output
    assert "llm 'Capital of France?'" in result.output

    result = cli_runner.invoke(llm_cli.cli, ["chat", "--help"])
    assert result.exit_code == 0
    assert "Hold an ongoing chat with a model." in result.output


VENICE_O_OPTIONS = [
    ("include_venice_system_prompt", "0", False),
    ("enable_web_search", "on", "on"),
    ("enable_web_scraping", "1", True),
    ("enable_web_citations", "1", True),
    ("include_search_results_in_stream", "1", True),
    ("character_slug", "alan-watts", "alan-watts"),
    ("strip_thinking_response", "1", True),
    ("disable_thinking", "1", True),
]


def test_cli_venice_o_options_reach_the_model(cli_runner, monkeypatch, hermetic_venice_model):
    """Every flag replacement reaches the model through llm's own -o handling."""
    from unittest.mock import patch

    from llm import cli as llm_cli

    model_id = hermetic_venice_model(capabilities={"supportsWebSearch": True})
    monkeypatch.setenv("LLM_VENICE_KEY", "test-venice-key")
    seen_options = {}

    def fake_execute(self, prompt, stream=False, **kwargs):
        seen_options.update(prompt.options.model_dump())
        return iter(["Mock response"])

    with patch.object(VeniceChat, "execute", fake_execute):
        for key, raw_value, expected_value in VENICE_O_OPTIONS:
            seen_options.clear()
            result = cli_runner.invoke(
                llm_cli.cli,
                ["prompt", "-m", model_id, "-o", key, raw_value, "--no-log", "Test prompt"],
            )
            assert result.exit_code == 0, f"-o {key} {raw_value} failed: {result.output}"
            assert seen_options[key] == expected_value, f"-o {key} {raw_value}"


def test_cli_venice_o_options_resolution_paths(
    cli_runner, monkeypatch, hermetic_venice_model, tmp_path
):
    """-o options work however llm resolves the model."""
    from unittest.mock import patch

    from llm import cli as llm_cli

    model_id = hermetic_venice_model(capabilities={"supportsWebSearch": True})
    monkeypatch.setenv("LLM_VENICE_KEY", "test-venice-key")
    seen = []

    def fake_execute(self, prompt, stream=False, **kwargs):
        seen.append(prompt.options.enable_web_search)
        return iter(["Mock response"])

    template_path = tmp_path / "template.yaml"
    template_path.write_text(f"model: {model_id}\nprompt: Test prompt\n")

    with patch.object(VeniceChat, "execute", fake_execute):
        # Model from -m
        result = cli_runner.invoke(
            llm_cli.cli,
            ["prompt", "-m", model_id, "-o", "enable_web_search", "on", "--no-log", "Test"],
        )
        assert result.exit_code == 0, result.output
        assert seen[-1] == "on"

        # Default model via LLM_MODEL
        monkeypatch.setenv("LLM_MODEL", model_id)
        result = cli_runner.invoke(
            llm_cli.cli,
            ["prompt", "-o", "enable_web_search", "on", "--no-log", "Test"],
        )
        assert result.exit_code == 0, result.output
        assert seen[-1] == "on"
        monkeypatch.delenv("LLM_MODEL")

        # Model from a template
        result = cli_runner.invoke(
            llm_cli.cli,
            [
                "prompt",
                "-t",
                str(template_path),
                "-o",
                "enable_web_search",
                "on",
                "--no-log",
            ],
        )
        assert result.exit_code == 0, result.output
        assert seen[-1] == "on"

        # Model from a logged conversation
        result = cli_runner.invoke(llm_cli.cli, ["prompt", "-m", model_id, "Start"])
        assert result.exit_code == 0, result.output
        result = cli_runner.invoke(
            llm_cli.cli,
            ["prompt", "-c", "-o", "enable_web_search", "on", "--no-log", "Continue"],
        )
        assert result.exit_code == 0, result.output
        assert seen[-1] == "on"


def test_venice_parameters_validation():
    """Test validation of Venice parameter values."""
    # Test thinking parameters
    options = VeniceChatOptions(disable_thinking=True)
    assert options.disable_thinking is True

    options = VeniceChatOptions(strip_thinking_response=True)
    assert options.strip_thinking_response is True

    # Test min_p validation (must be between 0 and 1)
    with pytest.raises(ValidationError):
        VeniceChatOptions(min_p=1.5)

    with pytest.raises(ValidationError):
        VeniceChatOptions(min_p=-0.1)


def test_venice_chat_options_invalid_values_raise_validation_errors():
    """Ensure Pydantic validators surface errors for bad option values."""
    with pytest.raises(ValidationError) as exc_info:
        VeniceChatOptions(min_p=-0.1)
    assert any(error["loc"] == ("min_p",) for error in exc_info.value.errors())

    with pytest.raises(ValidationError) as exc_info:
        VeniceChatOptions(enable_web_search="maybe")
    assert any(error["type"] == "value_error" for error in exc_info.value.errors())
    assert "enable_web_search must be one of" in str(exc_info.value)


def test_thinking_parameters_build_kwargs():
    """Test that thinking parameters are processed correctly in build_kwargs."""
    chat = VeniceChat(
        model_id="venice/test-thinking-model",
        model_name="test-thinking-model",
        api_base="https://api.venice.ai/api/v1",
    )

    # Test single parameter: strip_thinking_response
    options = VeniceChatOptions(strip_thinking_response=True)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    assert "extra_body" in kwargs, "extra_body should be present in kwargs"
    assert "venice_parameters" in kwargs["extra_body"], "venice_parameters should be in extra_body"
    assert kwargs["extra_body"]["venice_parameters"]["strip_thinking_response"] is True, (
        "strip_thinking_response should be True"
    )

    # Test with streaming enabled
    kwargs_stream = chat.build_kwargs(prompt, stream=True)
    assert "extra_body" in kwargs_stream, "extra_body should be present when streaming"
    assert kwargs_stream["extra_body"]["venice_parameters"]["strip_thinking_response"] is True, (
        "strip_thinking_response should be preserved when streaming"
    )

    # Test single parameter: disable_thinking
    options = VeniceChatOptions(disable_thinking=True)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    assert kwargs["extra_body"]["venice_parameters"]["disable_thinking"] is True, (
        "disable_thinking should be True"
    )

    # Test both parameters together
    options = VeniceChatOptions(
        strip_thinking_response=True,
        disable_thinking=False,
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    venice_params = kwargs["extra_body"]["venice_parameters"]
    assert venice_params["strip_thinking_response"] is True, (
        "strip_thinking_response should be True when combined"
    )
    assert venice_params["disable_thinking"] is False, (
        "disable_thinking should be False when explicitly set"
    )

    # Test that Venice top-level params (min_p, top_k) go in extra_body
    options = VeniceChatOptions(
        min_p=0.05,
        top_k=40,
        strip_thinking_response=True,
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    # Top-level Venice params should be in extra_body directly
    assert kwargs["extra_body"]["min_p"] == 0.05, "min_p should be in extra_body"
    assert kwargs["extra_body"]["top_k"] == 40, "top_k should be in extra_body"
    # Venice parameters should be nested
    assert kwargs["extra_body"]["venice_parameters"]["strip_thinking_response"] is True, (
        "venice_parameters should coexist with top-level params"
    )

    # Test without any Venice parameters (shouldn't create extra_body)
    options = VeniceChatOptions()
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    # Should not raise an error and should return a dict (may be empty)
    assert isinstance(kwargs, dict), "build_kwargs should return a dict even without extra_body"
    # When no options are provided, kwargs may be empty
    assert "extra_body" not in kwargs or "venice_parameters" not in kwargs.get("extra_body", {}), (
        "venice_parameters should not be added when not specified in options"
    )


def test_venice_parameters_edge_cases():
    """Test edge cases and validation for venice_parameters."""
    chat = VeniceChat(
        model_id="venice/minimax-m25",
        model_name="minimax-m25",
        api_base="https://api.venice.ai/api/v1",
    )

    # Test with no Venice parameters
    options = VeniceChatOptions()
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)
    # Should not raise an error and should not have extra_body key
    assert "extra_body" not in kwargs, (
        "extra_body key should not exist when no Venice params are set"
    )

    # Test with multiple Venice parameters combined
    options = VeniceChatOptions(
        strip_thinking_response=True,
        character_slug="test-character",
        min_p=0.1,
        top_k=50,
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    # venice_parameters should be nested
    assert kwargs["extra_body"]["venice_parameters"]["strip_thinking_response"] is True
    assert kwargs["extra_body"]["venice_parameters"]["character_slug"] == "test-character"
    # Top-level params should be at extra_body root
    assert kwargs["extra_body"]["min_p"] == 0.1
    assert kwargs["extra_body"]["top_k"] == 50


def test_extra_body_option_parses_json_and_rejects_collisions():
    """extra_body accepts CLI JSON strings but cannot override declared fields."""
    assert VeniceChatOptions.model_validate({"extra_body": '{"future": null}'}).extra_body == {
        "future": None
    }
    assert VeniceChatOptions(extra_body={"future": 1}).extra_body == {"future": 1}

    for value in ("[1]", "{not json", '"text"'):
        with pytest.raises(ValidationError, match="extra_body must be a JSON object"):
            VeniceChatOptions.model_validate({"extra_body": value})

    for value, field in [
        ({"min_p": 0.1}, "min_p"),
        ({"temperature": 0.1}, "temperature"),
        ({"messages": []}, "messages"),
        ({"model": "other"}, "model"),
        ({"venice_parameters": {"character_slug": "x"}}, "venice_parameters.character_slug"),
    ]:
        with pytest.raises(ValidationError, match=f"reserved fields: {field}"):
            VeniceChatOptions(extra_body=value)

    with pytest.raises(ValidationError, match="venice_parameters must be an object"):
        VeniceChatOptions(extra_body={"venice_parameters": True})


@pytest.mark.parametrize("cls", [VeniceChat, AsyncVeniceChat])
def test_anon_user_id_is_sent_top_level_with_image_validation(cls):
    """anon_user_id goes top-level in extra_body and reuses AnonUserId validation."""
    chat = cls(model_id="venice/test-model", model_name="test-model")
    options = VeniceChatOptions(anon_user_id="end-user-123")
    kwargs = chat.build_kwargs(Prompt(prompt="Test", model=chat, options=options), stream=False)
    assert kwargs["extra_body"] == {"anon_user_id": "end-user-123"}
    assert "anon_user_id" not in kwargs


def test_chat_anon_user_id_validation():
    with pytest.raises(ValidationError):
        VeniceChatOptions(anon_user_id="a||b")


@pytest.mark.parametrize("cls", [VeniceChat, AsyncVeniceChat])
def test_extra_body_option_is_merged_with_venice_parameters(cls):
    """User extra_body fields survive alongside option-derived fields."""
    chat = cls(model_id="venice/test-model", model_name="test-model")
    extra_body = {"future": None, "venice_parameters": {"new_flag": True}}
    options = VeniceChatOptions(
        extra_body=extra_body,
        min_p=0.1,
        character_slug="alan-watts",
    )
    kwargs = chat.build_kwargs(Prompt(prompt="Test", model=chat, options=options), stream=False)

    assert kwargs["extra_body"] == {
        "future": None,
        "min_p": 0.1,
        "venice_parameters": {"new_flag": True, "character_slug": "alan-watts"},
    }
    # The caller's dict is not mutated.
    assert extra_body == {"future": None, "venice_parameters": {"new_flag": True}}

    # extra_body alone passes through unchanged.
    options = VeniceChatOptions(extra_body={"venice_parameters": {"new_flag": True}})
    kwargs = chat.build_kwargs(Prompt(prompt="Test", model=chat, options=options), stream=False)
    assert kwargs["extra_body"] == {"venice_parameters": {"new_flag": True}}


def test_cli_extra_body_option_reaches_request(cli_runner, monkeypatch, hermetic_venice_model):
    """-o extra_body '<json>' works from the CLI and merges with other options."""
    from unittest.mock import patch

    from llm import cli as llm_cli

    model_id = hermetic_venice_model()
    monkeypatch.setenv("LLM_VENICE_KEY", "test-venice-key")
    captured = {}

    def fake_execute(self, prompt, stream=False, **kwargs):
        captured.update(self.build_kwargs(prompt, stream))
        return iter(["Mock response"])

    with patch.object(VeniceChat, "execute", fake_execute):
        result = cli_runner.invoke(
            llm_cli.cli,
            [
                "prompt",
                "-m",
                model_id,
                "-o",
                "extra_body",
                '{"future": 1, "venice_parameters": {"new_flag": true}}',
                "-o",
                "strip_thinking_response",
                "1",
                "--no-log",
                "Test prompt",
            ],
        )
        assert result.exit_code == 0, result.output
        assert captured["extra_body"] == {
            "future": 1,
            "venice_parameters": {"new_flag": True, "strip_thinking_response": True},
        }

        result = cli_runner.invoke(
            llm_cli.cli,
            ["prompt", "-m", model_id, "-o", "extra_body", '{"top_k": 5}', "--no-log", "x"],
        )
        assert result.exit_code != 0
        assert "reserved fields: top_k" in result.output


def test_new_parameters_validation():
    """Test validation for new parameters focusing on error cases and JSON parsing."""
    # Invalid min_p values
    with pytest.raises(ValidationError) as exc_info:
        VeniceChatOptions(min_p=-0.1)
    assert "greater than or equal to 0" in str(exc_info.value).lower()

    with pytest.raises(ValidationError) as exc_info:
        VeniceChatOptions(min_p=1.1)
    assert "less than or equal to 1" in str(exc_info.value).lower()

    # Invalid top_k values
    with pytest.raises(ValidationError) as exc_info:
        VeniceChatOptions(top_k=-1)
    assert "greater than or equal to 0" in str(exc_info.value).lower()

    # Invalid repetition_penalty values
    with pytest.raises(ValidationError) as exc_info:
        VeniceChatOptions(repetition_penalty=-0.1)
    assert "greater than or equal to 0" in str(exc_info.value).lower()

    # Valid stop_token_ids values (JSON string) should parse
    options = VeniceChatOptions(stop_token_ids="[151643, 151645]")
    assert options.stop_token_ids == [151643, 151645]

    options = VeniceChatOptions(stop_token_ids="[]")
    assert options.stop_token_ids == []

    # Test invalid stop_token_ids values (invalid JSON)
    # Pydantic validates type before our validator runs,
    # and wraps ValueError into ValidationError
    with pytest.raises(ValidationError) as exc_info:
        VeniceChatOptions(stop_token_ids="[not valid json")
    assert "Invalid JSON" in str(exc_info.value)

    # Test invalid stop_token_ids values (not an array)
    with pytest.raises(ValidationError) as exc_info:
        VeniceChatOptions(stop_token_ids='{"not": "array"}')
    assert "must be an array" in str(exc_info.value)

    # Test invalid stop_token_ids values (not integers in list)
    with pytest.raises(ValidationError):
        VeniceChatOptions(stop_token_ids=[1.5, 2.5])  # type: ignore[invalid-argument-type]

    # Test invalid stop_token_ids values (non-integers in JSON string)
    with pytest.raises(ValidationError) as exc_info:
        VeniceChatOptions(stop_token_ids="[1.5, 2.5]")
    assert "must be integers" in str(exc_info.value)


def test_new_parameters_build_kwargs():
    """Test that new parameters are moved into extra_body in build_kwargs output."""
    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
    )

    # Test min_p parameter is in extra_body, not top-level
    options = VeniceChatOptions(min_p=0.05)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)
    assert "min_p" not in kwargs, "min_p should not be at top level"
    assert "extra_body" in kwargs
    assert kwargs["extra_body"]["min_p"] == 0.05

    # Test top_k parameter
    options = VeniceChatOptions(top_k=40)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)
    assert "top_k" not in kwargs, "top_k should not be at top level"
    assert "extra_body" in kwargs
    assert kwargs["extra_body"]["top_k"] == 40

    # Test repetition_penalty parameter
    options = VeniceChatOptions(repetition_penalty=1.2)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)
    assert "repetition_penalty" not in kwargs, "repetition_penalty should not be at top level"
    assert "extra_body" in kwargs
    assert kwargs["extra_body"]["repetition_penalty"] == 1.2

    # Test stop_token_ids parameter
    options = VeniceChatOptions(stop_token_ids=[151643, 151645])
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)
    assert "stop_token_ids" not in kwargs, "stop_token_ids should not be at top level"
    assert "extra_body" in kwargs
    assert kwargs["extra_body"]["stop_token_ids"] == [151643, 151645]

    # Test multiple parameters together
    options = VeniceChatOptions(
        min_p=0.05,
        top_k=40,
        repetition_penalty=1.2,
        stop_token_ids=[151643, 151645],
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)
    assert "extra_body" in kwargs
    assert kwargs["extra_body"]["min_p"] == 0.05
    assert kwargs["extra_body"]["top_k"] == 40
    assert kwargs["extra_body"]["repetition_penalty"] == 1.2
    assert kwargs["extra_body"]["stop_token_ids"] == [151643, 151645]

    # Test that None values are not included in extra_body
    options = VeniceChatOptions(min_p=None)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)
    assert "min_p" not in kwargs
    assert "extra_body" not in kwargs or "min_p" not in kwargs.get("extra_body", {})

    # Test combination with existing parameters (temperature, max_tokens)
    # These should stay at top level
    options = VeniceChatOptions(
        min_p=0.05,
        top_k=40,
        temperature=0.7,
        max_tokens=100,
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)
    assert kwargs["extra_body"]["min_p"] == 0.05
    assert kwargs["extra_body"]["top_k"] == 40
    assert kwargs["temperature"] == 0.7, "temperature should stay at top level"
    assert kwargs["max_tokens"] == 100, "max_tokens should stay at top level"


def test_new_parameters_with_streaming():
    """Test that new parameters work correctly with streaming enabled."""
    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
    )

    options = VeniceChatOptions(
        min_p=0.05,
        top_k=40,
        repetition_penalty=1.2,
        stop_token_ids=[151643, 151645],
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=True)

    # Verify all parameters are in extra_body when streaming
    assert "extra_body" in kwargs
    assert kwargs["extra_body"]["min_p"] == 0.05
    assert kwargs["extra_body"]["top_k"] == 40
    assert kwargs["extra_body"]["repetition_penalty"] == 1.2
    assert kwargs["extra_body"]["stop_token_ids"] == [151643, 151645]
    assert "stream_options" in kwargs
    assert kwargs["stream_options"]["include_usage"] is True

    # Enable web search validator (invalid value)
    with pytest.raises(ValidationError) as exc_info:
        VeniceChatOptions(enable_web_search="invalid")
    assert "enable_web_search must be one of" in str(exc_info.value)


def test_new_parameters_merge_with_venice_parameters():
    """Test that new parameters merge correctly with venice_parameters."""
    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
    )

    # Test merging top-level Venice params with venice_parameters
    options = VeniceChatOptions(
        min_p=0.05,
        top_k=40,
        strip_thinking_response=True,
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    assert "extra_body" in kwargs
    # Venice parameters should be nested
    assert kwargs["extra_body"]["venice_parameters"]["strip_thinking_response"] is True
    # Top-level parameters should be at extra_body root
    assert kwargs["extra_body"]["min_p"] == 0.05
    assert kwargs["extra_body"]["top_k"] == 40

    # Test all top-level parameters together
    options = VeniceChatOptions(
        min_p=0.05,
        top_k=40,
        repetition_penalty=1.2,
        stop_token_ids=[151643, 151645],
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    assert kwargs["extra_body"]["min_p"] == 0.05
    assert kwargs["extra_body"]["top_k"] == 40
    assert kwargs["extra_body"]["repetition_penalty"] == 1.2
    assert kwargs["extra_body"]["stop_token_ids"] == [151643, 151645]

    # Test that all parameters work together
    options = VeniceChatOptions(
        min_p=0.05,
        top_k=40,
        repetition_penalty=1.2,
        stop_token_ids=[151643, 151645],
        strip_thinking_response=True,
        disable_thinking=False,
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    # All venice_parameters should be preserved
    assert kwargs["extra_body"]["venice_parameters"]["strip_thinking_response"] is True
    assert kwargs["extra_body"]["venice_parameters"]["disable_thinking"] is False
    # Top-level parameters should all be present
    assert kwargs["extra_body"]["min_p"] == 0.05
    assert kwargs["extra_body"]["top_k"] == 40
    assert kwargs["extra_body"]["repetition_penalty"] == 1.2
    assert kwargs["extra_body"]["stop_token_ids"] == [151643, 151645]


def test_new_parameters_no_extra_body_pollution():
    """Test that new parameters don't pollute extra_body when not specified."""
    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
    )

    # Test with only venice_parameters, no top-level parameters
    options = VeniceChatOptions(
        strip_thinking_response=True,
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    assert "extra_body" in kwargs
    assert kwargs["extra_body"]["venice_parameters"]["strip_thinking_response"] is True
    # Top-level parameters should not appear
    assert "min_p" not in kwargs["extra_body"]
    assert "top_k" not in kwargs["extra_body"]
    assert "repetition_penalty" not in kwargs["extra_body"]
    assert "stop_token_ids" not in kwargs["extra_body"]

    # Test with no options at all
    prompt = Prompt(prompt="Test", model=chat)
    kwargs = chat.build_kwargs(prompt, stream=False)

    # extra_body should not exist if there are no parameters to include
    assert "extra_body" not in kwargs


def test_new_parameters_cli_usage(cli_runner, monkeypatch, hermetic_venice_model):
    """Test that new parameters work via CLI and don't cause runtime errors."""
    from unittest.mock import patch

    model_id = hermetic_venice_model()
    monkeypatch.setenv("LLM_VENICE_KEY", "test-venice-key")

    with patch.object(
        VeniceChat,
        "execute",
        side_effect=lambda *args, **kwargs: iter(["Mock response"]),
    ):
        from llm import cli as llm_cli

        # Test min_p parameter
        result = cli_runner.invoke(
            llm_cli.cli,
            [
                "prompt",
                "-m",
                model_id,
                "-o",
                "min_p",
                "0.05",
                "--no-log",
                "Test prompt",
            ],
        )
        assert result.exit_code == 0, f"Command failed with: {result.output}"

        # Test top_k parameter
        result = cli_runner.invoke(
            llm_cli.cli,
            [
                "prompt",
                "-m",
                model_id,
                "-o",
                "top_k",
                "40",
                "--no-log",
                "Test prompt",
            ],
        )
        assert result.exit_code == 0, f"Command failed with: {result.output}"

        # Test repetition_penalty parameter
        result = cli_runner.invoke(
            llm_cli.cli,
            [
                "prompt",
                "-m",
                model_id,
                "-o",
                "repetition_penalty",
                "1.2",
                "--no-log",
                "Test prompt",
            ],
        )
        assert result.exit_code == 0, f"Command failed with: {result.output}"

        # Test stop_token_ids parameter with JSON string
        result = cli_runner.invoke(
            llm_cli.cli,
            [
                "prompt",
                "-m",
                model_id,
                "-o",
                "stop_token_ids",
                "[151643, 151645]",
                "--no-log",
                "Test prompt",
            ],
        )
        assert result.exit_code == 0, f"Command failed with: {result.output}"

        # Test multiple parameters together
        result = cli_runner.invoke(
            llm_cli.cli,
            [
                "prompt",
                "-m",
                model_id,
                "-o",
                "min_p",
                "0.05",
                "-o",
                "top_k",
                "40",
                "-o",
                "repetition_penalty",
                "1.2",
                "-o",
                "stop_token_ids",
                "[151643, 151645]",
                "--no-log",
                "Test prompt",
            ],
        )
        assert result.exit_code == 0, f"Command failed with: {result.output}"


def test_cli_web_search_capability_enforced_via_catalog(
    cli_runner, monkeypatch, hermetic_venice_model
):
    """Web search must be rejected through the real CLI model-resolution path.

    Regression test: registers the hermetic model WITHOUT web search support and
    does not mock VeniceChat.prompt, so build_kwargs runs and the capability guard
    fires. This guards against the dead-code pattern where a capability was set on
    a throwaway llm.get_model() instance that the CLI never used.
    """
    from llm import cli as llm_cli

    model_id = hermetic_venice_model()  # no supportsWebSearch capability
    monkeypatch.setenv("LLM_VENICE_KEY", "test-venice-key")

    result = cli_runner.invoke(
        llm_cli.cli,
        [
            "prompt",
            "-m",
            model_id,
            "-o",
            "enable_web_search",
            "on",
            "--no-log",
            "Test prompt",
        ],
    )
    assert result.exit_code != 0
    assert "does not support web search" in result.output


def test_new_parameters_request_shape_client_call(monkeypatch):
    """Spy on the OpenAI client call to ensure request shape is correct.

    Verifies that the four Venice-specific parameters do not appear at the
    top-level of the API call and are instead included inside extra_body.
    Also checks that unrelated options (e.g. temperature) remain top-level
    and that stream_options is present when streaming.
    """
    from llm import Prompt
    from llm_venice import VeniceChat

    captured_kwargs = {}

    class FakeCompletions:
        def create(self, **kwargs):
            # Capture all keyword arguments passed to the API call
            captured_kwargs.update(kwargs)
            # Return an empty iterable for streaming branch
            return []

    class FakeChat:
        def __init__(self):
            self.completions = FakeCompletions()

    class FakeClient:
        def __init__(self):
            self.chat = FakeChat()

    # Patch get_client to return our fake client
    monkeypatch.setattr(VeniceChat, "get_client", lambda self, key: FakeClient())

    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
    )

    options = VeniceChatOptions(
        min_p=0.05,
        top_k=40,
        repetition_penalty=1.2,
        stop_token_ids=[151643, 151645],
        temperature=0.7,
        max_tokens=25,
    )
    prompt_obj = Prompt(prompt="Test request shape", model=chat, options=options)

    # Execute with streaming to take the simpler code path
    response = Response(prompt_obj, chat, stream=True)
    list(chat.execute(prompt_obj, stream=True, response=response))

    # Ensure our fake client was called with expected shape
    assert "extra_body" in captured_kwargs, "extra_body must be included"
    assert captured_kwargs["extra_body"]["min_p"] == 0.05
    assert captured_kwargs["extra_body"]["top_k"] == 40
    assert captured_kwargs["extra_body"]["repetition_penalty"] == 1.2
    assert captured_kwargs["extra_body"]["stop_token_ids"] == [151643, 151645]

    # These should NOT appear at the top-level
    assert "min_p" not in captured_kwargs
    assert "top_k" not in captured_kwargs
    assert "repetition_penalty" not in captured_kwargs
    assert "stop_token_ids" not in captured_kwargs

    # Unrelated options should remain top-level
    assert captured_kwargs["temperature"] == 0.7
    assert captured_kwargs["max_tokens"] == 25

    # Streaming should add stream_options.include_usage
    assert captured_kwargs.get("stream_options") == {"include_usage": True}

    # Sanity check for other required arguments
    assert isinstance(captured_kwargs.get("messages"), list)


def test_web_search_capability_guard():
    """Test that ModelError is raised when web search is requested on unsupported model.

    This verifies that the error handling works for both CLI and Python API usage.
    """
    import llm

    # Create a model that doesn't support web search
    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
        supports_web_search=False,
    )

    # Create prompt with web search enabled
    options = VeniceChatOptions(enable_web_search="on")
    prompt_obj = Prompt(prompt="Test", model=chat, options=options)

    # Should raise llm.ModelError (not click.ClickException)
    with pytest.raises(llm.ModelError) as exc_info:
        chat.build_kwargs(prompt_obj, stream=False)

    assert "does not support web search" in str(exc_info.value)
    assert "venice/test-model" in str(exc_info.value)

    # Verify that a model WITH web search support doesn't raise
    chat.supports_web_search = True
    kwargs = chat.build_kwargs(prompt_obj, stream=False)
    assert "extra_body" in kwargs
    assert "venice_parameters" in kwargs["extra_body"]
    assert kwargs["extra_body"]["venice_parameters"]["enable_web_search"] == "on"

    # Web scraping should work regardless of web_search
    scraping_options = VeniceChatOptions(enable_web_scraping=True)
    scraping_prompt = Prompt(prompt="Test", model=chat, options=scraping_options)
    kwargs = chat.build_kwargs(scraping_prompt, stream=False)
    assert kwargs["extra_body"]["venice_parameters"]["enable_web_scraping"] is True

    kwargs = chat.build_kwargs(scraping_prompt, stream=False)
    assert kwargs["extra_body"]["venice_parameters"]["enable_web_scraping"] is True


def test_web_search_citation_parameters_options():
    """Test that web search citation parameters can be set in VeniceChatOptions."""
    # Test enable_web_citations
    options = VeniceChatOptions(enable_web_citations=True)
    assert options.enable_web_citations is True

    options = VeniceChatOptions(enable_web_citations=False)
    assert options.enable_web_citations is False

    # Test include_search_results_in_stream
    options = VeniceChatOptions(include_search_results_in_stream=True)
    assert options.include_search_results_in_stream is True

    options = VeniceChatOptions(include_search_results_in_stream=False)
    assert options.include_search_results_in_stream is False

    # Test both together
    options = VeniceChatOptions(
        enable_web_citations=True,
        include_search_results_in_stream=True,
    )
    assert options.enable_web_citations is True
    assert options.include_search_results_in_stream is True


def test_web_search_citation_parameters_build_kwargs():
    """Test that web search citation parameters are properly passed in build_kwargs."""
    chat = VeniceChat(
        model_id="venice/test-model",
        model_name="test-model",
        api_base="https://api.venice.ai/api/v1",
    )
    import llm

    # Should reject citations/search-results when model lacks web search
    options = VeniceChatOptions(enable_web_citations=True)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    with pytest.raises(llm.ModelError, match="does not support web search"):
        chat.build_kwargs(prompt, stream=False)

    options = VeniceChatOptions(include_search_results_in_stream=True)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    with pytest.raises(llm.ModelError, match="does not support web search"):
        chat.build_kwargs(prompt, stream=False)

    # Enable support but require web search to be turned on
    chat.supports_web_search = True

    options = VeniceChatOptions(enable_web_scraping=True)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)
    assert kwargs["extra_body"]["venice_parameters"]["enable_web_scraping"] is True

    options = VeniceChatOptions(enable_web_citations=True)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    with pytest.raises(llm.ModelError, match="enable_web_search must be set to 'on' or 'auto'"):
        chat.build_kwargs(prompt, stream=False)

    options = VeniceChatOptions(include_search_results_in_stream=True)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    with pytest.raises(llm.ModelError, match="enable_web_search must be set to 'on' or 'auto'"):
        chat.build_kwargs(prompt, stream=False)

    # Test enable_web_citations with web search enabled
    options = VeniceChatOptions(enable_web_search="on", enable_web_citations=True)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    assert "extra_body" in kwargs
    assert "venice_parameters" in kwargs["extra_body"]
    assert kwargs["extra_body"]["venice_parameters"]["enable_web_citations"] is True

    # Test include_search_results_in_stream with web search enabled
    options = VeniceChatOptions(enable_web_search="auto", include_search_results_in_stream=True)
    prompt = Prompt(prompt="Test", model=chat, options=options)
    kwargs = chat.build_kwargs(prompt, stream=False)

    assert "extra_body" in kwargs
    assert "venice_parameters" in kwargs["extra_body"]
    assert kwargs["extra_body"]["venice_parameters"]["include_search_results_in_stream"] is True

    # Test both together with web search enabled
    options = VeniceChatOptions(
        enable_web_search="on",
        enable_web_citations=True,
        include_search_results_in_stream=True,
    )
    prompt = Prompt(prompt="Test", model=chat, options=options)

    # Set web search support to avoid validation error
    chat.supports_web_search = True
    kwargs = chat.build_kwargs(prompt, stream=False)

    assert "extra_body" in kwargs
    assert "venice_parameters" in kwargs["extra_body"]
    venice_params = kwargs["extra_body"]["venice_parameters"]
    assert venice_params["enable_web_search"] == "on"
    assert venice_params["enable_web_citations"] is True
    assert venice_params["include_search_results_in_stream"] is True


def test_cli_venice_o_options_web_search_citations(cli_runner, monkeypatch, hermetic_venice_model):
    """Citations and streamed search results still reach the request via -o."""
    from unittest.mock import patch

    from llm import cli as llm_cli

    model_id = hermetic_venice_model(capabilities={"supportsWebSearch": True})
    monkeypatch.setenv("LLM_VENICE_KEY", "test-venice-key")
    captured = {}

    def fake_execute(self, prompt, stream=False, **kwargs):
        captured["kwargs"] = self.build_kwargs(prompt, stream=stream)
        return iter(["Mock response"])

    with patch.object(VeniceChat, "execute", fake_execute):
        result = cli_runner.invoke(
            llm_cli.cli,
            [
                "prompt",
                "-m",
                model_id,
                "-o",
                "enable_web_search",
                "on",
                "-o",
                "enable_web_citations",
                "1",
                "-o",
                "include_search_results_in_stream",
                "1",
                "--no-log",
                "--no-stream",
                "Test prompt",
            ],
        )
        assert result.exit_code == 0, f"Command failed with: {result.output}"
        venice_params = captured["kwargs"]["extra_body"]["venice_parameters"]
        assert venice_params["enable_web_search"] == "on"
        assert venice_params["enable_web_citations"] is True
        assert venice_params["include_search_results_in_stream"] is True


def stream_chunk(choices=(), **fields):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "venice-model",
        "choices": list(choices),
        **fields,
    }


def delta(index=0, finish_reason=None, **fields):
    return {"index": index, "delta": fields, "finish_reason": finish_reason}


VENICE_STREAM = [
    stream_chunk(
        [delta(role="assistant", content="", reasoning_content="Think")],
        venice_parameters={
            "enable_web_search": "on",
            "web_search_citations": [{"title": "Venice", "url": "https://venice.ai"}],
        },
    ),
    stream_chunk(
        [
            delta(
                reasoning_content="ing.",
                reasoning_details=[{"type": "reasoning.text", "text": "Thinking.", "index": 0}],
                thought_signature="sig-1",
                extra_content={"google": {"thought_signature": "sig-1"}},
            )
        ]
    ),
    stream_chunk(
        [
            delta(
                content="Hello",
                reasoning_details=[{"type": "reasoning.encrypted", "data": "abc", "index": 1}],
            )
        ]
    ),
    stream_chunk(
        [
            {
                **delta(
                    finish_reason="stop",
                    content=" world",
                    cache_control={"type": "ephemeral", "ttl": "1h"},
                ),
                "stop_reason": "end_turn",
            }
        ]
    ),
    stream_chunk(
        usage={
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {
                "cached_tokens": 2,
                "cache_creation_input_tokens": 6,
                "cache_write_tokens": 6,
                "cache_creation_5m_input_tokens": 4,
                "cache_creation_1h_input_tokens": 2,
            },
        },
        cost={"usd": 0.0012, "diem": 0.5},
        prompt_logprobs={"1": {"logprob": -0.5, "decoded_token": "hi"}},
        venice_parameters={"enable_web_search": "on", "include_venice_system_prompt": True},
    ),
]

VENICE_METADATA = {
    "venice_parameters": {
        "enable_web_search": "on",
        "web_search_citations": [{"title": "Venice", "url": "https://venice.ai"}],
        "include_venice_system_prompt": True,
    },
    "cost": {"usd": 0.0012, "diem": 0.5},
    "prompt_logprobs": {"1": {"logprob": -0.5, "decoded_token": "hi"}},
    "stop_reason": "end_turn",
    "reasoning_content": "Thinking.",
    "reasoning_details": [
        {"type": "reasoning.text", "text": "Thinking.", "index": 0},
        {"type": "reasoning.encrypted", "data": "abc", "index": 1},
    ],
    "thought_signature": "sig-1",
    "extra_content": {"google": {"thought_signature": "sig-1"}},
    "cache_control": {"type": "ephemeral", "ttl": "1h"},
}


def add_stream(httpx2_mock, chunks):
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    httpx2_mock.add_response(
        method="POST",
        url=CHAT_URL,
        content=body.encode(),
        headers={"content-type": "text/event-stream"},
    )


def stream_text(model, **kwargs):
    """Stream a prompt to completion; return its text and response."""
    if isinstance(model, AsyncChat):

        async def run():
            response = model.prompt("hi", stream=True, **kwargs)
            return await response.text(), response

        return asyncio.run(run())
    response = model.prompt("hi", stream=True, **kwargs)
    return response.text(), response


def json_of(response) -> dict:
    data = response.response_json
    assert isinstance(data, dict)
    return data


def llm_response_json(httpx2_mock, chunks):
    """What llm's own Chat model records for the same stream."""
    add_stream(httpx2_mock, chunks)
    _, response = stream_text(Chat("venice-model", api_base=API_BASE), key="test")
    return json_of(response)


@pytest.mark.parametrize("is_async", [False, True])
def test_streaming_keeps_venice_metadata_beside_llm_fields(
    is_async, httpx2_mock, mock_venice_api_key
):
    baseline = llm_response_json(httpx2_mock, VENICE_STREAM)
    add_stream(httpx2_mock, VENICE_STREAM)
    model = (AsyncVeniceChat if is_async else VeniceChat)("venice-model")

    text, response = stream_text(model)

    assert text == "Hello world"
    data = json_of(response)
    # llm's flattened keys and values are unchanged.
    assert {key: data[key] for key in baseline} == baseline
    assert baseline["content"] == "Hello world" and baseline["finish_reason"] == "stop"
    assert {key: value for key, value in data.items() if key not in baseline} == VENICE_METADATA
    # TTL-split cache writes survive in usage.
    assert data["usage"]["prompt_tokens_details"] == {
        "cached_tokens": 2,
        "cache_creation_input_tokens": 6,
        "cache_write_tokens": 6,
        "cache_creation_5m_input_tokens": 4,
        "cache_creation_1h_input_tokens": 2,
    }


def test_streaming_without_venice_fields_matches_llm(httpx2_mock, mock_venice_api_key):
    plain = [
        stream_chunk([delta(role="assistant", content="Hi")]),
        stream_chunk([delta(finish_reason="stop", content="!")]),
        stream_chunk(usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}),
    ]
    baseline = llm_response_json(httpx2_mock, plain)
    add_stream(httpx2_mock, plain)
    model = VeniceChat("venice-model")

    text, response = stream_text(model)

    assert text == "Hi!"
    assert json_of(response) == baseline


def test_streaming_ignores_metadata_of_other_choices(httpx2_mock, mock_venice_api_key):
    chunks = [
        stream_chunk(
            [
                delta(content="A", reasoning_content="first"),
                delta(1, content="B", reasoning_content="second", thought_signature="other"),
            ]
        ),
    ]
    add_stream(httpx2_mock, chunks)

    _, response = stream_text(VeniceChat("venice-model"))

    assert json_of(response)["reasoning_content"] == "first"
    assert "thought_signature" not in json_of(response)


def cost_stream(text, usd):
    return [
        stream_chunk([delta(role="assistant", content=text)]),
        stream_chunk([delta(finish_reason="stop")], cost={"usd": usd}),
    ]


def test_interleaved_sync_streams_keep_their_own_metadata(httpx2_mock, mock_venice_api_key):
    add_stream(httpx2_mock, cost_stream("A", 1))
    add_stream(httpx2_mock, cost_stream("B", 2))
    model = VeniceChat("venice-model")
    first = model.prompt("one", stream=True)
    second = model.prompt("two", stream=True)

    pieces = [piece for pair in zip_longest(first, second) for piece in pair if piece]

    assert pieces == ["A", "B"]
    assert json_of(first)["cost"] == {"usd": 1}
    assert json_of(second)["cost"] == {"usd": 2}


def test_concurrent_async_streams_keep_their_own_metadata(httpx2_mock, mock_venice_api_key):
    add_stream(httpx2_mock, cost_stream("A", 1))
    add_stream(httpx2_mock, cost_stream("B", 2))
    model = AsyncVeniceChat("venice-model")

    async def run():
        responses = [model.prompt(text, stream=True) for text in ("one", "two")]
        texts = await asyncio.gather(*(response.text() for response in responses))
        return list(zip(texts, responses))

    results = asyncio.run(run())

    assert sorted((text, json_of(response)["cost"]["usd"]) for text, response in results) == [
        ("A", 1),
        ("B", 2),
    ]


COMPLETION = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "venice-model",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.mark.parametrize("cls", [VeniceChat, AsyncVeniceChat])
def test_request_options_reach_the_request_body(
    cls, httpx2_mock, request_json, mock_venice_api_key
):
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=COMPLETION)
    model = cls("venice-model")
    options = {
        "reasoning": '{"effort": "high", "summary": "auto"}',
        "verbosity": "auto",
        "prompt_cache_retention": "extended",
        "fallbacks": '["venice/claude-opus-4-8", {"model": "claude-sonnet-5"}]',
        "anon_user_id": "end-user-123",
    }

    async def run_async():
        return await model.prompt("hi", stream=False, **options).text()

    text = asyncio.run(run_async()) if cls is AsyncVeniceChat else None
    if text is None:
        text = model.prompt("hi", stream=False, **options).text()

    assert text == "ok"
    payload = request_json()
    assert payload["reasoning"] == {"effort": "high", "summary": "auto"}
    assert payload["verbosity"] == "auto"
    assert payload["prompt_cache_retention"] == "extended"
    assert payload["fallbacks"] == [{"model": "claude-opus-4-8"}, {"model": "claude-sonnet-5"}]
    assert payload["anon_user_id"] == "end-user-123"


def test_cli_logs_reasoning_options(
    cli_runner, hermetic_venice_model, httpx2_mock, mock_venice_api_key
):
    from llm.cli import cli

    model = hermetic_venice_model()
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=COMPLETION)
    result = cli_runner.invoke(
        cli, ["-m", model, "--no-stream", "-o", "reasoning", '{"enabled":false}', "hi"]
    )
    assert result.exit_code == 0, result.exception
    logs = cli_runner.invoke(cli, ["logs", "--json"])
    assert logs.exit_code == 0, logs.exception
    assert json.loads(logs.stdout)[0]["options_json"]["reasoning"] == {"enabled": False}


@pytest.mark.parametrize(
    "options",
    [
        {"prompt_cache_retention": "1h"},
        {"verbosity": "loud"},
        {"reasoning": {"summary": "long"}},
        {"reasoning": {"effort": "high", "budget": 100}},
        {"reasoning": "[1]"},
        {"reasoning": "{not json"},
        {"fallbacks": ["model"] * 11},
        {"fallbacks": [""]},
        {"fallbacks": ["venice/"]},
        {"fallbacks": '{"model": "x"}'},
        {"fallbacks": "[not json"},
        {"fallbacks": [{"model": "x", "provider": "y"}]},
        {"image_detail": "max"},
    ],
)
def test_request_options_are_validated(options):
    with pytest.raises(ValidationError):
        VeniceChatOptions.model_validate(options)


def test_image_detail_original_reaches_image_attachments(
    httpx2_mock, request_json, mock_venice_api_key
):
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=COMPLETION)
    model = VeniceChat("venice-model", vision=True)
    image = llm.Attachment(content=b"\x89PNG\r\n\x1a\nimage", type="image/png")

    model.prompt("Describe", attachments=[image], stream=False, image_detail="original").text()

    (part,) = [
        part for part in request_json()["messages"][-1]["content"] if part["type"] == "image_url"
    ]
    assert part["image_url"]["detail"] == "original"


@pytest.mark.parametrize("cls", [VeniceChat, AsyncVeniceChat])
def test_llm_option_flags_do_not_replace_venice_options(cls):
    """llm's _Shared.__init__ would assign a generic OpenAI Options class."""
    model = cls(
        "venice-model",
        reasoning=True,
        verbosity=True,
        image_detail_original=True,
        service_tier=True,
    )
    assert issubclass(model.Options, VeniceChat.Options)
    assert {"min_p", "fallbacks", "reasoning"} <= set(model.Options.model_fields)
    assert model.Options.model_validate({"image_detail": "original"}).image_detail == "original"


@pytest.mark.parametrize("cls", [VeniceChat, AsyncVeniceChat])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "returned_model,expected",
    [
        ("venice-model", None),
        ("claude-opus-4-8", "venice/claude-opus-4-8"),
        ("venice/claude-opus-4-8", "venice/claude-opus-4-8"),
        ("openai-gpt-4o-mini-2024-07-18", "venice/openai-gpt-4o-mini-2024-07-18"),
        ("", None),
    ],
)
def test_resolved_model_recorded_when_different(
    cls, stream, returned_model, expected, httpx2_mock, mock_venice_api_key
):
    if stream:
        chunks = [
            {
                **stream_chunk([delta(role="assistant", content="ok")]),
                "model": returned_model,
            },
            {
                **stream_chunk([delta(finish_reason="stop")]),
                "model": returned_model,
            },
        ]
        add_stream(httpx2_mock, chunks)
    else:
        httpx2_mock.add_response(
            method="POST", url=CHAT_URL, json={**COMPLETION, "model": returned_model}
        )
    model = cls("venice-model")

    async def run_async():
        response = model.prompt("hi", stream=stream)
        await response.text()
        return response

    if cls is AsyncVeniceChat:
        response = asyncio.run(run_async())
    else:
        response = model.prompt("hi", stream=stream)
        response.text()

    assert response.resolved_model == expected


def test_cli_logs_match_resolved_model_and_condense_payload(
    cli_runner, hermetic_venice_model, httpx2_mock, mock_venice_api_key
):
    import sqlite_utils
    from llm.cli import cli

    model = hermetic_venice_model()
    default_vp = dict(VeniceChat.json_replacements["venice_parameters_0"])
    body = {
        **COMPLETION,
        "model": "remapped-model",
        "venice_parameters": default_vp,
    }
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=body)

    result = cli_runner.invoke(cli, ["-m", model, "--no-stream", "hi"])
    assert result.exit_code == 0, result.exception

    # Stored turn payload condenses Venice's default venice_parameters block.
    db_path = cli_runner.invoke(cli, ["logs", "path"]).stdout.strip()
    db = sqlite_utils.Database(db_path)
    stored_row = next(db["turns"].rows)
    assert stored_row["resolved_model"] == "venice/remapped-model"
    assert '"m.venice_parameters_0"' in stored_row["response_json"]

    # Both requested and resolved model IDs match in llm logs -m, and the
    # resolved response_json round-trips losslessly.
    for query_model in (model, "venice/remapped-model"):
        logs = cli_runner.invoke(cli, ["logs", "-m", query_model, "--json"])
        assert logs.exit_code == 0, logs.exception
        entries = json.loads(logs.stdout)
        assert len(entries) == 1
        assert entries[0]["resolved_model"] == "venice/remapped-model"
        assert entries[0]["response_json"]["venice_parameters"] == default_vp


@pytest.mark.parametrize("cls", [VeniceChat, AsyncVeniceChat])
def test_chat_json_replacements_extend_llm_and_condense(cls):
    from llm.default_plugins.openai_models import Responses
    from llm.logs import condense_payload, resolve_payload

    replacements = cls.json_replacements
    for key, value in Chat.json_replacements.items():
        assert replacements[key] == value
    for key, value in Responses.json_replacements.items():
        assert replacements[key] == value

    # Modified venice_parameters condenses as a merge-base patch and restores cleanly.
    modified_vp = {
        **replacements["venice_parameters_0"],
        "enable_web_search": "on",
        "include_venice_system_prompt": False,
    }
    sample = {**COMPLETION, "venice_parameters": modified_vp}
    condensed = condense_payload(sample, [], model_replacements=replacements)
    assert condensed is not None
    assert '"m.venice_parameters_0"' in condensed
    assert len(condensed) < len(json.dumps(sample))
    assert resolve_payload(condensed, [], model_replacements=replacements) == sample

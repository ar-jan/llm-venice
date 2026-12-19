"""Venice /responses: requests, routing headers, compat-lane streams, chat delegation."""

import asyncio
import json
import re
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import llm
import pytest
from llm.parts import ReasoningPart
from pydantic import ValidationError

from llm.cli import cli

from llm_venice import (
    AsyncVeniceChat,
    AsyncVeniceResponses,
    VeniceChat,
    VeniceResponses,
    VeniceWebSearch,
    VeniceXSearch,
)
from llm_venice.models.responses import (
    _CHAT_ONLY_OPTIONS,
    _VENICE_PARAMETERS,
    _events,
)

URL = "https://api.venice.ai/api/v1/responses"
FIXTURE = Path(__file__).parent / "fixtures/openapi.json"
REASONING_SPEC = {"capabilities": {"supportsReasoning": True}}


def message(text, item_id="msg_1"):
    return {
        "type": "message",
        "id": item_id,
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def payload(*output, status="completed", **extra):
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "test-model",
        "status": status,
        "output": list(output),
        "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        **extra,
    }


def sse(*events):
    lines = [f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def text_stream(text="Hello"):
    item = message(text)
    return sse(
        {"type": "response.created", "response": payload(status="in_progress")},
        {"type": "response.output_item.added", "output_index": 0, "item": {**item, "content": []}},
        {"type": "response.output_text.delta", "item_id": "msg_1", "delta": text},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": payload(item)},
    )


def add_response(httpx2_mock, *, stream, body=None, headers=None):
    headers = {"x-venice-responses-lane": "compat", **(headers or {})}
    if stream:
        httpx2_mock.add_response(
            method="POST",
            url=URL,
            content=body if body is not None else text_stream(),
            headers={"content-type": "text/event-stream", **headers},
        )
    else:
        httpx2_mock.add_response(
            method="POST", url=URL, json=body or payload(message("Hello")), headers=headers
        )


def run(model, *, stream=True, prompt="hi", **options):
    """Run a prompt to completion; return its text and response."""
    if isinstance(model, (AsyncVeniceResponses, AsyncVeniceChat)):

        async def go():
            response = model.prompt(prompt, stream=stream, **options)
            return await response.text(), response

        return asyncio.run(go())
    response = model.prompt(prompt, stream=stream, **options)
    return response.text(), response


def json_of(response) -> dict:
    data = response.response_json
    assert isinstance(data, dict)
    return data


def make(is_async=False, model_id="test-model", **kwargs):
    return (AsyncVeniceResponses if is_async else VeniceResponses)(model_id, **kwargs)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_requests_are_stateless_and_carry_the_bare_model(
    is_async, stream, httpx2_mock, mock_venice_api_key, request_json
):
    add_response(httpx2_mock, stream=stream)
    model = make(is_async, "venice/test-model")
    text, response = run(model, stream=stream, max_tokens=50)
    assert text == "Hello"
    assert str(model) == "Venice Responses: venice/test-model"
    body = request_json()
    assert body["model"] == "test-model"
    assert body["input"] == [{"role": "user", "content": "hi"}]
    assert body["store"] is False and "previous_response_id" not in body
    assert body["max_output_tokens"] == 50
    assert body.get("stream", False) is stream
    request = httpx2_mock.get_request()
    assert request.headers["authorization"] == "Bearer fake-venice-api-key"
    assert "x-venice-responses-mode" not in request.headers
    assert json_of(response)["venice_headers"] == {"x-venice-responses-lane": "compat"}


def test_mode_header_and_routing_headers(httpx2_mock, mock_venice_api_key):
    add_response(
        httpx2_mock,
        stream=False,
        headers={"x-venice-responses-compat-reason": "web_search", "x-other": "x"},
    )
    _, response = run(make(), stream=False, responses_api="compat")
    assert httpx2_mock.get_request().headers["x-venice-responses-mode"] == "compat"
    assert json_of(response)["venice_headers"] == {
        "x-venice-responses-lane": "compat",
        "x-venice-responses-compat-reason": "web_search",
    }


def test_venice_fields_are_sent(httpx2_mock, mock_venice_api_key, request_json):
    add_response(httpx2_mock, stream=False)
    run(
        make(supports_web_search=True),
        stream=False,
        anon_user_id="end-user",
        fallbacks='["venice/claude-opus-4-8"]',
        prompt_cache_retention="24h",
        include_venice_system_prompt=False,
        character_slug="alan-watts",
        enable_web_search="auto",
        enable_web_citations=True,
        extra_body='{"parallel_tool_calls": false, "venice_parameters": {"new_flag": 1}}',
    )
    body = request_json()
    assert body["anon_user_id"] == "end-user"
    assert body["fallbacks"] == [{"model": "claude-opus-4-8"}]
    assert body["prompt_cache_retention"] == "24h"
    assert body["parallel_tool_calls"] is False
    assert body["venice_parameters"] == {
        "new_flag": 1,
        "include_venice_system_prompt": False,
        "character_slug": "alan-watts",
        "enable_web_search": "auto",
        "enable_web_citations": True,
    }


def test_reasoning_settings(httpx2_mock, mock_venice_api_key, request_json):
    add_response(httpx2_mock, stream=False)
    add_response(httpx2_mock, stream=False)
    add_response(httpx2_mock, stream=False)
    # A reasoning model asks for summaries and encrypted reasoning, as llm does.
    run(make(model_spec=REASONING_SPEC), stream=False)
    assert request_json()["reasoning"] == {"summary": "auto"}
    assert request_json()["include"] == ["reasoning.encrypted_content"]
    run(
        make(model_spec=REASONING_SPEC),
        stream=False,
        reasoning='{"effort": "low", "summary": "detailed"}',
        reasoning_effort="high",
    )
    # reasoning_effort takes precedence over reasoning.effort, as in chat.
    assert request_json()["reasoning"] == {"summary": "detailed", "effort": "high"}
    run(make(), stream=False, reasoning='{"enabled": false}')
    assert request_json()["reasoning"] == {"enabled": False}
    assert "include" not in request_json()


def test_web_search_tool_becomes_venice_parameters(httpx2_mock, mock_venice_api_key, request_json):
    add_response(httpx2_mock, stream=False)
    model = make(supports_web_search=True)
    assert model.supported_server_side_tools == (VeniceWebSearch,)
    run(model, stream=False, tools=[VeniceWebSearch(mode="on")])
    body = request_json()
    assert "tools" not in body
    assert body["venice_parameters"] == {
        "enable_web_search": "on",
        "enable_web_citations": True,
        "enable_web_scraping": False,
    }


@pytest.mark.parametrize(
    "kwargs,options,message",
    [
        ({}, {"min_p": 0.1, "seed": 1}, "does not take seed, min_p"),
        ({}, {"verbosity": "low"}, "does not take verbosity"),
        ({}, {"enable_web_search": "on"}, "does not support web search"),
        (
            {"supports_web_search": True},
            {"enable_web_citations": True},
            "enable_web_search must be set to 'on' or 'auto'",
        ),
        (
            {"supports_web_search": True},
            {"enable_web_search": "off", "enable_web_citations": True},
            "enable_web_search must be set to 'on' or 'auto'",
        ),
        (
            {"supports_web_search": True},
            {"include_search_results_in_stream": True},
            "enable_web_search must be set to 'on' or 'auto'",
        ),
        (
            {},
            {"extra_body": '{"input": "x"}'},
            "extra_body conflicts with fields set by the request: input",
        ),
        (
            {"model_spec": {"capabilities": {"supportsE2EE": True}}},
            {},
            "E2EE model, which the Venice Responses API does not serve",
        ),
        (
            {
                "model_spec": MappingProxyType(
                    {"capabilities": MappingProxyType({"supportsE2EE": True})}
                )
            },
            {},
            "E2EE model, which the Venice Responses API does not serve",
        ),
        ({}, {"responses_api": "fast"}, "responses_api"),
    ],
)
def test_requests_that_cannot_be_served_fail_first(
    kwargs, options, message, httpx2_mock, mock_venice_api_key
):
    with pytest.raises((llm.ModelError, ValueError), match=message):
        run(make(**kwargs), stream=False, **options)
    assert not httpx2_mock.get_requests()


def test_web_search_off_is_allowed_without_web_search_capability(
    httpx2_mock, mock_venice_api_key, request_json
):
    add_response(httpx2_mock, stream=False)
    run(make(supports_web_search=False), stream=False, enable_web_search="off")
    assert request_json()["venice_parameters"] == {"enable_web_search": "off"}


def test_structured_output_schema_and_json_object(httpx2_mock, mock_venice_api_key, request_json):
    schema = {
        "type": "object",
        "properties": {
            "person": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            }
        },
        "required": ["person"],
    }
    original = json.loads(json.dumps(schema))
    # Venice requires strict mode with every object closed, as on Chat Completions.
    strict = json.loads(json.dumps(schema))
    strict["additionalProperties"] = False
    strict["properties"]["person"]["additionalProperties"] = False
    add_response(httpx2_mock, stream=False)
    add_response(httpx2_mock, stream=False)
    add_response(httpx2_mock, stream=False)

    run(make(supports_schema=True), stream=False, schema=schema)
    assert request_json()["text"] == {
        "format": {"type": "json_schema", "name": "output", "schema": strict, "strict": True}
    }
    assert schema == original

    run(
        chat_model(False, supports_schema=True),
        stream=False,
        responses_api="compat",
        schema=schema,
    )
    assert request_json()["text"]["format"]["strict"] is True
    assert request_json()["text"]["format"]["schema"] == strict
    assert schema == original

    run(make(), stream=False, json_object=True)
    assert request_json()["text"] == {"format": {"type": "json_object"}}

    with pytest.raises(ValueError, match="does not support schemas"):
        run(make(supports_schema=False), stream=False, schema=schema)
    map_schema = {"type": "object", "properties": {"counts": {"additionalProperties": {}}}}
    with pytest.raises(llm.ModelError, match=r"arbitrary keys at \$\.properties\.counts"):
        run(make(supports_schema=True), stream=False, schema=map_schema)
    assert len(httpx2_mock.get_requests()) == 3


def test_chat_only_flags_set_to_false_are_allowed(httpx2_mock, mock_venice_api_key, request_json):
    add_response(httpx2_mock, stream=False)
    run(
        make(),
        stream=False,
        enable_x_search=False,
        strip_thinking_response=False,
        disable_thinking=False,
    )
    body = request_json()
    assert "venice_parameters" not in body
    assert not {"enable_x_search", "strip_thinking_response", "disable_thinking"} & set(body)


def test_options_are_refused_before_attachments_are_resolved(httpx2_mock, mock_venice_api_key):
    # Reading this attachment would raise FileNotFoundError.
    attachment = llm.Attachment(path="/nonexistent/image.png", type="image/png")
    with pytest.raises(llm.ModelError, match="does not take seed"):
        run(make(vision=True), stream=False, attachments=[attachment], seed=1)
    map_schema = {"type": "object", "properties": {"counts": {"additionalProperties": {}}}}
    with pytest.raises(llm.ModelError, match="arbitrary keys"):
        run(
            make(vision=True, supports_schema=True),
            stream=False,
            attachments=[attachment],
            schema=map_schema,
        )
    assert not httpx2_mock.get_requests()


def test_x_search_is_refused(httpx2_mock, mock_venice_api_key):
    with pytest.raises(ValueError, match="does not support server-side tool 'venice_x_search'"):
        run(make(), stream=False, tools=[VeniceXSearch()])
    assert not httpx2_mock.get_requests()


def test_options_match_dated_fixture():
    schema = json.loads(FIXTURE.read_text())["schemas"]["ResponsesRequest"]
    properties = schema["properties"]
    for name in ("anon_user_id", "fallbacks", "prompt_cache_retention", "venice_parameters"):
        assert name in properties
    assert set(_VENICE_PARAMETERS) <= set(properties["venice_parameters"]["properties"])
    assert "enable_x_search" not in properties["venice_parameters"]["properties"]
    assert {"default", "extended", "24h"} <= set(properties["prompt_cache_retention"]["enum"])
    assert properties["fallbacks"]["items"]["required"] == ["model"]
    assert set(properties["reasoning"]["properties"]) == {"effort", "summary", "enabled"}
    formats = {
        variant["properties"]["type"]["enum"][0]: variant["properties"]
        for variant in properties["text"]["properties"]["format"]["oneOf"]
    }
    assert {"text", "json_object", "json_schema"} <= set(formats)
    assert {"name", "schema", "strict"} <= set(formats["json_schema"])
    # Chat-only options have no field in the Responses request.
    wire = {"stop_token_ids", "min_p", "top_k", "repetition_penalty", "logit_bias", "seed"}
    assert wire <= set(_CHAT_ONLY_OPTIONS)
    assert not wire & set(properties)


# Venice's compat lane and final statuses.

REASONING_ITEM = {
    "type": "reasoning",
    "id": "rs_1",
    "status": "completed",
    "summary": ["Thinking about it."],
}


def messages_of(response):
    if isinstance(response, llm.AsyncResponse):
        return asyncio.run(response.messages())
    return response.messages()


def compat_stream(*, final="response.completed", status="completed", output=None):
    item = message("Hi")
    output = output if output is not None else [REASONING_ITEM, item]
    extra = (
        {"incomplete_details": {"reason": "max_output_tokens"}} if status == "incomplete" else {}
    )
    return sse(
        {"type": "response.created", "response": payload(status="in_progress")},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "reasoning", "id": "rs_1", "status": "in_progress"},
        },
        {"type": "response.reasoning.delta", "item_id": "rs_1", "delta": "Thinking "},
        {"type": "response.reasoning.delta", "item_id": "rs_1", "delta": "about it."},
        {"type": "response.output_item.done", "output_index": 0, "item": REASONING_ITEM},
        {"type": "response.output_item.added", "output_index": 1, "item": {**item, "content": []}},
        {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hi"},
        {"type": "response.output_item.done", "output_index": 1, "item": item},
        {"type": final, "response": payload(*output, status=status, **extra)},
    )


@pytest.mark.parametrize("is_async", [False, True])
def test_compat_stream_reasoning_and_text(is_async, httpx2_mock, mock_venice_api_key):
    add_response(httpx2_mock, stream=True, body=compat_stream())
    text, response = run(make(is_async, model_spec=REASONING_SPEC))
    assert text == "Hi"
    reasoning = [
        part
        for message_ in messages_of(response)
        for part in message_.parts
        if isinstance(part, ReasoningPart)
    ]
    # The streamed text, then the item's metadata; the text is not repeated.
    assert "".join(part.text for part in reasoning) == "Thinking about it."
    meta = [part.provider_metadata for part in reasoning if part.provider_metadata]
    assert meta == [
        {
            "openai": {
                "id": "rs_1",
                "summary": [{"text": "Thinking about it.", "type": "summary_text"}],
            }
        }
    ]
    data = json_of(response)
    assert data["output"][0]["summary"] == [{"text": "Thinking about it.", "type": "summary_text"}]
    assert (response.input_tokens, response.output_tokens) == (5, 3)


@pytest.mark.parametrize("is_async", [False, True])
def test_compat_summaries_in_a_full_response(is_async, httpx2_mock, mock_venice_api_key):
    add_response(httpx2_mock, stream=False, body=payload(REASONING_ITEM, message("Hi")))
    text, response = run(make(is_async, model_spec=REASONING_SPEC), stream=False)
    assert text == "Hi"
    reasoning = [
        part
        for message_ in messages_of(response)
        for part in message_.parts
        if isinstance(part, ReasoningPart)
    ]
    assert [part.text for part in reasoning] == ["Thinking about it."]
    assert not reasoning[0].redacted


def test_compat_reasoning_is_replayed_on_the_next_turn(
    httpx2_mock, mock_venice_api_key, request_json
):
    add_response(httpx2_mock, stream=True, body=compat_stream())
    add_response(httpx2_mock, stream=False)
    model = make(model_spec=REASONING_SPEC)
    conversation = model.conversation()
    conversation.prompt("first").text()
    conversation.prompt("second").text()
    replayed = request_json()["input"]
    assert replayed[0] == {"role": "user", "content": "first"}
    assert {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"text": "Thinking about it.", "type": "summary_text"}],
    } in replayed
    assert replayed[-2:] == [
        {"role": "assistant", "content": "Hi"},
        {"role": "user", "content": "second"},
    ]
    assert "previous_response_id" not in request_json()


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_incomplete_responses_keep_their_status_output_and_usage(
    is_async, stream, httpx2_mock, mock_venice_api_key
):
    if stream:
        body = compat_stream(final="response.incomplete", status="incomplete")
    else:
        body = payload(
            message("Hi"), status="incomplete", incomplete_details={"reason": "content_filter"}
        )
    add_response(httpx2_mock, stream=stream, body=body)
    text, response = run(make(is_async), stream=stream)
    assert text == "Hi"
    data = json_of(response)
    assert data["status"] == "incomplete"
    assert data["incomplete_details"]["reason"] in ("max_output_tokens", "content_filter")
    assert response.output_tokens == 3
    assert data["venice_headers"] == {"x-venice-responses-lane": "compat"}


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "event,message",
    [
        (
            {
                "type": "response.failed",
                "response": payload(
                    status="failed", error={"code": "server_error", "message": "Upstream failed"}
                ),
            },
            "Venice response failed: Upstream failed (server_error)",
        ),
        (
            {"type": "error", "code": "rate_limited", "message": "Slow down", "param": None},
            "Venice response failed: Slow down (rate_limited)",
        ),
    ],
)
def test_failed_streams_raise(is_async, event, message, httpx2_mock, mock_venice_api_key):
    body = sse({"type": "response.created", "response": payload(status="in_progress")}, event)
    add_response(httpx2_mock, stream=True, body=body)
    with pytest.raises(llm.ModelError, match=re.escape(message)):
        run(make(is_async))


@pytest.mark.parametrize("is_async", [False, True])
def test_failed_non_streaming_response_raises(is_async, httpx2_mock, mock_venice_api_key):
    body = payload(status="failed", error={"code": "server_error", "message": "Upstream failed"})
    add_response(httpx2_mock, stream=False, body=body)
    with pytest.raises(llm.ModelError, match=re.escape("Upstream failed (server_error)")):
        run(make(is_async), stream=False)


def test_events_close_the_stream_when_abandoned():
    closed = []

    class Stream:
        def __iter__(self):
            yield SimpleNamespace(type="response.created")
            yield SimpleNamespace(type="response.output_text.delta", delta="x")

        def close(self):
            closed.append(True)

    events = _events(Stream())
    next(events)
    events.close()
    assert closed == [True]


# Chat models hand a prompt to /responses with the responses_api option.

CHAT_URL = "https://api.venice.ai/api/v1/chat/completions"


def chat_completion(text):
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


def chat_model(is_async, **kwargs):
    return (AsyncVeniceChat if is_async else VeniceChat)("venice/test-model", **kwargs)


def test_responses_models_take_the_chat_options():
    assert VeniceResponses.Options is VeniceChat.Options
    assert AsyncVeniceResponses.Options is VeniceChat.Options
    assert "responses_api" in VeniceChat.Options.model_fields


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_chat_models_delegate_with_responses_api(
    is_async, stream, httpx2_mock, mock_venice_api_key, request_json
):
    add_response(httpx2_mock, stream=stream, headers={"x-venice-responses-lane": "native"})
    model = chat_model(is_async, model_spec=REASONING_SPEC)
    text, response = run(model, stream=stream, responses_api="native", reasoning_effort="low")
    assert text == "Hello"
    request = httpx2_mock.get_request()
    assert str(request.url) == URL
    assert request.headers["x-venice-responses-mode"] == "native"
    assert request_json()["model"] == "test-model"
    assert request_json()["reasoning"] == {"summary": "auto", "effort": "low"}
    assert json_of(response)["venice_headers"] == {"x-venice-responses-lane": "native"}
    assert response.model is model


@pytest.mark.parametrize("is_async", [False, True])
def test_chat_models_keep_chat_completions_by_default(is_async, httpx2_mock, mock_venice_api_key):
    httpx2_mock.add_response(
        method="POST",
        url=CHAT_URL,
        json=chat_completion("Chat"),
    )
    text, _ = run(chat_model(is_async), stream=False)
    assert text == "Chat"
    assert str(httpx2_mock.get_request().url) == CHAT_URL


def test_async_delegation_closes_the_responses_stream_when_abandoned(monkeypatch):
    closed = []

    async def execute(self, *args):
        try:
            yield "a"
            yield "b"
        finally:
            closed.append(True)

    monkeypatch.setattr(AsyncVeniceResponses, "execute", execute)
    prompt: Any = SimpleNamespace(options=SimpleNamespace(responses_api="native"))
    model: Any = chat_model(True)

    async def go():
        events = model.execute(prompt, True, None)
        async for _ in events:
            break
        await events.aclose()
        return list(closed)

    # Checked inside the loop: asyncio.run's shutdown would close it anyway.
    assert asyncio.run(go()) == [True]


def test_delegated_x_search_is_refused(httpx2_mock, mock_venice_api_key):
    model = chat_model(False, supports_x_search=True)
    with pytest.raises(llm.ModelError, match="venice_x_search is not available"):
        run(model, stream=False, responses_api="auto", tools=[VeniceXSearch()])
    assert not httpx2_mock.get_requests()


def test_delegated_web_search_tool(httpx2_mock, mock_venice_api_key, request_json):
    add_response(httpx2_mock, stream=False)
    model = chat_model(False, supports_web_search=True)
    run(model, stream=False, responses_api="compat", tools=[VeniceWebSearch()])
    assert request_json()["venice_parameters"]["enable_web_search"] == "auto"


def test_responses_reject_audio_before_request(httpx2_mock, mock_venice_api_key):
    audio = llm.Attachment(content=b"audio", type="audio/wav")
    with pytest.raises(llm.ModelError, match="audio/wav.*use Chat Completions"):
        run(chat_model(False, audio=True), attachments=[audio], responses_api="compat")
    assert not httpx2_mock.get_requests()


@pytest.mark.parametrize("vision", [False, True])
def test_pdf_works_on_native_and_is_rejected_on_compat(
    vision, httpx2_mock, mock_venice_api_key, request_json
):
    pdf = llm.Attachment(content=b"%PDF-1.4\n", type="application/pdf")
    add_response(httpx2_mock, stream=False, headers={"x-venice-responses-lane": "native"})
    run(
        chat_model(False, vision=vision),
        stream=False,
        attachments=[pdf],
        responses_api="native",
    )
    content = request_json()["input"][0]["content"]
    assert content[1]["type"] == "input_file"
    assert content[1]["file_data"].startswith("data:application/pdf;base64,")

    with pytest.raises(llm.ModelError, match="compat lane.*application/pdf"):
        run(
            chat_model(False, vision=vision),
            stream=False,
            attachments=[pdf],
            responses_api="compat",
        )
    assert len(httpx2_mock.get_requests()) == 1


@pytest.mark.parametrize("is_async", [False, True])
def test_direct_responses_pdf_decoupled_from_vision_and_e2ee_excluded(
    is_async, httpx2_mock, mock_venice_api_key, request_json
):
    pdf = llm.Attachment(content=b"%PDF-1.4\n", type="application/pdf")
    non_vision = make(is_async, vision=False)
    assert non_vision.attachment_types == {"application/pdf"}
    add_response(httpx2_mock, stream=False, headers={"x-venice-responses-lane": "native"})
    run(non_vision, stream=False, attachments=[pdf], responses_api="native")
    assert request_json()["input"][0]["content"][1]["type"] == "input_file"

    with pytest.raises(llm.ModelError, match="compat lane.*application/pdf"):
        run(non_vision, stream=False, attachments=[pdf], responses_api="compat")

    e2ee = make(is_async, vision=True, model_spec={"capabilities": {"supportsE2EE": True}})
    assert "application/pdf" not in e2ee.attachment_types

    readonly_e2ee = make(
        is_async,
        vision=True,
        model_spec=MappingProxyType(
            {
                "capabilities": MappingProxyType(
                    {
                        "supportsE2EE": True,
                        "supportsReasoning": True,
                        "supportsReasoningEffort": False,
                    }
                )
            }
        ),
    )
    assert readonly_e2ee._reasoning is True
    assert "application/pdf" not in readonly_e2ee.attachment_types
    with pytest.raises(ValidationError):
        readonly_e2ee.Options.model_validate({"reasoning_effort": "high"})


@pytest.mark.parametrize(
    "capability,attachment,mode,match",
    [
        (
            {"audio": True},
            llm.Attachment(content=b"audio", type="audio/wav"),
            "auto",
            "audio/wav.*use Chat Completions",
        ),
        (
            {"vision": False},
            llm.Attachment(content=b"%PDF-1.4\n", type="application/pdf"),
            "compat",
            "compat lane.*application/pdf",
        ),
    ],
)
def test_switching_to_responses_checks_earlier_attachments(
    capability, attachment, mode, match, httpx2_mock, mock_venice_api_key
):
    httpx2_mock.add_response(method="POST", url=CHAT_URL, json=chat_completion("One"))
    conversation = chat_model(False, **capability).conversation()
    conversation.prompt("first", attachments=[attachment], stream=False).text()
    with pytest.raises(llm.ModelError, match=match):
        conversation.prompt("second", responses_api=mode).text()
    assert len(httpx2_mock.get_requests()) == 1


def test_a_conversation_can_switch_to_responses(httpx2_mock, mock_venice_api_key, request_json):
    httpx2_mock.add_response(
        method="POST",
        url=CHAT_URL,
        json=chat_completion("One"),
    )
    add_response(httpx2_mock, stream=False)
    conversation = chat_model(False).conversation()
    conversation.prompt("first", stream=False).text()
    conversation.prompt("second", stream=False, responses_api="auto").text()
    assert request_json()["input"] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "One"},
        {"role": "user", "content": "second"},
    ]


def test_cli_option(cli_runner, httpx2_mock, mock_venice_api_key, hermetic_venice_catalog):
    hermetic_venice_catalog()
    add_response(httpx2_mock, stream=True)
    result = cli_runner.invoke(
        cli, ["-m", "venice/test-model", "-o", "responses_api", "compat", "hi"], input=""
    )
    assert result.exit_code == 0, result.output
    assert result.output == "Hello\n"
    assert httpx2_mock.get_request().headers["x-venice-responses-mode"] == "compat"
    result = cli_runner.invoke(
        cli, ["-m", "venice/test-model", "-o", "responses_api", "fast", "hi"], input=""
    )
    assert result.exit_code == 1
    assert "responses_api" in result.output


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("delegated", [False, True])
@pytest.mark.parametrize(
    "returned_model,expected",
    [
        ("test-model", None),
        ("openai-gpt-54-2026-01-15", "venice/openai-gpt-54-2026-01-15"),
        ("venice/openai-gpt-54-2026-01-15", "venice/openai-gpt-54-2026-01-15"),
    ],
)
def test_resolved_model_recorded_on_responses(
    is_async, stream, delegated, returned_model, expected, httpx2_mock, mock_venice_api_key
):
    item = message("Hello")
    final_payload = payload(item, model=returned_model)
    if stream:
        body = sse(
            {
                "type": "response.created",
                "response": payload(status="in_progress", model=returned_model),
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**item, "content": []},
            },
            {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hello"},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": final_payload},
        )
        add_response(httpx2_mock, stream=True, body=body)
    else:
        add_response(httpx2_mock, stream=False, body=final_payload)

    model = chat_model(is_async) if delegated else make(is_async)
    options = {"responses_api": "compat"} if delegated else {}
    _, response = run(model, stream=stream, **options)
    assert response.resolved_model == expected


@pytest.mark.parametrize("cls", [VeniceResponses, AsyncVeniceResponses])
def test_responses_json_replacements_extend_llm_and_match_chat(cls):
    from llm.default_plugins.openai_models import Responses
    from llm.logs import condense_payload, resolve_payload

    replacements = cls.json_replacements
    for key, value in Responses.json_replacements.items():
        assert replacements[key] == value
    # Every Responses key must also resolve through VeniceChat (what llm.get_model returns).
    for key, value in replacements.items():
        assert VeniceChat.json_replacements[key] == value

    for lane, marker in (
        ("native", "m.venice_headers_native"),
        ("compat", "m.venice_headers_compat"),
    ):
        sample = {
            **payload(message("Hello")),
            "usage": {
                "input_tokens": 10,
                "input_tokens_details": {
                    "cached_tokens": 0,
                    "cache_write_tokens": 0,
                    "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 0},
                },
                "output_tokens": 2,
                "total_tokens": 12,
            },
            "venice_headers": {"x-venice-responses-lane": lane},
        }
        condensed = condense_payload(sample, [], model_replacements=replacements)
        assert condensed is not None
        assert f'"{marker}"' in condensed
        assert '"m.venice_input_tokens_details_0"' in condensed
        assert resolve_payload(condensed, [], model_replacements=replacements) == sample
        assert (
            resolve_payload(condensed, [], model_replacements=VeniceChat.json_replacements)
            == sample
        )


def test_cli_responses_log_condensing_round_trip(
    cli_runner, httpx2_mock, mock_venice_api_key, hermetic_venice_catalog
):
    import sqlite_utils

    hermetic_venice_catalog()
    native_body = {
        **payload(message("Hello")),
        "model": "openai-gpt-4o-mini-2024-07-18",
        "usage": {
            "input_tokens": 10,
            "input_tokens_details": {
                "cached_tokens": 0,
                "cache_write_tokens": 0,
                "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 0},
            },
            "output_tokens": 2,
            "total_tokens": 12,
        },
    }
    add_response(
        httpx2_mock,
        stream=False,
        body=native_body,
        headers={"x-venice-responses-lane": "native"},
    )
    result = cli_runner.invoke(
        cli,
        ["-m", "venice/test-model", "--no-stream", "-o", "responses_api", "native", "hi"],
        input="",
    )
    assert result.exit_code == 0, result.output

    db_path = cli_runner.invoke(cli, ["logs", "path"]).stdout.strip()
    db = sqlite_utils.Database(db_path)
    stored_row = next(db["turns"].rows)
    assert stored_row["resolved_model"] == "venice/openai-gpt-4o-mini-2024-07-18"
    assert '"m.venice_headers_native"' in stored_row["response_json"]
    assert '"m.venice_input_tokens_details_0"' in stored_row["response_json"]

    logs = cli_runner.invoke(cli, ["logs", "-m", "venice/openai-gpt-4o-mini-2024-07-18", "--json"])
    assert logs.exit_code == 0, logs.exception
    entries = json.loads(logs.stdout)
    assert len(entries) == 1
    assert entries[0]["response_json"]["venice_headers"] == {"x-venice-responses-lane": "native"}

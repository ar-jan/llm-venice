"""Venice /responses models: llm's Responses classes adapted to Venice.

Venice stores no responses, so every request carries the full conversation, as
llm's Responses classes already build it from the prompt's messages; they never
send ``previous_response_id``. Venice's compat lane, which serves models through
Chat Completions, streams some events in its own form; the client adapts them.

Chat models keep Chat Completions; their ``responses_api`` option hands a prompt
to these models instead.
"""

from contextvars import ContextVar
import copy
from collections.abc import AsyncGenerator, Generator, Mapping, Sequence
from itertools import islice
from types import SimpleNamespace
from typing import Any, ClassVar, Dict, List, Optional, cast

import llm
from llm.default_plugins.openai_models import AsyncResponses, Responses
from llm.parts import StreamEvent

from llm_venice._options import CatalogOptionsMixin, normalize_policy
from llm_venice.constants import VENICE_API_BASE
from ._common import initialize_model, model_error_boundary, warn_deprecated
from .chat import (
    _VENICE_RESPONSES_JSON_REPLACEMENTS,  # pyright: ignore[reportPrivateUsage]
    VeniceChat,
    VeniceWebSearch,
    _check_attachment_limits,  # pyright: ignore[reportPrivateUsage]
    _make_json_schema_strict,  # pyright: ignore[reportPrivateUsage]
    _openai_client,  # pyright: ignore[reportPrivateUsage]
    _set_resolved_model,  # pyright: ignore[reportPrivateUsage]
    _split_server_side_tools,  # pyright: ignore[reportPrivateUsage]
    _wire_value,  # pyright: ignore[reportPrivateUsage]
)

MODE_HEADER = "x-venice-responses-mode"
# Response headers that say how Venice served the request.
_LANE_HEADERS = ("x-venice-responses-lane", "x-venice-responses-compat-reason")

# Chat options with no /responses equivalent; setting one is an error.
_CHAT_ONLY_OPTIONS = (
    "seed",
    "stop",
    "logit_bias",
    "frequency_penalty",
    "presence_penalty",
    "min_p",
    "top_k",
    "repetition_penalty",
    "stop_token_ids",
    "prompt_cache_key",
    "verbosity",
    "enable_x_search",
    "strip_thinking_response",
    "disable_thinking",
    "cache_control",
)
# Top-level /responses fields that llm's OpenAI SDK call does not take as arguments.
_TOP_LEVEL_OPTIONS = ("anon_user_id", "fallbacks", "prompt_cache_retention")
_VENICE_PARAMETERS = (
    "character_slug",
    "include_venice_system_prompt",
    "enable_web_search",
    "enable_web_scraping",
    "enable_web_citations",
    "include_search_results_in_stream",
)
# Request fields that llm or this module set; extra_body must not override them.
# Its venice_parameters merge with the options', which the chat options check.
_RESERVED_REQUEST_KEYS = {
    "model",
    "input",
    "instructions",
    "stream",
    "store",
    "include",
    "text",
    "tools",
    "tool_choice",
    "reasoning",
    "max_output_tokens",
}


class _LlmOptions(llm.Options):
    """The options llm's Responses code reads; Venice's are applied separately."""

    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    json_object: Optional[bool] = None


def _as_dict(value: object) -> dict[str, object] | None:
    return cast(dict[str, object], value) if isinstance(value, dict) else None


def _check_options(model: Any, options: Any) -> None:
    # A chat-only flag set to False asks for nothing, so it is not refused.
    unsupported = [
        name
        for name in _CHAT_ONLY_OPTIONS
        if getattr(options, name, None) is not None and getattr(options, name) is not False
    ]
    if unsupported:
        raise llm.ModelError(
            f"The Venice Responses API does not take {', '.join(unsupported)}; "
            "leave them out, or use Chat Completions without responses_api"
        )
    capabilities = _as_dict(model.model_spec.get("capabilities")) or {}
    if capabilities.get("supportsE2EE") is True:
        raise llm.ModelError(
            f"{model.model_id} is an E2EE model, which the Venice Responses API does not "
            "serve; use Chat Completions without responses_api"
        )
    collisions = sorted(_RESERVED_REQUEST_KEYS.intersection(options.extra_body or {}))
    if collisions:
        raise llm.ModelError(
            f"extra_body conflicts with fields set by the request: {', '.join(collisions)}"
        )


def _venice_parameters(model: Any, options: Any, server_side_tools: List[Any]) -> Dict[str, Any]:
    """The venice_parameters the options and server-side tools ask for, checked."""
    venice_parameters = {
        name: getattr(options, name)
        for name in _VENICE_PARAMETERS
        if getattr(options, name, None) is not None
    }
    for tool in server_side_tools:
        if not isinstance(tool, VeniceWebSearch):
            raise llm.ModelError(
                f"{tool.name} is not available with the Venice Responses API; "
                "use Chat Completions without responses_api"
            )
        venice_parameters.update(tool.venice_parameters())
    searching = venice_parameters.get("enable_web_search") in ("on", "auto")
    citations = venice_parameters.get("enable_web_citations")
    stream_results = venice_parameters.get("include_search_results_in_stream")
    if (searching or citations or stream_results) and not model.supports_web_search:
        raise llm.ModelError(f"Model {model.model_id} does not support web search")
    if (citations or stream_results) and not searching:
        raise llm.ModelError(
            "enable_web_search must be set to 'on' or 'auto' when using web citations or "
            "including search results in stream"
        )
    return venice_parameters


def _check_request(model: Any, prompt: Any) -> None:
    """Refuse a prompt /responses cannot serve, before llm reads any attachment."""
    options = prompt.options
    with model_error_boundary():
        model.Options.model_validate(options.model_dump())
    _check_options(model, options)
    _venice_parameters(model, options, _split_server_side_tools(prompt)[1])
    schema = _as_dict(prompt.schema)
    if schema is not None:
        _make_json_schema_strict(copy.deepcopy(schema))


def _strict_schema_format(text: dict[str, object]) -> dict[str, object]:
    """Send --schema in strict mode with closed objects, as Chat Completions does.

    llm sends ``strict: False`` and the schema as given; Venice requires strict
    mode. The schema is copied so the caller's prompt.schema is never mutated.
    """
    text_format = _as_dict(text.get("format"))
    if text_format is None or text_format.get("type") != "json_schema":
        return text
    text_format = {**text_format, "strict": True}
    schema = _as_dict(text_format.get("schema"))
    if schema is not None:
        text_format["schema"] = _make_json_schema_strict(copy.deepcopy(schema))
    return {**text, "format": text_format}


def _venice_kwargs(
    model: Any, options: Any, server_side_tools: List[Any], kwargs: Dict[str, Any]
) -> Dict[str, Any]:
    """Add Venice's request fields and mode header to llm's Responses kwargs."""
    if isinstance(kwargs.get("text"), dict):
        kwargs["text"] = _strict_schema_format(kwargs["text"])

    reasoning: Dict[str, Any] = dict(kwargs.pop("reasoning", None) or {})
    if options.reasoning is not None:
        reasoning.update(options.reasoning)
    # As in Chat Completions, reasoning_effort takes precedence over reasoning.effort.
    if options.reasoning_effort is not None:
        reasoning["effort"] = options.reasoning_effort
    if reasoning:
        kwargs["reasoning"] = reasoning

    extra_body: Dict[str, Any] = copy.deepcopy(options.extra_body or {})
    for name in _TOP_LEVEL_OPTIONS:
        value = getattr(options, name, None)
        if value is not None:
            extra_body[name] = _wire_value(name, value)

    venice_parameters = _venice_parameters(model, options, server_side_tools)
    if venice_parameters:
        extra_body["venice_parameters"] = {
            **extra_body.get("venice_parameters", {}),
            **venice_parameters,
        }
    if extra_body:
        kwargs["extra_body"] = extra_body

    if options.responses_api is not None:
        kwargs["extra_headers"] = {MODE_HEADER: options.responses_api}
    return kwargs


# Header dict for the execute() call that is creating its client: set only for
# the first step of llm's execute(), which builds the client, as in chat.py.
_captured_headers: ContextVar[Optional[Dict[str, str]]] = ContextVar(
    "venice_responses_headers", default=None
)


def _capture_headers(raw: Any, sink: Optional[Dict[str, str]]) -> None:
    if sink is None:
        return
    for name in _LANE_HEADERS:
        value = raw.headers.get(name)
        if value:
            sink[name] = value


def _summary_parts(item: Any) -> None:
    """Make a reasoning item's summary the parts llm reads.

    Venice's compat lane sends each summary as a plain string, where OpenAI sends
    ``{"type": "summary_text", "text": ...}``; llm would drop the strings.
    """
    summary: Any = getattr(item, "summary", None)
    if getattr(item, "type", None) != "reasoning" or not isinstance(summary, list):
        return
    parts = cast(Sequence[object], summary)
    if any(isinstance(part, str) for part in parts):
        from openai.types.responses.response_reasoning_item import Summary

        item.summary = [
            Summary(type="summary_text", text=part) if isinstance(part, str) else part
            for part in parts
        ]


def _normalize_response(response: Any) -> Any:
    if getattr(response, "status", None) == "failed":
        raise llm.ModelError(_failure(getattr(response, "error", None)))
    for item in getattr(response, "output", None) or ():
        _summary_parts(item)
    return response


def _failure(error: Any) -> str:
    message = getattr(error, "message", None) or "no reason given"
    code = getattr(error, "code", None)
    return f"Venice response failed: {message}" + (f" ({code})" if code else "")


def _translate(event: Any) -> Any:
    """Turn a Venice stream event into the one llm's Responses loop handles."""
    kind = getattr(event, "type", None)
    if kind == "response.reasoning.delta":
        # The compat lane's reasoning text; OpenAI's event for it is reasoning_text.delta.
        return SimpleNamespace(
            type="response.reasoning_text.delta",
            delta=getattr(event, "delta", None) or "",
            item_id=getattr(event, "item_id", None),
        )
    if kind in ("response.output_item.added", "response.output_item.done"):
        _summary_parts(getattr(event, "item", None))
    elif kind in ("response.completed", "response.incomplete"):
        _normalize_response(event.response)
        if kind == "response.incomplete":
            # llm reads the final payload only from response.completed. An incomplete
            # response (max_output_tokens, content_filter) has the same payload, with
            # its status and incomplete_details, and the partial output and usage.
            return SimpleNamespace(type="response.completed", response=event.response)
    elif kind in ("response.failed", "error"):
        raise llm.ModelError(
            _failure(getattr(getattr(event, "response", None), "error", None) or event)
        )
    return event


def _events(stream: Any) -> Generator[Any, None, None]:
    try:
        for event in stream:
            yield _translate(event)
    finally:
        stream.close()


async def _aevents(stream: Any) -> AsyncGenerator[Any, None]:
    try:
        async for event in stream:
            yield _translate(event)
    finally:
        await stream.close()


def _adapt_client(client: Any, *, async_: bool) -> Any:
    """Have this client's responses.create() read Venice's replies as llm expects.

    It records the routing headers, adapts compat-lane stream events and
    reasoning summaries, and finishes on an incomplete response too.
    """
    sink = _captured_headers.get()
    responses = client.responses
    raw_create = responses.with_raw_response.create

    def create(*args: Any, **kwargs: Any) -> Any:
        raw = raw_create(*args, **kwargs)
        _capture_headers(raw, sink)
        parsed = raw.parse()
        return _events(parsed) if kwargs.get("stream") else _normalize_response(parsed)

    async def acreate(*args: Any, **kwargs: Any) -> Any:
        raw = await raw_create(*args, **kwargs)
        _capture_headers(raw, sink)
        parsed = raw.parse()
        return _aevents(parsed) if kwargs.get("stream") else _normalize_response(parsed)

    # The client is new for this call, so patching it affects nothing else.
    responses.create = acreate if async_ else create
    return client


def _add_headers(response: llm.Response | llm.AsyncResponse, headers: Dict[str, str]) -> None:
    """Record how Venice served the request (its lane, and why compat) in response_json."""
    if headers and isinstance(response.response_json, dict):
        response.response_json = {**response.response_json, "venice_headers": headers}


class _VeniceResponsesMixin:
    """Venice configuration shared by the sync and async Responses models."""

    needs_key = "venice"
    key_env_var = "LLM_VENICE_KEY"
    supports_web_search = False
    model_spec: dict[str, Any]
    # NEVER remove or change an existing entry - only ever append new ones.
    json_replacements: ClassVar[dict[str, Any]] = {
        **cast(dict[str, object], getattr(Responses, "json_replacements")),
        **_VENICE_RESPONSES_JSON_REPLACEMENTS,
    }

    def __init__(
        self,
        model_id: str,
        *args: Any,
        supports_web_search: bool = False,
        model_spec: Mapping[str, object] | None = None,
        **kwargs: Any,
    ) -> None:
        spec_dict = dict(model_spec or {})
        capabilities = _as_dict(spec_dict.get("capabilities")) or {}
        # llm asks for reasoning summaries and encrypted reasoning only for reasoning models.
        kwargs.setdefault("reasoning", capabilities.get("supportsReasoning") is True)
        super().__init__(model_id, *args, **kwargs)  # type: ignore[call-arg]
        model: Any = self
        # llm's Responses.__init__ assigns its OpenAI Options class to the instance.
        vars(self).pop("Options", None)
        initialize_model(self, model.model_id, model.model_name, spec_dict)
        # Without a base URL the OpenAI SDK would send the Venice key to OpenAI.
        model.api_base = model.api_base or VENICE_API_BASE
        model.catalog_policy = normalize_policy("text", model.model_spec)
        model.supports_web_search = supports_web_search
        # Non-vision native OpenAI routes accept PDFs via input_file too; compat
        # routes are guarded in _build_responses_input, and E2EE is refused.
        if capabilities.get("supportsE2EE") is True:
            model.attachment_types.discard("application/pdf")
        else:
            model.attachment_types.add("application/pdf")

    def __str__(self) -> str:
        return f"Venice Responses: {getattr(self, 'model_id')}"

    @property
    def supported_server_side_tools(self) -> tuple[type[llm.ServerSideTool], ...]:
        return (VeniceWebSearch,) if self.supports_web_search else ()

    def get_client(self, key: Any, *, async_: bool = False) -> Any:
        return _adapt_client(_openai_client(self, key, async_=async_), async_=async_)  # type: ignore[arg-type]

    def _build_responses_input(
        self, prompt: llm.Prompt, image_detail: str | None = None
    ) -> tuple[list[dict[str, object]], str | None]:
        from llm.parts import AttachmentPart

        # llm builds the input first, so refuse unservable requests before any
        # attachment is read, downloaded or encoded.
        _check_request(self, prompt)
        # llm falls back to input_image for unknown media, and Venice's compat
        # lane rejects input_file (PDFs work only on the native OpenAI lane).
        # Check the full history before llm reads or encodes attachments. Only an
        # explicit compat mode refuses a PDF here: with auto, or no mode, Venice
        # picks the lane, and a PDF it serves on compat fails with an API error.
        compat = getattr(prompt.options, "responses_api", None) == "compat"
        for message in prompt.messages:
            for part in message.parts:
                if isinstance(part, AttachmentPart) and part.attachment:
                    mime = part.attachment.resolve_type() or ""
                    if mime == "application/pdf":
                        if compat:
                            raise llm.ModelError(
                                "The Venice Responses compat lane does not support "
                                "'application/pdf' attachments; use responses_api='native' "
                                "(OpenAI models) or Chat Completions without responses_api"
                            )
                    elif not mime.startswith("image/"):
                        raise llm.ModelError(
                            f"The Venice Responses API does not support {mime!r} attachments; "
                            "use Chat Completions without responses_api"
                        )
        _check_attachment_limits(self, prompt)
        return super()._build_responses_input(prompt, image_detail=image_detail)  # type: ignore[misc]

    def _finalize_responses_kwargs(
        self, prompt: Any, stream: bool, instructions: Optional[str] = None
    ) -> Dict[str, Any]:
        warn_deprecated(self)
        options = prompt.options
        # _build_responses_input, which llm runs first, has checked the request.
        plain, server_side_tools = _split_server_side_tools(prompt)
        plain = copy.copy(plain)
        plain.options = _LlmOptions.model_validate(
            {name: getattr(options, name, None) for name in _LlmOptions.model_fields}
        )
        kwargs = cast(
            dict[str, object],
            super()._finalize_responses_kwargs(plain, stream, instructions),  # type: ignore[misc]
        )
        return _venice_kwargs(self, options, server_side_tools, kwargs)


class VeniceResponses(_VeniceResponsesMixin, CatalogOptionsMixin, Responses):  # type: ignore[reportIncompatibleMethodOverride]
    """Venice model served by /responses; takes the chat options, minus chat-only ones."""

    # The chat options, so a chat model can hand its prompt over unchanged.
    Options = VeniceChat.Options  # type: ignore[reportIncompatibleVariableOverride]

    def execute(
        self,
        prompt: llm.Prompt,
        stream: bool,
        response: llm.Response,
        conversation: llm.Conversation | None = None,
        key: str | None = None,
    ) -> Generator[str | StreamEvent, None, None]:
        """Run llm's Responses execution, recording Venice's routing headers."""
        # llm annotates this as Iterator, but its implementation is a generator.
        events = cast(
            Generator[str | StreamEvent, None, None],
            super().execute(prompt, stream, response, conversation, key),
        )
        headers: Dict[str, str] = {}
        try:
            token = _captured_headers.set(headers)
            try:
                first = list(islice(events, 1))
            finally:
                _captured_headers.reset(token)
            yield from first
            yield from events
        finally:
            events.close()
        _add_headers(response, headers)
        _set_resolved_model(self, response)


class AsyncVeniceResponses(_VeniceResponsesMixin, CatalogOptionsMixin, AsyncResponses):  # type: ignore[reportIncompatibleMethodOverride]
    """Async Venice model served by /responses."""

    Options = VeniceResponses.Options  # type: ignore[reportIncompatibleVariableOverride]

    async def execute(
        self,
        prompt: llm.Prompt,
        stream: bool,
        response: llm.AsyncResponse,
        conversation: llm.AsyncConversation | None = None,
        key: str | None = None,
    ) -> AsyncGenerator[str | StreamEvent, None]:
        """Run llm's Responses execution, recording Venice's routing headers."""
        events = super().execute(prompt, stream, response, conversation, key)
        headers: Dict[str, str] = {}
        try:
            first: list[str | StreamEvent] = []
            token = _captured_headers.set(headers)
            try:
                async for event in events:
                    first.append(event)
                    break
            finally:
                _captured_headers.reset(token)
            for event in first:
                yield event
            async for event in events:
                yield event
        finally:
            await events.aclose()
        _add_headers(response, headers)
        _set_resolved_model(self, response)

"""Venice chat model implementation."""

from contextvars import ContextVar
import copy
import inspect
from itertools import islice
import json
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Dict, List, Literal, Optional, Union

import llm
from llm.utils import remove_dict_none_values
from llm_venice import _logging
from llm_venice._options import CatalogOptionsMixin, normalize_policy, parse_json_object
from ._common import model_error_boundary
from ._common import initialize_model, normalize_model_id, warn_deprecated
from llm.default_plugins.openai_models import (
    AsyncChat,
    Chat,
    ImageDetailWithOriginalEnum,
    Responses,
)
from llm_venice.constants import (
    NON_OPENAI_COMPATIBLE_PARAMS,
    VENICE_API_BASE,
    VENICE_PARAMETERS,
)
from llm_venice.params import ANON_USER_ID_DESCRIPTION, AnonUserId
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from typing_extensions import Self

if TYPE_CHECKING:
    import openai

# Request keys set by llm or this plugin outside of Options; extra_body must not
# override them, because the OpenAI SDK merges extra_body over the request body.
_RESERVED_REQUEST_KEYS = {
    "model",
    "messages",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "response_format",
}


class _Reasoning(BaseModel):
    """The request's `reasoning` object; unset fields keep the model's defaults."""

    model_config = ConfigDict(extra="forbid")
    # An open string like reasoning_effort, narrowed by the same catalog choices.
    effort: Optional[str] = None
    summary: Optional[Literal["auto", "concise", "detailed"]] = None
    enabled: Optional[bool] = None


class _ChatOptions(Chat.Options):
    """Options for Venice chat models."""

    if TYPE_CHECKING:
        # llm assembles Chat.Options dynamically, so type checkers cannot see
        # the inherited parameters. Declare only the names here; the real
        # fields and their descriptions come from llm at runtime.
        temperature: Optional[float] = None
        max_tokens: Optional[int] = None

    # Non-standard generation parameters (top-level in extra_body)
    min_p: Optional[float] = Field(
        description=(
            "Sets a minimum probability threshold for token selection. "
            "Tokens with probabilities below this value are filtered out."
        ),
        ge=0,
        le=1,
        default=None,
    )
    top_k: Optional[int] = Field(
        description=(
            "The number of highest probability vocabulary tokens to keep for top-k-filtering."
        ),
        ge=0,
        default=None,
    )
    repetition_penalty: Optional[float] = Field(
        description=(
            "The parameter for repetition penalty. 1.0 means no penalty. "
            "Values > 1.0 discourage repetition."
        ),
        ge=0,
        default=None,
    )
    stop_token_ids: Optional[Union[List[int], str]] = Field(
        description=(
            "Array of token IDs where the API will stop generating further tokens. "
            "When provided via CLI, pass as JSON array string: '[151643, 151645]'"
        ),
        default=None,
    )
    anon_user_id: Optional[AnonUserId] = Field(
        description=ANON_USER_ID_DESCRIPTION,
        default=None,
    )
    reasoning: Optional[Dict[str, Any]] = Field(
        description=(
            "Reasoning settings as a JSON object: effort, summary ('auto', 'concise' "
            "or 'detailed') and enabled. reasoning_effort takes precedence over effort."
        ),
        default=None,
    )
    fallbacks: Optional[List[Annotated[str, Field(min_length=1)]]] = Field(
        description=(
            "Up to 10 model IDs to try if an Anthropic model refuses the request; "
            "forwarded on direct Anthropic routes only. On the CLI, pass a JSON "
            """array: '["claude-opus-4-8"]'."""
        ),
        default=None,
        max_length=10,
    )

    # OpenAI-compatible parameters sent at the top level of the request body
    reasoning_effort: Optional[str] = Field(
        description=(
            "Reasoning effort for models that support it: one of 'none', 'minimal', "
            "'low', 'medium', 'high', 'xhigh' or 'max'."
        ),
        default=None,
    )
    verbosity: Optional[Literal["low", "medium", "high", "auto"]] = Field(
        description="Response verbosity: 'low', 'medium', 'high' or 'auto'.",
        default=None,
    )
    prompt_cache_key: Optional[str] = Field(
        description="Key used to group related requests for prompt caching.",
        default=None,
    )
    prompt_cache_retention: Optional[Literal["default", "extended", "24h"]] = Field(
        description="Prompt cache retention: 'default', 'extended' or '24h'.",
        default=None,
    )
    image_detail: Optional[ImageDetailWithOriginalEnum] = Field(
        description=(
            "Detail level for image attachments: 'auto', 'low', 'high' or 'original'. "
            "Venice sends 'original' to OpenAI models and treats it as 'high' elsewhere."
        ),
        default=None,
    )

    # Venice-specific parameters (extra_body.venice_parameters)
    include_venice_system_prompt: Optional[bool] = Field(
        description=(
            "Whether to include Venice-supplied default system prompts alongside your own."
        ),
        default=None,
    )
    enable_web_search: Optional[str] = Field(
        description=("Enable web search: one of 'on', 'off', or 'auto'."),
        default=None,
    )
    enable_x_search: Optional[bool] = Field(
        description=(
            "Enable xAI native web and X/Twitter search on models with X search support. "
            "Replaces Venice web-search settings when true. VeniceXSearch overrides false."
        ),
        default=None,
    )
    enable_web_scraping: Optional[bool] = Field(
        description=("Enable scraping of URLs in the latest user message using."),
        default=None,
    )
    enable_web_citations: Optional[bool] = Field(
        description=(
            "When web search is enabled, request that the LLM cite its sources using ^index^ or ^i,j^ superscript format."
        ),
        default=None,
    )
    include_search_results_in_stream: Optional[bool] = Field(
        description=(
            "Experimental: Include search results in the stream as the first emitted chunk."
        ),
        default=None,
    )
    character_slug: Optional[str] = Field(
        description=("Public character slug to use (e.g. 'alan-watts')."),
        default=None,
    )
    strip_thinking_response: Optional[bool] = Field(
        description=("Strip <think></think> blocks from the response (reasoning models)."),
        default=None,
    )
    disable_thinking: Optional[bool] = Field(
        description=("Disable thinking and strip <think></think> blocks (reasoning models)."),
        default=None,
    )

    cache_control: Optional[Literal["5m", "1h"]] = Field(
        description=(
            "Mark the system prompt and the newest message as prompt-cache breakpoints "
            "(cache_control, type ephemeral) with this lifetime: '5m' or '1h', which costs "
            "more to write. For providers that cache explicitly, such as Anthropic."
        ),
        default=None,
    )
    responses_api: Optional[Literal["auto", "native", "compat"]] = Field(
        description=(
            "Send this prompt to Venice's Responses API instead of Chat Completions: "
            "'native' forwards to OpenAI's Responses API (most OpenAI models), 'compat' "
            "translates through Chat Completions, 'auto' lets Venice choose."
        ),
        default=None,
    )

    extra_body: Optional[Dict[str, Any]] = Field(
        description=(
            "Additional API fields, as a JSON object; cannot override other options. "
            "New Venice parameters go under 'venice_parameters'."
        ),
        default=None,
    )

    @field_validator("extra_body", mode="before")
    @classmethod
    def _parse_extra_body(cls, value: Any) -> Any:
        return parse_json_object(value, "extra_body")

    @field_validator("reasoning", mode="before")
    @classmethod
    def _parse_reasoning(cls, value: Any) -> Any:
        if value is None:
            return None
        parsed = parse_json_object(value, "reasoning")
        if not isinstance(parsed, dict):
            raise ValueError("reasoning must be a JSON object")
        return _Reasoning.model_validate(parsed).model_dump(exclude_none=True)

    @field_validator("fallbacks", mode="before")
    @classmethod
    def _parse_fallbacks(cls, value: Any) -> Any:
        """Accept a JSON array of model IDs or {"model": ID} objects, stripping venice/."""
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                raise ValueError("fallbacks must be a JSON array of model IDs") from None
        if isinstance(value, list):
            items = [
                item["model"] if isinstance(item, dict) and list(item) == ["model"] else item
                for item in value
            ]
            # llm names Venice models venice/<id>; the API takes the bare ID.
            return [normalize_model_id(item) if isinstance(item, str) else item for item in items]
        return value

    @model_validator(mode="after")
    def _check_reasoning_effort(self) -> Self:
        """Apply the model's reasoning_effort choices to reasoning.effort too."""
        effort = self.reasoning.get("effort") if self.reasoning else None
        if effort is not None:
            try:
                type(self).model_validate({"reasoning_effort": effort})
            except ValidationError as exc:
                raise ValueError(f"reasoning.effort: {exc.errors()[0]['msg']}") from None
        return self

    @model_validator(mode="after")
    def _check_extra_body(self) -> Self:
        """Reject extra_body fields that would silently override declared options."""
        extra_body = self.extra_body or {}
        fields = type(self).model_fields
        reserved = _RESERVED_REQUEST_KEYS | set(fields)
        reserved.update(field.alias for field in fields.values() if field.alias)
        collisions = sorted(reserved.intersection(extra_body))
        if "venice_parameters" in extra_body:
            nested = extra_body["venice_parameters"]
            if not isinstance(nested, dict):
                raise ValueError("extra_body.venice_parameters must be an object")
            collisions += sorted(
                f"venice_parameters.{key}" for key in VENICE_PARAMETERS.intersection(nested)
            )
        if collisions:
            raise ValueError(
                f"extra_body conflicts with reserved fields: {', '.join(collisions)}; "
                "use the corresponding option instead"
            )
        return self

    @field_validator("enable_web_search")
    def validate_enable_web_search(cls, value):
        if value is None:
            return None
        if value not in ("on", "off", "auto"):
            raise ValueError("enable_web_search must be one of 'on', 'off', or 'auto'")
        return value

    @field_validator("stop_token_ids")
    def validate_stop_token_ids(cls, stop_token_ids):
        """Validate and parse stop_token_ids parameter."""
        if stop_token_ids is None:
            return None

        if isinstance(stop_token_ids, str):
            try:
                parsed = json.loads(stop_token_ids)
            except json.JSONDecodeError:
                raise ValueError("Invalid JSON in stop_token_ids string")

            if not isinstance(parsed, list):
                raise ValueError("stop_token_ids must be an array")

            # Validate all elements are integers
            if not all(isinstance(x, int) for x in parsed):
                raise ValueError("All elements in stop_token_ids must be integers")

            return parsed

        if isinstance(stop_token_ids, list):
            # Validate all elements are integers
            if not all(isinstance(x, int) for x in stop_token_ids):
                raise ValueError("All elements in stop_token_ids must be integers")
            return stop_token_ids

        raise ValueError("stop_token_ids must be a list or JSON array string")


_WEB_SEARCH_KEYS = (
    "enable_web_search",
    "enable_web_citations",
    "enable_web_scraping",
    "include_search_results_in_stream",
)


class VeniceWebSearch(llm.ServerSideTool):
    """Search the web with Venice's hosted web search.

    ``mode`` is passed through as ``enable_web_search``: ``"auto"`` (default)
    lets Venice decide when to search, ``"on"`` always searches. ``citations``
    asks the model to cite results with ``^index^`` markers, and ``scraping``
    lets Venice scrape URLs in the latest user message. Advanced combinations
    remain available through llm's ``-o`` options.
    """

    name = "venice_web_search"

    def __init__(
        self,
        mode: Literal["auto", "on"] = "auto",
        citations: bool = True,
        scraping: bool = False,
    ):
        super().__init__()
        if mode not in ("auto", "on"):
            raise ValueError("mode must be 'auto' or 'on'")
        if not isinstance(citations, bool) or not isinstance(scraping, bool):
            raise TypeError("citations and scraping must be booleans")
        self.mode = mode
        self.citations = citations
        self.scraping = scraping

    def venice_parameters(self) -> Dict[str, object]:
        """Return the ``venice_parameters`` entries for this tool.

        Both booleans are emitted even when false so that tool configuration
        always takes precedence over conflicting ``-o`` options.
        """
        return {
            "enable_web_search": self.mode,
            "enable_web_citations": self.citations,
            "enable_web_scraping": self.scraping,
        }


class VeniceXSearch(llm.ServerSideTool):
    """Use xAI native search (web plus X/Twitter) on supported Grok models.

    X search replaces Venice web search, as in the official venice-cli, so any
    web-search parameters are dropped when this tool is used.
    """

    name = "venice_x_search"

    def __init__(self):
        super().__init__()

    def venice_parameters(self) -> Dict[str, object]:
        """Return the ``venice_parameters`` entries for this tool."""
        return {"enable_x_search": True}


def _split_server_side_tools(prompt: llm.Prompt) -> tuple[llm.Prompt, list[llm.ServerSideTool]]:
    """Split server-side tools out of a prompt so only function tools are sent.

    llm only calls ``prepare_request()`` for Responses-API models, so Venice
    applies server-side tool configuration in ``build_kwargs`` instead.
    """
    server_side_tools = [tool for tool in prompt.tools if isinstance(tool, llm.ServerSideTool)]
    if not server_side_tools:
        return prompt, []
    prompt_without_server_side_tools = copy.copy(prompt)
    prompt_without_server_side_tools.tools = [
        tool for tool in prompt.tools if not isinstance(tool, llm.ServerSideTool)
    ]
    return prompt_without_server_side_tools, server_side_tools


def _apply_server_side_tools(kwargs: Dict, server_side_tools: List) -> Dict:
    """Expose server-side tool configuration as Venice request parameters.

    Tool values are merged before ``_build_venice_kwargs`` so they get the same
    normalization and capability validation as ``-o`` parameters, with the tool
    configuration taking precedence.
    """
    if not server_side_tools:
        return kwargs

    tool_parameters: Dict[str, object] = {}
    for tool in server_side_tools:
        tool_parameters.update(tool.venice_parameters())

    kwargs.update(tool_parameters)
    return kwargs


def _make_json_schema_strict(schema: dict[str, object], path: str = "$") -> dict[str, object]:
    """Recursively set ``additionalProperties: false`` on every object schema.

    Venice (like OpenAI strict mode) requires every object in a JSON schema to
    disallow additional properties, including nested objects, objects in arrays
    and objects under ``$defs``.

    Strict mode cannot express a map with arbitrary keys (such as a Pydantic
    ``dict[str, int]`` field). Closing it would silently change its meaning to
    "always empty", so such a schema raises ``llm.ModelError`` instead.
    """
    if schema.get("patternProperties") == {}:
        # Matches no keys, so it adds nothing once the object is closed.
        del schema["patternProperties"]
    if (
        "patternProperties" in schema
        or schema.get("additionalProperties", False) is not False
        or schema.get("unevaluatedProperties", False) is not False
    ):
        raise llm.ModelError(
            "Venice structured output uses strict JSON schema mode, which cannot "
            f"express an object with arbitrary keys at {path}. Declare fixed "
            "properties, or use a list of key/value objects instead of a dict."
        )

    schema_maps = ("properties", "$defs", "definitions", "dependentSchemas")
    schema_lists = ("anyOf", "oneOf", "allOf", "prefixItems")
    schema_values = ("items", "not", "contains", "if", "then", "else", "propertyNames")

    for key in schema_maps:
        subschemas = schema.get(key)
        if isinstance(subschemas, dict):
            for name, subschema in subschemas.items():
                if isinstance(subschema, dict):
                    _make_json_schema_strict(subschema, f"{path}.{key}.{name}")

    for key in schema_lists:
        subschemas = schema.get(key)
        if isinstance(subschemas, list):
            for index, subschema in enumerate(subschemas):
                if isinstance(subschema, dict):
                    _make_json_schema_strict(subschema, f"{path}.{key}[{index}]")

    for key in schema_values:
        subschema = schema.get(key)
        if isinstance(subschema, dict):
            _make_json_schema_strict(subschema, f"{path}.{key}")

    schema_type = schema.get("type")
    if (
        schema_type == "object"
        or (isinstance(schema_type, list) and "object" in schema_type)
        or (schema_type is None and "properties" in schema)
    ):
        schema["additionalProperties"] = False

    return schema


def _wire_value(name: str, value: Any) -> Any:
    """The request-body form of an option value."""
    if name == "fallbacks":
        return [{"model": model} for model in value]
    return value


def _build_venice_kwargs(
    model_id: str, supports_web_search: bool, supports_x_search: bool, kwargs: Dict
) -> Dict:
    """Apply Venice-specific request shaping to kwargs."""
    # Venice requires strict mode and no additional properties for JSON schema.
    # The schema is copied so the caller's prompt.schema is never mutated.
    if "response_format" in kwargs and kwargs["response_format"].get("type") == "json_schema":
        json_schema = kwargs["response_format"]["json_schema"]
        json_schema["strict"] = True
        if isinstance(json_schema.get("schema"), dict):
            json_schema["schema"] = _make_json_schema_strict(copy.deepcopy(json_schema["schema"]))

    # Move non-openai-compatible generation parameters into extra_body
    non_openai_compatible_params = {}

    for param in NON_OPENAI_COMPATIBLE_PARAMS:
        if param in kwargs:
            non_openai_compatible_params[param] = _wire_value(param, kwargs.pop(param))

    venice_parameters = {}
    for key in VENICE_PARAMETERS:
        if key in kwargs and kwargs[key] is not None:
            venice_parameters[key] = kwargs.pop(key)

    # Validate the effective configuration after tool values override options.
    # xAI native search replaces Venice search for both entry points.
    if venice_parameters.get("enable_x_search") is True:
        if not supports_x_search:
            raise llm.ModelError(f"Model {model_id} does not support X search")
        for key in _WEB_SEARCH_KEYS:
            venice_parameters.pop(key, None)

    web_search_requested = venice_parameters.get("enable_web_search")
    web_search_enabled = web_search_requested in ("on", "auto")
    web_citations_requested = venice_parameters.get("enable_web_citations")
    include_results_requested = venice_parameters.get("include_search_results_in_stream")

    # Capability guard for web-search-related features
    if (
        web_search_enabled or web_citations_requested or include_results_requested
    ) and not supports_web_search:
        raise llm.ModelError(f"Model {model_id} does not support web search")

    if (web_citations_requested or include_results_requested) and not web_search_enabled:
        raise llm.ModelError(
            "enable_web_search must be set to 'on' or 'auto' when using web citations or including search results in stream"
        )

    # Build extra_body on top of any user-supplied extra_body. Options validation
    # rejects collisions, so merging here never overrides user fields.
    extra_body = copy.deepcopy(kwargs.pop("extra_body", None) or {})
    # Non-standard parameters go top-level inside extra_body
    extra_body.update(non_openai_compatible_params)
    # Venice-specific parameters go in extra_body.venice_parameters
    if venice_parameters:
        extra_body["venice_parameters"] = {
            **extra_body.get("venice_parameters", {}),
            **venice_parameters,
        }
    if extra_body:
        kwargs["extra_body"] = extra_body

    return kwargs


# Chunk list for the streaming execute() call that is creating its client. It is
# set only for the first step of llm's execute(), which builds the client, so
# concurrent or interleaved calls never share a list.
_stream_chunks: ContextVar[Optional[List[Any]]] = ContextVar("venice_stream_chunks", default=None)

# Venice fields that llm's combine_chunks() leaves out of streamed response_json.
_CHUNK_FIELDS = ("venice_parameters", "cost", "prompt_logprobs")
_CHOICE_FIELDS = ("stop_reason",)
_DELTA_TEXT = ("reasoning_content",)
_DELTA_LISTS = ("reasoning_details",)
_DELTA_FIELDS = ("thought_signature", "extra_content", "cache_control")


def _record(stream, chunks: List[Any]):
    try:
        for chunk in stream:
            chunks.append(chunk)
            yield chunk
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()


async def _arecord(stream, chunks: List[Any]):
    try:
        async for chunk in stream:
            chunks.append(chunk)
            yield chunk
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result


def _record_streams(client, *, async_: bool):
    """Have this client's streamed completions record their chunks for execute()."""
    chunks = _stream_chunks.get()
    if chunks is None:
        return client
    completions = client.chat.completions
    create = completions.create

    def create_and_record(*args, **kwargs):
        return _record(create(*args, **kwargs), chunks)

    async def acreate_and_record(*args, **kwargs):
        return _arecord(await create(*args, **kwargs), chunks)

    # The client is new for this call, so patching it affects nothing else.
    completions.create = acreate_and_record if async_ else create_and_record
    return client


def _plain(value: Any) -> Any:
    """JSON data for a chunk field, whether the SDK declares it or keeps it as extra."""
    dump = getattr(value, "model_dump", None)
    if dump is not None:
        return dump()
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def _merged(old: Any, new: Any) -> Any:
    """Later chunks win, but objects merge so fields sent earlier are kept."""
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return new
    result = dict(old)
    for key, value in new.items():
        if value is not None:
            result[key] = _merged(result.get(key), value)
    return result


def _stream_metadata(chunks: List[Any]) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {}

    def keep(key: str, value: Any) -> None:
        value = _plain(value)
        if value is not None:
            metadata[key] = _merged(metadata.get(key), value)

    for chunk in chunks:
        for key in _CHUNK_FIELDS:
            keep(key, getattr(chunk, key, None))
        for choice in getattr(chunk, "choices", None) or []:
            # llm's text comes from the first choice.
            if getattr(choice, "index", 0) != 0:
                continue
            for key in _CHOICE_FIELDS:
                keep(key, getattr(choice, key, None))
            delta = getattr(choice, "delta", None)
            for key in _DELTA_TEXT:
                text = getattr(delta, key, None)
                if isinstance(text, str) and text:
                    metadata[key] = metadata.get(key, "") + text
            for key in _DELTA_LISTS:
                items = _plain(getattr(delta, key, None))
                if isinstance(items, list):
                    metadata.setdefault(key, []).extend(items)
            for key in _DELTA_FIELDS:
                keep(key, getattr(delta, key, None))
    return remove_dict_none_values(metadata)


def _add_stream_metadata(response, chunks: List[Any]) -> None:
    """Add Venice fields to llm's flattened streaming response_json, keeping its keys."""
    if not chunks or not isinstance(response.response_json, dict):
        return
    combined = response.response_json
    metadata = _stream_metadata(chunks)
    response.response_json = {
        **combined,
        **{key: value for key, value in metadata.items() if key not in combined},
    }


# Assistant-message fields that Venice asks to be sent back exactly as received,
# such as Gemini thought signatures, so later turns keep the model's reasoning state.
_REPLAY_FIELDS = ("thought_signature", "extra_content", "reasoning_details")


def _stream_tool_signatures(chunks: List[Any]) -> Dict[str, str]:
    """Thought signatures that streamed tool calls carry, by tool call ID.

    Venice sends a call's ID and signature in its first delta; later deltas
    give only the index.
    """
    signatures: Dict[str, str] = {}
    for chunk in chunks:
        for choice in getattr(chunk, "choices", None) or []:
            if getattr(choice, "index", 0) != 0:
                continue
            for call in getattr(getattr(choice, "delta", None), "tool_calls", None) or []:
                call_id = getattr(call, "id", None)
                signature = getattr(call, "thought_signature", None)
                if isinstance(call_id, str) and isinstance(signature, str) and signature:
                    signatures[call_id] = signature
    return signatures


def _replay_metadata(response_json: Any, chunks: Optional[List[Any]]) -> Dict[str, Any]:
    """What a response asks to be replayed: message fields and tool call signatures."""
    if not isinstance(response_json, dict):
        return {}
    if chunks is None:
        choices = response_json.get("choices") or [{}]
        first: Any = choices[0] if isinstance(choices[0], dict) else {}
        found: Any = first.get("message")
        message: Dict[str, Any] = found if isinstance(found, dict) else {}
        calls = message.get("tool_calls") or []
        signatures = {
            call["id"]: call["thought_signature"]
            for call in calls
            if isinstance(call, dict) and call.get("id") and call.get("thought_signature")
        }
    else:
        # A stream's fields are in llm's flattened response_json (see _stream_metadata).
        message = response_json
        signatures = _stream_tool_signatures(chunks)
    fields = {key: message[key] for key in _REPLAY_FIELDS if message.get(key) is not None}
    metadata: Dict[str, Any] = {}
    if fields:
        metadata["message"] = fields
    if signatures:
        metadata["tool_calls"] = signatures
    return metadata


def _replay_events(model: Any, response: Any, chunks: Optional[List[Any]]) -> List[Any]:
    """A metadata-only reasoning event that stores the replay fields on the message.

    llm keeps provider_metadata on the message's parts, in memory and in its logs,
    so the fields are there when a later turn rebuilds the conversation.
    """
    from llm.parts import StreamEvent

    metadata = _replay_metadata(response.response_json, chunks)
    if not metadata:
        return []
    venice: Dict[str, Any] = {"model": model.model_name, **metadata}
    resolved = getattr(response, "resolved_model", None)
    if isinstance(resolved, str) and resolved:
        venice["resolved_model"] = normalize_model_id(resolved)
    return [StreamEvent(type="reasoning", chunk="", provider_metadata={"venice": venice})]


def _add_replay_fields(entry: Dict[str, Any], message: Any, model_name: str) -> None:
    """Send an assistant message's recorded fields back, to the model that sent them."""
    from llm.parts import ReasoningPart

    recorded = [
        (part.provider_metadata or {}).get("venice")
        for part in message.parts
        if isinstance(part, ReasoningPart)
    ]
    metadata = next((item for item in reversed(recorded) if isinstance(item, dict)), None)
    # Another model would not know what to do with these fields; allow either
    # the requested alias or the resolved model that actually produced them.
    if metadata is None:
        return
    allowed = {metadata.get("model"), metadata.get("resolved_model")} - {None}
    if model_name not in allowed:
        return
    entry.update(metadata.get("message") or {})
    signatures = metadata.get("tool_calls") or {}
    for call in entry.get("tool_calls") or []:
        signature = signatures.get(call.get("id"))
        if signature:
            call["thought_signature"] = signature


def _openai_client(
    model: Union[Chat, AsyncChat], key: str | None, *, async_: bool
) -> "openai.OpenAI | openai.AsyncOpenAI":
    """Build the SDK client, using Venice's logging setting instead of llm's."""
    # Deferred like in llm (0.38+): importing openai at plugin load would slow
    # down every llm command, including ones that never use a Venice model.
    import openai

    kwargs: Dict[str, Any] = {"api_key": model.get_key(key)}
    if model.api_base:
        kwargs["base_url"] = model.api_base
    if model.headers:
        kwargs["default_headers"] = model.headers
    if _logging.enabled():
        kwargs["http_client"] = (
            _logging.async_chat_http_client() if async_ else _logging.chat_http_client()
        )
    return openai.AsyncOpenAI(**kwargs) if async_ else openai.OpenAI(**kwargs)


# Swagger's input_audio formats, keyed by the MIME types llm detects for them.
# PCM has no MIME type to detect, so it is not offered.
AUDIO_FORMATS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/aac": "aac",
    "audio/x-aac": "aac",
    "audio/ogg": "ogg",
    # Ogg detected from bytes rather than a .ogg name.
    "application/ogg": "ogg",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/aiff": "aiff",
    "audio/x-aiff": "aiff",
}
# Video types Venice accepts (mp4, mpeg, mov, webm), and the type to send.
VIDEO_TYPES = {
    "video/mp4": "video/mp4",
    "video/mpeg": "video/mpeg",
    # What llm detects for an MPEG program stream, the usual .mpeg file.
    "video/dvd": "video/mpeg",
    "video/quicktime": "video/quicktime",
    "video/webm": "video/webm",
}


def _venice_attachment(attachment: Any, item: Dict[str, Any]) -> Dict[str, Any]:
    """Correct llm's content part for audio and video, which it labels mp3 audio.

    llm sends every non-image, non-PDF attachment as input_audio, with format
    wav or mp3, after encoding it when it has no URL.
    """
    type_ = attachment.resolve_type()
    if type_ in VIDEO_TYPES:
        url = attachment.url
        if not url:
            data = (item.get("input_audio") or {}).get("data") or attachment.base64_content()
            url = f"data:{VIDEO_TYPES[type_]};base64,{data}"
        return {"type": "video_url", "video_url": {"url": url}}
    if type_ in AUDIO_FORMATS and item.get("type") == "input_audio":
        audio = item["input_audio"]
        # llm loads remote audio/* but leaves data empty for application/ogg.
        return {
            "type": "input_audio",
            "input_audio": {
                **audio,
                "format": AUDIO_FORMATS[type_],
                "data": audio["data"] or attachment.base64_content(),
            },
        }
    return item


def _mark_cache_breakpoints(messages: List[Dict[str, Any]], ttl: str) -> None:
    """Add cache_control to the last system message and to the newest message.

    A text or attachment block carries it on user and system messages; assistant
    and tool messages with plain text carry it on the message itself, as Venice
    documents for those roles.
    """
    control = {"type": "ephemeral", "ttl": ttl}
    systems = [entry for entry in messages if entry.get("role") in ("system", "developer")]
    for entry in {id(entry): entry for entry in systems[-1:] + messages[-1:]}.values():
        content = entry.get("content")
        if isinstance(content, list) and content:
            content[-1] = {**content[-1], "cache_control": control}
        elif (
            isinstance(content, str) and content and entry.get("role") not in ("assistant", "tool")
        ):
            entry["content"] = [{"type": "text", "text": content, "cache_control": control}]
        else:
            entry["cache_control"] = control


def _attachment_limits(model_spec: Any) -> tuple[Optional[int], Optional[int]]:
    """Catalog image and video count limits per request, or None when unspecified."""
    capabilities = model_spec.get("capabilities") if isinstance(model_spec, dict) else None
    if not isinstance(capabilities, dict):
        return None, None
    max_images: Optional[int]
    if capabilities.get("supportsMultipleImages") is False:
        max_images = 1
    else:
        raw_images = capabilities.get("maxImages")
        max_images = raw_images if type(raw_images) is int and raw_images > 0 else None
    raw_videos = capabilities.get("maxVideos")
    max_videos = raw_videos if type(raw_videos) is int and raw_videos > 0 else None
    return max_images, max_videos


def _check_attachment_limits(model: Any, prompt: Any) -> None:
    """Reject requests with more images or videos than the model's catalog allows."""
    from llm.parts import AttachmentPart

    max_images, max_videos = _attachment_limits(getattr(model, "model_spec", None))
    if max_images is None and max_videos is None:
        return
    images = 0
    videos = 0
    for message in prompt.messages:
        for part in message.parts:
            if isinstance(part, AttachmentPart) and part.attachment:
                mime = part.attachment.resolve_type() or ""
                if mime.startswith("image/"):
                    images += 1
                elif mime.startswith("video/"):
                    videos += 1
    if max_images is not None and images > max_images:
        noun = "image" if max_images == 1 else "images"
        raise llm.ModelError(
            f"{model.model_id} accepts at most {max_images} {noun} per request (got {images})"
        )
    if max_videos is not None and videos > max_videos:
        noun = "video" if max_videos == 1 else "videos"
        raise llm.ModelError(
            f"{model.model_id} accepts at most {max_videos} {noun} per request (got {videos})"
        )


def _redact_video_urls(data: Any) -> None:
    """Redact inline base64 video_url data on prompt_json, matching llm's image_url redaction."""
    if not isinstance(data, dict):
        return
    messages = data.get("messages")
    if not isinstance(messages, list):
        return
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for item in content:
            video = item.get("video_url") if isinstance(item, dict) else None
            if (
                isinstance(video, dict)
                and isinstance(video.get("url"), str)
                and video["url"].startswith("data:")
            ):
                video["url"] = "data:..."


def _set_resolved_model(model: Any, response: Any) -> None:
    """Record the model ID Venice actually ran when it differs from the requested one."""
    payload = getattr(response, "response_json", None)
    if not isinstance(payload, dict):
        return
    resolved = payload.get("model")
    if not isinstance(resolved, str):
        return
    bare = normalize_model_id(resolved).strip()
    if bare and bare != model.model_name:
        response.set_resolved_model(f"venice/{bare}")


# Recurring Venice boilerplate for llm's response_json log condensing.
# NEVER remove or change an existing entry - only ever append new ones.
# Stored payloads resolve against these keys at read time.
_VENICE_CHAT_JSON_REPLACEMENTS: Dict[str, Any] = {
    "venice_parameters_0": {
        "strip_thinking_response": False,
        "disable_thinking": False,
        "enable_e2ee": True,
        "enable_web_search": "off",
        "enable_web_scraping": False,
        "enable_web_citations": False,
        "include_search_results_in_stream": False,
        "include_venice_system_prompt": True,
        "enable_x_search": False,
        "web_search_citations": [],
        "return_search_results_as_documents": False,
    },
}

_VENICE_RESPONSES_JSON_REPLACEMENTS: Dict[str, Any] = {
    "venice_headers_native": {
        "x-venice-responses-lane": "native",
    },
    "venice_headers_compat": {
        "x-venice-responses-lane": "compat",
    },
    "venice_input_tokens_details_0": {
        "cached_tokens": 0,
        "cache_write_tokens": 0,
        "cache_write_tokens_details": {
            "ttl_12h_tokens": 0,
            "ttl_30m_tokens": 0,
        },
    },
}


class _VeniceMessages:
    """Chat message serialization shared by the sync and async chat models."""

    # NEVER remove or change an existing entry - only ever append new ones.
    # llm resolves logged payloads through get_model(), which returns VeniceChat
    # for both Chat Completions and -o responses_api (or direct VeniceResponses)
    # turns, so this dictionary extends both Chat and Responses defaults.
    json_replacements: ClassVar[dict[str, Any]] = {
        **Chat.json_replacements,
        **Responses.json_replacements,
        **_VENICE_CHAT_JSON_REPLACEMENTS,
        **_VENICE_RESPONSES_JSON_REPLACEMENTS,
    }

    def build_messages(self, prompt, conversation, image_detail=None):
        _check_attachment_limits(self, prompt)
        messages = super().build_messages(  # type: ignore[misc]
            prompt, conversation, image_detail=image_detail
        )
        ttl = getattr(prompt.options, "cache_control", None)
        if ttl is not None:
            _mark_cache_breakpoints(messages, ttl)
        return messages

    def _append_llm_message(self, out, message, current_system, image_detail=None):
        from llm.parts import AttachmentPart

        attachments = [
            part.attachment
            for part in message.parts
            if isinstance(part, AttachmentPart) and part.attachment
        ]
        start = len(out)
        current_system = super()._append_llm_message(  # type: ignore[misc]
            out, message, current_system, image_detail=image_detail
        )
        content = out[start].get("content") if attachments and len(out) > start else None
        if isinstance(content, list):
            # llm puts the attachments, in order, after the message's text block.
            first = len(content) - len(attachments)
            for index, attachment in enumerate(attachments, first):
                content[index] = _venice_attachment(attachment, content[index])
        if message.role == "assistant" and len(out) > start:
            model: Any = self
            _add_replay_fields(out[start], message, model.model_name)
        return current_system


def _add_media_types(model: Any, video: bool, pdf: bool = True) -> None:
    # Venice /chat/completions extracts PDFs server-side to text, independent of
    # vision; llm's _Shared.__init__ ties application/pdf to vision=True.
    if pdf:
        model.attachment_types.add("application/pdf")
    else:
        model.attachment_types.discard("application/pdf")
    # llm enables WAV and MP3 for audio models; Venice also takes these formats.
    if "audio/wav" in model.attachment_types:
        model.attachment_types.update(AUDIO_FORMATS)
    if video:
        model.attachment_types.update(VIDEO_TYPES)


def _responses_kwargs(model: Union[Chat, AsyncChat]) -> Dict[str, Any]:
    """Construct a /responses model with this chat model's ID, endpoint and capabilities."""
    chat: Any = model
    return {
        "model_id": chat.model_id,
        "key": chat.key,
        "model_name": chat.model_name,
        "api_base": chat.api_base,
        "headers": chat.headers,
        "can_stream": chat.can_stream,
        "vision": chat.vision,
        "supports_schema": chat.supports_schema,
        "supports_tools": chat.supports_tools,
        "supports_web_search": chat.supports_web_search,
        "model_spec": chat.model_spec,
    }


class VeniceChat(_VeniceMessages, CatalogOptionsMixin, Chat):
    """Venice AI chat model."""

    needs_key = "venice"
    key_env_var = "LLM_VENICE_KEY"
    supports_web_search = False
    supports_x_search = False
    model_spec: dict

    def __init__(
        self,
        *args,
        supports_web_search: bool = False,
        supports_x_search: bool = False,
        video: bool = False,
        pdf: bool = True,
        model_spec=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # llm's reasoning, verbosity, image_detail_original and service_tier flags
        # make _Shared.__init__ assign its OpenAI Options class to the instance,
        # hiding the Venice options, which declare their own reasoning, verbosity
        # and image_detail.
        vars(self).pop("Options", None)
        # The llm model ID carries the plugin prefix; the API needs the bare ID.
        initialize_model(self, self.model_id, self.model_name, model_spec)
        # Without a base URL the OpenAI SDK would send the Venice key to OpenAI.
        self.api_base = self.api_base or VENICE_API_BASE
        self.catalog_policy = normalize_policy("text", self.model_spec)
        self.supports_web_search = supports_web_search
        self.supports_x_search = supports_x_search
        _add_media_types(self, video, pdf=pdf)

    def __str__(self):  # type: ignore[invalid-argument-type]
        return f"Venice Chat: {self.model_id}"

    class Options(_ChatOptions):
        pass

    @property
    def supported_server_side_tools(self) -> tuple[type[llm.ServerSideTool], ...]:
        """Server-side tools allowed by this model's catalog capabilities."""
        tools: list[type[llm.ServerSideTool]] = []
        if self.supports_web_search:
            tools.append(VeniceWebSearch)
        if self.supports_x_search:
            tools.append(VeniceXSearch)
        return tuple(tools)

    def get_client(self, key, *, async_=False):
        return _record_streams(_openai_client(self, key, async_=async_), async_=async_)

    def execute(self, prompt, stream, response, conversation=None, key=None):
        """Run llm's chat execution, then keep the Venice fields of a streamed reply.

        With the responses_api option, the prompt goes to /responses instead.
        """
        if getattr(prompt.options, "responses_api", None) is not None:
            from .responses import VeniceResponses

            responses = VeniceResponses(**_responses_kwargs(self))
            yield from responses.execute(prompt, stream, response, conversation, key)
            return
        events: Any = super().execute(prompt, stream, response, conversation, key)
        if not stream:
            # Non-streaming response_json is the full JSON response already.
            yield from events
            _redact_video_urls(response._prompt_json)
            _set_resolved_model(self, response)
            yield from _replay_events(self, response, None)
            return
        chunks: List[Any] = []
        try:
            token = _stream_chunks.set(chunks)
            try:
                first = list(islice(events, 1))
            finally:
                _stream_chunks.reset(token)
            yield from first
            yield from events
        finally:
            events.close()
        _redact_video_urls(response._prompt_json)
        _add_stream_metadata(response, chunks)
        _set_resolved_model(self, response)
        yield from _replay_events(self, response, chunks)

    def build_kwargs(self, prompt, stream):
        warn_deprecated(self)
        with model_error_boundary():
            self.Options.model_validate(prompt.options.model_dump())
        prompt, server_side_tools = _split_server_side_tools(prompt)
        base_kwargs = super().build_kwargs(prompt, stream)
        # Applied to the messages by build_messages(), not a request field.
        base_kwargs.pop("cache_control", None)
        base_kwargs = _apply_server_side_tools(base_kwargs, server_side_tools)
        return _build_venice_kwargs(
            self.model_id, self.supports_web_search, self.supports_x_search, base_kwargs
        )


class AsyncVeniceChat(_VeniceMessages, CatalogOptionsMixin, AsyncChat):
    """Venice AI async chat model."""

    needs_key = "venice"
    key_env_var = "LLM_VENICE_KEY"
    supports_web_search = False
    supports_x_search = False
    model_spec: dict

    def __init__(
        self,
        *args,
        supports_web_search: bool = False,
        supports_x_search: bool = False,
        video: bool = False,
        pdf: bool = True,
        model_spec=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # llm's reasoning, verbosity, image_detail_original and service_tier flags
        # make _Shared.__init__ assign its OpenAI Options class to the instance,
        # hiding the Venice options, which declare their own reasoning, verbosity
        # and image_detail.
        vars(self).pop("Options", None)
        # The llm model ID carries the plugin prefix; the API needs the bare ID.
        initialize_model(self, self.model_id, self.model_name, model_spec)
        # Without a base URL the OpenAI SDK would send the Venice key to OpenAI.
        self.api_base = self.api_base or VENICE_API_BASE
        self.catalog_policy = normalize_policy("text", self.model_spec)
        self.supports_web_search = supports_web_search
        self.supports_x_search = supports_x_search
        _add_media_types(self, video, pdf=pdf)

    def __str__(self):  # type: ignore[invalid-argument-type]
        return f"Venice Chat: {self.model_id}"

    Options = VeniceChat.Options

    @property
    def supported_server_side_tools(self) -> tuple[type[llm.ServerSideTool], ...]:
        """Server-side tools allowed by this model's catalog capabilities."""
        tools: list[type[llm.ServerSideTool]] = []
        if self.supports_web_search:
            tools.append(VeniceWebSearch)
        if self.supports_x_search:
            tools.append(VeniceXSearch)
        return tuple(tools)

    def get_client(self, key, *, async_=False):
        return _record_streams(_openai_client(self, key, async_=async_), async_=async_)

    async def execute(self, prompt, stream, response, conversation=None, key=None):
        """Run llm's chat execution, then keep the Venice fields of a streamed reply.

        With the responses_api option, the prompt goes to /responses instead.
        """
        if getattr(prompt.options, "responses_api", None) is not None:
            from .responses import AsyncVeniceResponses

            responses = AsyncVeniceResponses(**_responses_kwargs(self))
            delegated: Any = responses.execute(prompt, stream, response, conversation, key)
            try:
                # Unlike yield from, async for leaves the inner generator open when
                # the caller stops early; close it to close its HTTP stream.
                async for event in delegated:
                    yield event
            finally:
                await delegated.aclose()
            return
        events: Any = super().execute(prompt, stream, response, conversation, key)
        try:
            if not stream:
                # Non-streaming response_json is the full JSON response already.
                async for event in events:
                    yield event
                _redact_video_urls(response._prompt_json)
                _set_resolved_model(self, response)
                for event in _replay_events(self, response, None):
                    yield event
                return
            chunks: List[Any] = []
            first: List[Any] = []
            token = _stream_chunks.set(chunks)
            try:
                async for event in events:
                    first.append(event)
                    break
            finally:
                _stream_chunks.reset(token)
            for event in first:
                yield event
            async for event in events:
                yield event
        finally:
            await events.aclose()
        _redact_video_urls(response._prompt_json)
        _add_stream_metadata(response, chunks)
        _set_resolved_model(self, response)
        for event in _replay_events(self, response, chunks):
            yield event

    def build_kwargs(self, prompt, stream):
        warn_deprecated(self)
        with model_error_boundary():
            self.Options.model_validate(prompt.options.model_dump())
        prompt, server_side_tools = _split_server_side_tools(prompt)
        base_kwargs = super().build_kwargs(prompt, stream)
        # Applied to the messages by build_messages(), not a request field.
        base_kwargs.pop("cache_control", None)
        base_kwargs = _apply_server_side_tools(base_kwargs, server_side_tools)
        return _build_venice_kwargs(
            self.model_id, self.supports_web_search, self.supports_x_search, base_kwargs
        )

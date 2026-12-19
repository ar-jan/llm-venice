"""Shared adapter construction and use-time catalog notices."""

from contextlib import contextmanager
from collections.abc import Generator, Mapping
import copy
import sys
from typing import TYPE_CHECKING, Any, cast

import llm
from llm.parts import AttachmentPart, TextPart
from pydantic import ValidationError
from llm_venice import _logging
from llm_venice.errors import ContentViolationError, VeniceError
from llm_venice.results import ModelDeprecation
from llm_venice._notices import VeniceNotice, deprecation_message, render_notice

if TYPE_CHECKING:
    import openai

_deprecated_warnings: set[str] = set()


def normalize_model_id(value: str) -> str:
    return value.removeprefix("venice/")


def initialize_model(
    model: Any, model_id: str, model_name: str | None, model_spec: dict[str, Any] | None
) -> None:
    model.model_id = f"venice/{normalize_model_id(model_id)}"
    model.model_name = normalize_model_id(model_name or model_id)
    model.model_spec = model_spec or {}


def single_turn_text(model: Any, prompt: Any) -> str:
    """Return the text of the single user turn that a media endpoint receives.

    ``prompt.messages`` is authoritative: with ``messages=`` the user text is
    only there, and positional text outside it is not sent. llm rejects
    assistant and tool messages for single-turn models before execute() runs;
    system messages are ignored, as ``-s`` is. Without a user message the text
    is empty, which request validation rejects.
    """
    user_messages = [message for message in prompt.messages if message.role == "user"]
    if not user_messages:
        return ""
    if len(user_messages) > 1:
        raise ValueError(f"{model.model_id} takes a single prompt, not several user messages")
    parts = user_messages[0].parts
    if not all(isinstance(part, TextPart) for part in parts):
        raise ValueError(f"{model.model_id} accepts only text in its prompt")
    return "\n".join(part.text for part in parts)


def _warn_deprecation_once(model: Any, message: str, replacement: Any) -> None:
    # One warning per model, whether the catalog or a response reported it first.
    if model.model_id in _deprecated_warnings:
        return
    if isinstance(replacement, str) and replacement:
        message += f"; use venice/{normalize_model_id(replacement)} instead"
    _deprecated_warnings.add(model.model_id)
    print(render_notice(VeniceNotice("warning", message)), file=sys.stderr)


def warn_deprecated(model: Any) -> None:
    """Warn before a request when the cached catalog marks the model deprecated."""
    spec = getattr(model, "model_spec", {})
    deprecation = spec.get("deprecation")
    if not isinstance(deprecation, Mapping) or not deprecation:
        return
    replacement: Any = cast(Mapping[str, Any], deprecation).get("replacementModelId")
    _warn_deprecation_once(model, f"{model.model_id} is deprecated", replacement)


def warn_response_deprecation(model: Any, deprecation: ModelDeprecation | None) -> None:
    """Warn when response headers report a deprecation the catalog may not know yet."""
    if deprecation is None:
        return
    message = deprecation_message(model.model_id, deprecation, replacement_prefix="venice/")
    _warn_deprecation_once(model, message, replacement=None)


@contextmanager
def model_error_boundary() -> Generator[None, None, None]:
    """Map expected service/file/input failures while preserving llm key handling."""
    try:
        yield
    except llm.NeedsKeyException:
        raise
    except ContentViolationError as exc:
        # Name the recommended model as llm users select it.
        raise llm.ModelError(exc.describe(model_prefix="venice/")) from exc
    except (VeniceError, ValidationError, ValueError, OSError) as exc:
        raise llm.ModelError(str(exc)) from exc


# Recurring Venice boilerplate for llm's /responses log condensing.
# NEVER remove or change an existing entry - only ever append new ones.
# Stored payloads resolve against these keys at read time.
VENICE_RESPONSES_JSON_REPLACEMENTS: dict[str, Any] = {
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


def split_server_side_tools(prompt: llm.Prompt) -> tuple[llm.Prompt, list[llm.ServerSideTool]]:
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


def make_json_schema_strict(schema: dict[str, object], path: str = "$") -> dict[str, object]:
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
            for name, subschema in cast(dict[object, object], subschemas).items():
                if isinstance(subschema, dict):
                    make_json_schema_strict(
                        cast(dict[str, object], subschema), f"{path}.{key}.{name}"
                    )

    for key in schema_lists:
        subschemas = schema.get(key)
        if isinstance(subschemas, list):
            for index, subschema in enumerate(cast(list[object], subschemas)):
                if isinstance(subschema, dict):
                    make_json_schema_strict(
                        cast(dict[str, object], subschema), f"{path}.{key}[{index}]"
                    )

    for key in schema_values:
        subschema = schema.get(key)
        if isinstance(subschema, dict):
            make_json_schema_strict(cast(dict[str, object], subschema), f"{path}.{key}")

    schema_type = schema.get("type")
    if (
        schema_type == "object"
        or (isinstance(schema_type, list) and "object" in schema_type)
        or (schema_type is None and "properties" in schema)
    ):
        schema["additionalProperties"] = False

    return schema


def wire_value(name: str, value: Any) -> Any:
    """The request-body form of an option value."""
    if name == "fallbacks":
        return [{"model": model} for model in value]
    return value


def openai_client(
    model: Any, key: str | None, *, async_: bool
) -> "openai.OpenAI | openai.AsyncOpenAI":
    """Build the SDK client, using Venice's logging setting instead of llm's."""
    # Deferred like in llm (0.38+): importing openai at plugin load would slow
    # down every llm command, including ones that never use a Venice model.
    import openai

    kwargs: dict[str, Any] = {"api_key": model.get_key(key)}
    if model.api_base:
        kwargs["base_url"] = model.api_base
    if model.headers:
        kwargs["default_headers"] = model.headers
    if _logging.enabled():
        kwargs["http_client"] = (
            _logging.async_chat_http_client() if async_ else _logging.chat_http_client()
        )
    return openai.AsyncOpenAI(**kwargs) if async_ else openai.OpenAI(**kwargs)


def attachment_limits(model_spec: Any) -> tuple[int | None, int | None]:
    """Catalog image and video count limits per request, or None when unspecified."""
    capabilities = (
        cast(Mapping[str, Any], model_spec).get("capabilities")
        if isinstance(model_spec, Mapping)
        else None
    )
    if not isinstance(capabilities, Mapping):
        return None, None
    caps = cast(Mapping[str, Any], capabilities)
    max_images: int | None
    if caps.get("supportsMultipleImages") is False:
        max_images = 1
    else:
        raw_images = caps.get("maxImages")
        max_images = raw_images if type(raw_images) is int and raw_images > 0 else None
    raw_videos = caps.get("maxVideos")
    max_videos = raw_videos if type(raw_videos) is int and raw_videos > 0 else None
    return max_images, max_videos


def check_attachment_limits(model: Any, prompt: llm.Prompt) -> None:
    """Reject requests with more images or videos than the model's catalog allows."""
    max_images, max_videos = attachment_limits(getattr(model, "model_spec", None))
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


def set_resolved_model(model: Any, response: llm.Response | llm.AsyncResponse) -> None:
    """Record the model ID Venice actually ran when it differs from the requested one."""
    payload: Any = getattr(response, "response_json", None)
    if not isinstance(payload, dict):
        return
    resolved: Any = cast(dict[str, Any], payload).get("model")
    if not isinstance(resolved, str):
        return
    bare = normalize_model_id(resolved).strip()
    if bare and bare != model.model_name:
        response.set_resolved_model(f"venice/{bare}")

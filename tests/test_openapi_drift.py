"""Monitor upstream Venice OpenAPI drift against the tracked contract fixture.

The live check (``test_openapi_fixture_matches_live_swagger``) is marked
``integration`` and excluded from the default test run; it fetches the public
Venice ``swagger.yaml`` without an API key and diffs tracked schemas and
resources against ``tests/fixtures/openapi.json``. Unit tests for the diffing
helpers run offline in the default suite.
"""

import difflib
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
import yaml

FIXTURE = Path(__file__).parent / "fixtures/openapi.json"
_MAX_DIFF_LINES = 80
# Pure documentation fields whose copy edits do not change wire contracts.
_DOC_KEYS = frozenset({"description", "example", "examples", "summary", "title"})
# OpenAPI / JSON Schema maps whose keys are arbitrary API names rather than keywords.
_NAMED_MAPS = frozenset(
    {
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        "dependentSchemas",
        "headers",
        "content",
        "encoding",
        "responses",
        "schemas",
        "requestBodies",
    }
)


def _normalize(obj: Any) -> Any:
    """Coerce YAML-only values/keys (e.g. timestamps, int status codes) to JSON primitives."""
    return json.loads(json.dumps(obj, default=str))


def _strip_docs(obj: Any, *, is_named_map: bool = False) -> Any:
    """Drop prose/example annotations without dropping API fields named like them."""
    if isinstance(obj, dict):
        if is_named_map:
            return {key: _strip_docs(value) for key, value in obj.items()}
        return {
            key: _strip_docs(value, is_named_map=(key in _NAMED_MAPS))
            for key, value in obj.items()
            if key not in _DOC_KEYS
        }
    if isinstance(obj, list):
        return [_strip_docs(item) for item in obj]
    return obj


def _extract_resource(operation: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    responses = operation.get("responses") or {}
    success = responses.get("200") or responses.get("201")
    entry: dict[str, Any] = {
        "requestBody": operation.get("requestBody"),
        "response": success,
    }
    if operation.get("parameters"):
        entry["parameters"] = operation["parameters"]
    if "errors" in expected:
        entry["errors"] = {code: responses.get(code) for code in expected["errors"]}
    return entry


def _format_diff(label: str, expected: Any, actual: Any) -> str:
    lines = list(
        difflib.unified_diff(
            json.dumps(expected, indent=2, sort_keys=True).splitlines(),
            json.dumps(actual, indent=2, sort_keys=True).splitlines(),
            fromfile=f"fixture:{label}",
            tofile=f"live:{label}",
            lineterm="",
        )
    )
    if len(lines) > _MAX_DIFF_LINES:
        omitted = len(lines) - _MAX_DIFF_LINES
        lines = [*lines[:_MAX_DIFF_LINES], f"... ({omitted} more lines)"]
    return "\n".join(lines)


def _compare(label: str, expected: Any, actual: Any) -> str | None:
    expected_clean = _strip_docs(expected)
    actual_clean = _strip_docs(actual)
    if actual_clean != expected_clean:
        return _format_diff(label, expected_clean, actual_clean)
    return None


def _diff_fixture(fixture: dict[str, Any], live: dict[str, Any]) -> list[str]:
    """Return human-readable drift entries for tracked schemas and resources."""
    live_norm = _normalize(live)
    drifts: list[str] = []

    live_schemas = (live_norm.get("components") or {}).get("schemas") or {}
    for name, expected in fixture.get("schemas", {}).items():
        actual = live_schemas.get(name)
        if actual is None:
            drifts.append(f"Schema removed upstream: {name}")
        elif diff := _compare(f"schema/{name}", expected, actual):
            drifts.append(diff)

    live_paths = live_norm.get("paths") or {}
    for resource_key, expected in fixture.get("resources", {}).items():
        method, path = resource_key.split(" ", 1)
        operation = (live_paths.get(path) or {}).get(method.lower())
        if operation is None:
            drifts.append(f"Resource removed upstream: {resource_key}")
        elif diff := _compare(resource_key, expected, _extract_resource(operation, expected)):
            drifts.append(diff)

    return drifts


def test_diff_fixture_tracks_properties_named_like_doc_keys():
    fixture = {
        "schemas": {
            "Reasoning": {
                "type": "object",
                "description": "Old prose",
                "properties": {
                    "summary": {
                        "type": "string",
                        "enum": ["auto", "concise", "detailed"],
                        "description": "Old field prose",
                    },
                    "headers": {
                        "type": "object",
                        "description": "Old headers prose",
                    },
                },
            }
        },
        "resources": {
            "POST /api_keys": {
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "description": {"type": "string", "maxLength": 64},
                                },
                            }
                        }
                    }
                },
                "response": {"description": "Created"},
            }
        },
    }
    # Prose-only edits and YAML integer status keys produce no drift.
    prose_only = {
        "components": {
            "schemas": {
                "Reasoning": {
                    "type": "object",
                    "description": "Reworded prose",
                    "example": {"summary": "auto"},
                    "properties": {
                        "summary": {
                            "type": "string",
                            "enum": ["auto", "concise", "detailed"],
                            "description": "Reworded field prose",
                        },
                        "headers": {
                            "type": "object",
                            "description": "Reworded headers prose",
                        },
                    },
                }
            }
        },
        "paths": {
            "/api_keys": {
                "post": {
                    "requestBody": fixture["resources"]["POST /api_keys"]["requestBody"],
                    "responses": {201: {"description": "Reworded"}},
                }
            }
        },
    }
    assert _diff_fixture(fixture, prose_only) == []

    # Structural changes to fields named "summary" and "description" are detected.
    drifted = _normalize(prose_only)
    drifted["components"]["schemas"]["Reasoning"]["properties"]["summary"]["enum"] = ["auto"]
    drifted["paths"]["/api_keys"]["post"]["requestBody"]["content"]["application/json"]["schema"][
        "properties"
    ]["description"]["maxLength"] = 10
    drifts = _diff_fixture(fixture, drifted)
    assert len(drifts) == 2
    assert any("schema/Reasoning" in item and '"concise"' in item for item in drifts)
    assert any("POST /api_keys" in item and "10" in item for item in drifts)


@pytest.mark.integration
def test_openapi_fixture_matches_live_swagger():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    source = fixture["source"]
    response = httpx2.get(source, timeout=30.0)
    response.raise_for_status()
    live = yaml.safe_load(response.text)
    assert isinstance(live, dict), f"Expected OpenAPI document from {source}"

    drifts = _diff_fixture(fixture, live)
    if drifts:
        live_version = (live.get("info") or {}).get("version", "unknown")
        header = (
            f"Venice OpenAPI drift detected against {FIXTURE.name} "
            f"(fixture {fixture.get('version')} from {fixture.get('retrieved')} "
            f"vs live {live_version}, {len(drifts)} tracked item(s) changed):"
        )
        pytest.fail("\n\n".join([header, *drifts]))

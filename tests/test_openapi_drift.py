"""Monitor upstream Venice OpenAPI drift against the tracked contract fixture.

Excluded from the default test run (marked ``integration``); fetches the public
Venice ``swagger.yaml`` without an API key and diffs tracked schemas and
resources against ``tests/fixtures/openapi.json``.
"""

import difflib
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
import yaml

FIXTURE = Path(__file__).parent / "fixtures/openapi.json"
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
    """JSON round-trip matching extract_fixture.py (e.g. YAML timestamps as str)."""
    return json.loads(json.dumps(obj, default=str))


def _strip_docs(obj: Any, *, preserve_keys: bool = False) -> Any:
    """Drop prose/example annotations without dropping API fields named like them."""
    if isinstance(obj, dict):
        return {
            key: _strip_docs(value, preserve_keys=(not preserve_keys and key in _NAMED_MAPS))
            for key, value in obj.items()
            if preserve_keys or key not in _DOC_KEYS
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
    return "\n".join(lines[:80])


def _diff_fixture(fixture: dict[str, Any], live: dict[str, Any]) -> list[str]:
    """Return human-readable drift entries for tracked schemas and resources."""
    drifts: list[str] = []
    live_schemas = (live.get("components") or {}).get("schemas") or {}
    for name, expected in fixture.get("schemas", {}).items():
        actual_raw = live_schemas.get(name)
        if actual_raw is None:
            drifts.append(f"Schema removed upstream: {name}")
            continue
        expected_norm = _strip_docs(_normalize(expected))
        actual_norm = _strip_docs(_normalize(actual_raw))
        if actual_norm != expected_norm:
            drifts.append(_format_diff(f"schema/{name}", expected_norm, actual_norm))

    live_paths = live.get("paths") or {}
    for resource_key, expected in fixture.get("resources", {}).items():
        method, path = resource_key.split(" ", 1)
        operation = (live_paths.get(path) or {}).get(method.lower())
        if operation is None:
            drifts.append(f"Resource removed upstream: {resource_key}")
            continue
        actual_raw = _extract_resource(operation, expected)
        expected_norm = _strip_docs(_normalize(expected))
        actual_norm = _strip_docs(_normalize(actual_raw))
        if actual_norm != expected_norm:
            drifts.append(_format_diff(resource_key, expected_norm, actual_norm))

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
                    }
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
    # Prose-only edits produce no drift.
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
                        }
                    },
                }
            }
        },
        "paths": {
            "/api_keys": {
                "post": {
                    "requestBody": fixture["resources"]["POST /api_keys"]["requestBody"],
                    "responses": {"201": {"description": "Reworded"}},
                }
            }
        },
    }
    assert _diff_fixture(fixture, prose_only) == []

    # Structural changes to fields named "summary" and "description" are detected.
    drifted = json.loads(json.dumps(prose_only))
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

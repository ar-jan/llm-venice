"""Disk-only persistence, cache-first registration policy, and model trait mappings."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import httpx2
import llm
import pytest
from llm.cli import cli
from pydantic import ValidationError

from llm_venice._endpoints import ModelTypeFilter, parse_envelope
from llm_venice.catalog import load_catalog, refresh_catalog, save_catalog
from llm_venice.client import VeniceClient
from llm_venice.errors import VeniceResponseError
from llm_venice.models import register_venice_models
from llm_venice.models._common import warn_deprecated
from llm_venice import _catalog_state


def registered():
    models = []
    register_venice_models(lambda model, async_model=None: models.extend((model, async_model)))
    return models


def test_old_cache_avoids_keys_and_http(tmp_path, monkeypatch, httpx2_mock, capsys):
    monkeypatch.setenv("LLM_USER_PATH", str(tmp_path))
    path = tmp_path / "venice_models.json"
    save_catalog([{"id": "m", "type": "text"}], path)
    os.utime(path, (0, 0))

    def no_key(*args, **kwargs):
        pytest.fail("usable cache must not resolve keys")

    monkeypatch.setattr(llm, "get_key", no_key)
    assert len(registered()) == 2
    assert load_catalog(path) == [{"id": "m", "type": "text"}]
    assert not httpx2_mock.get_requests()
    assert not capsys.readouterr().err


def test_failed_bootstrap_is_memoized_per_configuration(tmp_path, monkeypatch, httpx2_mock):
    monkeypatch.setenv("LLM_USER_PATH", str(tmp_path))
    monkeypatch.setattr(llm, "get_key", lambda *a: "first")
    httpx2_mock.add_exception(httpx2.ReadTimeout("unavailable"))
    assert registered() == registered() == []
    assert len(httpx2_mock.get_requests()) == 1
    assert httpx2_mock.get_requests()[0].extensions["timeout"]["read"] == 5
    monkeypatch.setattr(llm, "get_key", lambda *a: "second")
    httpx2_mock.add_exception(httpx2.ReadTimeout("unavailable"))
    assert registered() == []
    assert len(httpx2_mock.get_requests()) == 2
    httpx2_mock.add_response(json={"data": [{"id": "m", "type": "text"}]})
    refresh_catalog()
    assert not any(
        item[0] == str((tmp_path / "venice_models.json").resolve())
        for item in _catalog_state.failed_bootstraps
    )
    assert len(registered()) == 2


@pytest.mark.parametrize("payload", [{"data": []}, {"data": [{"id": 42}]}, {"oops": []}])
def test_bad_refresh_preserves_good_cache(tmp_path, httpx2_mock, payload):
    path = tmp_path / "catalog"
    save_catalog([{"id": "old", "type": "text"}], path)
    previous = path.read_bytes()
    httpx2_mock.add_response(json=payload)
    with VeniceClient(key="k") as client:
        with pytest.raises(VeniceResponseError):
            refresh_catalog(client, path)
    assert path.read_bytes() == previous


def test_refresh_skips_malformed_entries(tmp_path, httpx2_mock):
    path = tmp_path / "catalog"
    valid = {"id": "m", "type": "text", "model_spec": {"future": {"x": 1}}}
    httpx2_mock.add_response(json={"data": [{"id": "bad", "model_spec": None}, valid]})
    with VeniceClient(key="k") as client:
        assert refresh_catalog(client, path) == [valid]
    assert json.loads(path.read_text()) == [valid]


def test_refresh_owns_only_temporary_client(tmp_path, httpx2_mock, monkeypatch):
    monkeypatch.setattr(llm, "get_key", lambda *a: "k")
    httpx2_mock.add_response(json={"data": [{"id": "m", "type": "text"}]})
    with patch.object(VeniceClient, "close", autospec=True) as close:
        refresh_catalog(path=tmp_path / "catalog")
        assert close.call_count == 1
    with VeniceClient(key="k") as client:
        httpx2_mock.add_response(json={"data": [{"id": "m", "type": "text"}]})
        refresh_catalog(client, tmp_path / "catalog")
        httpx2_mock.add_response(json={"data": []})
        assert client.list_models() == []


def test_raw_fields_retained_and_bad_entries_skipped(tmp_path, capsys):
    path = tmp_path / "catalog"
    raw = [
        None,
        {"id": "m", "type": "future", "future": {"value": 1}, "model_spec": {"traits": ["raw"]}},
    ]
    path.write_text(json.dumps(raw))
    loaded = load_catalog(path)
    assert loaded == raw[1:]
    assert loaded is not None
    save_catalog(loaded, path)
    assert json.loads(path.read_text()) == raw[1:]
    assert capsys.readouterr().err == ""
    path.write_text("bad json")
    assert load_catalog(path) is None


def test_offline_and_traits_and_deprecation(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LLM_USER_PATH", str(tmp_path))
    save_catalog(
        [
            {"id": "offline", "type": "text", "model_spec": {"offline": True}},
            {
                "id": "venice/old",
                "type": "tts",
                "model_spec": {"traits": ["fast"], "deprecation": {"replacementModelId": "new"}},
            },
        ]
    )
    models = registered()
    assert [m.model_id for m in models] == ["venice/old", "venice/old"]
    assert capsys.readouterr().err == ""
    warn_deprecated(models[0])
    warn_deprecated(models[1])
    assert capsys.readouterr().err == "Warning: venice/old is deprecated; use venice/new instead\n"


# Model traits and compatibility mappings: /models/traits and /models/compatibility_mapping.

API = "https://api.venice.ai/api/v1"


@pytest.mark.parametrize(
    "path,schema_name",
    [
        ("/models/traits", "ModelTraitSchema"),
        ("/models/compatibility_mapping", "ModelCompatibilitySchema"),
    ],
)
def test_mappings_match_dated_fixture(path, schema_name):
    fixture = json.loads((Path(__file__).parent / "fixtures/openapi.json").read_text())
    resource = fixture["resources"][f"GET {path}"]
    (parameter,) = resource["parameters"]
    assert (parameter["name"], parameter["in"], parameter["schema"]["default"]) == (
        "type",
        "query",
        "text",
    )
    assert {"text", "image", "embedding", "inpaint"} <= set(parameter["schema"]["enum"])
    schema = resource["response"]["content"]["application/json"]["schema"]
    assert schema["properties"]["data"] == {"$ref": f"#/components/schemas/{schema_name}"}
    mapping = fixture["schemas"][schema_name]
    assert (mapping["type"], mapping["additionalProperties"]) == ("object", {"type": "string"})


def test_model_type_filter():
    assert ModelTypeFilter().query() == {}
    assert ModelTypeFilter(type="image").query() == {"type": "image"}
    with pytest.raises(ValidationError):
        ModelTypeFilter(type="")


@pytest.mark.parametrize("data", [None, ["a"], {"trait": 1}, {"trait": None}])
def test_malformed_mappings(data):
    response = httpx2.Response(
        200,
        json={"object": "list", "data": data},
        request=httpx2.Request("GET", f"{API}/models/traits"),
    )
    with pytest.raises(VeniceResponseError, match="expected data mapping names to model IDs"):
        parse_envelope(response, "model_traits", "Fetching model traits")


@pytest.mark.parametrize(
    "path,command",
    [
        ("models/traits", "traits"),
        ("models/compatibility_mapping", "compatibility-mapping"),
    ],
)
def test_mapping_commands(path, command, httpx2_mock, cli_runner, mock_venice_api_key):
    body = {"object": "list", "type": "embedding", "data": {"x": "y"}}
    httpx2_mock.add_response(url=f"{API}/{path}?type=embedding", json=body)
    result = cli_runner.invoke(cli, ["venice", command, "--type", "embedding"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == body
    result = cli_runner.invoke(cli, ["venice", command, "--type", ""])
    assert result.exit_code == 2
    assert "Invalid value for --type:" in result.output
    httpx2_mock.add_response(url=f"{API}/{path}", status_code=400, json={"error": "Bad type"})
    result = cli_runner.invoke(cli, ["venice", command])
    assert result.exit_code == 1
    assert "400" in result.output and "Bad type" in result.output

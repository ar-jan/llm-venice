"""Image style presets through /image/styles: contract, parser and CLI."""

import json
from pathlib import Path

import httpx2
import pytest
from llm.cli import cli

from llm_venice._endpoints import parse_envelope
from llm_venice.errors import VeniceResponseError

URL = "https://api.venice.ai/api/v1/image/styles"
FIXTURE = Path(__file__).parent / "fixtures/openapi.json"
STYLES = {"object": "list", "data": ["3D Model", "Analog Film", "Watercolor"]}


def test_response_matches_dated_fixture():
    resource = json.loads(FIXTURE.read_text())["resources"]["GET /image/styles"]
    schema = resource["response"]["content"]["application/json"]["schema"]
    assert schema["properties"]["data"]["items"] == {"type": "string"}
    assert resource["requestBody"] is None and "parameters" not in resource


@pytest.mark.parametrize(
    "body,detail", [({"data": ["a", 1]}, "must be strings"), ({"object": "list"}, "data array")]
)
def test_malformed_responses(body, detail):
    response = httpx2.Response(200, json=body, request=httpx2.Request("GET", URL))
    with pytest.raises(VeniceResponseError, match=detail):
        parse_envelope(response, "image_styles", "Listing image styles")


def test_cli_lists_one_style_per_line(cli_runner, httpx2_mock, mock_venice_api_key):
    httpx2_mock.add_response(url=URL, json={"data": ["Anime", "Evil\x1b[2J\nstyle"]})
    result = cli_runner.invoke(cli, ["venice", "image-styles"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "Anime\nEvil[2J style\n"


def test_cli_json_and_errors(cli_runner, httpx2_mock, mock_venice_api_key):
    httpx2_mock.add_response(url=URL, json=STYLES)
    result = cli_runner.invoke(cli, ["venice", "image-styles", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == STYLES
    httpx2_mock.add_response(url=URL, status_code=500, json={"error": "Unknown error"})
    result = cli_runner.invoke(cli, ["venice", "image-styles"])
    assert result.exit_code == 1
    assert result.output.startswith("Error: Listing image styles failed: Venice API returned 500")

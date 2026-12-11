"""Image editing through /image/edit and /image/multi-edit: contract, clients and CLI."""

import asyncio
import base64
import io
import json
import re
from pathlib import Path

import httpx2
import pytest
from llm.cli import cli
from pydantic import ValidationError

from llm_venice import GeneratedImage, ImageEditResult
from llm_venice._endpoints import (
    ASPECT_RATIO_PATTERN,
    ImageEditInput,
    MultiImageEditInput,
    data_url,
    form_fields,
    parse_image_edit,
    validate_image_urls,
)
from llm_venice.client import AsyncVeniceClient, VeniceClient
from llm_venice.errors import VeniceResponseError
from llm_venice.results import ModelDeprecation

EDIT_URL = "https://api.venice.ai/api/v1/image/edit"
MULTI_URL = "https://api.venice.ai/api/v1/image/multi-edit"
FIXTURE = Path(__file__).parent / "fixtures/openapi.json"
PNG = b"\x89PNG\r\n\x1a\nsource"
JPEG = b"\xff\xd8\xff\xe0layer"
EDITED = b"\xff\xd8\xffedited jpeg"
IMAGE_URL = "https://example.com/photos/sky.png"
HEADERS = {
    "content-type": "image/jpeg",
    "x-venice-model-id": "qwen-image-2-1-turbo-edit",
    "x-venice-model-name": "Qwen Image 2.1 Turbo",
    "x-venice-is-blurred": "false",
    "x-venice-is-content-violation": "false",
}
CATALOG = [
    {
        "id": "edit-model",
        "type": "inpaint",
        "model_spec": {
            "constraints": {
                "aspectRatios": ["auto", "1:1", "16:9"],
                "resolutions": ["1K", "2K"],
                "qualities": ["low", "high"],
                "maxInputImages": 2,
                "promptCharacterLimit": 20,
            }
        },
    },
    {
        "id": "clear-model",
        "type": "inpaint",
        "model_spec": {"constraints": {"supportsTransparentBackground": True}},
    },
    {
        "id": "single-only-model",
        "type": "inpaint",
        "model_spec": {"constraints": {"combineImages": False}},
    },
]


def invoke(is_async, method, *args, **kwargs):
    if is_async:

        async def run():
            async with AsyncVeniceClient(key="test") as client:
                return await getattr(client, method)(*args, **kwargs)

        return asyncio.run(run())
    with VeniceClient(key="test") as client:
        return getattr(client, method)(*args, **kwargs)


def respond(httpx2_mock, url=EDIT_URL, content=EDITED, headers=None):
    httpx2_mock.add_response(
        method="POST", url=url, content=content, headers={**HEADERS, **(headers or {})}
    )


def edited_response(content=EDITED, headers=None):
    return httpx2.Response(
        200, content=content, headers=headers or {}, request=httpx2.Request("POST", EDIT_URL)
    )


def test_body_omits_unset_options_and_names_the_model():
    assert ImageEditInput(prompt="p").body() == {"prompt": "p"}
    every = ImageEditInput(
        prompt="p",
        model="m",
        aspect_ratio="19.5:9",
        resolution="2K",
        output_format="webp",
        safe_mode=False,
        transparent_background=True,
        enhance_prompt=True,
        disable_prompt_optimization_thinking=False,
        anon_user_id="u",
    )
    assert every.body()["model"] == "m"
    assert every.body("modelId")["modelId"] == "m" and "model" not in every.body("modelId")
    assert form_fields(every.body()) == {
        "model": "m",
        "prompt": "p",
        "aspect_ratio": "19.5:9",
        "resolution": "2K",
        "output_format": "webp",
        "safe_mode": "false",
        "transparent_background": "true",
        "enhance_prompt": "true",
        "disable_prompt_optimization_thinking": "false",
        "anon_user_id": "u",
    }


@pytest.mark.parametrize(
    "inputs",
    [
        {"prompt": ""},
        {"prompt": "x" * 32769},
        {"prompt": "p", "model": ""},
        {"prompt": "p", "aspect_ratio": "16x9"},
        {"prompt": "p", "aspect_ratio": "auto:1"},
        {"prompt": "p", "aspect_ratio": "1" * 31 + ":1"},
        {"prompt": "p", "resolution": ""},
        {"prompt": "p", "resolution": "x" * 11},
        {"prompt": "p", "output_format": "jpg"},
        {"prompt": "p", "safe_mode": "false"},
        {"prompt": "p", "anon_user_id": "a||b"},
        {"prompt": "p", "transparent_background": True, "output_format": "jpeg"},
        {"prompt": "p", "modelId": "m"},
        {"prompt": "p", "image_url": IMAGE_URL},
        {"prompt": "p", "quality": "high"},
    ],
)
def test_options_are_validated(inputs):
    with pytest.raises(ValidationError):
        ImageEditInput.model_validate(inputs)


def test_request_matches_dated_fixture():
    fixture = json.loads(FIXTURE.read_text())
    schema = fixture["schemas"]["EditImageRequest"]
    properties = schema["properties"]
    every = ImageEditInput(
        prompt="p",
        model="m",
        aspect_ratio="auto",
        resolution="1K",
        output_format="png",
        safe_mode=True,
        transparent_background=True,
        enhance_prompt=True,
        disable_prompt_optimization_thinking=True,
        anon_user_id="u",
    ).body()
    # modelId is the deprecated alias of model; image is attached by the client.
    assert set(every) | {"image"} == set(properties) - {"modelId"}
    assert set(schema["required"]) == {"image", "prompt"}
    ratio = properties["aspect_ratio"]
    assert (ratio["pattern"], ratio["maxLength"]) == (ASPECT_RATIO_PATTERN, 32)
    for value in ("auto", "16:9", "19.5:9", "2:1.5"):
        assert re.fullmatch(ratio["pattern"], value)
        ImageEditInput(prompt="p", aspect_ratio=value)
    assert properties["prompt"]["maxLength"] == 32768
    assert set(properties["output_format"]["enum"]) == {"jpeg", "png", "webp"}
    resolution = properties["resolution"]
    declared = ImageEditInput.model_json_schema()["properties"]["resolution"]["anyOf"][0]
    assert (declared["minLength"], declared["maxLength"]) == (
        resolution["minLength"],
        resolution["maxLength"],
    )
    resource = fixture["resources"]["POST /image/edit"]
    assert set(resource["requestBody"]["content"]) == {"application/json", "multipart/form-data"}
    headers = set(resource["response"]["headers"])
    assert {
        "x-venice-is-content-violation",
        "x-venice-model-id",
        "x-venice-model-name",
        "x-venice-deprecated",
        "x-venice-deprecated-replacement",
    } <= headers


def test_response_headers_are_reported():
    result = parse_image_edit(
        edited_response(
            headers={
                **HEADERS,
                "x-venice-is-blurred": "true",
                "x-venice-enhanced-prompt": "a%20blue%20sky%2C%20sunrise",
                "x-venice-deprecated": "true",
                "x-venice-deprecated-replacement": "new-edit",
            },
        ),
        "Editing image",
    )
    assert result == ImageEditResult(
        GeneratedImage(EDITED, "jpeg", "image/jpeg"),
        model_id="qwen-image-2-1-turbo-edit",
        model_name="Qwen Image 2.1 Turbo",
        blurred=True,
        enhanced_prompt="a blue sky, sunrise",
        deprecation=ModelDeprecation(deprecated=True, replacement="new-edit"),
    )
    # Whitespace-only encoded prompt headers normalize to None; flagged images are kept.
    flagged = parse_image_edit(
        edited_response(
            headers={
                **HEADERS,
                "x-venice-is-content-violation": "true",
                "x-venice-enhanced-prompt": "%20%20",
            }
        ),
        "Editing image",
    )
    assert flagged.content_violation and flagged.image.data == EDITED
    assert flagged.enhanced_prompt is None
    bare = parse_image_edit(edited_response(PNG), "Editing image")
    assert bare == ImageEditResult(GeneratedImage(PNG, "png", None))


@pytest.mark.parametrize(
    "content,headers,detail",
    [
        (EDITED, {"x-venice-is-blurred": "maybe"}, "invalid x-venice-is-blurred header"),
        (b"", {}, "response did not include an image"),
        (b"", {"x-venice-is-content-violation": "true"}, "flagged a content violation"),
        (b"not an image", {}, "unknown output format"),
    ],
)
def test_malformed_responses(content, headers, detail):
    with pytest.raises(VeniceResponseError, match=detail):
        parse_image_edit(edited_response(content, headers), "Editing image")


@pytest.mark.parametrize("is_async", [False, True])
def test_local_images_are_uploaded_with_form_fields(
    is_async, httpx2_mock, multipart_parts, tmp_path
):
    path = tmp_path / "photo.png"
    path.write_bytes(PNG)
    respond(httpx2_mock)
    result = invoke(
        is_async,
        "edit_image",
        path,
        "make the sky purple",
        model="qwen-image-2-1-turbo-edit",
        safe_mode=False,
        aspect_ratio="16:9",
    )
    assert result.model_id == "qwen-image-2-1-turbo-edit"
    assert result.save(tmp_path / "out.jpg").read_bytes() == EDITED
    parts = multipart_parts()
    assert parts["image"] == [("photo.png", "image/png", PNG)]
    fields = {name: value[0][2] for name, value in parts.items() if name != "image"}
    assert fields == {
        "model": b"qwen-image-2-1-turbo-edit",
        "prompt": b"make the sky purple",
        "safe_mode": b"false",
        "aspect_ratio": b"16:9",
    }
    assert httpx2_mock.get_request().headers["authorization"] == "Bearer test"


@pytest.mark.parametrize("is_async", [False, True])
def test_urls_are_sent_as_json(is_async, httpx2_mock, request_json):
    respond(httpx2_mock)
    invoke(is_async, "edit_image", IMAGE_URL, "p", enhance_prompt=True)
    assert httpx2_mock.get_request().headers["content-type"] == "application/json"
    assert request_json() == {"image": IMAGE_URL, "prompt": "p", "enhance_prompt": True}


@pytest.mark.parametrize("is_async", [False, True])
def test_validation_precedes_reading_and_http(is_async, httpx2_mock, tmp_path):
    missing = tmp_path / "missing.png"
    with pytest.raises(ValidationError):
        invoke(is_async, "edit_image", missing, "p", aspect_ratio="wide")
    with pytest.raises(ValidationError):
        invoke(is_async, "edit_image", missing, "p", image_url=IMAGE_URL)
    with pytest.raises(ValidationError):
        invoke(is_async, "edit_image", "https://", "p")
    assert not httpx2_mock.get_requests()


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "photo.png"
    path.write_bytes(PNG)
    return path


def edit_cli(cli_runner, *args):
    return cli_runner.invoke(cli, ["venice", "edit", *map(str, args)])


def test_cli_edits_and_saves_next_to_the_image(
    cli_runner, httpx2_mock, mock_venice_api_key, multipart_parts, photo
):
    respond(httpx2_mock, headers={"x-venice-enhanced-prompt": "a%20purple%20sky"})
    result = edit_cli(
        cli_runner, photo, "make", "the sky purple", "-m", "venice/edit-model", "--enhance-prompt"
    )
    assert result.exit_code == 0, result.output
    saved = photo.with_name("photo_edited.jpg")
    assert result.stdout == f"Edited image saved to {saved}\n"
    assert result.stderr == "Enhanced prompt: a purple sky\n"
    assert saved.read_bytes() == EDITED
    fields = {name: value[0][2] for name, value in multipart_parts().items() if name != "image"}
    # Safe mode is off unless asked for, as for image models.
    assert fields == {
        "model": b"edit-model",
        "prompt": b"make the sky purple",
        "safe_mode": b"false",
        "enhance_prompt": b"true",
    }


def test_cli_sends_every_option(
    cli_runner, httpx2_mock, mock_venice_api_key, multipart_parts, photo, tmp_path
):
    respond(httpx2_mock, content=PNG, headers={"content-type": "image/png"})
    result = edit_cli(
        cli_runner,
        photo,
        "p",
        "--aspect-ratio",
        "auto",
        "--resolution",
        "2K",
        "--format",
        "png",
        "--safe-mode",
        "--transparent-background",
        "--disable-prompt-optimization-thinking",
        "--anon-user-id",
        "u",
        "-o",
        tmp_path / "exact.png",
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "exact.png").read_bytes() == PNG
    fields = {name: value[0][2] for name, value in multipart_parts().items() if name != "image"}
    assert fields == {
        "prompt": b"p",
        "aspect_ratio": b"auto",
        "resolution": b"2K",
        "output_format": b"png",
        "safe_mode": b"true",
        "transparent_background": b"true",
        "disable_prompt_optimization_thinking": b"true",
        "anon_user_id": b"u",
    }


def test_cli_edits_a_url_image(
    cli_runner, httpx2_mock, mock_venice_api_key, request_json, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    respond(httpx2_mock)
    result = edit_cli(cli_runner, IMAGE_URL, "p")
    assert result.exit_code == 0, result.output
    assert request_json() == {"image": IMAGE_URL, "prompt": "p", "safe_mode": False}
    assert (tmp_path / "sky_edited.jpg").read_bytes() == EDITED


def test_cli_warns_about_blurring_and_deprecation(
    cli_runner, httpx2_mock, mock_venice_api_key, photo
):
    respond(
        httpx2_mock,
        headers={
            "x-venice-is-blurred": "true",
            "x-venice-model-deprecation-warning": "Moving to v2",
            "x-venice-model-deprecation-date": "2027-01-01",
            "x-venice-deprecated-replacement": "new-edit",
        },
    )
    result = edit_cli(cli_runner, photo, "p")
    assert result.exit_code == 0, result.output
    assert result.stderr == (
        "Warning: edited image was blurred because Safe Venice filtered adult material\n"
        "Warning: qwen-image-2-1-turbo-edit is scheduled for deprecation on 2027-01-01:"
        " Moving to v2; use new-edit instead\n"
    )
    # A retired model auto-remapped to its replacement names the requested model, not the replacement.
    respond(
        httpx2_mock,
        headers={
            "x-venice-model-id": "new-edit",
            "x-venice-deprecated": "true",
            "x-venice-model-deprecation-date": "2026-12-01",
            "x-venice-deprecated-replacement": "new-edit",
        },
    )
    result = edit_cli(cli_runner, photo, "p", "-m", "retired-edit")
    assert result.exit_code == 0, result.output
    assert result.stderr == (
        "Warning: retired-edit is deprecated (2026-12-01); use new-edit instead\n"
    )


def test_cli_does_not_save_a_content_violation(cli_runner, httpx2_mock, mock_venice_api_key, photo):
    respond(httpx2_mock, headers={"x-venice-is-content-violation": "true"})
    result = edit_cli(cli_runner, photo, "p")
    assert result.exit_code == 1
    assert "content violation; it was not saved" in result.output
    assert not photo.with_name("photo_edited.jpg").exists()


@pytest.mark.parametrize(
    "model,args,message",
    [
        (
            "edit-model",
            ["--aspect-ratio", "4:3"],
            "--aspect-ratio for edit-model must be one of: auto, 1:1, 16:9",
        ),
        (
            "edit-model",
            ["--resolution", "4K"],
            "--resolution for edit-model must be one of: 1K, 2K",
        ),
        (
            "edit-model",
            ["--transparent-background"],
            "edit-model does not support transparent backgrounds",
        ),
        # The catalog is checked first; a model without an entry gets the request checks.
        ("other", ["--aspect-ratio", "wide"], "Invalid value for --aspect-ratio: String should"),
        (
            "other",
            ["--format", "jpeg", "--transparent-background"],
            "--transparent-background requires --format png or webp",
        ),
    ],
)
def test_cli_checks_options_before_editing(
    cli_runner, httpx2_mock, photo, hermetic_venice_catalog, model, args, message
):
    hermetic_venice_catalog(CATALOG)
    result = edit_cli(cli_runner, photo, "p", "-m", model, *args)
    assert result.exit_code == 2
    assert message in result.output
    assert not httpx2_mock.get_requests()


def test_cli_cleans_catalog_choices_in_errors(cli_runner, photo, hermetic_venice_catalog):
    hermetic_venice_catalog(
        [
            {
                "id": "m",
                "type": "inpaint",
                "model_spec": {"constraints": {"resolutions": ["1K\x1b[2J\n2K"]}},
            }
        ]
    )
    result = edit_cli(cli_runner, photo, "p", "-m", "m", "--resolution", "4K")
    assert result.exit_code == 2
    assert "--resolution for m must be one of: 1K[2J 2K" in result.output
    assert "\x1b" not in result.output


def test_cli_checks_the_prompt_length_and_skips_unknown_models(
    cli_runner, httpx2_mock, mock_venice_api_key, photo, hermetic_venice_catalog
):
    hermetic_venice_catalog(CATALOG)
    result = edit_cli(cli_runner, photo, "x" * 21, "-m", "edit-model")
    assert result.exit_code == 2
    assert "edit-model accepts prompts of at most 20 characters" in result.output
    respond(httpx2_mock)
    result = edit_cli(cli_runner, photo, "x" * 21, "-m", "unknown", "--aspect-ratio", "4:3")
    assert result.exit_code == 0, result.output
    respond(httpx2_mock)
    result = edit_cli(cli_runner, photo, "p", "-m", "clear-model", "--transparent-background")
    assert result.exit_code == 0, result.output


def test_cli_errors(cli_runner, httpx2_mock, mock_venice_api_key, photo, tmp_path):
    result = edit_cli(cli_runner, tmp_path / "missing.png", "p")
    assert result.exit_code == 2
    assert "does not exist or is not a file" in result.output
    result = edit_cli(cli_runner, "https://", "p")
    assert result.exit_code == 2
    assert "not a valid http or https URL" in result.output
    assert "--image-url" not in result.output
    httpx2_mock.add_response(url=EDIT_URL, status_code=400, json={"error": "Image too small"})
    result = edit_cli(cli_runner, photo, "p")
    assert result.exit_code == 1
    assert result.output == (
        "Error: Editing image failed: Venice API returned 400 Bad Request - Image too small\n"
    )


# Multi-image edits through /image/multi-edit.


def test_multi_edit_body_names_the_model_model_id():
    inputs = MultiImageEditInput(prompt="p", model="m", quality="high")
    assert inputs.body() == {"modelId": "m", "prompt": "p", "quality": "high"}
    with pytest.raises(ValidationError):
        MultiImageEditInput.model_validate({"prompt": "p", "quality": "max"})
    with pytest.raises(ValidationError):
        MultiImageEditInput.model_validate({"prompt": "p", "image_urls": [None]})
    with pytest.raises(ValidationError):
        validate_image_urls([])
    with pytest.raises(ValidationError):
        validate_image_urls(["https://"])


def test_multi_edit_matches_dated_fixture():
    fixture = json.loads(FIXTURE.read_text())
    for name in ("MultiEditImageRequest", "MultiEditImageMultipartRequest"):
        schema = fixture["schemas"][name]
        properties = schema["properties"]
        every = MultiImageEditInput(
            prompt="p",
            model="m",
            aspect_ratio="auto",
            resolution="1K",
            quality="low",
            output_format="webp",
            safe_mode=True,
            transparent_background=True,
            enhance_prompt=True,
            disable_prompt_optimization_thinking=True,
            anon_user_id="u",
        ).body()
        assert set(every) | {"images"} == set(properties)
        assert set(schema["required"]) == {"prompt", "images"}
        assert properties["images"]["minItems"] == 1
        assert set(properties["quality"]["enum"]) == {"low", "medium", "high"}
        assert properties["aspect_ratio"]["pattern"] == ASPECT_RATIO_PATTERN
    resource = fixture["resources"]["POST /image/multi-edit"]
    assert set(resource["requestBody"]["content"]) == {"application/json", "multipart/form-data"}


def test_data_urls_carry_known_types():
    assert data_url(("image.png", b"\x00\x01", "image/png")) == "data:image/png;base64,AAE="
    assert data_url(("image", b"\x00\x01")) == "AAE="


@pytest.mark.parametrize("is_async", [False, True])
def test_local_images_are_uploaded_in_order(is_async, httpx2_mock, multipart_parts, tmp_path):
    base = tmp_path / "base.png"
    base.write_bytes(PNG)
    respond(httpx2_mock, url=MULTI_URL)
    result = invoke(
        is_async,
        "multi_edit_image",
        [base, JPEG, io.BytesIO(b"unknown")],
        "combine",
        model="qwen-image-2-1-turbo-edit",
        quality="low",
    )
    assert result.model_name == "Qwen Image 2.1 Turbo"
    parts = multipart_parts()
    assert parts["images"] == [
        ("base.png", "image/png", PNG),
        ("image.jpg", "image/jpeg", JPEG),
        ("image", "application/octet-stream", b"unknown"),
    ]
    fields = {name: value[0][2] for name, value in parts.items() if name != "images"}
    assert fields == {
        "modelId": b"qwen-image-2-1-turbo-edit",
        "prompt": b"combine",
        "quality": b"low",
    }


@pytest.mark.parametrize("is_async", [False, True])
def test_any_url_sends_json_with_local_images_inlined(is_async, httpx2_mock, request_json):
    respond(httpx2_mock, url=MULTI_URL)
    invoke(is_async, "multi_edit_image", (IMAGE_URL, PNG), "combine", safe_mode=True)
    assert httpx2_mock.get_request().headers["content-type"] == "application/json"
    assert request_json() == {
        "prompt": "combine",
        "safe_mode": True,
        "images": [IMAGE_URL, "data:image/png;base64," + base64.b64encode(PNG).decode()],
    }
    # All-URL requests also work without touching local files.
    respond(httpx2_mock, url=MULTI_URL)
    invoke(is_async, "multi_edit_image", [IMAGE_URL, IMAGE_URL], "combine")
    assert request_json() == {"prompt": "combine", "images": [IMAGE_URL, IMAGE_URL]}


@pytest.mark.parametrize("images", [[], "photo.png", PNG, Path("photo.png")])
def test_multi_edit_needs_a_list_of_images(images, httpx2_mock):
    with pytest.raises((ValidationError, TypeError)):
        invoke(False, "multi_edit_image", images, "p")
    assert not httpx2_mock.get_requests()


def multi_edit_cli(cli_runner, *args):
    return cli_runner.invoke(cli, ["venice", "multi-edit", *map(str, args)])


def test_cli_multi_edit_saves_after_the_base_image(
    cli_runner, httpx2_mock, mock_venice_api_key, multipart_parts, photo, tmp_path
):
    layer = tmp_path / "layer.jpg"
    layer.write_bytes(JPEG)
    respond(httpx2_mock, url=MULTI_URL)
    result = multi_edit_cli(
        cli_runner, photo, layer, "-p", "combine them", "--quality", "high", "-m", "edit-model"
    )
    assert result.exit_code == 0, result.output
    assert result.stdout == f"Edited image saved to {tmp_path / 'photo_edited.jpg'}\n"
    parts = multipart_parts()
    assert [part[0] for part in parts["images"]] == ["photo.png", "layer.jpg"]
    fields = {name: value[0][2] for name, value in parts.items() if name != "images"}
    assert fields == {
        "modelId": b"edit-model",
        "prompt": b"combine them",
        "safe_mode": b"false",
        "quality": b"high",
    }


def test_cli_multi_edit_with_a_url(
    cli_runner, httpx2_mock, mock_venice_api_key, request_json, photo, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    respond(httpx2_mock, url=MULTI_URL)
    result = multi_edit_cli(cli_runner, IMAGE_URL, photo, "-p", "p")
    assert result.exit_code == 0, result.output
    assert request_json()["images"][0] == IMAGE_URL
    assert request_json()["images"][1].startswith("data:image/png;base64,")
    assert (tmp_path / "sky_edited.jpg").exists()


def test_cli_multi_edit_checks_catalog_and_inputs(
    cli_runner, httpx2_mock, photo, hermetic_venice_catalog
):
    hermetic_venice_catalog(CATALOG)
    result = multi_edit_cli(cli_runner, photo, "-p", "p", "-m", "edit-model", "--quality", "medium")
    assert result.exit_code == 2
    assert "--quality for edit-model must be one of: low, high" in result.output
    result = multi_edit_cli(cli_runner, photo, photo, photo, "-p", "p", "-m", "edit-model")
    assert result.exit_code == 2
    assert "edit-model accepts at most 2 input images" in result.output
    result = multi_edit_cli(cli_runner, photo, photo, "-p", "p", "-m", "single-only-model")
    assert result.exit_code == 2
    assert "single-only-model accepts at most 1 input image" in result.output
    result = multi_edit_cli(cli_runner, photo, "-p", "")
    assert result.exit_code == 2
    assert "Invalid value for --prompt:" in result.output
    result = multi_edit_cli(cli_runner, "https://", "-p", "p")
    assert result.exit_code == 2
    assert "not a valid http or https URL" in result.output
    assert "--image-urls" not in result.output
    assert not httpx2_mock.get_requests()


@pytest.mark.parametrize(
    "cls,reserved",
    [
        (ImageEditInput, "image"),
        (ImageEditInput, "images"),
        (ImageEditInput, "model"),
        (ImageEditInput, "modelId"),
        (ImageEditInput, "prompt"),
        (ImageEditInput, "aspect_ratio"),
        (ImageEditInput, "extra_body"),
        (MultiImageEditInput, "quality"),
        (MultiImageEditInput, "images"),
        (MultiImageEditInput, "modelId"),
    ],
)
def test_edit_extra_body_rejects_reserved_fields(cls, reserved):
    with pytest.raises(ValidationError, match="extra_body conflicts with reserved fields"):
        cls(prompt="p", extra_body={reserved: "x"})


@pytest.mark.parametrize(
    "bad_extra",
    [
        {"x": float("nan")},
        {"x": float("inf")},
        {"nested": {"x": float("-inf")}},
        {"x": object()},
    ],
)
def test_edit_extra_body_rejects_non_json_values(bad_extra):
    with pytest.raises(ValidationError, match="JSON-compatible"):
        ImageEditInput(prompt="p", extra_body=bad_extra)


@pytest.mark.parametrize("is_async", [False, True])
def test_edit_image_extra_body_json_and_multipart(
    is_async, httpx2_mock, request_json, multipart_parts
):
    extra = {
        "seed": 42,
        "future_flag": True,
        "nested": {"k": [1, 2]},
        "pair": (1, 2),
        "nullable": None,
    }
    # JSON request (URL image) keeps explicit None and nested values verbatim.
    respond(httpx2_mock, url=EDIT_URL)
    invoke(is_async, "edit_image", IMAGE_URL, "recolor", model="m", extra_body=extra)
    assert request_json() == {
        "image": IMAGE_URL,
        "model": "m",
        "prompt": "recolor",
        "seed": 42,
        "future_flag": True,
        "nested": {"k": [1, 2]},
        "pair": [1, 2],
        "nullable": None,
    }
    # Multipart request (local bytes) encodes booleans and JSON-encodes containers; omits None.
    respond(httpx2_mock, url=EDIT_URL)
    invoke(is_async, "edit_image", PNG, "recolor", model="m", extra_body=extra)
    parts = multipart_parts()
    fields = {name: value[0][2] for name, value in parts.items() if name != "image"}
    assert fields == {
        "model": b"m",
        "prompt": b"recolor",
        "seed": b"42",
        "future_flag": b"true",
        "nested": b'{"k": [1, 2]}',
        "pair": b"[1, 2]",
    }


@pytest.mark.parametrize("is_async", [False, True])
def test_multi_edit_image_extra_body_json_and_multipart(
    is_async, httpx2_mock, request_json, multipart_parts
):
    extra = {"seed": 7, "tags": ["a", "b"], "nullable": None}
    respond(httpx2_mock, url=MULTI_URL)
    invoke(is_async, "multi_edit_image", [IMAGE_URL, PNG], "combine", model="m", extra_body=extra)
    payload = request_json()
    assert payload["modelId"] == "m"
    assert payload["seed"] == 7
    assert payload["tags"] == ["a", "b"]
    assert payload["nullable"] is None
    assert "extra_body" not in payload

    respond(httpx2_mock, url=MULTI_URL)
    invoke(is_async, "multi_edit_image", [PNG, JPEG], "combine", model="m", extra_body=extra)
    parts = multipart_parts()
    fields = {name: value[0][2] for name, value in parts.items() if name != "images"}
    assert fields == {
        "modelId": b"m",
        "prompt": b"combine",
        "seed": b"7",
        "tags": b'["a", "b"]',
    }


def test_cli_edit_transparent_background_semantics(
    cli_runner, httpx2_mock, mock_venice_api_key, photo, hermetic_venice_catalog
):
    """Empty/missing constraints stay unknown; populated constraints omitting the key reject."""
    hermetic_venice_catalog(
        [
            *CATALOG,
            {"id": "empty-constraints", "type": "inpaint", "model_spec": {"constraints": {}}},
            {"id": "no-constraints", "type": "inpaint", "model_spec": {}},
        ]
    )
    # edit-model has populated constraints omitting supportsTransparentBackground -> rejected.
    rejected = edit_cli(cli_runner, photo, "p", "-m", "edit-model", "--transparent-background")
    assert rejected.exit_code == 2
    assert "edit-model does not support transparent backgrounds" in rejected.output
    assert not httpx2_mock.get_requests()

    # Empty or missing constraints stay unknown and pass through to Venice.
    for model_id in ("empty-constraints", "no-constraints"):
        respond(httpx2_mock)
        result = edit_cli(cli_runner, photo, "p", "-m", model_id, "--transparent-background")
        assert result.exit_code == 0, result.output

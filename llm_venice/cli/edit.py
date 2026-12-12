"""Image edit commands for Venice CLI."""

from typing import Any, cast, get_args

import click
from pydantic import ValidationError

from llm_venice._notices import VeniceNotice, deprecation_message
from llm_venice.catalog import load_catalog
from llm_venice.client import VeniceClient
from llm_venice.errors import VeniceError
from llm_venice.models._common import normalize_model_id
from llm_venice.results import ImageEditResult
from llm_venice.cli.errors import handle_cli_error, usage_error
from llm_venice.cli.images import ImageSource, output_target, save_image
from llm_venice.cli.notices import emit_cli_notices
from llm_venice.cli.output import clean_text
from llm_venice.types import ImageOutputFormat, ImageQuality


def _object(value: Any) -> dict[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _check_edit_request(
    model: str | None, prompt: str, options: dict[str, Any], *, images: int = 1
) -> None:
    """Check an edit against the model's cached catalog entry, when there is one.

    Without ``model`` Venice picks its default, so nothing is checked. Venice lists
    edit models as type ``inpaint``; ``llm venice refresh`` updates the cache.
    """
    if model is None:
        return
    entry = next((item for item in load_catalog() or [] if item["id"] == model), None)
    if entry is None:
        return
    spec = _object(entry.get("model_spec"))
    constraints = _object(spec.get("constraints"))
    capabilities = _object(spec.get("capabilities"))
    problems: list[str] = []
    limit = constraints.get("promptCharacterLimit")
    if type(limit) is int and len(prompt) > limit:
        problems.append(f"{model} accepts prompts of at most {limit} characters")
    for name, key in (
        ("aspect_ratio", "aspectRatios"),
        ("resolution", "resolutions"),
        ("quality", "qualities"),
    ):
        value = options.get(name)
        choices = constraints.get(key)
        if value is not None and isinstance(choices, list) and choices and value not in choices:
            allowed = ", ".join(
                clean_text(str(choice), single_line=True) for choice in cast(list[Any], choices)
            )
            problems.append(f"--{name.replace('_', '-')} for {model} must be one of: {allowed}")
    if (
        options.get("transparent_background")
        and constraints
        and constraints.get("supportsTransparentBackground") is not True
    ):
        problems.append(f"{model} does not support transparent backgrounds")
    # Inpaint Model Constraints puts maxInputImages under constraints; /image/multi-edit
    # prose names capabilities. Absent maxInputImages with combineImages=False allows 1.
    maximum = constraints.get("maxInputImages", capabilities.get("maxInputImages"))
    if maximum is None and constraints.get("combineImages") is False:
        maximum = 1
    if type(maximum) is int and images > maximum:
        noun = "image" if maximum == 1 else "images"
        problems.append(f"{model} accepts at most {maximum} input {noun}")
    if problems:
        raise click.UsageError("\n".join(problems))


def _edit_notices(result: ImageEditResult, model: str | None) -> list[VeniceNotice]:
    """Warnings about a returned edit: blurring and model deprecation."""
    notices: list[VeniceNotice] = []
    if result.blurred:
        notices.append(
            VeniceNotice(
                "warning",
                "edited image was blurred because Safe Venice filtered adult material",
            )
        )
    if result.deprecation is not None:
        name = model or result.model_id or "the edit model"
        message = deprecation_message(name, result.deprecation)
        notices.append(VeniceNotice("warning", clean_text(message, single_line=True)))
    return notices


def _edit_options(function):
    """Options shared by `llm venice edit` and `llm venice multi-edit`."""
    for option in reversed(
        [
            click.option(
                "-m",
                "--model",
                help="Edit model ID; Venice's default edit model when omitted",
            ),
            click.option("--aspect-ratio", help="auto, or a ratio such as 16:9"),
            click.option("--resolution", help="Resolution tier, such as 1K, 2K or 4K"),
            click.option(
                "--format",
                "output_format",
                type=click.Choice(get_args(ImageOutputFormat)),
                help="Output format; Venice picks PNG at 1K and JPEG above when omitted",
            ),
            click.option(
                "--safe-mode/--no-safe-mode",
                default=False,
                show_default=True,
                help="Blur adult content (off by default, as for image models)",
            ),
            click.option(
                "--transparent-background",
                is_flag=True,
                default=None,
                help="Transparent background, on supporting models (PNG or WebP)",
            ),
            click.option(
                "--enhance-prompt",
                is_flag=True,
                default=None,
                help="Have Venice rewrite the prompt with more detail first (extra cost)",
            ),
            click.option(
                "--disable-prompt-optimization-thinking",
                is_flag=True,
                default=None,
                help="Skip the prompt-optimization thinking step on models that have one",
            ),
            click.option("--anon-user-id", help="ID of your end user, for attribution"),
            click.option(
                "--output-path",
                "-o",
                type=click.Path(file_okay=True, dir_okay=True, writable=True),
                help="Output path (file or directory)",
            ),
            click.option(
                "--overwrite", is_flag=True, default=False, help="Overwrite existing files"
            ),
        ]
    ):
        function = option(function)
    return function


def _save(
    client_call,
    source,
    model,
    prompt,
    options,
    output_path,
    overwrite,
    *,
    images=1,
    prompt_flag="PROMPT",
):
    model = normalize_model_id(model) if model else None
    _check_edit_request(model, prompt, options, images=images)
    flags = {
        "prompt": prompt_flag,
        "output_format": "--format",
        "transparent_background": "--transparent-background",
    }
    try:
        with VeniceClient() as client:
            result = client_call(client, model)
        emit_cli_notices(_edit_notices(result, model))
        if result.content_violation:
            raise click.ClickException(
                "Venice marked the edited image as a content violation; it was not saved"
            )
        target = output_target(source, "edited", result.image, output_path)
        saved_path = save_image(result.image, target, overwrite=overwrite)
    except ValidationError as exc:
        raise usage_error(exc, flags) from exc
    except (VeniceError, ValueError, OSError) as e:
        handle_cli_error(e)
    if result.enhanced_prompt:
        click.echo(f"Enhanced prompt: {clean_text(result.enhanced_prompt)}", err=True)
    click.echo(f"Edited image saved to {saved_path}")


def create_edit_command():
    """
    Create the edit command.

    Returns:
        Click command for editing one image with a prompt
    """

    @click.command(name="edit")
    @click.argument("image", type=ImageSource())
    @click.argument("prompt", nargs=-1, required=True)
    @_edit_options
    def edit(image, prompt, model, output_path, overwrite, **values):
        """Edit an image as the prompt directs.

        IMAGE is a local file or an http(s) URL, which Venice fetches. Multiple
        PROMPT words are joined with spaces. The result is saved as
        <name>_edited.<ext> next to a local image, or in the current directory for
        a URL. Each edit is billed.

        \b
        Example:
          llm venice edit photo.jpg "change the sky to sunrise" -m qwen-image-2-1-turbo-edit
        """
        text = " ".join(prompt)
        options = {key: value for key, value in values.items() if value is not None}
        _save(
            lambda client, model_id: client.edit_image(image, text, model=model_id, **options),
            image,
            model,
            text,
            options,
            output_path,
            overwrite,
        )

    return edit


def create_multi_edit_command():
    """
    Create the multi-edit command.

    Returns:
        Click command for editing layered images with one prompt
    """

    @click.command(name="multi-edit")
    @click.argument("images", nargs=-1, required=True, type=ImageSource())
    @click.option("-p", "--prompt", required=True, help="Directions for the edit")
    @click.option(
        "--quality",
        type=click.Choice(get_args(ImageQuality)),
        help="Output quality on models that offer it; higher can cost more",
    )
    @_edit_options
    def multi_edit(images, prompt, quality, model, output_path, overwrite, **values):
        """Edit layered images with one prompt; the first IMAGE is the base.

        Each IMAGE is a local file or an http(s) URL, which Venice fetches. The rest
        are layers or masks; how many a model takes is maxInputImages in the catalog.
        The result is saved as <name>_edited.<ext> after the first image. Each edit is
        billed.

        \b
        Example:
          llm venice multi-edit room.jpg sofa.png -p "place the sofa in the room"
        """
        options = {
            key: value for key, value in {**values, "quality": quality}.items() if value is not None
        }
        _save(
            lambda client, model_id: client.multi_edit_image(
                images, prompt, model=model_id, **options
            ),
            images[0],
            model,
            prompt,
            options,
            output_path,
            overwrite,
            images=len(images),
            prompt_flag="--prompt",
        )

    return multi_edit

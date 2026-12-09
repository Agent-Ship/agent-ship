"""Image generation: the model port, its value helpers, the registry, and the fake model."""

from __future__ import annotations

import pytest
from agentship.errors import SpecError
from agentship.media import IMAGE_MODELS, FakeImageModel, resolve_image_model
from agentship.media.image import parse_size, sniff_image, solid_png

# --- value helpers -----------------------------------------------------------------------------


def test_solid_png_round_trips_through_sniff() -> None:
    assert sniff_image(solid_png(7, 3, (0, 0, 0))) == ("image/png", 7, 3)


def test_sniff_reads_jpeg_dimensions() -> None:
    sof = (
        b"\xff\xc0\x00\x11\x08"
        + (48).to_bytes(2, "big")
        + (32).to_bytes(2, "big")
        + b"\x03"
        + b"\x00" * 9
    )
    assert sniff_image(b"\xff\xd8" + sof) == ("image/jpeg", 32, 48)


def test_sniff_unknown_bytes() -> None:
    assert sniff_image(b"not an image") == (None, None, None)


def test_parse_size() -> None:
    assert parse_size("1536x1024") == (1536, 1024)
    assert parse_size("auto") == (None, None)
    assert parse_size(None) == (None, None)


# --- registry ----------------------------------------------------------------------------------


def test_fake_provider_is_registered_and_resolves() -> None:
    assert "fake" in IMAGE_MODELS
    model = resolve_image_model("fake/anything")
    assert isinstance(model, FakeImageModel) and model.model_id == "fake/anything"
    assert model.provider == "fake"


def test_unregistered_provider_is_a_spec_error() -> None:
    with pytest.raises(SpecError, match="no image model provider registered for 'acme'"):
        resolve_image_model("acme/v1")


def test_instance_passes_through_and_bare_name_is_rejected() -> None:
    model = FakeImageModel()
    assert resolve_image_model(model) is model
    with pytest.raises(SpecError, match="provider prefix"):
        resolve_image_model("gpt-image-1")


def test_registering_a_provider_wins_over_litellm() -> None:
    IMAGE_MODELS.register("acme", lambda ref: FakeImageModel(ref))
    try:
        assert isinstance(resolve_image_model("acme/v1"), FakeImageModel)
    finally:
        IMAGE_MODELS._providers.pop("acme", None)


# --- fake model --------------------------------------------------------------------------------


async def test_fake_model_is_deterministic_and_sized() -> None:
    model = FakeImageModel()
    first = await model.generate("squat", size="32x16", n=2, seed=1)
    again = await model.generate("squat", size="32x16", n=2, seed=1)
    assert [i.data for i in first] == [i.data for i in again]
    assert first[0].data != first[1].data
    assert (first[0].width, first[0].height) == (32, 16)
    assert sniff_image(first[0].data) == ("image/png", 32, 16)

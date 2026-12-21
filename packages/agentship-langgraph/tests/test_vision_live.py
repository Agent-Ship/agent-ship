"""Opt-in real-provider vision proof: a real VLM describes a real uploaded image.

Skipped unless ``OPENAI_API_KEY`` is set — this is the live counterpart of the offline
vision tests, proving the data-URL materialization is a shape a real provider accepts and
answers, not merely one a recording stub round-trips.
"""

from __future__ import annotations

import os
import struct
import zlib

import pytest
from agentship.media.assets import MemoryAssetSink, configure_asset_sink
from agentship.parts import ImagePart
from agentship.runtime import build_agent
from agentship.spec import AgentSpec

pytestmark = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"), reason="opt-in live test — OPENAI_API_KEY not set"
)


def _png_blocks() -> bytes:
    """A small PNG with three distinct color bands — something a VLM can describe verifiably.

    Top half solid red, bottom half solid blue: the correct answer mentions red and blue,
    so a hallucinating or image-less model fails the assertion for the right reason.
    """
    width, height = 8, 8

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = []
    for y in range(height):
        color = b"\xff\x00\x00" if y < height // 2 else b"\x00\x00\xff"
        rows.append(b"\x00" + color * width)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )


@pytest.mark.asyncio
async def test_gpt4o_mini_describes_a_real_image() -> None:
    """End to end against the real provider: upload, reference, answer names the colors."""
    sink = MemoryAssetSink()
    configure_asset_sink(sink)
    ref = await sink.put(_png_blocks(), "image/png", tenant="default")
    agent = build_agent(
        AgentSpec(
            name="viewer",
            engine="langgraph",
            model="openai/gpt-4o-mini",
            prompt="You describe images concisely and factually.",
        )
    )
    result = await agent.run(
        "What colors do you see in this image, and how are they arranged?",
        parts=[ImagePart(asset=ref)],
    )
    answer = str(result.output).lower()
    assert "red" in answer, f"no red in answer: {answer}"
    assert "blue" in answer, f"no blue in answer: {answer}"

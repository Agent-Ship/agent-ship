"""The asset sink port: round-trips, content addressing, tenant namespacing, and the parts gate."""

from __future__ import annotations

import struct
import zlib

import pytest
from agentship.engines.base import EngineCapabilities, Modality, assert_parts_supported
from agentship.errors import CapabilityError
from agentship.media.assets import (
    ASSET_SCHEME,
    LocalAssetSink,
    MemoryAssetSink,
    image_size,
)
from agentship.parts import ImagePart, TextPart


def _png(width: int = 2, height: int = 3) -> bytes:
    """A minimal valid PNG of known dimensions (no Pillow needed)."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def test_ref_is_content_addressed_and_tenant_namespaced() -> None:
    """Same bytes → same id; the tenant prefix is the access-control namespace."""
    data = _png()
    ref1 = MemoryAssetSink.ref_for(data, "image/png", tenant="acme")
    ref2 = MemoryAssetSink.ref_for(data, "image/png", tenant="acme")
    assert ref1.asset_id == ref2.asset_id
    assert ref1.tenant == "acme"
    assert ref1.uri == f"{ASSET_SCHEME}{ref1.asset_id}"
    other = MemoryAssetSink.ref_for(data, "image/png", tenant="beta")
    assert other.asset_id != ref1.asset_id


def test_image_size_reads_png_dimensions() -> None:
    """The width/height metadata comes out of the bytes, dependency-free."""
    assert image_size(_png(7, 4), "image/png") == (7, 4)


@pytest.mark.asyncio
async def test_memory_sink_roundtrip() -> None:
    """put → stat → fetch returns the same bytes and dimensions."""
    sink = MemoryAssetSink()
    data = _png(5, 6)
    ref = await sink.put(data, "image/png", tenant="acme")
    assert (ref.width, ref.height) == (5, 6)
    assert await sink.stat(ref.asset_id) is not None
    assert await sink.fetch(ref) == data
    assert sink.stat_sync(ref.asset_id) is not None
    assert sink.fetch_sync(ref) == data
    assert await sink.stat("acme/" + "0" * 64) is None


@pytest.mark.asyncio
async def test_local_sink_roundtrip(tmp_path) -> None:
    """The directory sink persists bytes and metadata side by side."""
    sink = LocalAssetSink(tmp_path)
    data = _png()
    ref = await sink.put(data, "image/png", tenant="acme")
    assert await sink.fetch(ref) == data
    # A fresh sink over the same directory still resolves — that is the point of local.
    again = LocalAssetSink(tmp_path)
    assert await again.stat(ref.asset_id) is not None
    assert await again.fetch(ref) == data


def test_parts_gate_rejects_image_for_text_only_engine() -> None:
    """A text-only engine must refuse an image part, naming the modality."""
    caps = EngineCapabilities()
    ref = MemoryAssetSink.ref_for(b"x", "image/png", tenant="acme")
    with pytest.raises(CapabilityError, match="image"):
        assert_parts_supported(caps, [ImagePart(asset=ref)])


def test_parts_gate_allows_image_when_declared() -> None:
    """An engine declaring Modality.IMAGE passes the gate."""
    caps = EngineCapabilities(multimodal_in={Modality.IMAGE})
    ref = MemoryAssetSink.ref_for(b"x", "image/png", tenant="acme")
    assert_parts_supported(caps, [ImagePart(asset=ref)])


def test_parts_gate_ignores_text_and_empty() -> None:
    """Text parts and no parts never trip the gate, even on a text-only engine."""
    caps = EngineCapabilities()
    assert_parts_supported(caps, None)
    assert_parts_supported(caps, [])
    assert_parts_supported(caps, [TextPart(text="hi")])

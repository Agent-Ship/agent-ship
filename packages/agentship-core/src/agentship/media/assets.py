"""Input assets: the vendor-free ``AssetSink`` port, its value types, and the configured instance.

An upload (a photo, a scan) is bytes a user hands the agent. Those bytes never belong in a
prompt, a checkpoint, or a trace: an :class:`AssetSink` stores them once and hands back a small
:class:`AssetRef` — content-addressed, tenant-namespaced — and the ref is all a conversation
ever carries. The bytes are materialized only at the one boundary that needs them: the model
call itself, re-fetched fresh each time so a signed-URL expiry or a resumed run never reads a
stale copy.

Sinks are deployment configuration, not agent configuration — one store per deployment, set
with :func:`configure_asset_sink` at startup. ``memory`` (in-process) is the dev/test default;
``local`` (a directory) is single-node dev; production sinks (Azure Blob, S3) implement the same
port in their own modules without core changing.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel

#: The URI scheme a message uses to reference an asset in history. Bytes live in the sink;
#: this scheme is what a content block carries so history stays small and stable.
ASSET_SCHEME = "asset://"

#: The image mime types the service accepts for upload in v1.
ALLOWED_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})


class AssetRef(BaseModel):
    """Where a sink put an asset: the reference a turn carries instead of the bytes.

    ``asset_id`` is tenant-namespaced (``{tenant}/{sha256}``) so one tenant's assets are
    unreachable by another and duplicate uploads dedupe for free.
    """

    asset_id: str
    mime: str
    size_bytes: int
    width: int | None = None
    height: int | None = None

    @property
    def tenant(self) -> str:
        """The tenant namespace prefix of this ref (the part before the first ``/``)."""
        return self.asset_id.split("/", 1)[0]

    @property
    def uri(self) -> str:
        """The stable in-history reference form (``asset://…``) — never bytes, never a URL."""
        return f"{ASSET_SCHEME}{self.asset_id}"


class AssetSink(ABC):
    """The asset-storage port. A deployment implements it once; everything else uses refs."""

    @abstractmethod
    async def put(self, data: bytes, mime: str, *, tenant: str) -> AssetRef:
        """Store ``data`` for ``tenant`` and return its content-addressed ref."""

    @abstractmethod
    async def fetch(self, ref: AssetRef) -> bytes:
        """Read back the bytes for ``ref`` — called at the model-call boundary, never before."""

    @abstractmethod
    async def stat(self, asset_id: str) -> AssetRef | None:
        """The ref metadata for ``asset_id``, or ``None`` when unknown or wrong tenant."""

    def fetch_sync(self, ref: AssetRef) -> bytes:
        """Sync form of :meth:`fetch` — needed where a sync graph node calls the model.

        The default has no answer: a sink whose only API is async cannot serve a sync call
        inside a running event loop, and guessing wrong there deadlocks a turn. Sinks that
        can (memory, local, and every real object-store SDK) override it trivially.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no sync fetch — use an async invocation path"
        )

    def stat_sync(self, asset_id: str) -> AssetRef | None:
        """Sync form of :meth:`stat`; see :meth:`fetch_sync` for why it exists."""
        raise NotImplementedError(
            f"{type(self).__name__} has no sync stat — use an async invocation path"
        )

    @staticmethod
    def ref_for(data: bytes, mime: str, *, tenant: str) -> AssetRef:
        """Compute the content-addressed ref for bytes not yet stored."""
        digest = hashlib.sha256(data).hexdigest()
        return AssetRef(asset_id=f"{tenant}/{digest}", mime=mime, size_bytes=len(data))


def image_size(data: bytes, mime: str) -> tuple[int | None, int | None]:
    """Best-effort ``(width, height)`` for PNG/JPEG/GIF/WEBP bytes without a dependency.

    ``None`` pair when the header does not parse — dimensions are metadata, never worth
    rejecting an upload over.
    """
    try:
        if mime == "image/png" and data[:8] == b"\x89PNG\r\n\x1a\n":
            return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
        if mime == "image/gif" and data[:6] in (b"GIF87a", b"GIF89a"):
            return int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
        if mime == "image/jpeg":
            return _jpeg_size(data)
    except (IndexError, ValueError):
        return None, None
    return None, None


def _jpeg_size(data: bytes) -> tuple[int | None, int | None]:
    """Walk JPEG segments to the first start-of-frame, which carries the dimensions."""
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            return int.from_bytes(data[i + 7 : i + 9], "big"), int.from_bytes(
                data[i + 5 : i + 7], "big"
            )
        length = int.from_bytes(data[i + 2 : i + 4], "big")
        i += 2 + max(length, 2)
    return None, None


class MemoryAssetSink(AssetSink):
    """In-process sink for dev/tests. Lost on restart — not a production store."""

    def __init__(self) -> None:
        self._store: dict[str, tuple[AssetRef, bytes]] = {}

    async def put(self, data: bytes, mime: str, *, tenant: str) -> AssetRef:
        ref = self.ref_for(data, mime, tenant=tenant)
        width, height = image_size(data, mime)
        ref = ref.model_copy(update={"width": width, "height": height})
        self._store[ref.asset_id] = (ref, data)
        return ref

    async def fetch(self, ref: AssetRef) -> bytes:
        if ref.asset_id not in self._store:
            raise KeyError(f"unknown asset {ref.asset_id!r}")
        return self._store[ref.asset_id][1]

    async def stat(self, asset_id: str) -> AssetRef | None:
        entry = self._store.get(asset_id)
        return entry[0] if entry else None

    def fetch_sync(self, ref: AssetRef) -> bytes:
        if ref.asset_id not in self._store:
            raise KeyError(f"unknown asset {ref.asset_id!r}")
        return self._store[ref.asset_id][1]

    def stat_sync(self, asset_id: str) -> AssetRef | None:
        entry = self._store.get(asset_id)
        return entry[0] if entry else None


class LocalAssetSink(AssetSink):
    """Directory-backed sink for single-node dev. NOT a production store: no sharing across
    replicas, no expiry, no access control beyond the tenant namespace in the id."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

    def _path(self, asset_id: str) -> Path:
        return self._root / f"{asset_id.replace('/', '_')}"

    @staticmethod
    def _meta_path(path: Path) -> Path:
        # Appended, not with_suffix: a tenant containing a dot would otherwise lose its tail.
        return path.parent / (path.name + ".meta")

    async def put(self, data: bytes, mime: str, *, tenant: str) -> AssetRef:
        ref = self.ref_for(data, mime, tenant=tenant)
        width, height = image_size(data, mime)
        ref = ref.model_copy(update={"width": width, "height": height})
        path = self._path(ref.asset_id)
        if not path.exists():
            path.write_bytes(data)
            self._meta_path(path).write_text(ref.model_dump_json())
        return ref

    async def fetch(self, ref: AssetRef) -> bytes:
        path = self._path(ref.asset_id)
        if not path.exists():
            raise KeyError(f"unknown asset {ref.asset_id!r}")
        return path.read_bytes()

    async def stat(self, asset_id: str) -> AssetRef | None:
        return self.stat_sync(asset_id)

    def fetch_sync(self, ref: AssetRef) -> bytes:
        path = self._path(ref.asset_id)
        if not path.exists():
            raise KeyError(f"unknown asset {ref.asset_id!r}")
        return path.read_bytes()

    def stat_sync(self, asset_id: str) -> AssetRef | None:
        meta = self._meta_path(self._path(asset_id))
        if not meta.exists():
            return None
        return AssetRef.model_validate_json(meta.read_text())


#: The configured deployment sink. ``memory`` is the implicit default so a dev service works
#: with zero configuration; a production deployment calls configure_asset_sink at startup.
_sink: AssetSink | None = None


def configure_asset_sink(sink: AssetSink) -> None:
    """Set the deployment's asset sink. Called once at service startup, never per-turn."""
    global _sink
    _sink = sink


def get_asset_sink() -> AssetSink:
    """The configured sink, defaulting to an in-process one for dev/tests."""
    global _sink
    if _sink is None:
        _sink = MemoryAssetSink()
    return _sink


def configure_asset_sink_from_env() -> AssetSink:
    """Build the sink from ``AGENTSHIP_ASSETS_SINK`` (``memory`` default, ``local`` with
    ``AGENTSHIP_ASSETS_DIR``) — the service startup path."""
    import os

    kind = os.environ.get("AGENTSHIP_ASSETS_SINK", "memory").strip().lower()
    if kind == "local":
        sink: AssetSink = LocalAssetSink(
            os.environ.get("AGENTSHIP_ASSETS_DIR", ".agentship-assets")
        )
    elif kind == "memory":
        sink = MemoryAssetSink()
    else:
        raise ValueError(f"unknown AGENTSHIP_ASSETS_SINK {kind!r} — supported: 'memory', 'local'")
    configure_asset_sink(sink)
    return sink

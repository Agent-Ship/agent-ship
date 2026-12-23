"""Media references for traces — where the bytes are, never the bytes themselves (§4.13).

A turn of audio, an uploaded PDF or a generated image is far too large (and far too sensitive)
to ride a span attribute, so a trace carries a :class:`MediaRef`: the blob's location, type,
size and hash. An eval or a human reviewer fetches the bytes from the store the URI names;
the trace stays small and, at the default capture level, carries nothing but non-PHI sizing.

Storage is a deployment decision, not a kernel one: an application installs a
:class:`MediaSink` (Azure Blob, S3, a local directory — anything) once at startup via
:func:`set_media_sink`, and every capture point stores through it. The kernel defines only
the contract; no vendor client is imported here.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger("agentship.media")

#: Where media goes when captured: nowhere, a store reference only, or the store plus a copy
#: attached to the trace backend itself. Ordered by sensitivity — each level includes the last.
CAPTURE_MEDIA_MODES = ("none", "reference", "attachment")


@dataclass(frozen=True)
class MediaRef:
    """A pointer to media bytes held outside the trace, with enough to verify and size them.

    ``uri`` is store-native (``container/blob`` for Azure, ``s3://`` for S3, a path for a local
    sink) — never a signed URL, because a signed URL is a credential and expires. ``storage``
    names the sink kind so a reader knows how to resolve the URI. ``bytes``/``duration_ms``/
    ``sha256`` are non-PHI sizing and integrity, safe at any capture level.
    """

    kind: str  # "audio" | "image" | "video" | "file"
    uri: str
    mime_type: str
    storage: str
    bytes: int
    duration_ms: float | None = None
    sha256: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class MediaSink(Protocol):
    """Where captured media bytes are put. One method, because one thing happens: a store."""

    async def put(self, data: bytes, mime_type: str, *, name: str) -> str:
        """Store ``data`` and return the store-native URI it landed at. Fail-open at callers."""
        ...


#: Uploads in flight. Awaiting a blob store inside a voice pipeline stalls the frames behind
#: it — a caller un-mutes late, an interruption plays out — so a sink that can name its URI
#: before the bytes land (``uri_for``) lets the upload finish in the background. Tracked here
#: because asyncio only weakly references tasks; dropped tasks would silently lose media.
_PENDING_UPLOADS: set[asyncio.Task] = set()


#: The installed sink, or ``None`` when no application wired one — in which case media capture
#: degrades to nothing rather than dropping bytes on the floor of a store nobody chose.
_sink: MediaSink | None = None
_sink_name: str = "none"


def set_media_sink(sink: MediaSink, *, storage: str) -> None:
    """Install the deployment's media sink. Called once at application startup."""
    global _sink, _sink_name
    _sink = sink
    _sink_name = storage


def media_sink() -> tuple[MediaSink | None, str]:
    """Return the installed ``(sink, storage_name)``, or ``(None, "none")`` when unwired."""
    return _sink, _sink_name


async def store_media(
    data: bytes, mime_type: str, *, kind: str, name: str, duration_ms: float | None = None
) -> MediaRef | None:
    """Store ``data`` through the installed sink and return its :class:`MediaRef`.

    Returns ``None`` when no sink is installed or the store fails — media capture is
    observability, and observability never breaks the run (§4.7). The digest is computed here
    rather than by each sink so integrity is uniform whichever store answers.
    """
    sink, storage = media_sink()
    if sink is None or not data:
        return None
    uri_for = getattr(sink, "uri_for", None)
    if uri_for is not None:
        uri = uri_for(name)
        _upload_in_background(sink, data, mime_type, name)
    else:
        try:
            uri = await sink.put(data, mime_type, name=name)
        except Exception:  # noqa: BLE001 - a media-store fault must never surface in the call
            return None
    return MediaRef(
        kind=kind,
        uri=uri,
        mime_type=mime_type,
        storage=storage,
        bytes=len(data),
        duration_ms=duration_ms,
        sha256=hashlib.sha256(data).hexdigest(),
    )


def _upload_in_background(sink: MediaSink, data: bytes, mime_type: str, name: str) -> None:
    """Schedule ``sink.put`` and keep the task referenced until it finishes."""

    async def _put() -> None:
        try:
            await sink.put(data, mime_type, name=name)
        except Exception:  # noqa: BLE001 - losing media must never surface in the call
            logger.warning("background media upload failed for %s", name, exc_info=True)

    try:
        task = asyncio.create_task(_put())
    except RuntimeError:  # no running loop — capture points are async, so this is defensive
        return
    _PENDING_UPLOADS.add(task)
    task.add_done_callback(_PENDING_UPLOADS.discard)


#: Attachment uploader: ``async (data, mime_type, name, entity) -> bool``. Installed by the
#: observability adapter when the backend supports native attachments (Opik does); ``entity``
#: is the backend-assigned trace/span id the attachment belongs to. Kept as a plain callable
#: slot rather than a method on Observer so the kernel never learns what an "attachment" is —
#: the backend-specific half lives entirely in the adapter.

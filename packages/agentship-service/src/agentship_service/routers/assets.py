"""Asset upload and retrieval: ``POST /v1/assets`` and ``GET /v1/assets/{asset_id}``.

An upload is bytes a user hands the agent (a photo, a scan). The bytes are stored in the
deployment's :class:`~agentship.media.assets.AssetSink` under a content-addressed,
tenant-namespaced id; the small :class:`AssetRef` is what a turn then carries. Bytes are
never inlined into a turn payload, a checkpoint, or a trace.

The GET endpoint exists because the dev sinks (memory/local) cannot mint signed URLs — it
is the universal rendering path, authenticated and tenant-checked exactly like every other
data route. A production sink with signed URLs can bypass it entirely.
"""

from __future__ import annotations

import logging

from agentship.context import Caller
from agentship.media.assets import ALLOWED_IMAGE_MIMES, AssetRef, get_asset_sink
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from ..middleware import get_caller

router = APIRouter(prefix="/v1/assets", tags=["assets"])

logger = logging.getLogger("agentship.service")

#: Largest upload accepted: 10 MiB. Photos from a phone camera fit comfortably; larger
#: belongs in a direct-to-blob upload flow, not through the service's memory.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@router.post("", response_model=AssetRef, status_code=201)
async def upload_asset(
    request: Request,
    caller: Caller = Depends(get_caller),
) -> AssetRef:
    """Store one image upload for the caller's tenant and return its reference.

    The body is the raw image bytes with the image's own ``Content-Type`` — no multipart
    ceremony for a single file. The mime is validated against an allowlist and the size
    capped before anything is stored; both failures are client errors, not server ones.
    """
    mime = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if mime not in ALLOWED_IMAGE_MIMES:
        raise HTTPException(
            status_code=415,
            detail=(
                f"unsupported media type {mime or '(none)'} — upload one of: "
                f"{', '.join(sorted(ALLOWED_IMAGE_MIMES))}"
            ),
        )
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"upload exceeds {MAX_UPLOAD_BYTES} bytes")
    data = await request.body()
    if not data:
        raise HTTPException(status_code=400, detail="empty upload body")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"upload exceeds {MAX_UPLOAD_BYTES} bytes")
    ref = await get_asset_sink().put(data, mime, tenant=caller.tenant_id)
    logger.info(
        "asset upload tenant=%s asset=%s mime=%s bytes=%d",
        caller.tenant_id,
        ref.asset_id,
        mime,
        len(data),
    )
    return ref


@router.get("/{asset_id:path}", include_in_schema=False)
async def get_asset(
    asset_id: str,
    caller: Caller = Depends(get_caller),
) -> Response:
    """Serve an asset's bytes for rendering — tenant-checked, never cross-tenant.

    ``asset_id`` is a path parameter because the id is namespaced (``tenant/sha256``).
    A caller may only read assets inside its own tenant namespace, so an id guessed or
    leaked across tenants is useless.
    """
    if not asset_id.startswith(f"{caller.tenant_id}/"):
        raise HTTPException(status_code=404, detail="no such asset")
    sink = get_asset_sink()
    ref = await sink.stat(asset_id)
    if ref is None:
        raise HTTPException(status_code=404, detail="no such asset")
    try:
        data = await sink.fetch(ref)
    except KeyError:
        raise HTTPException(status_code=404, detail="no such asset") from None
    return Response(
        content=data,
        media_type=ref.mime,
        # Content-addressed ids are immutable, so the bytes may be cached hard.
        headers={"Cache-Control": "private, max-age=31536000, immutable"},
    )


async def resolve_asset_refs(asset_ids: list[str], caller: Caller) -> list[AssetRef]:
    """Resolve turn asset ids to refs, enforcing the caller's tenant namespace.

    Every id must exist in the sink AND belong to the caller's tenant — a missing or
    cross-tenant id is a 404 either way, so a caller cannot probe which ids exist in
    other tenants by watching for different errors.
    """
    sink = get_asset_sink()
    refs: list[AssetRef] = []
    for asset_id in asset_ids:
        if not asset_id.startswith(f"{caller.tenant_id}/"):
            raise HTTPException(status_code=404, detail=f"no such asset {asset_id!r}")
        ref = await sink.stat(asset_id)
        if ref is None:
            raise HTTPException(status_code=404, detail=f"no such asset {asset_id!r}")
        refs.append(ref)
    return refs

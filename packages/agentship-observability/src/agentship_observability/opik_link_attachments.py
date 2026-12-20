"""Post-hoc attachment linker — put captured media onto Opik spans after they land.

Why post-hoc: Opik's OTLP ingest mints its own server-side span ids (UUIDv7), so at the moment
audio is captured nobody in-process knows the id of the span it belongs to — the runtime can
only stamp the *reference* (``agentship.media.*.uri``). The linker is the second half of
``capture_media: attachment``: it scans a project's recent spans for media references, fetches
the bytes from the media sink, and uploads them through Opik's attachment API keyed to the
server-side ids only Opik knows. Run it after sessions complete — from eval tooling, a cron,
or the end of a test harness.
"""

from __future__ import annotations

import logging
import os

import httpx

_log = logging.getLogger("agentship.observability")


def _base_url() -> str:
    """The Opik REST base, derived from the OTLP endpoint."""
    endpoint = os.getenv(
        "OPIK_OTEL_ENDPOINT", "http://localhost:5173/api/v1/private/otel/v1/traces"
    )
    for suffix in ("/api/v1/private/otel/v1/traces", "/v1/traces"):
        if endpoint.endswith(suffix):
            return endpoint[: -len(suffix)]
    return endpoint.rsplit("/api/", 1)[0] if "/api/" in endpoint else endpoint


def _headers(project: str) -> dict[str, str]:
    """Auth/workspace/project headers matching the exporter's env configuration."""
    headers: dict[str, str] = {}
    if api_key := os.getenv("OPIK_API_KEY"):
        headers["Authorization"] = api_key
    if workspace := os.getenv("OPIK_WORKSPACE"):
        headers["Comet-Workspace"] = workspace
    if project:
        headers["projectName"] = project
    return headers


async def _fetch_blob(uri: str) -> bytes | None:
    """Fetch media bytes for a reference URI through the installed sink's store.

    Currently resolves Azure-style ``container/blob`` URIs with the deployment's Azure env;
    other sinks are added as their schemes appear. ``None`` means the reference could not be
    resolved here — the linker skips it rather than failing the batch.
    """
    try:
        from azure.storage.blob import BlobServiceClient

        conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "").strip()
        if not conn:
            name = os.environ.get("AZURE_STORAGE_ACCOUNT_NAME", "").strip()
            key = os.environ.get("AZURE_STORAGE_ACCOUNT_KEY", "").strip()
            if name and key:
                conn = (
                    f"DefaultEndpointsProtocol=https;AccountName={name};AccountKey={key};"
                    "EndpointSuffix=core.windows.net"
                )
        if not conn or "/" not in uri:
            return None
        container, blob = uri.split("/", 1)
        import asyncio

        def _download() -> bytes:
            client = BlobServiceClient.from_connection_string(conn)
            return client.get_container_client(container).download_blob(blob).readall()

        return await asyncio.to_thread(_download)
    except Exception:  # noqa: BLE001 - one bad reference must not stop the batch
        _log.debug("blob fetch failed for %s", uri, exc_info=True)
        return None


async def upload_one(
    client: httpx.AsyncClient,
    base: str,
    headers: dict,
    *,
    span_id: str,
    data: bytes,
    mime_type: str,
    file_name: str,
    path: str,
    project: str = "",
) -> bool:
    """Run Opik's three-step attachment flow for one file onto one span. Best-effort."""
    import base64

    # Opik expects `path` base64-url-encoded (it decodes server-side); "." is the root folder.
    encoded_path = base64.urlsafe_b64encode((path or ".").encode()).decode().rstrip("=")
    payload = {
        "file_name": file_name,
        "entity_type": "span",
        "entity_id": span_id,
        "path": encoded_path,
        "mime_type": mime_type,
        "num_of_file_parts": 1,
        # Without the project in the body Opik files the bytes under Default Project, and the
        # attachment is invisible to every project-scoped read — download included.
        "project_name": project,
    }
    try:
        start = await client.post(
            f"{base}/api/v1/private/attachment/upload-start",
            json=payload,
            headers={**headers, "Content-Type": "application/json"},
        )
        if start.status_code >= 400:
            return False
        body = start.json()
        presign = (body.get("pre_sign_urls") or [None])[0]
        if not presign or "/v1/private/attachment/upload" not in presign:
            return False
        # The presigned URL's host is deployment-internal (MinIO/S3); the same path on the
        # Opik backend itself accepts the PUT, which is what makes self-hosted work.
        path_part = presign[presign.index("/v1/private/attachment/upload") :]
        put = await client.put(
            f"{base}/api{path_part}", content=data, headers={"Content-Type": mime_type, **headers}
        )
        if put.status_code >= 400:
            return False
        complete_payload = {
            **payload,
            "upload_id": body["upload_id"],
            "file_size": len(data),
            "uploaded_file_parts": [
                {"part_number": 1, "e_tag": "agentship", "part_size": len(data)}
            ],
        }
        complete = await client.post(
            f"{base}/api/v1/private/attachment/upload-complete",
            json=complete_payload,
            headers={**headers, "Content-Type": "application/json"},
        )
        return complete.status_code < 400
    except Exception:  # noqa: BLE001
        _log.debug("attachment upload failed", exc_info=True)
        return False


async def link_attachments(project: str, *, since_minutes: int = 60, limit: int = 100) -> dict:
    """Scan recent spans for ``agentship.media.*`` references and attach the media in Opik.

    Returns a small report: how many spans carried references, how many uploads completed.
    Idempotent per file name — re-running re-uploads, which Opik stores as the same path.
    """
    base = _base_url()
    headers = _headers(project)
    report = {"spans_with_media": 0, "uploaded": 0, "failed": 0}
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.get(
            f"{base}/api/v1/private/spans?project_name={project}&size={limit}",
            headers=headers,
        )
        if resp.status_code >= 400:
            return {**report, "error": f"span query failed: {resp.status_code}"}
        for span in resp.json().get("content", []):
            attrs = {
                **(span.get("input") or {}),
                **(span.get("output") or {}),
                **(span.get("metadata") or {}),
            }
            for role in ("in", "out"):
                uri = attrs.get(f"agentship.media.{role}.uri")
                if not uri:
                    continue
                report["spans_with_media"] += 1
                mime = attrs.get(f"agentship.media.{role}.mime_type", "application/octet-stream")
                data = await _fetch_blob(str(uri))
                if data is None:
                    report["failed"] += 1
                    continue
                file_name = f"{role}-{span['id']}.wav"
                ok = await upload_one(
                    client,
                    base,
                    headers,
                    span_id=span["id"],
                    data=data,
                    mime_type=str(mime),
                    file_name=file_name,
                    path=str(uri).rsplit("/", 1)[0],
                    project=project,
                )
                report["uploaded" if ok else "failed"] += 1
    return report

"""Reusable conformance suite every :class:`LongTermMemory` store must pass."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from .contracts import LongTermMemory, MemoryRecord, MemoryScope


async def assert_round_trip(store: LongTermMemory, *, prefix: str = "conf") -> None:
    """Verify add, get, list, search, update, and delete on a single scope."""
    scope = MemoryScope(tenant_id=f"{prefix}-t1", user_id=f"{prefix}-u1")
    await store.delete(scope)
    try:
        saved = await store.add(scope, MemoryRecord(content="Allergic to penicillin"))
        assert saved.id
        assert saved.tenant_id == scope.tenant_id
        assert saved.user_id == scope.user_id

        fetched = await store.get(scope, saved.id)
        assert fetched is not None and fetched.content == "Allergic to penicillin"

        listed = await store.list(scope)
        assert any(r.id == saved.id for r in listed)

        found = await store.search(scope, "penicillin", limit=5)
        assert any("penicillin" in r.content.lower() for r in found)

        updated = await store.update(scope, saved.id, "Allergic to amoxicillin")
        assert updated is not None and updated.content == "Allergic to amoxicillin"
        fetched2 = await store.get(scope, saved.id)
        assert fetched2 is not None and fetched2.content == "Allergic to amoxicillin"
    finally:
        await store.delete(scope)


async def assert_tenant_and_user_isolation(store: LongTermMemory, *, prefix: str = "iso") -> None:
    """Verify no cross-user or cross-tenant reads, updates, deletes, or identity spoofing."""
    alice_a = MemoryScope(tenant_id=f"{prefix}-ta", user_id="alice")
    bob_a = MemoryScope(tenant_id=f"{prefix}-ta", user_id="bob")
    alice_b = MemoryScope(tenant_id=f"{prefix}-tb", user_id="alice")
    for s in (alice_a, bob_a, alice_b):
        await store.delete(s)
    try:
        spoofed = MemoryRecord(
            tenant_id=alice_b.tenant_id, user_id=bob_a.user_id, content="Takes metformin 500mg"
        )
        saved = await store.add(alice_a, spoofed)
        assert saved.tenant_id == alice_a.tenant_id
        assert saved.user_id == alice_a.user_id

        for other in (bob_a, alice_b):
            assert await store.get(other, saved.id) is None
            assert await store.list(other) == []
            assert await store.search(other, "metformin") == []
            assert await store.update(other, saved.id, "tampered") is None
            assert await store.delete(other, record_id=saved.id) == 0

        still_there = await store.get(alice_a, saved.id)
        assert still_there is not None and still_there.content == "Takes metformin 500mg"
    finally:
        for s in (alice_a, bob_a, alice_b):
            await store.delete(s)


async def assert_delete_removes_data(store: LongTermMemory, *, prefix: str = "del") -> None:
    """Verify single-record and full-scope delete genuinely remove data without touching peers."""
    scope_a = MemoryScope(tenant_id=f"{prefix}-t1", user_id="u1")
    scope_b = MemoryScope(tenant_id=f"{prefix}-t1", user_id="u2")
    await store.delete(scope_a)
    await store.delete(scope_b)
    try:
        r1 = await store.add(scope_a, "Prefers morning appointments")
        r2 = await store.add(scope_a, "Runs 5k on Sundays")
        rb = await store.add(scope_b, "Prefers evening appointments")

        assert await store.delete(scope_a, record_id=r1.id) == 1
        assert await store.get(scope_a, r1.id) is None
        assert await store.get(scope_a, r2.id) is not None

        assert await store.delete(scope_a) == 1
        assert await store.list(scope_a) == []
        assert await store.search(scope_a, "Sundays") == []
        assert await store.get(scope_b, rb.id) is not None
    finally:
        await store.delete(scope_a)
        await store.delete(scope_b)


async def assert_capabilities_honest(store: LongTermMemory, *, prefix: str = "cap") -> None:
    """Verify every capability declared ``True`` on ``store.capabilities`` works as promised."""
    assert isinstance(store, LongTermMemory)
    caps = store.capabilities
    scope = MemoryScope(tenant_id=f"{prefix}-t1", user_id="u1")
    await store.delete(scope)
    try:
        if caps.bitemporal:
            now = datetime.now(UTC)
            old = MemoryRecord(
                content="Lives in Austin",
                valid_from=now - timedelta(days=30),
                valid_to=now - timedelta(days=1),
                status="superseded",
            )
            cur = MemoryRecord(
                content="Lives in Seattle",
                valid_from=now - timedelta(days=1),
                supersedes=old.id,
                status="active",
            )
            await store.add(scope, old)
            await store.add(scope, cur)
            active = await store.search(scope, "Lives", limit=5)
            assert [r.content for r in active] == ["Lives in Seattle"]
            past = await store.search(
                scope, "Lives", as_of=now - timedelta(days=10), include_superseded=True
            )
            assert [r.content for r in past] == ["Lives in Austin"]

        if caps.history:
            rec = await store.add(scope, MemoryRecord(content="Dose 10mg"))
            await store.update(scope, rec.id, "Dose 20mg")
            hist = await store.history(scope, rec.id)
            assert len(hist) >= 1
    finally:
        await store.delete(scope)


async def run_long_term_conformance(store: LongTermMemory, *, prefix: str = "conf") -> None:
    """Run the full long-term memory conformance suite against ``store``."""
    await assert_round_trip(store, prefix=f"{prefix}-rt")
    await assert_tenant_and_user_isolation(store, prefix=f"{prefix}-iso")
    await assert_delete_removes_data(store, prefix=f"{prefix}-del")
    await assert_capabilities_honest(store, prefix=f"{prefix}-cap")

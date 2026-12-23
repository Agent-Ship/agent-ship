"""Sessions: persistence, isolation between sessions, file transfer, TTL reaping."""

import asyncio

import pytest
from agentship.errors import CapabilityError
from agentship.spec import SandboxSpec
from agentship_sandbox import bind_tools, build_runner
from agentship_sandbox.conformance import verify_runner
from agentship_sandbox.contract import _clean_path


def spec(**overrides) -> SandboxSpec:
    base = {"runner": "subprocess", "isolation": "process", "network": "bridge", "session": True}
    return SandboxSpec(**{**base, **overrides})


def test_path_containment():
    assert _clean_path("/work", "a/b.txt") == "/work/a/b.txt"
    assert _clean_path("/work", "/a.txt") == "/work/a.txt"
    with pytest.raises(ValueError):
        _clean_path("/work", "../escape")
    with pytest.raises(ValueError):
        _clean_path("/work", "/../../etc/passwd")
    with pytest.raises(ValueError):
        _clean_path("/work", "a/../../escape")


def test_session_requires_support():
    class NoSessions:
        pass

    unsupported = SandboxSpec(
        runner="subprocess", isolation="process", network="bridge", session=True
    ).model_copy(update={"session": True})
    # subprocess supports sessions; prove the gate fires by monkeypatching the class.
    from agentship_sandbox.runners.subprocess import SubprocessRunner

    original = SubprocessRunner.supports_sessions
    SubprocessRunner.supports_sessions = False
    try:
        with pytest.raises(CapabilityError, match="sessions"):
            build_runner(unsupported)
    finally:
        SubprocessRunner.supports_sessions = original


@pytest.mark.asyncio
async def test_files_persist_across_calls():
    runner = build_runner(spec())
    session = await runner.open_session()
    await session.exec(["sh", "-c", "echo hi > note.txt"])
    probe = await session.exec(["sh", "-c", "cat note.txt"])
    assert probe.stdout.strip() == "hi"
    await session.close()


@pytest.mark.asyncio
async def test_file_roundtrip_binary():
    runner = build_runner(spec())
    session = await runner.open_session()
    blob = bytes(range(256)) * 3
    await session.put_file("deep/dir/blob.bin", blob)
    assert await session.get_file("deep/dir/blob.bin") == blob
    assert "deep/dir/blob.bin" in await session.list_files()
    await session.close()


@pytest.mark.asyncio
async def test_file_size_cap():
    runner = build_runner(spec(max_file_bytes=16))
    session = await runner.open_session()
    with pytest.raises(ValueError, match="max_file_bytes"):
        await session.put_file("big", b"x" * 17)
    await session.put_file("small", b"x" * 16)
    await session.close()


@pytest.mark.asyncio
async def test_sessions_isolated_from_each_other():
    runner = build_runner(spec())
    first, second = await runner.open_session(), await runner.open_session()
    await first.exec(["sh", "-c", "echo secret > mine.txt"])
    probe = await second.exec(["sh", "-c", "ls mine.txt 2>&1 || echo absent"])
    assert "absent" in probe.stdout
    await first.close()
    await second.close()


@pytest.mark.asyncio
async def test_conformance_with_sessions():
    await verify_runner(spec())


@pytest.mark.asyncio
async def test_tools_share_one_session_per_conversation():
    tools = {
        t.name: t
        for t in bind_tools(
            spec(tools=["run_python", "write_file", "read_file", "list_files"]), agent="a"
        )
    }
    assert "write_file" in tools
    await tools["write_file"].run(path="x.txt", content="shared")
    result = await tools["run_python"].run(code="print(open('x.txt').read())")
    assert "shared" in result


@pytest.mark.asyncio
async def test_manager_reaps_idle_sessions():
    from agentship_sandbox.sessions import SessionManager

    runner = build_runner(spec(session_ttl_s=0.5))
    manager = SessionManager(runner)
    session = await manager.acquire("conv-1")
    assert manager.acquire is not None
    again = await manager.acquire("conv-1")
    assert again is session  # same conversation, same session
    other = await manager.acquire("conv-2")
    assert other is not session
    await asyncio.sleep(1.5)
    assert not manager._sessions  # both reaped
    await manager.close_all()


@pytest.mark.asyncio
async def test_stateless_spec_has_no_file_tools():
    plain = SandboxSpec(runner="subprocess", isolation="process", network="bridge")
    names = [t.name for t in bind_tools(plain, agent="a")]
    assert names == ["run_python"]

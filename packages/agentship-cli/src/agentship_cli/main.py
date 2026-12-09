"""The ``agentship`` command-line interface.

A thin wrapper over the harness. It offers:

- ``agentship run <file> --input ... [--stream]`` — load a YAML spec, build the
  agent, run (or stream) one turn, and print the output.
- ``agentship doctor [--agents-dir DIR | FILE]`` — validate agent specs against
  their engines' declared capabilities, with actionable install hints when an
  engine's package is not installed.
- ``agentship init [DIR]`` — scaffold a new single-tenant project.
- ``agentship new-agent NAME`` — scaffold one starter agent spec.
- ``agentship db upgrade [--allow-migrations]`` — the single, gated owning
  entry point for all schema migrations (DDL). Plan-only by default; only
  ``--allow-migrations`` may apply anything (§13.9).

Harness errors are caught and printed as a clean message with a non-zero exit
code rather than a traceback.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
from pathlib import Path

import click
from agentship.engines.base import ENGINES, assert_spec_supported
from agentship.errors import AgentShipError, CapabilityError
from agentship.logs import configure_logging
from agentship.runtime import build_agent
from agentship.spec import load_spec

from . import scaffold
from .migrations import REGISTERED_MIGRATIONS, Migration

#: Environment variables consulted (in order) for the database DSN when
#: ``--database-url`` is not given. ``AGENTSHIP_DATABASE_URL`` is preferred; a
#: generic ``DATABASE_URL`` is accepted as a fallback for common deployments.
DATABASE_URL_ENV_VARS = ("AGENTSHIP_DATABASE_URL", "DATABASE_URL")

#: Known engine name → the ``pip install`` target that provides it. Used by
#: ``doctor`` to turn "engine not installed" into an actionable fix instead of an
#: opaque lookup miss. An engine not in this map gets a generic hint naming the
#: conventional ``agentship-<name>`` package.
ENGINE_PIP_TARGET = {
    "langgraph": "agentship-sdk[langgraph]",
    "pydantic-ai": "agentship-pydantic-ai",
    "pydantic_ai": "agentship-pydantic-ai",
    "adk": "agentship-adk",
}


def _install_hint(engine: str) -> str:
    """Return the ``pip install`` command that provides ``engine``.

    Looks the engine up in :data:`ENGINE_PIP_TARGET`; falls back to the
    conventional ``agentship-<engine>`` package name for an unknown engine so the
    message is always actionable rather than an opaque lookup miss.
    """
    target = ENGINE_PIP_TARGET.get(engine, f"agentship-{engine}")
    return f"pip install {target}"


def load_env_for_run(env_file: str | None) -> None:
    """Load provider credentials from a ``.env`` for a real ``agentship run``.

    Reads environment variables from a ``.env`` file so a user can supply a key
    like ``OPENAI_API_KEY`` without exporting it by hand. This is called only from
    inside a command function — never at import time — so importing ``agentship``
    or running the test suite never pulls a ``.env`` into the environment (which is
    what once caused tests to fire stray paid provider calls).

    When ``env_file`` is given it must exist: a missing path raises
    :class:`~agentship.errors.AgentShipError` so the CLI reports a clean ``Error:``
    rather than silently ignoring a typo. When it is ``None`` the current
    directory's ``.env`` is loaded if present (and skipped silently if absent).

    Loading uses ``override=False`` so a variable already exported in the real
    environment always wins over the ``.env`` value.
    """
    from dotenv import load_dotenv

    if env_file is not None:
        path = Path(env_file)
        if not path.is_file():
            raise AgentShipError(f"--env-file not found: {env_file}")
        load_dotenv(dotenv_path=path, override=False)
        return

    default = Path.cwd() / ".env"
    if default.is_file():
        load_dotenv(dotenv_path=default, override=False)


@click.group()
def main() -> None:
    """AgentShip — run agents authored in YAML or Python."""


@main.command()
@click.argument("file", type=click.Path(exists=True, dir_okay=False))
@click.option("--input", "input_text", required=True, help="The input text for one turn.")
@click.option("--stream", is_flag=True, help="Stream the response as events instead of one result.")
@click.option(
    "--env-file",
    "env_file",
    default=None,
    help="Load environment variables from this .env file (defaults to ./.env if present).",
)
@click.option("--debug", is_flag=True, help="Re-raise on failure so the full traceback is shown.")
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Show the agent's internal decision logs at INFO (routing, tool calls, checkpoints).",
)
def run(
    file: str,
    input_text: str,
    stream: bool,
    env_file: str | None,
    debug: bool,
    verbose: bool,
) -> None:
    """Run one turn of the agent declared in FILE and print its output.

    Before running, environment variables are loaded from a ``.env`` — the current
    directory's ``.env`` by default, or the file named by ``--env-file`` — so a
    provider key such as ``OPENAI_API_KEY`` need not be exported by hand. An
    already-exported variable is never overwritten by the ``.env``.

    With ``--verbose`` the agent's internal decision log is printed to stderr at INFO
    level — colorized and leveled — covering engine build, MCP discovery, tool calls,
    checkpoint/resume, and (for a supervisor) the classify → route → dispatch → resolve
    trace. ``--debug`` raises the log level to DEBUG (and re-raises on failure for the
    full traceback). Only stdout carries the final answer, so neither flag pollutes a
    piped result.

    On failure the CLI prints a single clean ``Error: …`` line to stderr and exits
    ``1`` — never a raw traceback. Known harness failures
    (:class:`~agentship.errors.AgentShipError` and its subclasses, e.g.
    ``ModelError`` / ``SpecError`` / ``CapabilityError``) print their actionable
    message as-is. Any unexpected error prints its concise message plus a hint to
    re-run with ``--debug``. With ``--debug`` set, the original exception is
    re-raised so the full traceback surfaces for diagnosis.
    """
    try:
        load_env_for_run(env_file)
        if debug:
            configure_logging(logging.DEBUG)
        elif verbose:
            configure_logging(logging.INFO)
        agent = build_agent(file)
        if stream:
            asyncio.run(_stream_turn(agent, input_text))
        else:
            result = asyncio.run(agent.run(input_text))
            click.echo(result.output)
    except AgentShipError as exc:
        # Expected harness failure: already carries an actionable message.
        if debug:
            raise
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except Exception as exc:
        # Unexpected failure: show a concise message, not a wall of traceback,
        # and point at --debug for the full trace.
        if debug:
            raise
        click.echo(f"Error: {exc} (run with --debug for the full traceback)", err=True)
        sys.exit(1)


async def _stream_turn(agent, input_text: str) -> None:
    """Drive the agent's stream, printing each content chunk as it arrives.

    Content events are printed inline; the terminal ``done`` event ends the line.
    """
    async for event in agent.stream(input_text):
        if event.type == "content" and event.data is not None:
            click.echo(event.data, nl=False)
        elif event.type == "done":
            click.echo()  # newline terminating the streamed line


def _check_agent(path: Path, *, check_environment: bool = True) -> str | None:
    """Validate one agent spec; return an error reason string, or ``None`` if OK.

    Loads the YAML into an :class:`~agentship.spec.AgentSpec`, resolves its engine
    from the :data:`~agentship.engines.base.ENGINES` registry, and runs the
    capability gate (:func:`~agentship.engines.base.assert_spec_supported`). Every
    expected failure is turned into a clean one-line reason (never a traceback):

    - a missing file / malformed YAML / unknown field raises ``SpecError`` →
      its actionable message;
    - an engine whose package is not installed → a reason naming the exact
      ``pip install`` fix (via :func:`_install_hint`), not an opaque lookup miss;
    - a capability mismatch raises ``CapabilityError`` → its actionable message.

    Any :class:`~agentship.errors.AgentShipError` is caught here so the caller can
    print a status line; unexpected errors propagate to be handled once at the
    command level (and re-raised under ``--debug``).
    """
    spec = load_spec(path)  # SpecError on bad YAML / unknown field — caught by caller
    if spec.engine not in ENGINES:
        return (
            f"engine {spec.engine!r} not installed — {_install_hint(spec.engine)} "
            f"(installed: {ENGINES.names()})"
        )
    engine = ENGINES.get(spec.engine)()
    assert_spec_supported(engine, spec)  # CapabilityError on mismatch — caught by caller
    # Everything below asks "can this run on THIS machine" — is the SDK installed, is the key
    # set. That is doctor's question, not verify's. The engine lookup and capability gate above
    # stay unconditional: without the engine there is nothing to validate a spec against.
    # An unknown provider or framework is wrong in the FILE, so it is checked either way.
    voice_reason = _check_voice(spec, check_environment=check_environment)
    if voice_reason is not None:
        return voice_reason
    # The rest ask "can this run on THIS machine" — is the SDK installed, is the key set. That
    # is doctor's question, not verify's, which is why they are skipped for the latter. The
    # engine lookup and capability gate above stay unconditional: without the engine there is
    # nothing to validate a spec against.
    if not check_environment:
        return None
    durability_reason = _check_durability_store(spec)
    if durability_reason is not None:
        return durability_reason
    autonomous_reason = _check_autonomous_version(spec)
    if autonomous_reason is not None:
        return autonomous_reason
    return _check_mcp_version(spec)


#: Set to ``1`` (or pass ``--allow-in-memory-durability``) to let a durable agent pass the doctor
#: gate with no store configured — for a laptop, where losing a run on restart is fine.
ENV_ALLOW_IN_MEMORY_DURABILITY = "AGENTSHIP_ALLOW_IN_MEMORY_DURABILITY"


def _check_durability_store(spec) -> str | None:
    """Refuse a durable agent that has nowhere durable to keep its runs.

    ``durability: checkpoint`` is a promise that a run survives the process dying. With no
    ``AGENT_SESSION_STORE_URI`` the engine quietly falls back to an in-memory checkpointer and
    ledger, which die with the process — the promise is broken silently, and the first anyone
    hears of it is a crashed run that cannot be resumed. So it is refused here, before the port
    binds, unless the operator explicitly accepts in-memory state for development.

    Environment-only, like the SDK and key checks: ``verify`` skips it, because the spec is
    right and it is this machine that is missing a store.
    """
    if getattr(spec, "durability", "none") == "none":
        return None
    if os.environ.get("AGENT_SESSION_STORE_URI"):
        return None
    if os.environ.get(ENV_ALLOW_IN_MEMORY_DURABILITY) == "1":
        return None
    return (
        f"declares `durability: {spec.durability}` but AGENT_SESSION_STORE_URI is not set, so "
        "its runs would live in memory and be lost on a crash or restart — set it to a Postgres "
        "URL (then run `agentship db upgrade --allow-migrations`), or pass "
        "--allow-in-memory-durability for local development"
    )


def _check_voice(spec, *, check_environment: bool = True) -> str | None:
    """Guard an agent that declares ``voice:`` against a missing framework, SDK or key.

    Returns one actionable reason, or ``None`` when the spec has no ``voice:`` block or the
    stack is ready. A voice agent fails in the worst possible place — the human speaks and
    hears silence — so the same problems are surfaced here, before anyone dials in.

    An unknown framework or provider name is wrong in the spec and is always reported. A missing
    SDK or unset key is wrong only on this machine, so those are reported for ``doctor`` and
    ``serve`` and skipped for ``verify`` — see :func:`_check_agent`.

    Never raises: if the voice package is not importable the guard is skipped rather than
    failing an otherwise valid text agent, matching how the MCP and autonomous guards behave.
    """
    voice = getattr(spec, "voice", None)
    if voice is None:
        return None
    try:
        from agentship_voice.adapters import get_adapter
        from agentship_voice.factories import preflight
    except ImportError:
        return (
            "declares `voice:` but the voice package is not installed — "
            'pip install "agentship-voice[pipecat]"'
        )
    try:
        adapter = get_adapter(voice.framework)
    except CapabilityError as exc:
        return str(exc)
    if check_environment and (missing := adapter.missing_dependency()):
        return missing
    problems = preflight(voice, check_environment=check_environment)
    if problems:
        return "; ".join(problems)
    return None


def _check_mcp_version(spec) -> str | None:
    """Guard an agent that declares ``mcp:`` servers against a missing/out-of-range ``mcp`` SDK.

    Returns an actionable reason when the ``[mcp]`` extra is not installed or the installed ``mcp``
    version is outside the supported ``>=1.28,<2`` range, or ``None`` when the spec has no ``mcp:``
    servers or the install is fine. Never raises — if the langgraph adapter is not importable here
    the guard is simply skipped.
    """
    if not getattr(spec, "mcp", None):
        return None
    try:
        from agentship_langgraph.mcp import mcp_version_ok
    except ImportError:
        return None
    ok, installed = mcp_version_ok()
    if ok:
        return None
    if installed is None:
        return "this agent declares mcp: servers — pip install 'agentship-langgraph[mcp]'"
    return (
        f"mcp {installed} is installed but agentship needs mcp>=1.28,<2 "
        f"(v2 reshaped the client API) — pip install 'mcp>=1.28,<2'"
    )


def _check_autonomous_version(spec) -> str | None:
    """Guard a ``template: autonomous`` spec against a missing/drifted deepagents install.

    The ``autonomous`` template wraps the deepagents library, which is pre-1.0 (its
    ``create_deep_agent`` signature can drift), so an ``autonomous`` spec is only
    healthy when the pinned version is installed. This reads the langgraph adapter's
    version guard *if that adapter is importable* (``doctor`` runs in projects that
    may not have it), returning an actionable reason when deepagents is absent or the
    wrong version, or ``None`` when the spec is not an autonomous one or the install
    is fine. Never raises: an import failure just means the guard is skipped (the
    capability gate already vouched for the engine).
    """
    if getattr(spec, "template", None) != "autonomous":
        return None
    try:
        from agentship_langgraph.templates.autonomous_tpl import (
            PINNED_DEEPAGENTS_VERSION,
            deepagents_version_ok,
        )
    except ImportError:
        return None  # langgraph adapter not importable here — skip the extra guard
    ok, installed = deepagents_version_ok()
    if ok:
        return None
    if installed is None:
        return (
            "template 'autonomous' needs the deepagents package — "
            "pip install 'agentship-langgraph[autonomous]'"
        )
    return (
        f"template 'autonomous' is pinned to deepagents=={PINNED_DEEPAGENTS_VERSION} "
        f"but {installed} is installed — pip install "
        f"'deepagents=={PINNED_DEEPAGENTS_VERSION}' (pre-1.0 API can drift)"
    )


def _agent_files(agents_dir: Path) -> list[Path]:
    """Return the sorted ``*.yaml``/``*.yml`` files directly under ``agents_dir``.

    Only the directory's own specs are listed (not a deep walk), so a nested
    Python package or fixtures folder is never mistaken for an agent spec.
    """
    files = sorted(p for p in agents_dir.iterdir() if p.suffix in (".yaml", ".yml"))
    return files


@main.command()
@click.argument("target", type=click.Path(exists=True), required=False)
@click.option(
    "--agents-dir",
    "agents_dir",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Validate every *.yaml agent in this directory (default: ./agents).",
)
@click.option(
    "--debug", is_flag=True, help="Re-raise on an unexpected failure for the full traceback."
)
@click.option(
    "--allow-in-memory-durability",
    "allow_in_memory_durability",
    is_flag=True,
    help="Accept durable agents with no AGENT_SESSION_STORE_URI (dev: runs are lost on restart).",
)
def doctor(
    target: str | None, agents_dir: str | None, debug: bool, allow_in_memory_durability: bool
) -> None:
    """Validate agent specs against their engines' declared capabilities.

    Give either a single spec FILE or ``--agents-dir DIR`` (default ``./agents``).
    For each agent this loads the YAML, resolves its ``engine`` from the registry,
    and runs the capability gate. It prints a per-agent status line — ``OK`` or
    ``✗`` with the reason — and exits ``1`` if *any* agent is invalid, ``0`` when
    all pass.

    Every expected failure is a clean status/``Error:`` line, never a traceback:
    a bad YAML, an unknown field, an engine whose package is not installed (the
    reason names the exact ``pip install`` fix), or a capability mismatch. Pass
    ``--debug`` to re-raise an *unexpected* error with its full traceback.

    A durable agent with no ``AGENT_SESSION_STORE_URI`` fails unless
    ``--allow-in-memory-durability`` is passed; see :func:`_check_durability_store`.
    """
    if allow_in_memory_durability:
        os.environ[ENV_ALLOW_IN_MEMORY_DURABILITY] = "1"
    try:
        files = _resolve_doctor_targets(target, agents_dir)
    except AgentShipError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)

    any_bad = False
    for path in files:
        try:
            reason = _check_agent(path)
        except AgentShipError as exc:
            # Expected harness failure (bad spec / capability mismatch): show it as
            # this agent's reason, keep checking the rest.
            reason = str(exc)
        except Exception as exc:  # noqa: BLE001 - unexpected; surface cleanly or re-raise
            if debug:
                raise
            reason = f"{exc} (run with --debug for the full traceback)"
        if reason is None:
            click.echo(f"OK   {path.name}")
        else:
            any_bad = True
            click.echo(f"✗    {path.name}: {reason}")

    if any_bad:
        sys.exit(1)


def _resolve_doctor_targets(target: str | None, agents_dir: str | None) -> list[Path]:
    """Resolve the doctor command's inputs to a non-empty list of spec files.

    Precedence: an explicit ``target`` file/dir wins; otherwise ``--agents-dir``;
    otherwise the default ``./agents`` directory. Raises
    :class:`~agentship.errors.AgentShipError` with an actionable message when the
    default ``./agents`` is missing or when a chosen directory holds no specs, so
    the caller prints one clean ``Error:`` line rather than silently passing.
    """
    if target is not None:
        path = Path(target)
        if path.is_dir():
            return _require_specs(path)
        return [path]
    if agents_dir is not None:
        return _require_specs(Path(agents_dir))
    default = Path("agents")
    if not default.is_dir():
        raise AgentShipError(
            "no agents to check — pass a spec FILE, use --agents-dir DIR, or run "
            "from a project with an ./agents directory (see `agentship init`)"
        )
    return _require_specs(default)


def _require_specs(agents_dir: Path) -> list[Path]:
    """Return the specs under ``agents_dir`` or raise when there are none."""
    files = _agent_files(agents_dir)
    if not files:
        raise AgentShipError(f"no *.yaml agent specs found in {agents_dir}")
    return files


def _write_new_file(path: Path, text: str, *, force: bool = False) -> None:
    """Write ``text`` to ``path``, refusing to overwrite unless ``force`` is set.

    Scaffolding never clobbers a user's work by default: an existing target raises
    :class:`~agentship.errors.AgentShipError` so the caller reports a clean error
    instead of silently replacing content. Passing ``force=True`` (from
    ``--force``) allows the overwrite — for re-scaffolding an agent on purpose.
    Parent directories are created first.
    """
    if path.exists() and not force:
        raise AgentShipError(
            f"refusing to overwrite existing file: {path} (pass --force to replace it)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


#: The agent-name pattern the spec's registry key must match: a lowercase
#: identifier (letter first, then letters/digits/underscore). Validated by
#: ``new-agent`` *before* any file is written so a bad name fails fast and cleanly
#: rather than producing a spec that later fails to load or a broken Python
#: class name in a ``graph`` scaffold.
_AGENT_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


def _validate_agent_name(name: str) -> None:
    """Raise :class:`AgentShipError` if ``name`` is not a valid agent identifier.

    Keeps scaffolding total: the name becomes the spec's ``name``, the YAML file
    stem, and (for ``graph``) a Python class prefix, so it must be a plain
    lowercase identifier. An invalid name is refused before any file is touched.
    """
    if not _AGENT_NAME_PATTERN.match(name):
        raise AgentShipError(
            f"invalid agent name {name!r} — use lowercase letters, digits and "
            f"underscores, starting with a letter (e.g. 'ticket_router')"
        )


@main.command()
@click.argument("directory", type=click.Path(file_okay=False), default=".")
def init(directory: str) -> None:
    """Scaffold a new single-tenant AgentShip project in DIRECTORY (default ``.``).

    Creates an ``agents/`` folder with a starter ``assistant.yaml`` (the default
    ``langgraph`` engine over ``openai/gpt-4o-mini``), a ``.env.example`` naming the
    one key the quickstart needs, and a ``README.md`` showing the ``agentship run``
    path. The scaffold is single-tenant — no auth or tenancy concepts — so a fresh
    project just runs.

    Existing files are never overwritten: if any target already exists the command
    reports a clean ``Error:`` and exits ``1`` without touching your files.
    """
    root = Path(directory)
    try:
        _write_new_file(root / "agents" / "assistant.yaml", scaffold.ASSISTANT_YAML)
        _write_new_file(root / ".env.example", scaffold.ENV_EXAMPLE)
        _write_new_file(root / "README.md", scaffold.README)
    except AgentShipError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Scaffolded an AgentShip project in {root}/")
    click.echo("Next: cp .env.example .env  # set OPENAI_API_KEY")
    click.echo('      agentship run agents/assistant.yaml --input "hello"')


#: The templates ``new-agent`` can scaffold. ``single`` and ``autonomous`` are
#: pure-YAML (the langgraph engine ships their build body); ``graph`` is a
#: custom-authoring scaffold that also writes a companion ``agent.py``.
_TEMPLATE_CHOICES = ("single", "graph", "autonomous")


@main.command(name="new-agent")
@click.argument("name")
@click.option(
    "--template",
    type=click.Choice(_TEMPLATE_CHOICES),
    default="single",
    show_default=True,
    help="Which agent template to scaffold.",
)
@click.option(
    "--agents-dir",
    "agents_dir",
    type=click.Path(file_okay=False),
    default="agents",
    show_default=True,
    help="Directory to write the agent spec into.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Overwrite existing scaffold files instead of refusing.",
)
def new_agent(name: str, template: str, agents_dir: str, force: bool) -> None:
    """Scaffold one starter agent from a template at ``<agents-dir>/NAME.yaml``.

    ``--template single`` (default) and ``--template autonomous`` write a single
    pure-YAML spec — no companion Python — that the ``langgraph`` engine turns into
    a runnable agent from the YAML alone. ``--template graph`` writes both
    ``NAME.yaml`` and a companion ``NAME/agent.py``: a fillable
    :class:`~agentship_langgraph.agent.LangGraphAgent` supervisor scaffold whose
    ``build_graph`` carries ``# TODO(author)`` markers, with the YAML's ``code:``
    pointing at it (written as an absolute path so the spec builds regardless of the
    working directory it is loaded from).

    ``NAME`` is validated against the agent-name pattern before any file is written,
    so a bad name fails fast and cleanly. Existing files are never clobbered: the
    command reports a clean ``Error:`` and exits ``1`` unless ``--force`` is passed.
    """
    try:
        _validate_agent_name(name)
        written = _scaffold_agent(name, template, Path(agents_dir), force=force)
    except AgentShipError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    for path in written:
        click.echo(f"Wrote {path}")
    yaml_path = Path(agents_dir) / f"{name}.yaml"
    click.echo(f'Run it: agentship run {yaml_path} --input "hello"')


def _scaffold_agent(name: str, template: str, agents_dir: Path, *, force: bool) -> list[Path]:
    """Write the files for ``template`` and return the paths written (YAML first).

    Dispatches on ``template``: ``single``/``autonomous`` write one pure-YAML spec;
    ``graph`` writes ``NAME.yaml`` plus a companion ``NAME/agent.py`` supervisor
    scaffold, with the YAML's ``code:`` referencing the ``agent.py`` by its absolute
    path so :func:`agentship.spec.resolve_code` finds it from any working directory.
    Refuses to overwrite an existing file unless ``force`` is set (via
    :func:`_write_new_file`). An unknown ``template`` is impossible here — Click's
    ``Choice`` rejects it at parse time — but is still guarded so a future caller
    gets a clean error rather than a silent miss.
    """
    yaml_path = agents_dir / f"{name}.yaml"
    if template == "single":
        _write_new_file(yaml_path, scaffold.single_template_yaml(name), force=force)
        return [yaml_path]
    if template == "autonomous":
        _write_new_file(yaml_path, scaffold.autonomous_template_yaml(name), force=force)
        return [yaml_path]
    if template == "graph":
        agent_py = (agents_dir / name / "agent.py").resolve()
        code_ref = f"{agent_py}:build_agent"
        # Write the companion agent.py first so a mid-way failure never leaves a
        # YAML whose code: points at a missing file.
        _write_new_file(agent_py, scaffold.graph_template_agent_py(name), force=force)
        _write_new_file(yaml_path, scaffold.graph_template_yaml(name, code_ref), force=force)
        return [yaml_path, agent_py]
    raise AgentShipError(f"unknown template {template!r} — choose one of {_TEMPLATE_CHOICES}")


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True, help="Interface to bind.")
@click.option("--port", default=8000, show_default=True, type=int, help="Port to bind.")
@click.option(
    "--reload",
    is_flag=True,
    help="Auto-reload on code changes (dev; mutually exclusive with --workers>1).",
)
@click.option(
    "--workers",
    type=int,
    default=None,
    help="Number of worker processes (prod; mutually exclusive with --reload).",
)
@click.option(
    "--agents-dir",
    "agents_dir",
    type=click.Path(file_okay=False),
    default="agents",
    show_default=True,
    help="Directory of agent specs to serve.",
)
@click.option(
    "--auth",
    "auth_provider",
    default="api_key",
    show_default=True,
    help="Auth provider name (api_key | forwarded | jwt | composite).",
)
@click.option(
    "--env-file",
    default=None,
    help="Load provider credentials from this .env before serving (default: ./.env).",
)
@click.option(
    "--log-level",
    "log_level",
    default=lambda: os.environ.get("AGENTSHIP_LOG_LEVEL", "info"),
    show_default="info (or $AGENTSHIP_LOG_LEVEL)",
    help="Log level for the agentship.* loggers: debug | info | warning | error.",
)
@click.option(
    "--allow-in-memory-durability",
    "allow_in_memory_durability",
    is_flag=True,
    help="Accept durable agents with no AGENT_SESSION_STORE_URI (dev: runs are lost on restart).",
)
def serve(
    host: str,
    port: int,
    reload: bool,
    workers: int | None,
    agents_dir: str,
    auth_provider: str,
    env_file: str | None,
    log_level: str,
    allow_in_memory_durability: bool,
) -> None:
    """Serve the agents in AGENTS-DIR over the secure ``/v1`` REST/SSE/WS surface.

    This is the supported launch path for the runtime service. It is **doctor-gated**: every
    ``agents/*.yaml`` is validated and the auth provider is built *before* the socket binds,
    so an invalid spec, an uninstalled engine, or an uninstalled/misconfigured auth provider
    fails fast (exit ``1``) rather than after the server is already listening. The app is
    then built by the same ``create_app()`` factory tests use and run under uvicorn.

    ``--host`` defaults to loopback (``127.0.0.1``) so a bare ``agentship serve`` is not
    network-exposed. ``--reload`` (dev) and ``--workers>1`` (prod) are mutually exclusive —
    a uvicorn constraint — and passing both is a usage error (exit ``2``).

    A ``durability: checkpoint`` agent with no ``AGENT_SESSION_STORE_URI`` fails the gate: its
    runs would silently live in memory. ``--allow-in-memory-durability`` accepts that for dev.
    """
    if allow_in_memory_durability:
        # Through the environment, so --reload and --workers children inherit the decision.
        os.environ[ENV_ALLOW_IN_MEMORY_DURABILITY] = "1"
    if reload and workers and workers > 1:
        raise click.UsageError(
            "--reload and --workers>1 are mutually exclusive (uvicorn constraint)"
        )
    try:
        _serve(host, port, reload, workers, Path(agents_dir), auth_provider, env_file, log_level)
    except AgentShipError as exc:
        # Doctor-gate failure (bad spec / uninstalled or misconfigured provider): exit 1
        # before anything is bound.
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)


def _serve(
    host: str,
    port: int,
    reload: bool,
    workers: int | None,
    agents_dir: Path,
    auth_provider: str,
    env_file: str | None,
    log_level: str = "info",
) -> None:
    """Doctor-gate, configure the app factory's environment, and launch the server.

    Raises :class:`~agentship.errors.AgentShipError` (→ the command exits 1) if any spec is
    invalid or the auth provider cannot be built; only past that gate does it hand off to
    :func:`run_server`, which binds the socket.
    """
    from agentship.auth.registry import build_auth_provider
    from agentship_service.serving import (
        ENV_AGENTS_DIR,
        ENV_AUTH_PROVIDER,
        _auth_config_from_env,
    )

    load_env_for_run(env_file)

    # Doctor-gate: validate every spec before binding, with actionable per-agent reasons.
    #
    # Two classes of problem, and only one of them is worth refusing to start over:
    #
    #   * an INVALID SPEC — a typo, an unknown engine, a capability the engine does not have —
    #     is broken everywhere and for everyone. Serving around it hides a deployment that was
    #     never going to work.
    #   * a MISSING SDK OR KEY is a fact about this machine. It stops that one agent doing that
    #     one thing, and says nothing about the others.
    #
    # Treating the second as fatal meant a single voice agent whose DEEPGRAM_API_KEY was unset
    # took down the nine agents beside it that needed no keys at all, and the only way to get
    # the service up was to move the file out of the directory. Nobody should have to hide a
    # spec to run the rest of their agents.
    specs = _agent_files(agents_dir) if agents_dir.is_dir() else []
    invalid = [(p.name, _check_agent(p, check_environment=False)) for p in specs]
    invalid = [(name, reason) for name, reason in invalid if reason is not None]
    if invalid:
        for name, reason in invalid:
            click.echo(f"✗ {name}: {reason}", err=True)
        raise AgentShipError(
            f"doctor gate failed: {len(invalid)} invalid agent spec(s) — fix before serving"
        )

    # A broken PROMISE is still fatal, even though it is an environment fact. `durability:
    # checkpoint` with no store does not fail when you use it — the engine quietly falls back
    # to memory and the agent runs, looking fine, until a crash eats the run it swore it would
    # survive. That is the difference from a missing provider key, which fails loudly the first
    # time you press the microphone: one degrades a feature visibly, the other removes a
    # guarantee invisibly, and only the second is worth refusing to start over.
    unkeepable = [(p.name, _check_durability_store(load_spec(p))) for p in specs]
    unkeepable = [(name, reason) for name, reason in unkeepable if reason is not None]
    if unkeepable:
        for name, reason in unkeepable:
            click.echo(f"✗ {name}: {reason}", err=True)
        raise AgentShipError(
            f"doctor gate failed: {len(unkeepable)} agent(s) promise durability this "
            f"deployment cannot keep — fix before serving"
        )

    # Valid specs this machine cannot fully run: served, and said out loud. Loud because the
    # alternative is a user pressing a microphone and wondering why nothing happens — the
    # answer belongs at startup, next to the thing that can fix it.
    not_ready = [(p.name, _check_agent(p)) for p in specs]
    for name, reason in ((n, r) for n, r in not_ready if r is not None):
        click.echo(f"!  {name}: {reason}", err=True)
        click.echo("   serving it anyway — that part will fail until this is fixed", err=True)

    # Configure the factory's environment, then build the provider once to fail fast on an
    # uninstalled or misconfigured provider (e.g. forwarded-header without an allow-list).
    os.environ[ENV_AGENTS_DIR] = str(agents_dir)
    os.environ[ENV_AUTH_PROVIDER] = auth_provider
    dev_key = _dev_key_if_unconfigured(auth_provider, host)
    build_auth_provider(auth_provider, _auth_config_from_env(auth_provider))

    # Turn the agentship.* logger tree on. Without this every component logger
    # (engine, supervisor, tools, mcp, skills) is silent, so a served deployment shows
    # only uvicorn's access lines and nothing about what an agent actually did.
    configure_logging(log_level)

    from agentship_service.build_info import build_id, installed_versions

    versions = installed_versions()
    click.echo(f"Serving {len(specs)} agent(s) from {agents_dir} on http://{host}:{port}")
    click.echo(f"Auth provider: {auth_provider}   Log level: {log_level}")
    if dev_key:
        click.secho(
            f"No API keys configured — minted a local dev key: {dev_key}\n"
            f"  Studio: http://{host}:{port}/studio  (paste that key when it asks)\n"
            "  Set AGENTSHIP_API_KEYS to turn this off. Loopback only; never happens on 0.0.0.0.",
            fg="yellow",
        )
    click.echo(
        f"Build: {build_id()}   "
        + "  ".join(f"{n.removeprefix('agentship-')}={v}" for n, v in versions.items())
    )
    run_server(host=host, port=port, reload=reload, workers=workers)


class _QuietHealthChecks(logging.Filter):
    """Drop uvicorn access lines for ``/healthz`` so the probe does not drown the log.

    Docker and Railway both poll the health endpoint every few seconds. Left alone that is
    one access line per probe forever, which buries the requests a reader actually cares
    about. The probe still shows up at DEBUG via uvicorn itself; only the access line goes.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Return False (drop) when the access record is a health-check request."""
        return "/healthz" not in record.getMessage()


def run_server(*, host: str, port: int, reload: bool, workers: int | None) -> None:
    """Launch uvicorn against the env-configured app factory (indirected for testability).

    Uses the import-string factory ``agentship_service.serving:build_from_env`` so uvicorn
    can rebuild the app in ``--reload``/``--workers`` subprocesses from the environment the
    doctor-gate already configured. Tests monkeypatch this function to avoid binding a socket.
    """
    import uvicorn

    logging.getLogger("uvicorn.access").addFilter(_QuietHealthChecks())

    uvicorn.run(
        "agentship_service.serving:build_from_env",
        factory=True,
        host=host,
        port=port,
        reload=reload,
        workers=workers or None,
    )


#: Hosts treated as loopback — the only interfaces ``agentship studio`` may bind (§13.8).
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@main.command()
@click.option(
    "--engine",
    type=click.Choice(["langgraph", "adk"]),
    default="langgraph",
    show_default=True,
    help="Which consumed studio UI to open (LangGraph Studio or ADK web).",
)
@click.option(
    "--host",
    default="127.0.0.1",
    show_default=True,
    help="Interface to bind — loopback only (127.0.0.1 | localhost | ::1).",
)
@click.option("--port", default=2024, show_default=True, type=int, help="Studio dev-server port.")
@click.option(
    "--agents-dir",
    "agents_dir",
    type=click.Path(file_okay=False),
    default="agents",
    show_default=True,
    help="Directory of agent specs to open in the studio.",
)
@click.option(
    "--env-file",
    default=None,
    help="Load credentials from this .env before launching (default: ./.env).",
)
def studio(engine: str, host: str, port: int, agents_dir: str, env_file: str | None) -> None:
    """Open a consumed studio UI (LangGraph Studio / ADK web) against AGENTS-DIR.

    We do **not** build a studio: for ``--engine langgraph`` we generate a ``langgraph.json``
    manifest from the discovered LangGraph agents and shell to ``langgraph dev``; for
    ``--engine adk`` we shell to ADK web. Phoenix remains the trace/eval surface.

    **Loopback-only (§13.8, non-negotiable):** the studio binds ``127.0.0.1`` with a minted dev
    token and a ``dev`` principal, and **refuses any non-loopback host outright**. Studio
    time-travel reads checkpoints, so exposing it on a network interface without an ``AuthProvider``
    is a hard cross-tenant leak — expose it only behind the secure service.
    """
    try:
        _studio(engine, host, port, Path(agents_dir), env_file)
    except AgentShipError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)


def _require_loopback(host: str) -> None:
    """Raise unless ``host`` is a loopback interface — the studio's hard §13.8 guard."""
    if host not in LOOPBACK_HOSTS:
        raise AgentShipError(
            f"studio binds loopback only (§13.8); refusing host {host!r}. Studio time-travel reads "
            "checkpoints — put it behind an AuthProvider to expose it on a network interface."
        )


def _studio(engine: str, host: str, port: int, agents_dir: Path, env_file: str | None) -> None:
    """Enforce the loopback guard, mint a dev token, generate the manifest, and launch the UI.

    Raises :class:`~agentship.errors.AgentShipError` (→ exit 1) on a non-loopback host or when no
    renderable agent is found; only past those gates does it hand off to :func:`run_studio_process`,
    which execs the consumed dev server.
    """
    import secrets

    _require_loopback(host)
    load_env_for_run(env_file)

    # Mint a dev token → dev principal for this loopback session (reuse one already in the env).
    dev_token = os.environ.get("AGENTSHIP_DEV_TOKEN") or secrets.token_urlsafe(24)
    env = {**os.environ, "AGENTSHIP_DEV_TOKEN": dev_token, "AGENTSHIP_PRINCIPAL": "dev"}

    if engine == "langgraph":
        from agentship.observability.studio import generate_langgraph_json

        manifest = generate_langgraph_json(agents_dir, Path("langgraph.json").resolve())
        click.echo(f"Wrote {manifest}")
        cmd = ["langgraph", "dev", "--host", host, "--port", str(port)]
        cwd = manifest.parent
    else:
        cmd = ["adk", "web", "--host", host, "--port", str(port), str(agents_dir.resolve())]
        cwd = agents_dir.parent

    click.echo(f"Dev token (loopback only): {dev_token}")
    click.echo(f"Opening {engine} studio on http://{host}:{port}")
    run_studio_process(cmd, env, cwd=cwd)


def run_studio_process(cmd: list[str], env: dict[str, str], *, cwd: Path) -> None:
    """Exec the consumed studio dev server (indirected so tests can avoid launching it).

    Runs ``langgraph dev`` / ``adk web`` in ``cwd`` with the dev-token environment. Tests
    monkeypatch this to assert the command and loopback host without spawning a process.
    """
    import subprocess

    subprocess.run(cmd, env=env, cwd=str(cwd), check=True)


@main.command()
@click.option(
    "--agents-dir",
    "agents_dir",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Also verify the agents + wired contracts of this project directory.",
)
@click.option(
    "--live/--offline",
    "live",
    default=False,
    show_default=True,
    help="Reserved for live-provider checks; today every section runs fully offline.",
)
@click.option(
    "--debug", is_flag=True, help="Re-raise on an unexpected failure for the full traceback."
)
def verify(agents_dir: str | None, live: bool, debug: bool) -> None:
    """Prove that installed engines honour their declared capabilities — no over-claims.

    This is the user-facing surface for AgentShip's "verifiable agents" theme. It runs
    a themed report of sections and exits non-zero if *any* present section has a real
    failure (an over-claim, an invalid spec, a broken contract); a section whose
    optional dependency is missing, or which has nothing to check, is reported
    ``SKIPPED`` with a reason and never fails the run (declare, don't fake):

    - ``engine×capability grid`` — every installed engine really honours what it
      declares (and rejects what it does not); any failed ``prove`` cell is named as
      an over-claim.
    - ``spec validation`` — with ``--agents-dir``, every spec loads and passes the same
      capability gate ``doctor`` runs.
    - ``observability span-tree`` — one ``echo`` run emits the frozen root ``agent``
      span (skipped if the observability extra is absent).
    - ``service contracts`` — with ``--agents-dir``, the served app rejects
      unauthenticated calls and isolates tenants (skipped if the service extra is
      absent).
    - ``A2A interop`` — every ``a2a.expose`` agent renders a schema-valid, honest Agent
      Card (skipped if none is exposed).

    Runs fully offline (fake model seam + the model-free ``echo`` engine), so it needs
    no provider keys. ``--debug`` re-raises an *unexpected* error with its traceback.
    """
    from .verify import run_verification

    try:
        report = asyncio.run(run_verification(Path(agents_dir) if agents_dir else None, live=live))
    except AgentShipError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 - unexpected; surface cleanly or re-raise
        if debug:
            raise
        click.echo(f"Error: {exc} (run with --debug for the full traceback)", err=True)
        sys.exit(1)

    _print_verify_report(report)
    if not report.ok:
        sys.exit(1)


#: Width the section label is dotted-out to, so the status column lines up in the report.
_VERIFY_LABEL_WIDTH = 28


def _print_verify_report(report) -> None:
    """Render a :class:`~agentship_cli.verify.VerifyReport` as the themed status block.

    Each section prints ``label ...... passed/total <status>`` — a green check when it
    ran and passed, a red cross when it really failed, or ``SKIPPED (reason)`` when it
    declared a missing path rather than faking one. Failure details (each named
    over-claim / invalid spec / broken contract) are indented beneath their section.
    The closing arrow summarises the headline honesty claim.
    """
    for section in report.sections:
        label = section.name
        dots = "." * max(3, _VERIFY_LABEL_WIDTH - len(label))
        if section.skipped:
            click.echo(f"  {label} {dots} SKIPPED ({section.skipped_reason})")
            continue
        mark = "✅" if not section.failed else "❌"
        click.echo(f"  {label} {dots} {section.passed}/{section.total} {mark}")
        if section.failed:
            for detail in section.details:
                click.echo(f"      - {detail}")

    if report.ok:
        click.echo(f"  → all declared capabilities proven, {len(report.over_claims)} over-claims")
    else:
        n = len(report.over_claims)
        click.echo(f"  → verification FAILED — {n} over-claim(s); see failures above")


@main.group()
def db() -> None:
    """Database schema commands (the gated owner of all DDL)."""


def _pending_migrations() -> list[Migration]:
    """Return the registered migrations sorted by ``version`` (apply order).

    This is the full plan for a fresh database. Because every migration is
    idempotent, applying already-present ones is a safe no-op, so the runner
    does not need to track applied state to be correct today. Later phases that
    add real DDL may add a version ledger; the KISS Week-1 runner does not.
    """
    return sorted(REGISTERED_MIGRATIONS, key=lambda m: m.version)


def _resolve_database_url(database_url: str | None) -> str | None:
    """Resolve the database DSN from the flag, then the environment.

    Precedence: an explicit ``--database-url`` wins; otherwise the first set of
    :data:`DATABASE_URL_ENV_VARS`. Returns ``None`` when no DSN is available so
    the caller can decide whether that is fatal (it is only fatal when there are
    pending migrations to apply).
    """
    if database_url:
        return database_url
    for name in DATABASE_URL_ENV_VARS:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _print_plan(migrations: list[Migration]) -> None:
    """Print the human-readable upgrade plan (what *would* run)."""
    if not migrations:
        click.echo("No migrations registered — nothing to apply.")
        return
    click.echo(f"{len(migrations)} migration(s) would be applied:")
    for migration in migrations:
        click.echo(f"  {migration.version}  {migration.description}")


@db.command()
@click.option(
    "--database-url",
    "database_url",
    default=None,
    help="Database DSN to migrate (falls back to $AGENTSHIP_DATABASE_URL / $DATABASE_URL).",
)
@click.option(
    "--allow-migrations",
    is_flag=True,
    help="Actually apply pending migrations. Without this flag the command is plan-only.",
)
@click.option(
    "--debug", is_flag=True, help="Re-raise on an unexpected failure for the full traceback."
)
def upgrade(database_url: str | None, allow_migrations: bool, debug: bool) -> None:
    """Apply pending database migrations — the single, gated owner of all DDL.

    This is the *only* sanctioned migration runner (§13.9): every phase that
    needs schema registers its idempotent, version-stamped migration in
    ``agentship_cli.migrations.REGISTERED_MIGRATIONS`` rather than shipping its
    own runner.

    **Plan-only by default.** With no ``--allow-migrations`` flag the command
    only *prints* what would run and touches no database — the apply path is
    unreachable, so ungated DDL is impossible by construction.

    **With ``--allow-migrations``** it applies the pending migrations in
    ``version`` order and prints an ``applied N migrations (M pending)``
    summary. If migrations are pending but no DSN is available (neither
    ``--database-url`` nor an environment variable), it refuses with a clean
    ``Error:`` naming the missing DSN. With zero registered migrations it
    succeeds as a no-op even without a DSN. On an unexpected failure it prints a
    concise ``Error:`` (no traceback) and exits ``1``; ``--debug`` re-raises.
    """
    migrations = _pending_migrations()

    if not allow_migrations:
        # Plan-only: never resolve or touch a database. The apply path below is
        # simply not reached, which is what makes ungated DDL impossible.
        _print_plan(migrations)
        click.echo("Plan-only — pass --allow-migrations to apply.")
        return

    try:
        _apply_migrations(migrations, database_url)
    except AgentShipError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 - unexpected; surface cleanly or re-raise
        if debug:
            raise
        click.echo(f"Error: {exc} (run with --debug for the full traceback)", err=True)
        sys.exit(1)


def _apply_migrations(migrations: list[Migration], database_url: str | None) -> None:
    """Apply ``migrations`` in order against the resolved DSN.

    This is the *only* code path that may run DDL, and it is reachable only from
    ``upgrade`` when ``--allow-migrations`` was passed — that is the gate. With
    no pending migrations it is a pure no-op and needs no DSN. With pending
    migrations and no resolvable DSN it raises
    :class:`~agentship.errors.AgentShipError` naming the missing DSN.
    """
    if not migrations:
        click.echo("applied 0 migrations (0 pending)")
        return

    resolved = _resolve_database_url(database_url)
    if resolved is None:
        raise AgentShipError(
            "no database URL — pass --database-url or set "
            f"{DATABASE_URL_ENV_VARS[0]} (or {DATABASE_URL_ENV_VARS[1]})"
        )

    for migration in migrations:
        click.echo(f"applying {migration.version}  {migration.description}")
        migration.apply(resolved)

    click.echo(f"applied {len(migrations)} migrations (0 pending)")


@db.command()
@click.option(
    "--older-than",
    "older_than",
    type=click.FloatRange(min=0, min_open=True),
    required=True,
    help="Days since a task finished (or a ledger row settled) before it is deleted.",
)
@click.option(
    "--database-url",
    "database_url",
    default=None,
    help="Database DSN to prune (falls back to $AGENTSHIP_DATABASE_URL / $DATABASE_URL).",
)
@click.option(
    "--allow-delete",
    is_flag=True,
    help="Actually delete. Without this flag the command only counts what would go.",
)
def prune(older_than: float, database_url: str | None, allow_delete: bool) -> None:
    """Delete finished background tasks, their checkpoints and settled ledger rows.

    Deletes ``completed``/``cancelled`` tasks that ended more than ``--older-than`` days ago,
    the checkpoints of their sessions (unless a kept task shares the session) and ``done``
    idempotency-ledger rows as old. Resumable tasks and ``pending`` ledger rows are never
    deleted. **Count-only by default**; ``--allow-delete`` commits the deletes.
    """
    from agentship_service.retention import prune as prune_database

    resolved = _resolve_database_url(database_url)
    if resolved is None:
        click.echo(
            f"Error: no database URL — pass --database-url or set {DATABASE_URL_ENV_VARS[0]}",
            err=True,
        )
        sys.exit(1)
    pruned = asyncio.run(prune_database(resolved, older_than, apply=allow_delete))
    verb = "deleted" if allow_delete else "would delete"
    click.echo(
        f"{verb} {pruned.tasks} task(s), the checkpoints of {pruned.sessions} session(s) "
        f"and {pruned.ledger_rows} ledger row(s)"
    )
    if not allow_delete:
        click.echo("Count-only — pass --allow-delete to delete.")


@main.group()
def voice() -> None:
    """Run an agent over live audio.

    Needs the voice package and a framework extra:
    ``pip install "agentship-voice[pipecat]"``.
    """


@voice.command("providers")
@click.option(
    "--env-file",
    "env_file",
    type=click.Path(dir_okay=False),
    default=None,
    help="Read keys from this .env instead of ./.env.",
)
def voice_providers(env_file: str | None) -> None:
    """List the speech providers this install can reach, and what each one still needs.

    Answers the question a spec cannot: `stt: deepgram` is easy to write and gives no hint
    whether this machine can actually run it. Shows SDK and key status per provider so the
    gap between "supported" and "usable here" is visible before a session fails.
    """
    # Load .env first, or this reports "needs key" for keys that are sitting right there and
    # would be found by `voice serve` — a status command that disagrees with the thing it is
    # reporting on is worse than no status command.
    load_env_for_run(env_file)
    try:
        from agentship_voice.factories import STT_PROVIDERS, TTS_PROVIDERS
    except ImportError:
        raise click.ClickException(
            'voice needs the voice package — pip install "agentship-voice[pipecat]"'
        ) from None

    from importlib import import_module

    for label, table in (("speech-to-text", STT_PROVIDERS), ("text-to-speech", TTS_PROVIDERS)):
        click.echo(f"\n{label}")
        for name, provider in sorted(table.items()):
            try:
                import_module(provider.module)
                installed = True
            except Exception:  # noqa: BLE001 — any import failure means "not usable here",
                # and a provider SDK that raises something exotic on import is still absent.
                installed = False
            keyed = bool(os.environ.get(provider.env_var))
            if installed and keyed:
                mark, note = click.style("ready", fg="green"), ""
            elif installed:
                mark, note = click.style("needs key", fg="yellow"), f"set {provider.env_var}"
            else:
                mark, note = (
                    click.style("not installed", fg="red"),
                    f'pip install "pipecat-ai[{provider.extra}]"',
                )
            click.echo(f"  {name:<14} {mark:<22} {note}")


@voice.command("serve")
@click.argument("file", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--env-file",
    "env_file",
    type=click.Path(dir_okay=False),
    default=None,
    help="Load provider keys from this .env instead of ./.env.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Check dependencies, keys and config, then exit without binding a transport.",
)
@click.option("--debug", is_flag=True, help="Re-raise on failure so the full traceback is shown.")
def voice_serve(file: str, env_file: str | None, dry_run: bool, debug: bool) -> None:
    """Serve the agent declared in FILE over a live voice session.

    Reads the agent's ``voice:`` block for which framework, ears and mouth to use, checks that
    each one's SDK is installed and its key is set, then runs until interrupted.

    ``--dry-run`` performs every check and stops before binding a transport, so a deployment can
    prove its configuration without opening a port or spending a provider call — the same reason
    ``doctor`` exists for text agents.
    """
    try:
        load_env_for_run(env_file)
        if debug:
            configure_logging(logging.DEBUG)

        spec = _spec_from(file)
        if spec.voice is None:
            raise click.ClickException(
                f"{file} has no `voice:` block — add one to run this agent over audio"
            )

        adapter = _voice_adapter(spec.voice.framework)
        missing = adapter.missing_dependency()
        if missing:
            raise click.ClickException(missing)

        from agentship_voice.factories import preflight

        problems = preflight(spec.voice)
        if problems:
            raise click.ClickException("voice cannot start:\n  - " + "\n  - ".join(problems))

        if dry_run:
            click.echo(
                f"ok: {spec.name} would serve on {spec.voice.framework} "
                f"({spec.voice.stt} → agent → {spec.voice.tts}, "
                f"transport={spec.voice.transport})"
            )
            return

        from agentship.runtime import build_agent
        from agentship_voice import VoiceTurn

        turn = VoiceTurn(build_agent(file), session_id=f"voice-{spec.name}")
        click.echo(f"serving {spec.name} over voice — ctrl-c to stop")
        asyncio.run(adapter.run(turn, spec.voice))
    except KeyboardInterrupt:
        # Ctrl-C is how a voice session is meant to end, not a failure.
        click.echo("stopped")
    except click.ClickException:
        raise
    except AgentShipError as exc:
        if debug:
            raise
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except Exception as exc:
        if debug:
            raise
        click.echo(f"Error: {exc} (run with --debug for the full traceback)", err=True)
        sys.exit(1)


def _spec_from(path: str):
    """Load an :class:`~agentship.spec.AgentSpec` from a YAML file."""
    import yaml
    from agentship.spec import AgentSpec

    return AgentSpec.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _voice_adapter(framework: str):
    """Return the voice adapter for ``framework``, or fail naming the install.

    The import is inside the function so every other CLI command keeps working on a stack with
    no voice package at all — the same reason engines are resolved lazily.
    """
    try:
        from agentship_voice.adapters import get_adapter
    except ImportError as exc:
        raise click.ClickException(
            'voice needs the voice package — pip install "agentship-voice[pipecat]"'
        ) from exc
    try:
        return get_adapter(framework)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


#: The environment variable the api_key provider reads its table from.
DEFAULT_KEYS_ENV = "AGENTSHIP_API_KEYS"


#: Hosts that only this machine can reach. A convenience that weakens auth must never be
#: reachable from anywhere else, so it is gated on the bind address rather than on a flag
#: somebody could set in production by accident.
_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})


def _dev_key_if_unconfigured(auth_provider: str, host: str) -> str | None:
    """Mint a throwaway API key when nobody configured one and we are bound to loopback.

    Running `agentship serve` with no keys used to return 401 for everything, including
    Studio's own calls — a UI you can open and cannot use, with nothing saying why. The fix is
    not to drop auth: it is to admit that an unconfigured local run still needs A key, and to
    print one.

    Returns the key so the caller can show it, or ``None`` when keys are already configured or
    the service is reachable from off-box. Deliberately regenerated per start: it is a
    convenience for a developer at a terminal, not a credential anything should depend on.
    """
    import secrets

    if auth_provider != "api_key" or os.environ.get(DEFAULT_KEYS_ENV):
        return None
    if host not in _LOOPBACK:
        return None
    key = "dev-" + secrets.token_hex(8)
    os.environ[DEFAULT_KEYS_ENV] = json.dumps(
        [{"key": key, "user": "local-dev", "tenant": "local", "scopes": ["*"]}]
    )
    return key

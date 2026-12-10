"""``agentship db prune``: count-only unless ``--allow-delete``, and it needs a database URL.

Offline: the retention call is replaced, so these test the command's gate and output only; the
deletes themselves are tested against Postgres in ``agentship-service``'s ``test_retention.py``.
"""

from __future__ import annotations

import agentship_service.retention as retention
import pytest
from agentship_cli.main import main
from agentship_service.retention import Pruned
from click.testing import CliRunner


@pytest.fixture
def calls(monkeypatch) -> list[tuple]:
    recorded: list[tuple] = []

    async def fake(conninfo: str, older_than_days: float, *, apply: bool = False) -> Pruned:
        recorded.append((conninfo, older_than_days, apply))
        return Pruned(tasks=2, sessions=1, ledger_rows=3)

    monkeypatch.setattr(retention, "prune", fake)
    monkeypatch.setenv("AGENTSHIP_DATABASE_URL", "postgresql://db")
    return recorded


def test_without_allow_delete_it_only_counts(calls) -> None:
    result = CliRunner().invoke(main, ["db", "prune", "--older-than", "30"])
    assert result.exit_code == 0, result.output
    assert calls == [("postgresql://db", 30.0, False)]
    assert "would delete 2 task(s)" in result.output and "Count-only" in result.output


def test_allow_delete_commits(calls) -> None:
    args = ["db", "prune", "--older-than", "7", "--allow-delete", "--database-url", "pg://x"]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert calls == [("pg://x", 7.0, True)]
    assert "deleted 2 task(s), the checkpoints of 1 session(s) and 3 ledger row(s)" in result.output


def test_it_refuses_without_a_database_url(calls, monkeypatch) -> None:
    monkeypatch.delenv("AGENTSHIP_DATABASE_URL")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    result = CliRunner().invoke(main, ["db", "prune", "--older-than", "30"])
    assert result.exit_code == 1 and calls == []

"""``--collect`` folds ``changes/*.md`` into ``[Unreleased]`` without losing or misfiling."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("changelog", Path(__file__).parent / "changelog.py")
changelog = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(changelog)

BASE = """# Changelog

## [Unreleased]

### Added
- old added

### Fixed
- old fixed

## [0.0.4] — 2026-10-11

### Fixed
- released
"""


@pytest.fixture
def repo(tmp_path, monkeypatch):
    (tmp_path / "changes").mkdir()
    (tmp_path / "changes" / "README.md").write_text("# not an entry\n")
    (tmp_path / "CHANGELOG.md").write_text(BASE)
    monkeypatch.setattr(changelog, "CHANGELOG", tmp_path / "CHANGELOG.md")
    monkeypatch.setattr(changelog, "FRAGMENTS", tmp_path / "changes")
    return tmp_path


def test_entries_land_under_their_group_and_fragments_are_deleted(repo):
    (repo / "changes" / "a.md").write_text("### Added\n- new added\n\n### Changed\n- new changed\n")
    (repo / "changes" / "b.md").write_text("### Fixed\n- new fixed\n")

    assert changelog.collect() == 0

    unreleased = changelog.extract("Unreleased", (repo / "CHANGELOG.md").read_text())
    assert unreleased == (
        "### Added\n- old added\n- new added\n\n"
        "### Fixed\n- old fixed\n- new fixed\n\n"
        "### Changed\n- new changed"
    )
    released = changelog.extract("0.0.4", (repo / "CHANGELOG.md").read_text())
    assert released == "### Fixed\n- released"
    assert [p.name for p in (repo / "changes").iterdir()] == ["README.md"]


def test_a_missing_unreleased_section_is_created_above_the_newest_release(repo):
    (repo / "CHANGELOG.md").write_text(BASE.split("## [Unreleased]")[0] + "## [0.0.4]\n\n- x\n")
    (repo / "changes" / "a.md").write_text("### Added\n- new\n")

    assert changelog.collect() == 0

    text = (repo / "CHANGELOG.md").read_text()
    assert text.index("## [Unreleased]") < text.index("## [0.0.4]")
    assert changelog.extract("Unreleased", text) == "### Added\n- new"


@pytest.mark.parametrize("bad", ["- no heading\n", "### Added\n\n### Fixed\n- x\n"])
def test_a_malformed_fragment_changes_nothing(repo, bad):
    (repo / "changes" / "good.md").write_text("### Added\n- fine\n")
    (repo / "changes" / "bad.md").write_text(bad)

    assert changelog.collect() == 1

    assert (repo / "CHANGELOG.md").read_text() == BASE
    assert (repo / "changes" / "good.md").exists()


def test_dry_run_writes_nothing(repo, capsys):
    (repo / "changes" / "a.md").write_text("### Added\n- new\n")

    assert changelog.collect(dry_run=True) == 0

    assert "- new" in capsys.readouterr().out
    assert (repo / "CHANGELOG.md").read_text() == BASE
    assert (repo / "changes" / "a.md").exists()

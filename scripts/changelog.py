"""Read one version's section out of ``docs/CHANGELOG.md``, and fold pending entries into it.

The GitHub release for a tag should say the same thing the changelog says. Keeping them in
two places means they disagree, and the one people read (the release page) is the one nobody
remembers to update — so the release notes are EXTRACTED from the changelog rather than
written again:

    python scripts/changelog.py --section 0.0.2      # print that section's body
    python scripts/changelog.py --check 0.0.2        # non-zero if it is missing or empty
    python scripts/changelog.py --collect            # move changes/*.md under [Unreleased]
    python scripts/changelog.py --collect --dry-run  # print the result, touch nothing

A section is a top-level ``## [<version>]`` heading and everything up to the next ``##``.
The heading may carry a date or any other trailing text::

    ## [0.0.2] — 2026-09-07

``--check`` is what the release pipeline runs before publishing anything: a tag with no
changelog section is a release nobody wrote notes for, and that is easier to fix before the
upload than after.

A PR does not edit ``docs/CHANGELOG.md``. It adds one file under ``changes/`` holding its
entry, with the same ``### Added`` / ``### Changed`` / ``### Fixed`` headings the changelog
uses. Every open PR appending to the same ``[Unreleased]`` lines made every merge conflict
with the rest of the queue; separate files cannot collide. ``--collect`` runs when a release
is cut and appends each fragment's entries under the matching heading in ``[Unreleased]``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = ROOT / "docs" / "CHANGELOG.md"
FRAGMENTS = ROOT / "changes"
UNRELEASED = "Unreleased"
GROUP = re.compile(r"^###\s+(.+?)\s*$", re.M)


def section_pattern(version: str) -> re.Pattern[str]:
    """Return the regex matching ``## [<version>]`` and its body, up to the next heading.

    The version is escaped, so a dotted version cannot act as a wildcard and match a
    neighbouring release (``0.0.2`` must not find ``0x0y2``).
    """
    return re.compile(
        r"^##\s*\[" + re.escape(version) + r"\][^\n]*\n(.*?)(?=^##\s|\Z)",
        re.M | re.S,
    )


def extract(version: str, text: str | None = None) -> str | None:
    """Return the body of ``version``'s changelog section, or ``None`` if there is none.

    Surrounding blank lines are stripped. A heading that exists but has an empty body
    returns the empty string, which :func:`check` treats as missing — a heading on its own
    is not release notes.
    """
    if text is None:
        text = CHANGELOG.read_text(encoding="utf-8")
    found = section_pattern(version).search(text)
    return found.group(1).strip() if found else None


def check(version: str) -> int:
    """Print a diagnosis and return an exit code: 0 when the section is usable."""
    if not CHANGELOG.exists():
        print(f"no changelog at {CHANGELOG}", file=sys.stderr)
        return 1
    body = extract(version)
    if body is None:
        print(
            f"docs/CHANGELOG.md has no '## [{version}]' section.\n"
            f"Add one — rename the [Unreleased] heading to [{version}] and date it — so the "
            "GitHub release has notes somebody wrote.",
            file=sys.stderr,
        )
        return 1
    if not body:
        print(f"'## [{version}]' exists but is empty; write the notes.", file=sys.stderr)
        return 1
    print(f"'## [{version}]' found, {len(body.splitlines())} lines")
    return 0


def fragment_paths(directory: Path | None = None) -> list[Path]:
    """Return the pending fragments in name order, leaving out the directory's README."""
    directory = FRAGMENTS if directory is None else directory
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.glob("*.md") if p.name.lower() != "readme.md")


def parse_fragment(text: str, name: str) -> list[tuple[str, str]]:
    """Split a fragment into ``(group, entries)`` pairs, in the order they appear.

    Raises ``ValueError`` for text before the first ``### <group>`` heading or for a group
    with nothing under it: either one would be dropped or misfiled at release time.
    """
    heads = list(GROUP.finditer(text))
    if not heads or text[: heads[0].start()].strip():
        raise ValueError(f"{name}: must start with a '### <group>' heading, e.g. '### Added'")
    groups = []
    for head, nxt in zip(heads, [*heads[1:], None], strict=True):
        body = text[head.end() : nxt.start() if nxt else len(text)].strip()
        if not body:
            raise ValueError(f"{name}: '### {head.group(1)}' has no entries under it")
        groups.append((head.group(1), body))
    return groups


def fold(changelog: str, groups: list[tuple[str, str]]) -> str:
    """Return ``changelog`` with each group's entries appended under ``[Unreleased]``.

    Entries go at the end of the matching ``### <group>`` block; a group the section does not
    have yet is added at the end of the section. The section is created above the newest
    release when it is missing.
    """
    found = section_pattern(UNRELEASED).search(changelog)
    if found is None:
        first = re.search(r"^##\s*\[", changelog, re.M)
        at = first.start() if first else len(changelog)
        changelog = changelog[:at] + f"## [{UNRELEASED}]\n\n" + changelog[at:]
        found = section_pattern(UNRELEASED).search(changelog)
    start, end = found.span(1)
    body = changelog[start:end].rstrip("\n")
    for group, entries in groups:
        heads = list(GROUP.finditer(body))
        match = next((i for i, h in enumerate(heads) if h.group(1) == group), None)
        if match is None:
            sep = "\n\n" if body.strip() else "\n"
            body = f"{body}{sep}### {group}\n{entries}"
            continue
        stop = heads[match + 1].start() if match + 1 < len(heads) else len(body)
        block = body[:stop].rstrip("\n")
        rest = body[stop:]
        body = f"{block}\n{entries}" + (f"\n\n{rest}" if rest else "")
    return changelog[:start] + body + "\n\n" + changelog[end:]


def collect(dry_run: bool = False) -> int:
    """Fold every fragment into ``[Unreleased]`` and delete it; return an exit code.

    Every fragment is parsed before anything is written, so one malformed file leaves the
    changelog and all the fragments untouched. ``dry_run`` prints the resulting section
    instead, which CI runs on every PR to reject a fragment the release could not fold.
    """
    paths = fragment_paths()
    try:
        groups = [g for p in paths for g in parse_fragment(p.read_text(encoding="utf-8"), p.name)]
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    text = fold(CHANGELOG.read_text(encoding="utf-8"), groups)
    if dry_run:
        print(extract(UNRELEASED, text))
        print(f"{len(paths)} fragment(s) would be folded", file=sys.stderr)
        return 0
    CHANGELOG.write_text(text, encoding="utf-8")
    for p in paths:
        p.unlink()
    print(f"folded {len(paths)} fragment(s) into [{UNRELEASED}]")
    return 0


def main() -> int:
    """Parse arguments and dispatch to --section, --check or --collect."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--section", metavar="VERSION", help="print the section body")
    group.add_argument("--check", metavar="VERSION", help="fail if the section is missing")
    group.add_argument("--collect", action="store_true", help="fold changes/*.md into [Unreleased]")
    parser.add_argument(
        "--dry-run", action="store_true", help="with --collect: print, write nothing"
    )
    args = parser.parse_args()

    if args.collect:
        return collect(dry_run=args.dry_run)
    if args.check:
        return check(args.check)

    body = extract(args.section)
    if not body:
        print(f"no '## [{args.section}]' section in docs/CHANGELOG.md", file=sys.stderr)
        return 1
    print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

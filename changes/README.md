# Pending changelog entries

Each PR adds one Markdown file here instead of editing `docs/CHANGELOG.md`. When every PR
appended to the same `## [Unreleased]` lines, each merge put the rest of the queue in conflict.
Separate files cannot collide.

Name the file after the branch or the change, for example `changes/image-generation.md`, and
use the changelog's own group headings:

```markdown
### Added
- **What was wrong or missing, in one sentence.** What changed, and where to read more.
```

A file may hold several groups (`### Added`, `### Changed`, `### Fixed`, ...). Text before
the first heading, or a heading with nothing under it, fails CI.

Cutting a release folds every file into `## [Unreleased]` and deletes it:

```bash
python scripts/changelog.py --collect --dry-run   # what the section will say
python scripts/changelog.py --collect
```

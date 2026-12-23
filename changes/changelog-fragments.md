### Changed
- **Every merge put the rest of the PR queue in conflict over `docs/CHANGELOG.md`.** A PR now adds
  its entry as a file under `changes/` instead, and `scripts/changelog.py --collect` folds those
  files into `## [Unreleased]` when a release is cut. CI rejects a fragment the release could not
  fold. See `changes/README.md`.

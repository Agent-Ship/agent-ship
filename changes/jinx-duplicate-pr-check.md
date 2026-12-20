### Added
- **Duplicate PRs from parallel agent sessions went unnoticed until review.** A `jinx` workflow
  now compares each new PR with the open ones and comments once when it finds a likely duplicate,
  with the reasons. The `agentship-pr` skill runs `jinx precheck` before opening.

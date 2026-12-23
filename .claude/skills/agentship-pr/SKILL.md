---
name: agentship-pr
description: >-
  Open a pull request against AgentShip — the gate to run, what the commit message and PR
  body must explain, and the branch rules. Use when asked to "open a PR", "raise a PR",
  "push this as a PR", or when finishing a change that is ready to land.
---

# Opening a pull request

## Branch first

`main` is protected and pushing to it directly is blocked. **Branch before committing** —
`feat/`, `fix/`, `chore/`, `docs/`, `refactor/`.

**One commit per PR, and branch from `origin/main`.** PRs are squash-merged, so `main` gets one
commit either way — a multi-commit branch buys nothing and costs review clarity, because the
commits a reviewer sees no longer match the diff they read.

- Fixing CI or review feedback → `git commit --amend` and `git push --force-with-lease`. Not a
  second commit. (Plain `--force` is forbidden.)
- Base branch moved → `git rebase origin/main`. Not `git merge origin/main`.
- Never branch off another feature branch. PR #69 was based on `fix/recover-voice-fixes` and
  arrived carrying eleven commits: seven inherited, a stacked CI fix, and a merge commit from
  resolving a CHANGELOG conflict the wrong way.

Two further traps that have cost real time here:

- **`git branch X` creates without switching.** Commits then land on the branch you were
  already on, and the push is a silent no-op. Use `git switch -c`.
- **PRs are squash-merged**, so after a merge your local branch's commits are no longer
  ancestors of `main`. A later `pull --rebase` tries to replay work that is already upstream
  and conflicts. Branch fresh from `origin/main` instead of rebasing a merged branch.

## The gate

Run all four, and **check exit codes, not output**:

```bash
make test                              # the suite
ruff check .                           # lint
ruff format --check .                  # formatting
agentship verify --agents-dir <dir>    # no over-claims
```

Piping any of these into `tail` or `grep` makes the pipeline return *that* command's status,
not ruff's. A formatting failure was committed here while the gate reported clean, for exactly
that reason. Run them bare, or check `$?` explicitly.

Docs changes additionally need `mkdocs build --strict` — it fails on a dead internal link.

## What the commit message has to do

Explain **why**, and what the broken behaviour looked like from outside. The history here is
the project's best asset for understanding a decision months later; a message that only
restates the diff wastes it.

For a fix, lead with the symptom a user would have reported:

> *"Voice failed: timed out opening the voice socket."*
>
> The route closed before calling `accept()`. That is not a WebSocket close — Starlette
> answers the handshake with a bare HTTP 403 and discards the code…

Conventional commit titles, because release notes are assembled from them: `feat(p07):`,
`fix(service):`, `docs:`, `chore:`.

**Never add `Co-Authored-By` or "Generated with" trailers.**

## What the PR body has to do

The template asks for three things. The second is the one people skip and the one that matters:

- **What changed, and why.**
- **How it was verified** — not "tests pass". What you *drove*: the request you made, the close
  code you observed, the span tree you printed, the screenshot you took. Several defects here
  held passing tests for weeks while broken in use.
- **Anything deliberately left undone** — known gaps and follow-ups. A limitation stated and
  marked `xfail` is a known limitation; the same limitation unstated is a bug waiting to be
  rediscovered.

**Every PR body carries the same parts, in this order:**

1. **TLDR** — one or two sentences a non-specialist could repeat. What the product does now,
   or what stopped breaking.
2. **Summary** — bullet points, one change each, plain English. Say what the behaviour is,
   not which file it lives in; class and module names only where the reader needs them.
3. **Why** — what was wrong before, as someone outside would have seen it.
4. **Mermaid diagram** — whenever the change is a flow, a lifecycle, or components wired
   together: one small diagram of what changed. Skip it for a change a diagram cannot explain
   (a config fix, a rename); never force one.
5. **Testing steps** — numbered and reproducible: what you ran or clicked, what you expected,
   what you saw. Screenshots or recordings embedded for anything visible — traces, UI,
   playback. "Tests pass" is not a testing step.
6. **Resource links** — everything a reviewer might open: related PRs, issues, traces,
   dashboards, docs.

Plain English throughout: short sentences, no jargon a new team member would have to look up,
and any term that is unavoidable glossed in a few words.

**Link the issue by name, not just number.** `Closes #52 — *Nothing in the repo says how to
file a bug, get help, or open a PR*`. A bare `Closes #52` means nothing in a notification, a
changelog, or a list of merged PRs six months from now — and naming it also catches the case
where you linked the wrong issue.

**The link only works if the PR targets the default branch.** `Closes #53` on a PR based on
another branch — a stacked PR — is treated as plain text and silently ignored. No error, no
warning, and the issue shows no link. If you stack a PR, either base it on `main` anyway and
let the diff narrow when the parent merges, or retarget it before asking anyone to look.

Confirm rather than assume the keyword took:

```bash
gh api graphql -f query='{repository(owner:"Agent-Ship",name:"agent-ship"){
  pullRequest(number:NN){closingIssuesReferences(first:5){nodes{number title}}}}}'
```

Write each part the way you would explain the change to someone, not as a filled-in form:
specifics over hedging.

Add the changelog entry as a new file under `changes/` (format in `changes/README.md`), not as an
edit to `docs/CHANGELOG.md`. Every open PR appending to the same `## [Unreleased]` lines put the
whole queue in conflict after each merge. The release folds the files into that section, which
*is* the next release's scope, so a missing entry means the work ships unannounced.

## Label it

**Same two axes as an issue, applied to the PR too** — `--label` on `gh pr create`, not as an
afterthought:

- `type:` — bug · feature · docs · chore. This is not a judgement call: it is whatever the
  conventional-commit prefix already says. `fix(voice):` is `type:bug` and `area:voice`.
- `area:` — core · langgraph · voice · service · observability · cli · demo. Studio lives in
  `agentship-service`, so a Studio change is `area:service`.
- `release` as well, on a version bump or the release plumbing.

This was missed on thirty-odd PRs because the skill did not ask for it, which is the only
reason a mechanical step gets skipped. The labels are what make `gh pr list --label area:voice`
answer "what have we changed about voice", and without them that history is only greppable by
title.

Use the `type:` vocabulary, never GitHub's stock `bug` / `documentation` / `enhancement`. Those
exist because they ship with a new repo, and a repo with both has two names for one thing and
neither filter returns everything.

## Check the queue first

Parallel agent sessions open PRs into the same queue, and one that repeats an open PR costs a
review before anyone notices. Before opening, run [Jinx](https://github.com/ReviewDebtZero/rd0-jinx)
against the open PRs:

```bash
pip install rd0-jinx
jinx precheck --base origin/main --issue NN --exit-code
```

Exit code 1 means a likely duplicate: stop, and comment on the PR it names instead of opening a
new one. A stacked PR checks against its parent branch with `--base`. The `jinx` workflow runs
the same check on every new PR and leaves one comment; it never blocks a merge.

## After opening

Watch CI to completion (`gh pr checks <n> --watch`) and report the result honestly. Do not
describe a PR as ready while checks are pending or red.

Do not merge. Merging is the maintainer's call.

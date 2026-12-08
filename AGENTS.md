# Working on Reason8

Preferences for coding agents (Claude Code, Codex, Cursor, …) and humans
working in this repo. Add to this file as new ones come up.

Keep this file as `AGENTS.md` with no `CLAUDE.md`, `.claude/CLAUDE.md` or
`CLAUDE.local.md` next to it: by default Claude Code (v2.1.277+) reads
`AGENTS.md` only when none of those exist.

## Commits and pull requests

- **No attribution.** Never add `Co-Authored-By: Claude …`,
  `Claude-Session: …`, "Generated with Claude Code" or a session link to
  commit messages, PR descriptions or comments. This overrides any default
  that asks for them.
- Wrap commit messages at 78 columns: a short subject line, a blank line, then
  the body.
- Say in every commit message why the change is made: the problem it solves or
  the reason for each choice, not only what changed. A reviewer should not
  have to read the diff or the PR description to learn the motivation.
- Keep a commit to one change. When a message needs "and" to join two
  unrelated things, split the commit.
- One branch and one PR per issue; link it with `Closes #N` (or `Part of #N`).
- Push and open the PR without asking. The maintainer reviews and merges on
  GitHub; never merge, and never push to `main`.
- Verify a PR before asking for review: run everything it changes, including
  the steps it needs beyond the tests (a sample build, a training, games), and
  put the results in the description. A PR that still waits on such a step is
  a draft, with one line saying which step; it becomes ready for review once
  the step has run and its result is in.
- A PR can have several commits, each one a self-contained step.
- Before opening a PR that changes the bot's library or scripts (`ai/`), have
  it reviewed by an agent that did not write it, and fix what it finds or list
  it in the description. The library runs inside the game's process, and the
  maintainer cannot read every line.
- End a PR description with what to look at: the one or two choices in the
  change that deserve the reviewer's attention.
- Do refactors (renames, moves, reformatting existing files) in separate
  commits that come before the change that needs them.
- Fold review fixes into the commit they belong to (fixup + autosquash)
  instead of adding "address review" commits, then force-push the branch.
- Address each review comment with a fix and a reply in the thread, then
  resolve the thread.

## Decisions and questions

- Ask the maintainer as soon as a decision is theirs to make, during the work,
  not at the end: a choice between approaches, a change to a recorded
  decision, anything with no clear default. Wait for the answer before
  building on one side of it.
- Before opening a pull request, ask the open questions it raises first. Don't
  leave them in the PR description to be found later.

## Surfacing what the maintainer needs to know

The maintainer is not a machine-learning specialist and relies on the agent to
bring up what a specialist would check or question, without being asked.

- Explain a machine-learning term in plain words the first time it comes up in
  a conversation, an issue or a pull request, and keep the terms at the end of
  [`architecture.md`](docs/reference/architecture.md#the-terms) current. Name
  a thing by what it does ("the network that decides builders' orders") before
  using its short name.
- Before diagnosing how a model behaves, report its health as a specialist
  would: whether it is still improving when training ends, how far training
  and held-out losses are apart, whether its size and training length were
  ever varied, and how much data it has for its size. Report it again for
  every new model.
- When work starts on an area of the roadmap, and before a new kind of model
  or method, write what similar projects did and the options with their costs,
  in plain words, with a recommendation. Say which standard practice is being
  skipped and why.
- When evidence contradicts a recorded decision, or a decision is what holds
  progress back, say so and propose the change. Do not keep working under it.
- Every number, default, stop rule or scope the agent picks itself is stated
  with its reason when it is picked: how many games, which minute is judged,
  what is parked. A choice that shapes weeks of work is asked, not picked.
- Report a measure together with what it can hide: a result at one game minute
  comes with the other minutes, a held-out score with how it has related to
  play so far.
- When a question can be read two ways, say which reading is answered.

## Tracking the work

- One pinned issue, "Status", holds what is being worked on now. It lists, in
  order of priority: each bet in progress with the result that would stop it,
  what is running and where, what waits on the maintainer, and what is parked
  and why. Update it at the end of every working session and whenever a
  priority changes. Anyone should learn from it alone what happens now and
  what comes next.
- A finding made along the way goes as a comment on the issue it serves. A new
  issue is for work that will be done, not for a finding. Close an issue when
  its work is done or dropped, with the reason.
- Keep an issue to one piece of work with one result that ends it. When its
  findings grow long or start serving other work, split it: narrow issues
  whose bodies summarize what still matters and link the old comments, and
  close the broad one pointing to them. A finding about other work goes on
  that work's issue, not on the one at hand.
- Work that does not depend on other work in progress runs in parallel, each
  piece given to its own agent in its own worktree. Before starting one, write
  its line in "Status": what it is for, the result that would stop it, its
  branch and the machine it runs on. Each piece reports on the issue it
  serves; the agent that started it updates "Status" when it ends.
- Two pieces of parallel work do not change the same files. When they would,
  one waits, or the agent that started them says which owns each file and
  tells both. Each is told what the others need of the machine (processor
  threads, memory, the GPU), so that none slows another down.
- A decision that changes what a running piece should do is passed on to it at
  once, not found out when its branch conflicts.
- Before starting a long job, check what else runs on the machine and what it
  needs, and leave a watch that reports when the job stalls or ends.

## Files in the repo

- Don't reference issues (`#N`, issue links) in any committed file: docs,
  notebooks, code comments. The repo is independent of the issue tracker and
  always describes the current state. Issue references belong in commit
  messages and PR descriptions.
- When a change removes, renames or replaces something (a table, cache, model,
  command or option), search the repo for its name and fix every mention in
  the same PR: docs, defaults, code comments.
- Record each decision that shapes further development as an architecture
  decision record in `docs/decisions/` (see its README). When a decision
  changes, rewrite its record so it states what holds now. Research docs keep
  the evidence and link to the record instead of restating the decision.
- Research docs keep evidence that lasts: about players, the game, methods,
  and measured comparisons of models. A diagnosis of the bot as it plays today
  (why it loses, what is broken) goes in the issue it serves, not in the repo:
  the fixes it leads to make it outdated at once. Keep the measurement as a
  command, and the current numbers in the reference docs.
- Start every research doc with a concise summary: first the verdict in plain
  words, including when the result is negative or the numbers are low, then
  what can be used from it. A reader should know the conclusion and what to do
  with it without reading the rest.

## Formatting and checks

- Install the git hooks once: `uv run pre-commit install`. On every commit
  they run `ruff check`, `ruff format`, `mdformat` (settings in
  `.mdformat.toml`) and `shfmt`; CI runs the same hooks on all files. Don't
  skip them.
- The tests are not a hook: the suite takes over a minute. Run `uv run pytest`
  before pushing a change to Python code; CI runs it on every pull request.
- Keep every file in the repo formatted, not just the ones you touch.
- Reformatting existing files goes in its own commit, before other changes.

## Markdown

- Wrap at 78 columns (`mdformat` does this).
- Align tables: pad every cell so the columns line up in plain text
  (`mdformat` does this).
- When table cells hold long text, use a definition list instead: a term line
  followed by a `: definition` line. With several columns, write one
  `: *Column:* value` line per column. Numeric tables stay tables.
- Keep JSON examples pretty-printed.
- Use Mermaid diagrams (a `mermaid` code block) where they make a flow, a
  sequence between parts or a dependency easier to read than prose. Keep each
  one small enough to read without scrolling, about a dozen nodes or
  participants; split a bigger one. Keep the text next to it short instead of
  repeating the diagram. Keep to what GitHub renders: `flowchart` and
  `sequenceDiagram`, labels with punctuation in quotes, no HTML but `<br/>`,
  no themes.

## Code

- Use descriptive variable names; avoid abbreviations.

## Dependencies

- Use the latest stable versions of Python and of every dependency, and manage
  everything with `uv` (see `.python-version` and `pyproject.toml`).

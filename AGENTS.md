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
- Push and open a PR for verified, decision-aligned changes without asking.
  Speculative experiments stay on branches and issues until their stop rule
  passes. The maintainer reviews and merges on GitHub; never merge, and never
  push to `main`.
- Verify a PR before asking for review: run everything it changes, including
  the steps it needs beyond the tests (a sample build, a training, games), and
  put the results in the description in plain English. Skip generic `pytest`
  and `pre-commit` lines (CI already reports those). A PR that still waits on
  a verification step is a draft, with one line saying which step; it becomes
  ready for review once the step has run and its result is in.
- A PR can have several commits, each one a self-contained step. Keep each
  changed module focused on one concern instead of growing one file past about
  1,000 lines; extract helpers or split refactors into earlier commits so the
  diff stays reviewable.
- Make a PR description show the change in practice:
  - For a PR adding a command, tool or visible behavior, include a real
    command and its actual output.
  - For a large PR (over 500 lines), state where the lines live (production
    code, tests, data or fixtures).
  - End with "What to look at": link the exact file, function and line range
    for each choice that deserves the reviewer's eye, and say *why* (the
    trade-off or risk they are signing off on).
- **No churn in ready PRs.** Before marking a PR ready for review, squash
  fixups, self-corrections, and pre-review agent fixes into the commits they
  belong to so the reviewer never has to read code that a later commit in the
  same PR rewrites.
- Before opening a PR that changes the bot's library or scripts (`ai/`), have
  it reviewed by an agent that did not write it, and fix what it finds or list
  it in the description. The library runs inside the game's process, and the
  maintainer cannot read every line.
- Before asking for a review of C++ in `ai/native/`, or of code that checks or
  scores games, go through @docs/reference/recoil-traps.md for that side.
- A review comes from a different model than the one that wrote the change:
  the same model shares the author's blind spots. Passing checks do not
  replace it.
- A change to documentation alone is not sent to another model for review. The
  maintainer reads it as written.
- Say in every PR description which model wrote the change and which model
  reviewed it, each with its effort setting, or that nobody reviewed it. Write
  it as one plain line, such as `Written by <model>, reviewed by <model>.`
  This line is the one exception to the rule against attribution above.
- Do refactors (renames, moves, reformatting existing files) in separate
  commits that come before the change that needs them.
- Address each review comment with a fix and a reply in the thread, then
  resolve the thread. Small review fixes can be normal follow-up commits
  unless the maintainer asks for a squashed history.

## Decisions and questions

- The maintainer decides what the bot should do and what it may cost: the
  goals, the roadmap's phases and exit gates, the recorded decisions, how a
  good player behaves, and spending beyond the stated budgets. Ask as soon as
  such a decision comes up, during the work, not at the end, and wait for the
  answer before building on one side of it.
- The agent decides the method: which model, inputs, training setup, measure
  and experiment come next. Pick one, state the reason and the options passed
  over, and carry on. Do not hand the maintainer a choice between methods they
  cannot judge.
- Treat a suggestion from the maintainer about method as a hypothesis. Check
  it against the evidence before building on it, and say so when the evidence
  or standard practice is against it.
- Change a recommendation only for new evidence or a new argument, and say
  which. Being questioned is not a reason to reverse it.
- Before opening a pull request, ask the open questions it raises first. Don't
  leave them in the PR description to be found later.
- A choice put to the maintainer states, for each option, how long it takes,
  what compute it needs and which other work waits for it. Say what an
  estimate rests on.

## The bot is the player

- Reason8 plays as a player does: it picks units, places, targets and areas
  and gives commands. Units and factories carry them out; they do not ask,
  choose or decide. Write it that way ("the player orders an area reclaim",
  not "the builder asks for the next wreck"), and design samples and answers
  the same way.
- Add no hand-written rules for how to play: no caps, timers, fixed radii or
  "send the army there". When the bot plays badly, find the input the model
  lacks or the answer it cannot give, and train it. Only limits that keep the
  bot human-like and what the engine does not allow stay in code.
- Before coding a change to `ai/`, check whether it adds a fixed radius,
  timer, cap or target exclusion to live play. If it does, ask the maintainer
  first instead of building it.
- A throwaway rule may prove a cause and set the result a learned version has
  to reach. It is never merged.

## Surfacing what the maintainer needs to know

The maintainer is not a machine-learning specialist and relies on the agent to
bring up what a specialist would check or question, without being asked.

- Explain a machine-learning term in plain words the first time it comes up in
  a conversation, an issue or a pull request. Keep the section "The terms" in
  @docs/reference/architecture.md current. Name a thing by what it does ("the
  network that decides builders' orders") before using its short name.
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

## Compute, experiments and two-host discipline

Follow @docs/reference/machines.md for host resource budgets, job routing
across the RTX 4090 and RTX 5080 machines, and the four-tier fast-fail
evaluation funnel.

- **Budget before running.** Before launching > 15 minutes of GPU training, a
  dataset/sample rebuild or > 5 headless games, state five lines in the issue
  or conversation: *hypothesis*, *change*, *baseline*, *pass/fail stop rule*,
  and *expected runtime / RAM / VRAM*.
- **Name the decision first.** Before an experiment, write which failure in
  the bot's play it targets and what will be done next under each outcome.
  When every outcome leads to the same next step, do not run it.
- **A stop rule ends the experiment, not the work.** When one fails, write
  what it rules out and start the next option toward the phase's exit gate.
  After two failed experiments on one bottleneck, check again that it is the
  bottleneck and that the approach can reach the gate before running a third.
- **Screen cheaply first.** Test new features and architectures on a fast dev
  slice (e.g. 600 games, 3 epochs) and a 1-game `bot check --state` before
  full-dataset or multi-seed trainings, and run Tier 1–2 screening (scenarios
  and 10-minute games) before a full 20-game confirmation.
- **Validate conditional heads on their trigger slice and spread.** Before a
  GPU run longer than 15 minutes or exporting a model for live play, score
  every conditionally invoked head strictly on the held-out rows where it
  fires in live play (such as camera destination when jumping, unit selection
  when switching, drag vector on drags, and unit type on production) and
  compare predicted versus human magnitude and spread (drag length, group
  size, camera jump rate) instead of relying on aggregate loss alone.
- **Run a Game-1 distribution diff before scaling.** After the first live game
  of a new model or input contract, compare its live gesture and economy
  distributions against human replays (camera jump rate and same-cell
  collapses, combat group sizes, buildings per drag, shift share by action,
  longest repeated-action streak, duplicate builds within 30 s, queue wipes
  after builds, opening unit mix, and early metal or energy stalls) before
  launching multi-game benchmarks or another full training run.
- **Measure before fixing.** When the bot's inputs or behaviour differ from
  what it was trained on, first measure what the difference changes in its
  decisions, with a line named beforehand. Write code only for what crosses
  the line; record the rest. A passed review is no reason to keep a change the
  measurement has made unnecessary.
- **Stop at twice the estimate.** When a change reaches twice the lines or
  review rounds it was expected to take, stop and ask again whether it is
  needed and whether a plainer way exists, before repairing it further.
- **Respect the noise floor.** Do not treat a change smaller than the
  evaluation noise floor (×1.10 at 10:00 or ×1.38 at 20:00 in 20 games) as a
  win, and do not chase small (< 2 point) offline replay-accuracy gains
  without a concrete in-game failure mechanism.
- **Stay in the active roadmap phase.** See the Roadmap section of @README.md
  for the exit gates. Do not build a later phase's polish (extra team rules,
  lobby etiquette) or bulk re-simulate thousands more replays while the
  current phase's exit gate is unmet.
- **Use both hosts cleanly.** Check running jobs (`nvidia-smi`, `free -h`)
  first, leave at least 8 GB RAM free, run 2-seed trainings in parallel across
  the two GPUs, size headless concurrency to available RAM
  (`floor((MemAvailable_GB - 8) / 6.5)`: 6–7 on the 56 GB host, 3–4 on the 32
  GB host), and transfer large caches over LAN `rsync` rather than
  round-tripping through S3.

## Tracking the work

- Start every piece of work from the current `origin/main`: fetch, branch from
  it, and read this file and the roadmap from it. A checkout left behind shows
  an old phase and old rules.
- One pinned issue, "Status", holds the short, trimmable milestone-level view:
  active bets with their stop rules, what long jobs are running and where,
  what waits on the maintainer, and what is temporarily parked and why. Update
  it when a bet starts, changes priority or finishes — not on every minor
  sub-task — so parallel agents do not overwrite each other.
- Before commenting on an issue, check that the update directly serves its
  title and closing condition. Never reuse a broad or older issue as a log for
  a new bet or unrelated experiment; open a focused issue for each distinct
  piece of work with one result that ends it.
- Record ruled-out ideas and negative experiments in
  `docs/research/ruled-out.md` (with the hypothesis, measured result, and what
  would reopen them) instead of piling them into open issues or growing
  "Status". Close an issue when its work is done or dropped, with the reason.
- Write issue comments, PR descriptions and docs in plain English with the
  verdict first: what was found, what to do next, and any risk that could
  change that decision. Reasons and evidence follow, most important first, so
  that a reader can stop at any point.
- Put long raw metrics and per-game tables in issue comments and PR
  descriptions into a collapsed block below the verdict:
  `<details><summary>Per-game results, 48 games</summary>`, a blank line, the
  table, a blank line, `</details>`. The summary line names what the block
  holds. Keep every raw number: collapse them, never drop them.
- Split an issue as soon as it branches into more than one independent bet or
  its findings start serving other work: open narrow issues whose bodies
  summarize only what still matters and link the old thread, then close the
  broad issue pointing to them. A finding about other work goes on that work's
  issue, not on the one at hand.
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
- When a host fails to wake or becomes unreachable for queued work, verify it
  immediately with `ping` and `ssh`, surface it on the first line of the next
  reply with `[ACTION NEEDED]`, and list it under "Waiting on maintainer" in
  Status.
- Start chat updates with explicit top-line tags whenever something important
  happens so the maintainer can scan without reading every detail:
  `[ACTION NEEDED]` (outage, blocker, approval, or review), `[ALERT]`
  (unexpected failure, regression, or stall), and `[DECISION]` (a non-trivial
  choice the agent made on its own, with a one-line reason).

## Files in the repo

- Don't reference issues (`#N`, issue links) in any committed file: docs,
  notebooks, code comments. The repo is independent of the issue tracker and
  always describes the current state. Issue references belong in commit
  messages and PR descriptions.
- When a change removes, renames or replaces something (a table, cache, model,
  command or option), search the repo for its name and fix every mention in
  the same PR: docs, defaults, code comments.
- Record cross-cutting architectural decisions in `docs/decisions/` (see its
  README); keep tactical rules and minor feature details in `docs/reference/`.
  Never renumber existing decision records. When a decision changes, rewrite
  its record so it states what holds now. Research docs keep the evidence and
  link to the record instead of restating the decision.
- Keep current headline numbers only in @docs/reference/evaluation.md and use
  @docs/README.md for the plain-English player summary. Detailed game-by-game
  bug diagnoses still belong on the issue they serve. Update @docs/README.md
  only when a roadmap phase or major bottleneck changes.
- Start every research doc with a concise summary: first the verdict in plain
  words, including when the result is negative or the numbers are low, then
  what can be used from it. A reader should know the conclusion and what to do
  with it without reading the rest.
- A reference doc is for a person to read. It says what a part does, what it
  accepts or refuses and what a reader needs to run or check it. How the code
  gets there stays in comments next to the code: search limits, the order of
  its steps, the cases its tests cover. Measurements that led to a rule go to
  a research doc or the issue. Keep a paragraph to one point and about eight
  lines.

## Formatting and checks

- Install the git hooks once: `uv run pre-commit install`. On every commit
  they run `ruff check`, `ruff format`, `mdformat` (settings in
  `.mdformat.toml`) and `shfmt`; CI runs the same hooks on all files. Don't
  skip them.
- The tests are not a hook: the suite takes over a minute. Run `uv run pytest`
  before pushing a change to Python code; CI runs it on every pull request.
- Format every file you touch; CI runs the hooks across the whole repo, so do
  not reformat unrelated files in feature PRs.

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

- Name values for their role and unit. Choose verbs that tell the reader what
  happens, such as `read`, `choose`, `queue` and `send`. Avoid abbreviations
  except for familiar terms and coordinates.
- Put the main operation before its private helpers where the language allows.
  Use early returns and `continue` to keep the usual path clear. Extract a
  helper when its name can explain a decision.
- Give outcomes distinct names when callers must react differently. Keep
  inline conditionals simple. Cover each case of a closed set explicitly so a
  new case cannot silently inherit another case's behavior.
- Keep fields named until a file, table or external interface requires a fixed
  order. Define that order once. Label flags, offsets and arguments that a
  reader could easily swap. Check agreement across languages with independent
  examples.
- Use comments to explain reasons, exceptions and compatibility constraints.
  Say which component makes a decision and where an offline approximation
  differs from live play. Keep those explanations current.
- When calls and expressions wrap, align equivalent parts. Prefer one
  substantial argument or step per line. Keep short key-value pairs together.
  Follow the language's formatter and local conventions.
- Write tests as carefully as production code. Name the guarantee, show what
  varies and check observable results. Use small substitutes at external
  boundaries. Check that a plausible wrong result would fail the test.
- Report the failed operation and the affected resource. Preserve distinctions
  that change recovery. Share duplicated logic only when callers follow the
  same rule.
- Declare what is specific to one part in that part, once: what a step is made
  from, the files it writes, the command that runs it. Shared code asks for it
  through a small interface and keeps no list of the parts it serves. When
  adding a part means editing shared code in several places, add the interface
  first.
- When order affects a decision, a file or a test, define the order and how to
  break ties. Do not rely on the iteration order of Python sets or C++
  unordered containers. Prefer immutable values when the data should stay
  fixed.
- Keep lambdas short. Give a multi-step decision a named function when the
  name makes the caller easier to read. In hot loops, avoid repeated
  allocations and defer formatting until a message will be used.
- Prefer a standard library operation that names the intent over hand-written
  indexing and bookkeeping. Use features supported by every runtime or
  compiler that runs the code. Keep a plain loop when it shows the order of
  effects or the stopping condition more clearly.
- Follow ADR 0022 in
  @docs/decisions/0022-compute-what-teams-knew-with-duckdb-sql.md for replay
  analysis and training samples, including offline experiments. Use DuckDB SQL
  for ownership, history and observations across many frames. Reuse existing
  views and keep queries in plain `.sql` files. Keep ordered gestures, sample
  layout, model training and single-moment checks in Python. When replacing an
  existing calculation, compare rows on saved games and explain any
  differences.

### Python

- Target the project's Python version. Keep the remote job helper compatible
  with Python 3.12 and its standard library. Declare type aliases with `type`
  and generic parameters on the function or class that uses them.
- For records with fixed fields, prefer frozen dataclasses. Make easily
  confused fields keyword-only. Use `match` when the shape of the data or a
  combination of values decides which case applies.
- Use `itertools.pairwise` for adjacent pairs and `itertools.batched` for
  fixed-size groups. Say whether a short final batch is valid. When inputs
  must have the same length, use `zip(..., strict=True)`. Keep array slices
  when they preserve a view or enable a vectorized operation.
- Prefer f-strings for interpolating values. Keep lazy formatting for log
  messages. When a method chain wraps, align the calls inside parentheses, one
  step per line. Use `_` for deliberately unused values. Keep parameter names
  that callers use as keywords.
- Raise and catch the most specific exception that fits. When translating an
  exception, preserve the cause with `raise ... from error`. In tests, use the
  specific exception type or match the part of the message that distinguishes
  the expected failure.
- Compare arrays, tensors and tables with the library's test assertions so
  failures show where the values differ. Use exact comparisons for discrete
  values and choose tolerances deliberately for floating-point results.

### C++

- Target C++20. Use `contains` for membership in maps and sets, and
  `starts_with` and `ends_with` for string boundaries. Prefer ranges
  algorithms for whole containers. When sorting by a field, use a projection
  and preserve the intended tie order.
- For borrowed inputs, use `std::span` for contiguous elements and
  `std::string_view` for text. Keep the owner alive for the lifetime of the
  view. Use RAII for owned resources. Respect the engine's ownership rules.
- Use `std::optional` for a result that can be absent, scoped enums for closed
  sets and `constexpr` for compile-time constants. Use structured bindings to
  name parts of a result and designated initializers to label easily confused
  fields.
- Use `auto` when the initializer makes the type clear. Spell out types when
  width, signedness or a conversion matters. Keep references and `const`
  explicit. Omit the names of unused parameters in definitions.
- In an exhaustive enum switch, list every enumerator and omit `default` so
  the compiler can flag new cases. When invalid values need a fallback, put it
  after the switch. Keep a trailing comma in multiline enum declarations.
- When an expression wraps, put binary operators at the start of continuation
  lines. Align the `?` and `:` of a wrapped conditional.

## Dependencies

- Use the latest stable versions of Python and of every dependency, and manage
  everything with `uv` (see `.python-version` and `pyproject.toml`).

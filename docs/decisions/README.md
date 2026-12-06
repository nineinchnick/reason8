# Decisions

Decisions that shape further development, one file each, from the most
fundamental to the most specific
([ADR 0001](0001-record-decisions-as-adrs.md)). Each record says what is
decided, why, and what follows from it; the measurements and research behind
it stay in the other docs and are linked from the record.

Each record states the decision as it holds today. To change a decision,
rewrite its record and say in the commit what changed and why. To add one,
copy [`template.md`](template.md) to `NNNN-short-title.md` with the next free
number and add it to the list below, under its heading.

## Project

- [0001. Record decisions as ADRs](0001-record-decisions-as-adrs.md)
- [0002. License the project GPL-2.0-or-later](0002-license-the-project-gpl-2-0-or-later.md)

## Goal

- [0003. Set the goal: a challenging player of its own, judged in the game](0003-set-the-goal-and-judge-it-in-the-game.md)
- [0004. Play under human-like limits](0004-play-under-human-like-limits.md)

## Learning

- [0005. Start from human replays, then learn to win by playing](0005-start-from-human-replays-then-learn-by-playing.md)
- [0006. One policy decides what, where and on what](0006-one-policy-decides-what-where-and-on-what.md)
- [0007. Play trees that decide each builder's next order, until the policy plays better](0007-play-trees-that-decide-each-builders-next-order.md)
- [0021. Fit the model first, then look for the cheapest cause of a failure](0021-look-for-the-cheapest-cause-before-changing-the-model.md)

## The bot

- [0008. Build on BARb's library and give our own orders](0008-build-on-barbs-library-and-give-our-own-orders.md)
- [0017. Answer threats with a first army model](0017-answer-threats-with-a-first-army-model.md)
- [0018. Ping the team about big fights on the map](0018-ping-the-team-about-big-fights.md)
- [0019. Report what the bot did through an event file; keep the engine log for people](0019-report-through-an-event-file.md)
- [0022. Share second-tier builders and pay for them as players do](0022-share-second-tier-builders-and-pay-for-them.md)

## Data

- [0009. Learn from recent ranked 8v8 games on three maps, across patches](0009-choose-the-games-to-learn-from.md)
- [0010. Download in a fixed order, keep the data in a private bucket by day](0010-download-and-store-the-data.md)
- [0011. Parse replays into tables, the one copy every pass reads](0011-parse-replays-into-tables.md)
- [0012. Re-simulate replays headlessly for game state](0012-re-simulate-replays-headlessly-for-game-state.md)
- [0013. Re-simulate replays in bulk on spot instances fed by a queue](0013-re-simulate-in-bulk-on-spot-instances.md)
- [0014. Take positions from BAR's map metadata](0014-take-positions-from-the-map-metadata.md)
- [0015. Learn from orders joined with the state just before them](0015-learn-from-orders-joined-with-the-state-before-them.md)
- [0023. Compute what teams knew at many moments with DuckDB SQL](0023-compute-what-teams-knew-with-duckdb-sql.md)

## Evaluation

- [0016. Evaluate on held-out games, split by match, one step per decision](0016-evaluate-on-held-out-games.md)
- [0020. Check fixed situations with scripted scenarios](0020-check-fixed-situations-with-scripted-scenarios.md)

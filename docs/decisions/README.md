# Decisions

Decisions that shape further development, one file each, from the most
fundamental to the most specific
([ADR 0001](0001-record-decisions-as-adrs.md)). Each record says what is
decided, why, and what follows from it; the measurements and research behind
it stay in the other docs and are linked from the record.

Each record states the decision as it holds today. To change a decision,
rewrite its record and say in the commit what changed and why. To add one,
copy [`template.md`](template.md) to `NNNN-short-title.md` with the next free
number and add it to the list below, which is in the same order.

- [0001. Record decisions as ADRs](0001-record-decisions-as-adrs.md)
- [0002. License the project GPL-2.0-or-later](0002-license-the-project-gpl-2-0-or-later.md)
- [0003. Set the goal: a challenging player of its own, judged in the game](0003-set-the-goal-and-judge-it-in-the-game.md)
- [0004. Play under human-like limits](0004-play-under-human-like-limits.md)
- [0005. Start from human replays, then learn to win by playing](0005-start-from-human-replays-then-learn-by-playing.md)
- [0006. Next model: one neural policy that decides what, where and on what](0006-one-policy-decides-what-where-and-on-what.md)
- [0007. First model: trees that decide each builder's next order, played live](0007-play-trees-that-decide-each-builders-next-order.md)
- [0008. Build on BARb's library, give our own orders, replace it layer by layer](0008-build-on-barbs-library-and-give-our-own-orders.md)
- [0009. First training slice](0009-choose-the-games-to-learn-from.md)
- [0010. Download in a fixed order, keep the data in a private S3 bucket by day, run locally first](0010-download-and-store-the-data.md)
- [0011. Learn decisions with their context](0011-parse-replays-into-tables.md)
- [0012. Re-simulate replays headlessly for game state](0012-re-simulate-replays-headlessly-for-game-state.md)
- [0013. Re-simulate replays in bulk on spot instances fed by a queue](0013-re-simulate-in-bulk-on-spot-instances.md)
- [0014. Take positions from BAR's map metadata](0014-take-positions-from-the-map-metadata.md)
- [0015. Learn from orders joined with the state just before them](0015-learn-from-orders-joined-with-the-state-before-them.md)
- [0016. Evaluate on held-out games, one step per decision](0016-evaluate-on-held-out-games.md)
- [0017. Ship the model as generated tables in a BARb variant](0017-ship-the-model-as-tables-in-a-barb-variant.md)
- [0018. Start with team-game openings per start position](0018-start-with-team-game-openings.md)
- [0019. End openings at first contact and split games by match id](0019-end-openings-at-first-contact.md)
- [0020. Train across balance patches](0020-train-across-balance-patches.md)
- [0021. Keep openings with automation widgets and flag them](0021-keep-openings-with-automation-widgets-flagged.md)

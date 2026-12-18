"""The army's missions in the bot's own games and how each fight went.

In data-collection games the player sends the army to a main target and holds it there
until the army has met the enemy; each such mission is scored by the side's fight
during it, to learn which targets fight well. `missions` reads the missions from the bot's
event file: as the rebuilt army general will log them (`missions.logged_missions`), or, for
the games played before it, approximated from where the present general sends most of a
decision's units (`missions.approximate_missions`). `outcomes` runs the queries of ``sql``
over a game's state tables: what the side destroyed and lost at each mission, when the army
first met the enemy at the target, and what an extractor makes in the next minutes.
`baseline` fits what the situation at a mission's start alone predicts of its outcome.
"""

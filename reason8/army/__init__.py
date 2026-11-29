"""The army model of ADR 0017, trained by imitation on the army table.

`samples` turns the decision points of the army table into arrays (the threat, the team's
vector, the entities near the threat, and what the player answered); `network` is the
model; `training` fits it; `scoring` scores it on held-out games against the rules of
docs/research/army-baselines.md; `rollout` decides whole threats from the model's own
orders; `command` is ``reason8 army``. docs/research/army-model.md has the results.
"""

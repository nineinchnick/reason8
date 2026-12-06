"""The neural policy of ADR 0006, trained by imitation on the policy table.

`samples` turns the decision steps of the policy table into fixed-size arrays (the team's
vector, the strategy, the entities near the builder, and the orders of the batch with
their targets and places); `network` is the policy; `training` fits it; `scoring` scores
it on held-out games against other policies and the nearest-candidate baselines; `command` is
``reason8 policy``. docs/research/neural-policy.md has the results.
"""

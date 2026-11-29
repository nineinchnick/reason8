"""The neural policy of ADR 0006, trained by imitation on the policy table.

`samples` turns the decision steps of the policy table into fixed-size arrays (the team's
vector, the strategy, the entities near the builder, and the orders of the batch with
their targets and places); `command` is ``reason8 policy``.
"""

"""The general's forward tilt: how its shares change when each cell's score gets β times
the scale times the cell's way to the enemy (the ``front`` plane: 0 at the player's
start, 1 at the enemy's) before the shares are made again to add up to one, as the
library plays them on each class's map (`Shares` in ``ai/native/GeneralInputs.h``).

`calibrated_scale` finds the scale at which β = 2 puts a given share of the army's
metal on the enemy half (players' forward share), from the general's untilted shares:
of the whole army, or of each class (moments x classes x cells), each tilted alone and
weighed by the class's metal (`reason8.army.general.army_shares`).
"""

from __future__ import annotations

import torch

from reason8.army import general

#: Players' share of the army's metal on the enemy half that β = 2 is set to give.
PLAYERS_FORWARD = 0.10
CALIBRATED_BETA = 2


def tilted(log_shares: torch.Tensor, front: torch.Tensor, tilt: float) -> torch.Tensor:
    """Log-shares (moments x cells) with `tilt` (β times the scale) times each cell's way
    to the enemy added and normalised again; cells off the map stay at zero share."""
    return torch.log_softmax(log_shares + tilt * front, dim=-1)


def enemy_half_share(
    log_shares: torch.Tensor,
    front: torch.Tensor,
    tilt: float,
    class_metal: torch.Tensor | None = None,
) -> torch.Tensor:
    """Each moment's share of the army's metal the tilted shares put on the enemy half;
    with `class_metal`, the log-shares are each class's (module docs)."""
    if class_metal is None:
        shares = tilted(log_shares, front, tilt).exp()
    else:
        shares = general.army_shares(tilted(log_shares, front[:, None], tilt).exp(), class_metal)
    return (shares * (front > general.ENEMY_HALF)).sum(-1)


def calibrated_scale(
    log_shares: torch.Tensor,
    front: torch.Tensor,
    target: float = PLAYERS_FORWARD,
    beta: float = CALIBRATED_BETA,
    highest: float = 50.0,
    class_metal: torch.Tensor | None = None,
) -> float:
    """The scale at which β = `beta` puts `target` of the army's metal on the enemy half,
    on average over the moments: the share grows with the scale, so it is bisected."""

    def share(scale: float) -> float:
        return enemy_half_share(log_shares, front, beta * scale, class_metal).mean().item()

    low, high = 0.0, highest
    if share(low) >= target:
        return 0.0
    if share(high) < target:
        raise ValueError(f"even a scale of {highest} gives less than {target:.0%}")
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if share(middle) < target else (low, middle)
    return (low + high) / 2

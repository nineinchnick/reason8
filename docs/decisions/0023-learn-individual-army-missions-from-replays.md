# 0023. Learn individual army missions from replays

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

The army general needs to give groups of units distinct jobs. Scouts make this
concrete because their best use changes with what the enemy can field and with
what the rest of the army needs. The
[BAR AI doctrine](https://github.com/apexearth/bar-ai/blob/9584d67cee92ea01c2c4ce5c771bc7149c5b187b/docs/doctrine.md)
also describes scouting for a siege and raiding around enemy forces.

## Decision

Teach the general these jobs separately:

- **Early ground scout raid.** Fast, armed ground scouts can travel deep and
  hit enemy economy while static defences are scarce and few units can
  intercept them. The general weighs the route, exposed economy, known
  defences and interceptors. Game time informs that choice alongside what the
  team has seen.
- **Strategic reconnaissance.** As deep raids become riskier, use scouts to
  learn what the enemy has built, where its forces are and which areas need
  another look. Choose ground or air scouts based on the opposition and the
  route.
- **Spot for long-range fire.** Keep relevant enemies visible so that
  artillery, snipers, Pulsars or other long-range weapons can engage. Choose
  ground or air scouts based on which threats can reach them and where their
  sight helps the fight.

The general chooses a job and the units suited to it. Initially it chooses
from finished units available to it. Add a way to ask production for units
when mission demand can inform the build model.

Orders are part of the choice. A route with fewer waypoints or a patrol can
keep a job going with fewer orders, leaving actions per minute (APM) for other
work. Learn when extra orders pay for themselves and when the previous orders
can continue. Keep the sequence of queued waypoints when it matters for
reaching the objective.

## Consequences

Start with locked human replay annotations and the state the player could see
before each order. Keep the reviewed objective, observed orders, execution
costs and outcome visible separately. Mark uncertain evidence. An extractor
attack demonstrates an order and does not by itself establish the start of a
raid. Locations revealed afterward belong in the outcome.

Build the first two or three missions individually. Use what they share to
shape a common framework. Later, let the model propose novel missions by
combining the information and capabilities it has learned to use. Each stage
builds on working missions with evidence from play.

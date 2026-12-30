# 0021. Share second-tier builders and pay for them as players do

- **Status:** Superseded by
  [ADR 0006](0006-one-network-decides-building-and-the-army.md)
- **Date:** 2026-12-30

## Context

A team of players reaches the second tier through one teammate: the map's tech
seat builds the second-tier factory in 86% of sides, gives a builder to each
of the seven others within about five minutes, and keeps one for itself only
late. A quarter of the receivers pay for theirs, about a builder's price in
metal, mostly before the gift, and those are served sooner
([`sharing-second-tier-builders.md`](../research/sharing-second-tier-builders.md)).

The policy decides the factory from the role of its start position, an input
it has in the tables, the model and the library
([ADR 0006](0006-one-network-decides-building-and-the-army.md)): the bot in
the tech seat techs. Nothing told the other seven to wait for its builders, or
the tech seat to give them, so each bot stayed on the first tier until it
teched alone. The engine lets a bot give units and send resources to a
teammate, and the game's rules allow both.

## Decision

**Superseded by
[ADR 0006](0006-one-network-decides-building-and-the-army.md).** Under the
unified player action loop, giving units to teammates (including second-tier
builders and other shared units) is a learned player action (`SHARE_UNITS`)
executed directly with no waiting queue, rather than a hand-written sharing
rule. The original rule is retained below for historical reference only.

- **Giving.** A bot gives each second-tier builder its factories finish to a
  teammate, a bot or not, that holds no second-tier builder, has no
  second-tier factory built or being built, and has no living one from this
  bot. A teammate that paid still gets its builder while its own factory is
  being built: nothing returns its metal, and its own first builder is minutes
  away. Once that factory is finished it makes its own. The bot gives the
  first ones it makes and keeps the fifth for itself, as players keep their
  fifth or sixth; once it holds one it gives the following ones again. A
  second-tier builder is a unit that builds a second-tier extractor.
- **Replacing a lost one.** When a given builder dies or is captured, its
  receiver may get another from the same bot, under the same conditions. What
  it paid was for the lost one. It waits a minute after the first loss, and
  twice as long after each further one: a receiver that keeps losing builders
  does not take every builder the giver makes, and one that lost its only
  builder is not left without for the rest of the game. Another giver of the
  side does not wait.
- **Order.** Teammates that paid first, then those this bot has given none
  yet, then the back seats (air, the tech seats), then the nearest by start
  position. A teammate needs no request.
- **Waiting for an action.** If the automatic STOP would exceed the player's
  [action limits](0004-play-under-human-like-limits.md), one gift waits for
  the next available action. Before sending, check that the player still owns
  the constructor and choose the recipient again in the same order. A payment
  or a new factory can change who should get it. Reserve the recipient and
  start the refusal clock only when sending the gift.
- **Paying.** A bot that has no second-tier builder and never had one pays,
  once, a teammate that has started a second-tier factory: the tech seat's if
  several have, else the nearest. It pays a factory it sees, not a seat: a
  teammate in the tech seat that never techs gets nothing. A bot that is not
  paid still gives.
- **The price.** The payment is the metal cost of the builder that teammate's
  factory makes, read from the game's unit definitions while the bot plays:
  the cheapest second-tier builder of that teammate's second-tier factories,
  the least the gift can cost the giver. No amount is written into the bot, so
  a change of the game's prices needs no change here. Players send about that
  much, a median of 448 metal. The bot pays when it holds the price and 200
  metal more, the reserve players keep when they pay, and the receiver's
  storage has room for all of it.
- **Seeing a payment.** The bots of a process tell each other who paid. A
  teammate that is no bot of the process has paid when it sent at least 0.45
  of the price of the giver's builder in a second in which the giver received
  at least as much, by the engine's counters, so a player's payment counts as
  a bot's: that share lies between what players send each other at other times
  (a median of 0.43 of their payments' median) and their smaller payments (a
  quarter are below 0.70 of it). Those shares are measured against what
  players pay; under a builder much cheaper than that, more of the other
  transfers count as payments. A giver without a second-tier factory yet takes
  the price of the game's cheapest second-tier builder. In a game that taxes
  sharing the counters stay empty, and a player's payment is not seen.
- **The tech role.** When no teammate, a bot or not, starts nearest to the
  side's tech seat, the bot that starts nearest to that seat takes its role
  and position as the model's inputs, decided once for the bots of a side five
  seconds into the game. Later in the game the role does not move: a side
  whose tech seat never techs has no rule yet.
- **One tech seat.** Giving and paying are built around the first factory of a
  side; the second tech seat gets a builder like any teammate.
- **The game's rules stay the game's.** The bot gives and pays through the
  engine's commands and takes what the game does with them: a tax on shares, a
  gift or a payment the game refuses (the bot tries that teammate again a
  minute later, and gives no more after three refused gifts in a row).
- **With the model.** A bot that BARb plays, without a model, does not share.

## Consequences

- The rule is `ai/native/Sharing.h` with its tests; the game's side is
  `ai/native/SharingLive.cpp`
  ([`in-game.md`](../reference/in-game.md#sharing-second-tier-builders)).
- The event file records each gift, each gift the game did not carry out, each
  payment sent and seen, and a tech role taken
  ([`event-file.md`](../reference/event-file.md)), so games can be measured
  against players' numbers.
- The bot in the tech seat has no second-tier builder of its own until its
  fifth: its own second-tier economy starts later than without sharing, as a
  player's does.
- Seven payments of a builder's price can reach one bot early in the game. If
  the receiver does not turn them into builders sooner, the number of payers
  is what to revisit.
- The choice of the next teammate, the bookkeeping of a gift (one at a time,
  refused, tried again, given up) and the events do not depend on what is
  given: the events name the kind of unit in a field (`second_tier_builder`).
  What a builder is, which ones the giver keeps and what is paid are the rule
  of second-tier builders; another kind of unit needs its own.
- To revisit when the second tech seat still does not tech once it holds a
  builder, and when a side's tech seat is held by a teammate that does not
  tech.

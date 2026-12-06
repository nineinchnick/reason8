# How players share second-tier builders

## Summary

**One teammate techs for the whole side, gives away the first builders it
makes, and a quarter of the receivers pay for theirs.** The first second-tier
factory of a side belongs to the map's tech seat in 86% of sides. Its owner
gives a builder to each of the seven teammates within about five minutes of
the factory, back seats first, and keeps one for itself only late. A receiver
upgrades its own extractors at once.

What can be used from it:

- **Who gives.** The team with the second-tier factory, to every teammate that
  holds no second-tier builder: 87% of gifts go to such a team, and 96% of
  receivers get exactly one.
- **Which builders.** The first ones made: the first builder is given away in
  71% of cases, and the first one the giver keeps is the fifth or sixth it
  makes.
- **In what order.** The air seat and the second tech seat first, then the
  lanes, roughly the nearest first. Teammates that paid are served sooner.
- **Paying.** About a builder's price (a median of 448 metal), sent once,
  before the gift, by a team that keeps about 200 metal after it.
- **No request.** 93% of gifts follow no ping or chat of the receiver.

## Context

One player of a team builds the second-tier factory and gives a builder to
each teammate. This is how a team of players reaches the second tier, and what
the bot follows
([ADR 0021](../decisions/0021-share-second-tier-builders-and-pay-for-them.md)).
Measured on 2,097 players' games of 8 against 8 on three maps (All That
Glitters, Supreme Isthmus, Rosetta), from the units given and the resources
sent in the replays and the state of each team.

## The giver

The first second-tier factory of a side is the tech seat's in 86% of sides and
the second tech seat's (front/tech) in 12%. It is started at a median of 3.9
minutes and finished at 5.2, by a team with about 5 extractors, 16 metal/s and
310 energy/s that holds a median of 580 metal when it orders it (a quarter
hold less than 427). The giver is the side's energy producer, not its best or
its richest player.

A game has 13.8 gifts of second-tier builders, 7 a side. The first comes 50 s
after the factory is finished, then one about every 36 s. A builder is given a
median of 20 s after it is finished, and 85% of the builders given are the bot
constructor.

Minutes after the factory at which the k-th teammate has its builder:

| Teammate | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th |
| -------- | --- | --- | --- | --- | --- | --- | --- |
| Minutes  | 0.7 | 1.8 | 2.9 | 3.6 | 4.2 | 4.7 | 5.0 |

The giver keeps one builder among those it makes until the last gift, and that
one is the fifth or sixth made.

## The order

The back seats come first: the air seat gets the first gift in 72% of sides on
All That Glitters; on Supreme Isthmus the second tech seat is served first in
73% and the air seat next in 84%. After them the lanes and the sea seats are
served roughly nearest first: the nearest remaining teammate is the next one
in 32% to 62% of cases, by map and step, against 20% to 33% by chance.

## The receiver

Its first order with the builder is a second-tier extractor in 89% of cases,
and 94% of those replace one of its own first-tier extractors; it starts 28 s
after the gift. In the five minutes after the gift its metal income grows by
25 to 37 metal/s, against 5 to 12 for teams that still have no builder. The
second number is of a selected group (teams served late or never), so the
difference is an upper bound of what the builder adds.

## Paying

A quarter of gifts (25%) are paid: the receiver sends the giver metal within
two minutes of the gift, a median of 448 (quartiles 388 and 552), in one
transfer in 77% of cases. 84% of the payments come before the gift, a median
of 43 s before. In the four minutes that end three minutes before a gift, 8%
of receivers send the giver metal, a median of 192: the payment is tied to the
gift.

Who pays depends on the seat: the second tech seat in 73% of its gifts, the
air seat in 49%, a front in 20%, a sea seat in 9%. A payer holds a median of
648 metal just before it pays (quartiles 371 and 1,054) and keeps a median of
204; payments come at a median of 6.3 minutes.

Paying is answered: a teammate that paid has its builder by 12:00 in 96% of
cases, at a median of 6.7 minutes; one that did not, in 75% at 9.0 minutes.

The tech seat is also fed before it gives anything. By 6:00 it has received
metal from teammates in 93% of sides on Supreme Isthmus (960 on average), 60%
on All That Glitters (277) and 24% on Rosetta (110), where the seat is a
front/tech one.

## The game's rules

Unit sharing was allowed in all of the games. The option that taxes sharing
(`easytax`, on in 16% of the games) takes 30% of a resource transfer, forbids
giving unfinished units and stops a given builder from building for 30 s.

The engine's commands for both pass the game's rules for a bot: a finished
builder sent with the send-units command becomes the receiver's, a bot's or
not, and the receiver's library gives it the model's orders; metal sent with
the send-resource command arrives about a second later. The game cuts a
transfer to the room below the share level of the receiver's storage, and the
call's return value says only whether the command was sent.

/* Reason8 next order: the bot, as one player, decides the next order for a
 * builder that has nothing to do, as a person notices an idle builder and
 * gives it something to do (ADR 0007), and gives the engine's commands for it
 * itself (ADR 0008). For BARb's AngelScript scripts. GPL-2.0-or-later. */

#ifndef REASON8_NEXT_ORDER_H
#define REASON8_NEXT_ORDER_H

#include <span>

class asIScriptEngine;
namespace circuit {
class CCircuitAI;
}

namespace reason8 {

/* Registers, for the scripts of one AI, the global functions
 *
 *   bool Reason8ModelOrders()
 *       whether the model decides the next order for each idle builder for
 *       the whole game: whenever the AI's folder has the policy and it can
 *       be read; without it BARb decides
 *   IUnitTask@ Reason8GiveOrder(CCircuitUnit@ builder)
 *       consults the model (Model.h) about the idle builder or factory,
 *       masks, holds back the answers it could not carry out lately and
 *       chooses (Choice.h, OrderBook.h); chooses the place or target among
 *       those the game allows (PlacesAndTargets.h), drawing the choice again
 *       without an order that cannot be given; and returns the task that
 *       gives the engine's commands for it and follows it to its end
 *       (OwnOrders.h). The task is of BARb's player-controlled type, so
 *       BARb's managers leave the unit alone until the order ends; then the
 *       unit is idle in its manager again. When no answer reaches the
 *       threshold for the first order, the library can try answers in
 *       rank order before making the unit wait. For a later order this
 *       ends the batch. When the model has no answers for the unit, the
 *       function returns null and BARb decides for it
 *   void Reason8UsualSpot(float x, float z)
 *       a metal spot players of the AI's map and position usually take, in
 *       their order: extractors go there first
 *   void Reason8BarbOrdered(CCircuitUnit@ builder, IUnitTask@ task)
 *       BARb gave a unit the model has no answers for `task`: an order of the
 *       bot for the model's order history all the same, unless the unit keeps
 *       the task it is on
 *   void Reason8SetStart(const string& in position, const string& in role)
 *       the team's start position and its role, for the model's inputs
 *   void Reason8Seat(const string& in position, float x, float z, const string& in role)
 *       a start position of the AI's map and its role: the seats of the team,
 *       for sharing second-tier builders (SharingLive.h)
 *
 * The model is the neural policy (Policy.h, ADR 0006, ADR 0008), read from
 * reason8/policy.r8onnx in the AI's folder when the AI starts: it decides
 * the answer, its target, metal spot or place and facing, and whether another
 * order of the batch follows, from the decision table's inputs and the units,
 * features and metal spots the team has (LiveEntities.h). Without a readable
 * policy the library logs why and leaves every order to BARb. Every line goes
 * to the engine log with the prefix "Reason8 next order: team <id>: ". */
void RegisterNextOrder(asIScriptEngine* engine, circuit::CCircuitAI* circuit);

/* Called on every frame of an AI before it handles it: the economy the model's
 * inputs read is that of the last whole second, as the state export has it. */
void NextOrderUpdate(int skirmishAIId, int frame);

/* Called with every idle event of an AI's own units: the idle build power of
 * the model's inputs. */
void NextOrderUnitIdle(int skirmishAIId, int unitId);

/* Called with every command-finished event of an AI's own units, before the
 * AI handles it, with the event's topic of the command: the command of an
 * order was with its unit. */
void NextOrderCommandFinished(int skirmishAIId, int unitId, int commandTopic);

/* Called with every unit-created event of an AI: what a build order of the
 * bot's started. */
void NextOrderUnitCreated(int skirmishAIId, int unitId, int builderId);

/* Finish the exact structure started at a planned site. A move requested by
 * BARb or a player only interrupts construction if it replaces the queue. */
void NextOrderUnitFinished(int skirmishAIId, int unitId);
/* True for a construction batch, including when a stale failure must be
 * ignored. Only unrelated tasks may use BARb's queue-replacing move. */
bool NextOrderRecoverBuild(int skirmishAIId, int unitId, float x, float y, float z, int deadline);
void NextOrderPlayerCommand(int skirmishAIId, int unitId, int topic);

/* Called with every unit-captured event of an AI, before the AI handles it:
 * the engine is moving one of its units to another team, given away or
 * captured, and the order of the unit ends as given, not destroyed. */
void NextOrderUnitCaptured(int skirmishAIId, int unitId);

/* Called with every unit-destroyed event of an AI, before the AI handles it:
 * the engine keeps listing a destroyed unit while its death script runs. */
void NextOrderUnitDestroyed(int skirmishAIId, int unitId);

/* Called with every enemy-destroyed event of an AI, before the AI handles it:
 * the engine keeps listing a destroyed enemy while its death script runs. */
void NextOrderEnemyDestroyed(int skirmishAIId, int enemyId);

/* Called when an enemy enters or leaves the AI's ally team's sight: tracks
 * spotted enemy extractors on metal spots even after they leave sight. */
void NextOrderEnemyEnterLOS(int skirmishAIId, int enemyId);
void NextOrderEnemyLeaveLOS(int skirmishAIId, int enemyId);

/* The frames of the team and its allies that the engine's friendly list leaves
 * out (FriendlyFrames.h), for BARb's own list of friendly units; valid until
 * the next call. None while the model does not decide: BARb, and BARbLimited
 * with it, then plays on the list it always had. */
std::span<const int> NextOrderFriendlyFrames(int skirmishAIId);

/* Whether that last list has the unit, for BARb's influence map to leave out. */
bool NextOrderAddedFrame(int skirmishAIId, int unitId);

}  // namespace reason8

#endif  // REASON8_NEXT_ORDER_H

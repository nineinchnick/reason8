/* Reason8 live state: what the game looks like now, for BARb's AngelScript
 * scripts, read from the engine when a script asks. GPL-2.0-or-later. */

#ifndef REASON8_LIVE_STATE_H
#define REASON8_LIVE_STATE_H

class asIScriptEngine;
struct SUnitDamagedEvent;

namespace reason8 {

/* Registers, for the scripts of one AI, the global functions
 *
 *   int Reason8FirstContactFrame()   the frame a unit of the team other than a
 *                                    scout was first damaged by an enemy unit
 *                                    (UnitDamaged), -1 before that
 *   bool Reason8ReactionDelays()     whether idle units wait a reaction delay,
 *                                    the AI option reaction_delays
 *   void Reason8LogState()           the state now (the wind, the team's metal
 *                                    and energy, its finished units by name) as
 *                                    an event (Events.h)
 *   void Reason8LogWait(int unitId, int frames)
 *                                    an idle unit waits its reaction delay
 *   void Reason8LogContact()         the first contact, as an event: "armck by
 *                                    corak", the attacker "unseen" when the AI
 *                                    could not see it
 *
 * The state's values are the engine's, the same that Spring.GetWind and
 * Spring.GetTeamResources give a widget. */
void RegisterLiveState(asIScriptEngine* engine, int skirmishAIId);

/* Forgets the state and the first contact of an AI. Called after the AI is
 * deleted, whose scripts are bound to them. */
void ReleaseLiveState(int skirmishAIId);

/* Called with every unit-damaged event of the AI (its own units only), before
 * BARb sees it: notes the team's first contact. A hit counts when the attacker
 * is an enemy unit, or a weapon whose unit the AI cannot see (its allies' are
 * always seen); damage with no unit behind it (debris, falling) does not. */
void UnitDamaged(int skirmishAIId, const SUnitDamagedEvent* event);

}  // namespace reason8

#endif  // REASON8_LIVE_STATE_H

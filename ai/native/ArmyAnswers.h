/* Reason8 army answers: the bot, as one player, answers threats to it with the
 * army model of ADR 0017, while BARb's military manager keeps the army
 * otherwise. GPL-2.0-or-later.
 *
 * The library watches what the team sees for threats (ArmyState.h). While a
 * threat is open the army model (ArmyModel.h, reason8/army.r8army in the AI's
 * folder) decides every 5 s from the inputs the army table defines: the
 * answer, drawn from its probabilities (send, pull back, move in place,
 * another order, nothing), and for an answer that moves units the most likely
 * units, place and command. The units are taken from BARb's military manager
 * into a task of BARb's player-controlled type, given the move or attack-move
 * in one frame (one action of the budget, through the governor), and handed
 * back to the manager's idle units when the threat closes or after
 * ANSWER_LONGEST. The first answer to a threat waits for a reaction delay
 * drawn from players' times (army_reactions.json). The AI option `army_model`
 * turns it off. Every line goes to the engine log with the prefix
 * "Reason8 army: team <id>: ". */

#ifndef REASON8_ARMY_ANSWERS_H
#define REASON8_ARMY_ANSWERS_H

#include <vector>

namespace circuit {
class CCircuitAI;
}
struct SUnitDamagedEvent;
struct SUnitDestroyedEvent;

namespace reason8 {

class Inputs;
struct LiveUnit;

/* What the army answers read from the builders' side of the library. */
class ArmyWorld {
public:
	virtual ~ArmyWorld() = default;
	/* The team vector of the builders' last decision whose state frame is at
	 * or before `atOrBefore`, and that frame; null for none. */
	virtual const Inputs* LastVector(int atOrBefore, int& stateFrame) const = 0;
	/* The skill the bot plays at (NaN when none). */
	virtual double Skill() const = 0;
	/* The units of the team and its allies, and the enemy in sight or radar,
	 * where and as the state export had them at `stateFrame` (LiveEntities.h). */
	virtual void ReadUnits(int stateFrame, std::vector<LiveUnit>& friendly, std::vector<LiveUnit>& enemies) = 0;
};

/* Starts the army answers of an AI whose builders' side is `world`; whether
 * the army model answers threats. */
bool StartArmy(circuit::CCircuitAI* circuit, ArmyWorld* world);

/* Called on every frame of an AI, after the governor and the next orders. */
void ArmyUpdate(int skirmishAIId, int frame);

/* The AI's events, before BARb handles them. */
void ArmyUnitDamaged(int skirmishAIId, const SUnitDamagedEvent* event);
void ArmyUnitDestroyed(int skirmishAIId, const SUnitDestroyedEvent* event);
void ArmyEnemySeen(int skirmishAIId, int enemyId, bool inSight);
void ArmyEnemyLeft(int skirmishAIId, int enemyId);
void ArmyEnemyDestroyed(int skirmishAIId, int enemyId);
void ArmyUnitCreated(int skirmishAIId, int unitId);

/* Hands back the units still held (none, normally: BARb's own release has let
 * go of the team's units by then, and they count as held at the end), logs
 * the totals and frees the state, the answers' tasks with it. Called before
 * the AI is deleted. */
void ReleaseArmy(int skirmishAIId);

}  // namespace reason8

#endif  // REASON8_ARMY_ANSWERS_H

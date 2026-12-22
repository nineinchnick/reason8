/* Reason8 army answers: the bot, as one player, answers threats to it with the
 * army model of ADR 0006, while BARb's military manager keeps the army
 * otherwise. GPL-2.0-or-later.
 *
 * The library watches what the team sees for threats (ArmyState.h). At a
 * moment, while any threat is open, when something happens (a threat opens, a
 * sighting or a loss in an open one, the units of one of its gestures go idle
 * or lose one of them) but no sooner than 1 s after the last, and 5 s after it
 * otherwise, the army model
 * (ArmyModel.h, reason8/army.r8army in the AI's folder) decides for all open
 * threats together, those whose latest events lie within 800 joined into one,
 * from the inputs the army table defines: gesture after gesture, an answer
 * drawn from its probabilities (send, pull back, move in place, another
 * order, nothing), and for one that moves units the most likely threat,
 * units (none an earlier gesture of the moment took), place and command,
 * until it answers nothing or has given three. A gesture's units are taken
 * from BARb's military manager (or from another answer) into a task of BARb's
 * player-controlled type for its threat, given the move or attack-move in one
 * frame (one action of the budget, through the governor), and handed back to
 * the manager's idle units when the threat closes (handed over to an open
 * threat joined with it, if there is one) or after ANSWER_LONGEST. The first
 * answer to a threat waits for a reaction delay drawn from players' times
 * (army_reactions.json). The AI option `army_control=threats` turns it on
 * (ArmyControl.h); with `army_control=player` the bot's own controller has
 * the whole army and the answers are off.
 * Every line goes to the engine log with the prefix
 * "Reason8 army: team <id>: ".
 *
 * The same threats, followed with the army model on or off, make the bot's
 * pings to its team (TeamPings.h): a marker on the map where a big fight goes
 * badly ("Need help"), and where one ended held or lost, within limits shared
 * by the bots of a process. The AI option `team_pings` (on by default) turns
 * them off. Without the army model the unit classes come from the engine's
 * unit defs. Their lines have the prefix "Reason8 pings: team <id>: ". */

#ifndef REASON8_ARMY_ANSWERS_H
#define REASON8_ARMY_ANSWERS_H

#include "ArmyState.h"

#include <span>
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
	/* The army model answers threats: the export's snapshots are kept for
	 * ReadUnits from now on, and its position lines too for a model of state
	 * format 8 (`eachSecond`), which ReadUnits then places units by. */
	virtual void KeepSnapshots(bool eachSecond) = 0;
	/* The AI ends: its totals, before the army's. */
	virtual void Released() {}
};

/* Starts the army answers and the pings of an AI whose builders' side is
 * `world`. */
void StartArmy(circuit::CCircuitAI* circuit, ArmyWorld* world);

/* Called on every frame of an AI, after the governor and the next orders. */
void ArmyUpdate(int skirmishAIId, int frame);
void ArmyMarker(int skirmishAIId, const char* message);

/* The enemies the team of the AI remembers at `stateFrame`, the frame before `frame`
 * (EnemyMemory::At), less `friendly`: the team's and its allies' units, among them
 * enemies taken or given since the last snapshot; none when it follows no threats. */
std::vector<EnemyMemory::Remembered> ArmyRemembered(
	int skirmishAIId, int frame, int stateFrame, std::span<const int> friendly);

/* A unit the AI's team received is no enemy to remember. */
void ArmyForgetEnemy(int skirmishAIId, int unitId);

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

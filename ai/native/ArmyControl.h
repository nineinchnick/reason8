/* Reason8 army control: who commands the army, the AI option `army_control`
 * (ADR 0006), and in the `player` and `general` modes the units the bot's
 * own controller commands. GPL-2.0-or-later.
 *
 * `reason8 bot build` makes `general` the option's default in a build that
 * holds a general and `barb` in any other. Without a value the library takes
 * `barb`.
 *
 *   barb     BARb's military manager commands the whole army.
 *   threats  The army model answers threats with the units it chooses
 *            (ArmyAnswers.h); BARb's manager commands the army otherwise.
 *   player   The library takes every mobile unit of BARb's military manager
 *            (scouts, raiders, assault, artillery, anti-air, support, air,
 *            naval; not the commander, builders, factories or static
 *            weapons) into one task of BARb's player-controlled type, which
 *            BARb's managers and their watchdogs leave alone. A unit is taken
 *            on the update after BARb gives it its first, idle task, before
 *            BARb's idle task gives it a fighting one, and any order to it
 *            the governor still holds is withdrawn; one BARb gave a task
 *            first (a resurrected unit sent to repair) keeps the order that
 *            task sent. A unit whose AI control the game turned off (another
 *            player-controlled task) is left alone. The units keep BARb's
 *            military manager as their manager, so that the army's cost and
 *            threat, which BARb's builders ask for defences by, still count
 *            them. BARb is not told when one of them fails to move (it
 *            would send it a move of its own, or stop it and reclaim it);
 *            the controller is. A controller (ArmyController) decides their
 *            orders; with none, they keep what their factory gave them.
 *            BARb still sends them settings: those it gives every finished
 *            unit, when the governor held them past the takeover, and the
 *            stockpile of a mobile stockpiler.
 *   general  The same takeover, with the army's general and its matching
 *            as the controller (GeneralController.h). A general that cannot
 *            play this game, because its files do not read or it does not know
 *            the map or the number of players, takes no unit: BARb's military
 *            manager commands the army as in `barb`. One that fails at three
 *            decisions in a row gives its units back, and BARb commands the
 *            army from then on.
 *
 * Every line goes to the engine log with the prefix
 * "Reason8 army control: team <id>: ". */

#ifndef REASON8_ARMY_CONTROL_H
#define REASON8_ARMY_CONTROL_H

#include <cstring>
#include <memory>
#include <set>
#include <vector>

namespace circuit {
class CCircuitAI;
}

namespace reason8 {

enum class ArmyControlMode { BARB, THREATS, PLAYER, GENERAL };

constexpr const char* ARMY_CONTROL_OPTION = "army_control";

/* The mode an option's value names; false for a value that names none. */
inline bool ParseArmyControl(const char* value, ArmyControlMode& mode)
{
	if (value == nullptr || *value == '\0' || std::strcmp(value, "barb") == 0) {
		mode = ArmyControlMode::BARB;
		return true;
	}
	if (std::strcmp(value, "threats") == 0) {
		mode = ArmyControlMode::THREATS;
		return true;
	}
	if (std::strcmp(value, "player") == 0) {
		mode = ArmyControlMode::PLAYER;
		return true;
	}
	if (std::strcmp(value, "general") == 0) {
		mode = ArmyControlMode::GENERAL;
		return true;
	}
	mode = ArmyControlMode::BARB;
	return false;
}

/* The mode that is played: a general that is not ready leaves the army to BARb. */
constexpr ArmyControlMode PlayedArmyControl(ArmyControlMode asked, bool generalReady)
{
	return asked == ArmyControlMode::GENERAL && !generalReady ? ArmyControlMode::BARB : asked;
}

/* One kind of order to several units in one frame, each to its own place:
 * one action of the budget (ADR 0004), as a player's click to a selection or
 * a formation move. */
struct Gesture {
	enum class Command { MOVE, ATTACK_MOVE };
	struct Order {
		int unitId = -1;
		float x = 0.f;
		float z = 0.f;
	};

	Command command = Command::MOVE;
	bool queued = false;  // with shift: after the units' current orders
	std::vector<Order> orders;
};

/* The army the controller commands in `player` and `general` modes. */
class ArmyControl {
public:
	virtual ~ArmyControl() = default;
	/* The ids of the units in the control task. */
	virtual const std::set<int>& Units() const = 0;
	/* Gives the gesture's orders to those of its units in the control task,
	 * in this frame, through the governor (which may hold them as it holds
	 * any command); returns the orders given. A place the unit cannot reach
	 * becomes the nearest one it can, and the order returned has that place. */
	virtual std::vector<Gesture::Order> Give(const Gesture& gesture) = 0;
};

/* What happened to a unit of the team, for the controller's roster. The engine also
 * tells an AI what its allies gain from the enemy: ALLY_RECEIVED, of a unit that never
 * was in the roster but is no enemy any more. It does not tell what they lose to the
 * enemy: such a unit comes into sight as the enemy's (EnemySight). */
enum class UnitChange {
	CREATED,
	FINISHED,
	DESTROYED,
	GIVEN_AWAY,
	RECEIVED,
	ALLY_RECEIVED,
};

/* A hit on a unit of the team: the engine's EVENT_UNIT_DAMAGED. `attackerId` is
 * -1 when no unit did it or the attacker is out of the team's sight. */
struct UnitDamage {
	int unitId = -1;
	int attackerId = -1;
	float damage = 0.f;
	int weaponDefId = -1;
	bool paralyzer = false;
};

/* What decides the army's orders in `player` and `general` modes, consulted on every frame
 * after new units are taken. */
class ArmyController {
public:
	virtual ~ArmyController() = default;
	virtual void Update(int frame, ArmyControl& control) = 0;
	/* Whether it still gives orders, asked after each update. When it does not, the
	 * control task gives its units back to BARb and takes no more: they would stand
	 * where their last order left them. */
	virtual bool CanCommand() const { return true; }
	/* An order the controller gave to a unit of the task goes to the engine now:
	 * at once, or later when the governor held it. */
	virtual void OrderSent(int /*unitId*/, int /*frame*/) {}
	virtual void OrderRejected(int /*unitId*/, int /*frame*/) {}
	/* A unit of the task could not move on: the engine's EVENT_UNIT_MOVE_FAILED. */
	virtual void MoveFailed(int /*unitId*/, ArmyControl& /*control*/) {}
	/* A unit of the team was created, finished, destroyed or changed hands, or
	 * an ally got one of the enemy's. */
	virtual void UnitChanged(int /*unitId*/, UnitChange /*change*/, int /*frame*/) {}
	/* An enemy came into or left the team's sight, or died. */
	virtual void EnemySight(int /*enemyId*/, bool /*inSight*/, int /*frame*/) {}
	/* The team saw an enemy destroyed in its sight or on its radar, after EnemySight
	 * told of it leaving sight. */
	virtual void EnemyDestroyed(int /*enemyId*/, int /*frame*/) {}
	/* A unit of the team was hit. */
	virtual void UnitDamaged(const UnitDamage& /*damage*/, int /*frame*/) {}
	/* The AI ends: the controller's totals, before the control task's. */
	virtual void Release(int /*frame*/) {}
};

/* Reads the AI option; in `player` mode, and in `general` mode with a general that can
 * play this game, starts taking the army. */
void StartArmyControl(circuit::CCircuitAI* circuit);

/* Whether the bot's own controller has the AI's army, from StartArmyControl on. */
bool OwnControllerHasArmy(int skirmishAIId);

/* The army of an AI in `player` and `general` modes, null otherwise or before BARb's
 * managers exist. */
ArmyControl* FindArmyControl(int skirmishAIId);

/* Called on every frame of an AI, before BARb's own update. */
void ArmyControlUpdate(int skirmishAIId, int frame);

/* A unit of the team was created, before BARb gives it a task: it is looked
 * at again on the following updates until it can be taken. */
void ArmyControlUnitCreated(int skirmishAIId, int unitId);

/* A unit of the team changed (UnitChange), for the controller; created
 * units are told by ArmyControlUnitCreated. */
void ArmyControlUnitChanged(int skirmishAIId, int unitId, UnitChange change);

/* An enemy came into (`inSight`) or left the team's sight, for the controller. */
void ArmyControlEnemySight(int skirmishAIId, int enemyId, bool inSight);

/* The team saw an enemy destroyed, for the controller. */
void ArmyControlEnemyDestroyed(int skirmishAIId, int enemyId);

/* A unit of the team was hit, for the controller. */
void ArmyControlUnitDamaged(int skirmishAIId, const UnitDamage& damage);

/* A unit failed to move, before BARb is told: true when it is a unit of the
 * control task, which BARb must then not be told about. */
bool ArmyControlMoveFailed(int skirmishAIId, int unitId);

/* Logs the totals and frees the control task without touching its units,
 * which BARb's release has deleted by then. Called before the AI is
 * deleted. */
void ReleaseArmyControl(int skirmishAIId);

}  // namespace reason8

#endif  // REASON8_ARMY_CONTROL_H

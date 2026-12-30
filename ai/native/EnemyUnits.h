/* Reason8: the enemy units the team has in sight or on radar.
 *
 * The engine's enemy list leaves out neutral units, and BAR makes units
 * neutral that the team still sees: a nanoframe until 5% of its build
 * (gadget "Prevent Nanoframe Blocking Hax"), an aircraft while its plant
 * builds it, a crashing aircraft, walls and decorations. The state export
 * lists them, so the training's queries count them. The engine's neutral
 * list holds them under the same rule of sight and radar as its enemy list
 * (CAICallback::GetNeutralUnits), so taking the enemy's from it shows the
 * player nothing its team could not know of. With cheats on (BARb's AI
 * option `cheating`, off by default), both lists hold every unit.
 *
 * GPL-2.0-or-later. */

#pragma once

#include "LiveEntities.h"
#include "SightMap.h"

#include "ExternalAI/Interface/SSkirmishAICallback.h"

#include <algorithm>
#include <set>
#include <vector>

namespace reason8 {

/* Whether every alliance between the game's ally teams goes both ways, as BAR's
 * fixed teams do. The engine lists every neutral unit of an ally team the team
 * counts as allied, in its sight or not (unit_IsInSensor checks Ally(own,
 * owner)), and names the owner only when the owner counts the team as allied
 * back (CAICallback::GetUnitAllyTeam): under a one-way alliance a neutral unit
 * outside the team's sight and radar would come in as an enemy with no owner,
 * at no place. Alliances are read once, at the start: BAR does not change them
 * during a game. */
inline bool AlliancesAreMutual(const SSkirmishAICallback* engine, int ai)
{
	std::set<int> allyTeams;
	for (int team = 0; team < engine->Game_getTeams(ai); ++team) {
		allyTeams.insert(engine->Game_getTeamAllyTeam(ai, team));
	}
	for (const int first : allyTeams) {
		for (const int second : allyTeams) {
			if (engine->Game_isAllied(ai, first, second) != engine->Game_isAllied(ai, second, first)) {
				return false;
			}
		}
	}
	return true;
}

/* What the engine lists of the enemy in the team's sight or on its radar, with
 * the neutral units of the enemy when `withNeutral` (AlliancesAreMutual). */
inline std::vector<int> ListedInRadarAndLos(
	const SSkirmishAICallback* engine, int ai, int maxUnits, bool withNeutral)
{
	std::vector<int> ids(maxUnits);
	const int enemies = std::clamp(engine->getEnemyUnitsInRadarAndLos(ai, ids.data(), maxUnits), 0, maxUnits);
	std::vector<int> found(ids.begin(), ids.begin() + enemies);
	if (!withNeutral) {
		return found;
	}
	const int neutral = std::clamp(engine->getNeutralUnits(ai, ids.data(), maxUnits), 0, maxUnits);
	const int allyTeam = engine->Game_getMyAllyTeam(ai);
	const int gaia = engine->Game_getTeams(ai) - 1;  // BAR appends Gaia after the playing teams
	for (int index = 0; index < neutral; ++index) {
		const int id = ids[index];
		const int ownerAllyTeam = engine->Unit_getAllyTeam(ai, id);
		const bool allied = ownerAllyTeam >= 0 && engine->Game_isAllied(ai, ownerAllyTeam, allyTeam);
		if (IsNeutralEnemy(allied, engine->Unit_getTeam(ai, id), gaia)) {
			found.push_back(id);
		}
	}
	return found;
}

/* Whether the team has a unit in sight, not on radar only. The engine tells
 * a unit's owner only for a unit in sight or an ally's
 * (CAICallback::GetUnitTeam). Health does not tell: a crashing aircraft in
 * sight has negative health, as a blip on radar does. */
inline bool InSight(const SSkirmishAICallback* engine, int ai, int unitId)
{
	return engine->Unit_getTeam(ai, unitId) >= 0;
}

/* What the engine shows of a unit, the team's, an ally's or an enemy's in
 * sight, that tells whether it was destroyed. */
struct Shown {
	float health = 0.f;
	bool flies = false;
	bool neutral = false;
};

/* Whether a unit is shown destroyed: at no health, and no aircraft that
 * falls. The engine's interface for AIs does not say that a unit is dead,
 * and the engine lists a destroyed one until it deletes it. A unit listed at
 * no health is in its death sequence. Only a shot-down aircraft lives there
 * while it falls: BAR makes it neutral, and its neutral walls and closed
 * turrets do not fly. An aircraft that hit the ground stays neutral through
 * its own death sequence: the interface tells neither its fall nor its death
 * apart. */
constexpr bool ShownDestroyed(const Shown& shown)
{
	return shown.health <= 0.f && !(shown.flies && shown.neutral);
}

/* Whether the engine shows an enemy in the team's sight destroyed
 * (ShownDestroyed). The engine tells a destruction only to a team that has
 * the unit in sight or on radar. It goes on updating the sight of a destroyed
 * unit until it deletes it, and tells and lists it coming into sight as any
 * other: a frame after the death of a unit destroyed in the frame of its
 * creation, before its sight was first set, and while its death script runs
 * for one destroyed out of sight. The training counts no unit after its
 * destruction, so such a contact is none: it begins no stretch of sight and
 * moves no remembered place. A shot leaves a unit less than no health, and
 * the engine destroys a reclaimed unit in the step that brings it to none. A
 * unit that destroyed itself or that a script destroyed keeps its health, and
 * nothing tells it from a live one. On radar alone the engine gives no
 * health: a blip is never shown destroyed. */
inline bool InSightDestroyed(const SSkirmishAICallback* engine, int ai, int unitId)
{
	if (!InSight(engine, ai, unitId)) {
		return false;
	}
	const int defId = engine->Unit_getDef(ai, unitId);
	return ShownDestroyed({
		.health = engine->Unit_getHealth(ai, unitId),
		.flies = defId >= 0 && engine->UnitDef_isAbleToFly(ai, defId),
		.neutral = engine->Unit_isNeutral(ai, unitId),
	});
}

/* Whether an enemy the engine lists is still alive for the builders' decisions:
 * the team was not told that it was destroyed, and does not see it destroyed. */
inline bool IsAliveEnemy(const SSkirmishAICallback* engine, int ai, int unitId, int frame, const DyingUnits& dying)
{
	return !dying.IsDying(unitId, frame) && !InSightDestroyed(engine, ai, unitId);
}

/* The enemy in the team's sight or on its radar, as the general and the army's
 * memory take it: what the engine lists (ListedInRadarAndLos) without the
 * units in sight it shows destroyed (InSightDestroyed). */
inline std::vector<int> EnemyUnitsInRadarAndLos(
	const SSkirmishAICallback* engine, int ai, int maxUnits, bool withNeutral)
{
	std::vector<int> listed = ListedInRadarAndLos(engine, ai, maxUnits, withNeutral);
	std::erase_if(listed, [engine, ai](int unitId) { return InSightDestroyed(engine, ai, unitId); });
	return listed;
}

/* Whether the general counts a friendly unit of type `defId` the engine lists: a
 * finished one that is not ShownDestroyed. The training counts a falling
 * aircraft until its destroyed event, for about three seconds at no health,
 * and no other unit in its death sequence. The general may count an aircraft
 * that hit the ground for the few frames of its death sequence, after the
 * training stopped. */
inline bool CountsAsFriendly(const SSkirmishAICallback* engine, int ai, int unitId, int defId)
{
	if (defId < 0 || engine->Unit_isBeingBuilt(ai, unitId)) {
		return false;
	}
	return !ShownDestroyed({
		.health = engine->Unit_getHealth(ai, unitId),
		.flies = engine->UnitDef_isAbleToFly(ai, defId),
		.neutral = engine->Unit_isNeutral(ai, unitId),
	});
}

/* Whether a unit the team has in sight is Gaia's: a critter, a ruin. On radar
 * only the engine does not tell, as for any blip. */
inline bool IsGaiaInSight(const SSkirmishAICallback* engine, int ai, int unitId)
{
	return engine->Unit_getTeam(ai, unitId) == engine->Game_getTeams(ai) - 1;  // BAR appends Gaia last
}

/* Whether a unit the team has in sight, of type `defId` and with its middle at
 * `middleHeight` (Unit_getPos gives the middle), is under water as the engine
 * decides it for the mod rule requireSonarUnderWater (UnderWater). The radius is
 * its model's, as UnitDef_getRadius gives it: a script that changed the unit's
 * radius moves the engine's line and not this one. */
inline bool IsUnderWater(const SSkirmishAICallback* engine, int ai, int defId, float middleHeight)
{
	return UnderWater(middleHeight, engine->UnitDef_getRadius(ai, defId));
}

}  // namespace reason8

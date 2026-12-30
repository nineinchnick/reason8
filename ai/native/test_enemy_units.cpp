/* The enemy the general and the army's memory take from the engine
 * (EnemyUnits.h), through the real Recoil callback struct with a small fake of
 * the engine behind it. Run separately from the engine-free tests, after a
 * native build:
 *
 *   native=data/native/2026.09.03 lib=$native/recoil/AI/Skirmish/BARb/src/lib
 *   g++ -std=c++20 -Wall -Wextra -Werror -I"$native/recoil/rts" -I"$lib" \
 *       -I<build>/onnxruntime/include -Iai/native ai/native/test_enemy_units.cpp \
 *       "$lib/json/jsoncpp.cpp" -o <build>/test_enemy_units && <build>/test_enemy_units
 *
 * GPL-2.0-or-later. */

#include "EnemyUnits.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>

namespace {

int failures = 0;

#define EXPECT(condition)                                                    \
	do {                                                                     \
		if (!(condition)) {                                                  \
			std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
			++failures;                                                      \
		}                                                                    \
	} while (false)

constexpr int AI = 1;
constexpr int GAIA = 4;  // after teams 0 to 3

/* The engine as the AI of team 0, ally team 0, sees it. A unit's owner is
 * named as the engine names it: its team and ally team, or -1 for both. */
struct Owner {
	int team = -1, allyTeam = -1;
};
std::vector<int> enemies;
std::vector<int> neutral;
std::map<int, Owner> owners;
std::map<int, float> healths;  // unless given: whole for a unit whose owner is named, else the engine's 0
std::map<int, int> defs;       // the types the engine gives, -1 for the others
std::set<int> beingBuilt;
std::set<int> neutralUnits;
std::set<int> flyingDefs;
std::map<int, int> teamAllyTeams = {{0, 0}, {1, 0}, {2, 1}, {3, 1}, {GAIA, 2}};
std::set<std::pair<int, int>> alliances;  // (first, second): first counts second as allied

int Copy(const std::vector<int>& from, int* to, int size)
{
	const int count = std::min(static_cast<int>(from.size()), size);
	std::copy_n(from.begin(), count, to);
	return count;
}

SSkirmishAICallback Engine()
{
	SSkirmishAICallback engine{};
	engine.getEnemyUnitsInRadarAndLos = [](int, int* ids, int size) { return Copy(enemies, ids, size); };
	engine.getNeutralUnits = [](int, int* ids, int size) { return Copy(neutral, ids, size); };
	engine.Game_getMyAllyTeam = [](int) { return 0; };
	engine.Game_getTeams = [](int) { return GAIA + 1; };
	engine.Game_getTeamAllyTeam = [](int, int team) { return teamAllyTeams.at(team); };
	engine.Game_isAllied = [](int, int first, int second) {
		return first == second || alliances.contains({first, second});
	};
	engine.Unit_getTeam = [](int, int id) { return owners[id].team; };
	engine.Unit_getAllyTeam = [](int, int id) { return owners[id].allyTeam; };
	engine.Unit_getHealth = [](int, int id) {
		const auto given = healths.find(id);
		if (given != healths.end()) {
			return given->second;
		}
		return owners[id].team >= 0 ? 100.f : 0.f;
	};
	engine.Unit_getDef = [](int, int id) {
		const auto given = defs.find(id);
		return given == defs.end() ? -1 : given->second;
	};
	engine.Unit_isBeingBuilt = [](int, int id) { return beingBuilt.contains(id); };
	engine.Unit_isNeutral = [](int, int id) { return neutralUnits.contains(id); };
	engine.UnitDef_isAbleToFly = [](int, int defId) { return flyingDefs.contains(defId); };
	return engine;
}

void Reset()
{
	enemies.clear();
	neutral.clear();
	owners.clear();
	healths.clear();
	defs.clear();
	beingBuilt.clear();
	neutralUnits.clear();
	flyingDefs.clear();
	alliances.clear();
}

/* What the general lists, as GeneralController::ListedEnemies and
 * ArmyAnswers::EnemyIds call it. */
std::vector<int> Listed(const SSkirmishAICallback& engine)
{
	return reason8::EnemyUnitsInRadarAndLos(&engine, AI, 100, reason8::AlliancesAreMutual(&engine, AI));
}

void NeutralEnemiesComeInWithoutAlliesOrGaia()
{
	Reset();
	const SSkirmishAICallback engine = Engine();
	enemies = {10};
	// an enemy nanoframe in sight, an enemy blip with no owner named, an ally's
	// nanoframe, a ruin in sight
	neutral = {11, 12, 13, 14};
	owners = {{10, {2, 1}}, {11, {2, 1}}, {13, {1, 0}}, {14, {GAIA, 2}}};
	EXPECT(Listed(engine) == (std::vector<int>{10, 11, 12}));
}

void AnAllyOfAnotherNumberIsNoEnemy()
{
	Reset();
	const SSkirmishAICallback engine = Engine();
	alliances = {{0, 1}, {1, 0}};
	neutral = {20};
	owners = {{20, {2, 1}}};
	EXPECT(reason8::AlliancesAreMutual(&engine, AI));
	EXPECT(Listed(engine).empty());
}

void AOneWayAllianceBringsInNoNeutralUnit()
{
	// the team counts ally team 1 as allied, which does not count it back: the
	// engine lists 1's neutral unit outside the team's sight and radar, and names
	// no owner, as for a blip
	Reset();
	const SSkirmishAICallback engine = Engine();
	alliances = {{0, 1}};
	enemies = {30};
	neutral = {31};
	owners = {{30, {2, 1}}};
	EXPECT(!reason8::AlliancesAreMutual(&engine, AI));
	EXPECT(Listed(engine) == (std::vector<int>{30}));
	// and the other way round
	alliances = {{1, 0}};
	EXPECT(!reason8::AlliancesAreMutual(&engine, AI));
	EXPECT(Listed(engine) == (std::vector<int>{30}));
}

void AnEnemyInItsDeathSequenceIsNoBlip()
{
	constexpr int NOW = 120;
	constexpr int TANK = 1, PLANE = 2;
	enum Enemy { OVERKILLED = 50, AT_NO_HEALTH, FALLING, WHOLE, BLIP, LOST_BLIP };
	Reset();
	const SSkirmishAICallback engine = Engine();
	for (const int inSight : {OVERKILLED, AT_NO_HEALTH, FALLING, WHOLE}) {
		owners[inSight] = {2, 1};
		defs[inSight] = inSight == FALLING ? PLANE : TANK;
	}
	flyingDefs = {PLANE};
	neutralUnits = {FALLING};
	// the engine gives a blip a health of -1, and an overkilled unit in sight what is left of it
	healths = {{OVERKILLED, -35.f}, {AT_NO_HEALTH, 0.f}, {FALLING, -35.f}, {BLIP, -1.f}, {LOST_BLIP, -1.f}};
	reason8::DyingUnits dying;
	dying.Destroyed(LOST_BLIP, NOW - 20);
	const auto isAlive = [&](int unitId) { return reason8::IsAliveEnemy(&engine, AI, unitId, NOW, dying); };
	EXPECT(!isAlive(OVERKILLED));
	EXPECT(!isAlive(AT_NO_HEALTH));
	EXPECT(isAlive(FALLING));
	EXPECT(isAlive(WHOLE));
	EXPECT(isAlive(BLIP));
	EXPECT(!isAlive(LOST_BLIP));
	dying.Destroyed(WHOLE, NOW);  // by itself or by a script: it keeps its health
	EXPECT(!isAlive(WHOLE));
}

void SightComesFromTheOwnerNotTheHealth()
{
	Reset();
	const SSkirmishAICallback engine = Engine();
	// a crashing aircraft in sight, whose health is below zero, a blip, whose
	// health the engine gives as below zero too, and a ruin in sight
	owners = {{40, {2, 1}}, {42, {GAIA, 2}}};
	healths = {{40, -35.f}, {41, -1.f}, {42, 600.f}};
	EXPECT(engine.Unit_getHealth(AI, 40) < 0.f && engine.Unit_getHealth(AI, 41) < 0.f);
	EXPECT(reason8::InSight(&engine, AI, 40));
	EXPECT(!reason8::InSight(&engine, AI, 41));
	EXPECT(!reason8::IsGaiaInSight(&engine, AI, 40));
	EXPECT(!reason8::IsGaiaInSight(&engine, AI, 41));
	EXPECT(reason8::IsGaiaInSight(&engine, AI, 42));
}

void AFallingAircraftCountsAndADeadUnitDoesNot()
{
	// a teammate's fighter (type 7) shot down and falling, at negative health
	// and made neutral; a tank (8) in its death sequence, still listed at
	// negative health; a closed turret (9), neutral on the ground, in its death
	// sequence; a fighter flying whole; a nanoframe
	Reset();
	const SSkirmishAICallback engine = Engine();
	flyingDefs = {7};
	healths = {{50, -35.f}, {51, -120.f}, {54, -60.f}, {52, 270.f}, {53, 10.f}};
	neutralUnits = {50, 54};
	beingBuilt = {53};
	EXPECT(reason8::CountsAsFriendly(&engine, AI, 50, 7));
	EXPECT(!reason8::CountsAsFriendly(&engine, AI, 51, 8));
	EXPECT(!reason8::CountsAsFriendly(&engine, AI, 54, 9));
	EXPECT(reason8::CountsAsFriendly(&engine, AI, 52, 7));
	EXPECT(!reason8::CountsAsFriendly(&engine, AI, 53, 7));
	EXPECT(!reason8::CountsAsFriendly(&engine, AI, 52, -1));  // an id the engine no longer lists
}

/* The engine tells the team no destruction of a unit destroyed out of its
 * sight and radar, and lists the unit when it comes into sight before the
 * engine deletes it: a tank shot (60), a nanoframe reclaimed (61), a fighter
 * shot on the ground (63). The general and the army's memory take none of
 * them from the listing. They keep a fighter that falls (62), a tank alive
 * (64), one that destroyed itself and keeps its health (65), which nothing
 * tells from a live one, and a blip on radar (66), whose health and owner the
 * engine does not give. */
void AnEnemyThatCameIntoSightDestroyedIsNotListed()
{
	Reset();
	const SSkirmishAICallback engine = Engine();
	flyingDefs = {7};
	enemies = {60, 61, 63, 64, 65, 66};
	neutral = {62};
	neutralUnits = {62};
	owners = {{60, {2, 1}}, {61, {2, 1}}, {62, {2, 1}}, {63, {2, 1}}, {64, {2, 1}}, {65, {2, 1}}};
	defs = {{60, 8}, {61, 8}, {62, 7}, {63, 7}, {64, 8}, {65, 8}};
	healths = {{60, -212.4f}, {61, 0.f}, {62, -35.f}, {63, -30.f}, {64, 890.f}, {65, 410.f}, {66, -1.f}};
	EXPECT(reason8::InSightDestroyed(&engine, AI, 60));
	EXPECT(reason8::InSightDestroyed(&engine, AI, 61));
	EXPECT(reason8::InSightDestroyed(&engine, AI, 63));
	EXPECT(!reason8::InSightDestroyed(&engine, AI, 62));
	EXPECT(!reason8::InSightDestroyed(&engine, AI, 64));
	EXPECT(!reason8::InSightDestroyed(&engine, AI, 65));
	EXPECT(!reason8::InSightDestroyed(&engine, AI, 66));
	EXPECT(Listed(engine) == (std::vector<int>{64, 65, 66, 62}));
}

/* Only a falling aircraft lives at no health. A unit that keeps its health
 * is not shown destroyed, whatever it is. */
void OnlyAFallingAircraftLivesAtNoHealth()
{
	using reason8::ShownDestroyed;
	static_assert(ShownDestroyed({.health = -212.4f}));                // shot
	static_assert(ShownDestroyed({.health = 0.f}));                    // reclaimed
	static_assert(ShownDestroyed({.health = 0.f, .neutral = true}));   // a wall: neutral, and does not fly
	static_assert(ShownDestroyed({.health = -30.f, .flies = true}));   // an aircraft shot on the ground
	static_assert(!ShownDestroyed({.health = -30.f, .flies = true, .neutral = true}));  // falling
	static_assert(!ShownDestroyed({.health = 0.1f}));                  // a nanoframe just started
	static_assert(!ShownDestroyed({.health = 890.f, .neutral = true}));
	EXPECT(ShownDestroyed({.health = -212.4f}));
}

}  // namespace

int main()
{
	NeutralEnemiesComeInWithoutAlliesOrGaia();
	AnAllyOfAnotherNumberIsNoEnemy();
	AOneWayAllianceBringsInNoNeutralUnit();
	AnEnemyInItsDeathSequenceIsNoBlip();
	SightComesFromTheOwnerNotTheHealth();
	AFallingAircraftCountsAndADeadUnitDoesNot();
	OnlyAFallingAircraftLivesAtNoHealth();
	AnEnemyThatCameIntoSightDestroyedIsNotListed();
	if (failures != 0) {
		std::fprintf(stderr, "%d failed\n", failures);
		return EXIT_FAILURE;
	}
	std::printf("test_enemy_units: all passed\n");
	return EXIT_SUCCESS;
}

/* The side's new construction frames taken from the engine's neutral list
 * (FriendlyFrames.h), through the real Recoil callback struct with a small
 * fake of the engine behind it. test.sh runs it when TEST_RECOIL_DIR names the
 * engine's sources.
 *
 * GPL-2.0-or-later. */

#include "FriendlyFrames.h"
#include "LiveEntities.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <set>
#include <span>
#include <vector>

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
constexpr int OWN_TEAM = 0;
constexpr int ALLIED_TEAM = 1;
constexpr int ENEMY_TEAM = 2;
constexpr int GAIA = 3;
constexpr int FRAME = 3000;
constexpr float NEW_FRAME_HEALTH = 0.1f;  // what Recoil gives one on creation

/* A unit as the engine tells the AI of team 0 of it. */
struct Unit {
	int id = 0;
	int team = OWN_TEAM;
	bool neutral = false;
	bool beingBuilt = false;
	bool named = true;  // false for one on radar only: neither owner nor progress is told
	float health = NEW_FRAME_HEALTH;
	float x = 0.f;
	float y = 0.f;
	float z = 0.f;
};
std::vector<Unit> units;

int AllyTeamOf(int team) { return team == ALLIED_TEAM ? 0 : team; }

const Unit& Find(int id)
{
	return *std::ranges::find(units, id, &Unit::id);
}

template <typename Includes>
int List(int* ids, int size, Includes includes)
{
	int count = 0;
	for (const Unit& unit : units) {
		if (count < size && includes(unit)) {
			ids[count++] = unit.id;
		}
	}
	return count;
}

SSkirmishAICallback Engine()
{
	SSkirmishAICallback engine{};
	// as many as the game has: a list never needs more room
	engine.Unit_getMax = [](int) { return static_cast<int>(units.size()); };
	engine.Game_getMyAllyTeam = [](int) { return AllyTeamOf(OWN_TEAM); };
	// as unit_IsFriendly of AICallback.cpp: no neutral unit is friendly
	engine.getFriendlyUnits = [](int, int* ids, int size) {
		return List(ids, size, [](const Unit& unit) { return !unit.neutral && AllyTeamOf(unit.team) == 0; });
	};
	engine.getNeutralUnits = [](int, int* ids, int size) {
		return List(ids, size, [](const Unit& unit) { return unit.neutral; });
	};
	engine.getNeutralUnitsIn = [](int, float* position, float radius, bool spherical, int* ids, int size) {
		return List(ids, size, [&](const Unit& unit) {
			const float height = spherical ? unit.y - position[1] : 0.f;
			return unit.neutral && std::hypot(unit.x - position[0], height, unit.z - position[2]) < radius;
		});
	};
	engine.Unit_getAllyTeam = [](int, int id) { return Find(id).named ? AllyTeamOf(Find(id).team) : -1; };
	engine.Unit_isBeingBuilt = [](int, int id) { return Find(id).named && Find(id).beingBuilt; };
	engine.Unit_getHealth = [](int, int id) { return Find(id).named ? Find(id).health : -1.f; };
	return engine;
}

std::vector<int> FramesToHelp(const SSkirmishAICallback& engine, std::array<float, 3> position, float radius,
	const reason8::DyingUnits& dying = {})
{
	std::vector<int> storage;
	const std::span<int> ids = reason8::RoomForAllUnits(&engine, AI, storage);
	storage.resize(reason8::FramesToHelpIn(&engine, AI, position.data(), radius, FRAME, dying, ids));
	return storage;
}

std::vector<int> UnitsAndFrames(const SSkirmishAICallback& engine)
{
	std::vector<int> storage;
	const std::span<int> ids = reason8::RoomForAllUnits(&engine, AI, storage);
	storage.resize(reason8::FriendlyUnitsAndFrames(&engine, AI, ids));
	return storage;
}

std::vector<int> EngineFriendly(const SSkirmishAICallback& engine)
{
	std::vector<int> ids(units.size());
	ids.resize(engine.getFriendlyUnits(AI, ids.data(), static_cast<int>(ids.size())));
	return ids;
}

/* What BARb does with the frames: the list of friendly units it makes and
 * looks targets up in (CAllyTeam::UpdateFriendlyUnits, GetFriendlyUnit), and
 * the units of it that its influence map counts (CInfluenceMap::Apply), both
 * as FriendlyFrames.patch has them. */
struct Barb {
	reason8::FramesForBarb frames;
	std::set<int> friendly;

	void Update(const SSkirmishAICallback& engine, bool deciding, const reason8::DyingUnits& dying = {})
	{
		const std::vector<int> listed = EngineFriendly(engine);
		friendly = {listed.begin(), listed.end()};
		for (const int id : frames.Read(&engine, AI, deciding, FRAME, dying)) {
			EXPECT(friendly.insert(id).second);  // in one of the two lists only
		}
	}

	std::vector<int> CountedInInfluence() const
	{
		std::vector<int> counted;
		std::ranges::copy_if(friendly, std::back_inserter(counted), [&](int id) { return !frames.Has(id); });
		return counted;
	}
};

void OwnAndAlliedNewFramesAreListed()
{
	const SSkirmishAICallback engine = Engine();
	units = {
		{.id = 10, .team = OWN_TEAM},
		{.id = 11, .team = OWN_TEAM, .neutral = true, .beingBuilt = true},
		{.id = 12, .team = ALLIED_TEAM, .neutral = true, .beingBuilt = true},
		{.id = 13, .team = ALLIED_TEAM, .beingBuilt = true},  // past 5%: friendly to the engine
	};
	EXPECT(UnitsAndFrames(engine) == (std::vector<int>{10, 13, 11, 12}));  // each once
	EXPECT(FramesToHelp(engine, {}, 100.f) == (std::vector<int>{11, 12}));
	Barb barb;
	barb.Update(engine, true);
	EXPECT(barb.friendly == (std::set<int>{10, 11, 12, 13}));
}

void OtherNeutralUnitsAreNeverListed()
{
	const SSkirmishAICallback engine = Engine();
	units = {
		{.id = 20, .team = ENEMY_TEAM, .neutral = true, .beingBuilt = true},  // in sight
		{.id = 21, .team = ENEMY_TEAM, .neutral = true, .beingBuilt = true, .named = false},  // on radar
		{.id = 22, .team = GAIA, .neutral = true},
		{.id = 23, .team = GAIA, .neutral = true, .beingBuilt = true},
		{.id = 24, .team = ALLIED_TEAM, .neutral = true},  // a finished wall
		{.id = 25, .team = OWN_TEAM, .neutral = true},     // a crashing aircraft
		{.id = 26, .team = ENEMY_TEAM},
	};
	EXPECT(UnitsAndFrames(engine).empty());
	EXPECT(FramesToHelp(engine, {}, 1000.f).empty());
	Barb barb;
	barb.Update(engine, true);
	EXPECT(barb.friendly.empty());
}

/* The engine fills a list in its own order and stops at the end of the buffer:
 * with room for every unit, the units dropped later push no frame out. */
void UnitsDroppedLaterPushNoFrameOut()
{
	const SSkirmishAICallback engine = Engine();
	units = {
		{.id = 40, .team = OWN_TEAM},
		{.id = 41, .team = OWN_TEAM},
		{.id = 42, .team = GAIA, .neutral = true},
		{.id = 43, .team = OWN_TEAM, .neutral = true, .beingBuilt = true},
	};
	EXPECT(UnitsAndFrames(engine) == (std::vector<int>{40, 41, 43}));
	EXPECT(FramesToHelp(engine, {}, 100.f) == (std::vector<int>{43}));
	Barb barb;
	barb.Update(engine, true);
	EXPECT(barb.friendly == (std::set<int>{40, 41, 43}));

	units.push_back({.id = 44, .team = ALLIED_TEAM, .neutral = true, .beingBuilt = true});
	barb.Update(engine, true);  // the storage grows with the game
	EXPECT(barb.friendly == (std::set<int>{40, 41, 43, 44}));

	std::vector<int> tooSmall(2);
	EXPECT(reason8::FriendlyUnitsAndFrames(&engine, AI, tooSmall) == 2);
}

void OnlyFramesWithinTheRadiusCanBeHelped()
{
	const SSkirmishAICallback engine = Engine();
	units = {
		{.id = 30, .team = ALLIED_TEAM, .neutral = true, .beingBuilt = true, .x = 1000.f, .z = 2100.f},
		{.id = 31, .team = OWN_TEAM, .neutral = true, .beingBuilt = true, .x = 1000.f, .z = 5000.f},
		{.id = 32, .team = ENEMY_TEAM, .neutral = true, .beingBuilt = true, .x = 1000.f, .z = 2050.f},
		{.id = 33, .team = OWN_TEAM, .neutral = true, .beingBuilt = true, .x = 1000.f, .y = 400.f, .z = 2000.f},
	};
	EXPECT(FramesToHelp(engine, {1000.f, 0.f, 2000.f}, 500.f) == (std::vector<int>{30, 33}));
	EXPECT(FramesToHelp(engine, {1000.f, 0.f, 5000.f}, 500.f) == (std::vector<int>{31}));
	// on a hill above the builder: out of reach by the height alone
	EXPECT(FramesToHelp(engine, {1000.f, 0.f, 2000.f}, 300.f) == (std::vector<int>{30}));
}

void DeadFramesAreNeitherHelpedNorGivenToBarb()
{
	const SSkirmishAICallback engine = Engine();
	units = {
		{.id = 60, .team = ALLIED_TEAM, .neutral = true, .beingBuilt = true, .health = 0.f},
		{.id = 61, .team = ALLIED_TEAM, .neutral = true, .beingBuilt = true, .health = -5.f},
		{.id = 62, .team = OWN_TEAM, .neutral = true, .beingBuilt = true},  // reported destroyed
		{.id = 63, .team = OWN_TEAM, .neutral = true, .beingBuilt = true},
	};
	reason8::DyingUnits dying;
	dying.Destroyed(62, FRAME - 1);
	EXPECT(FramesToHelp(engine, {}, 100.f, dying) == (std::vector<int>{63}));
	Barb barb;
	barb.Update(engine, true, dying);
	EXPECT(barb.friendly == (std::set<int>{63}));
}

/* What the bot shares builders by (SharingLive.cpp): a teammate that has just
 * started its second-tier factory, or whose only builder has just died, shows in
 * no other way. */
void TheLivingUnitsOfTheSideHaveItsNewFramesAndNoDeadUnit()
{
	const SSkirmishAICallback engine = Engine();
	units = {
		{.id = 100, .team = OWN_TEAM, .health = 500.f},
		{.id = 101, .team = OWN_TEAM, .health = 500.f},  // it destroyed itself: only the event tells
		{.id = 102, .team = ALLIED_TEAM, .health = 500.f},
		{.id = 103, .team = ALLIED_TEAM, .health = 0.f},
		{.id = 104, .team = ALLIED_TEAM, .health = -20.f},
		{.id = 105, .team = ENEMY_TEAM, .health = 500.f},
		{.id = 106, .team = ALLIED_TEAM, .neutral = true, .beingBuilt = true},
		{.id = 107, .team = OWN_TEAM, .neutral = true, .beingBuilt = true},
		{.id = 108, .team = ALLIED_TEAM, .neutral = true, .beingBuilt = true, .health = 0.f},
		{.id = 109, .team = ENEMY_TEAM, .neutral = true, .beingBuilt = true},
	};
	reason8::DyingUnits dying;
	dying.Destroyed(101, FRAME - 1);
	EXPECT(reason8::LivingFriendlyUnitsAndFrames(&engine, AI, FRAME, dying) == (std::vector<int>{100, 102, 106, 107}));
	units.clear();
	EXPECT(reason8::LivingFriendlyUnitsAndFrames(&engine, AI, FRAME, dying).empty());
}

/* An order to help build finds its target in BARb's list from the first
 * second until after the engine lists the frame itself, once at every time. */
void AFrameStaysATargetWhenItsNeutralityEnds()
{
	const SSkirmishAICallback engine = Engine();
	for (const int owner : {OWN_TEAM, ALLIED_TEAM}) {
		units = {{.id = 70, .team = owner, .neutral = true, .beingBuilt = true}};
		Barb barb;
		barb.Update(engine, true);
		EXPECT(barb.friendly.contains(70));
		EXPECT(barb.frames.Has(70));
		EXPECT(FramesToHelp(engine, {}, 100.f) == (std::vector<int>{70}));

		units[0].neutral = false;
		barb.Update(engine, true);
		EXPECT(barb.friendly.contains(70));
		EXPECT(!barb.frames.Has(70));
		EXPECT(FramesToHelp(engine, {}, 100.f).empty());  // the engine's friendly list has it now
	}
}

void BarbKeepsItsOwnListWhileThePolicyDoesNotDecide()
{
	const SSkirmishAICallback engine = Engine();
	units = {
		{.id = 80, .team = OWN_TEAM},
		{.id = 81, .team = ALLIED_TEAM, .neutral = true, .beingBuilt = true},
	};
	Barb barb;
	barb.Update(engine, false);
	EXPECT(barb.friendly == (std::set<int>{80}));
	barb.Update(engine, true);
	EXPECT(barb.friendly == (std::set<int>{80, 81}));
	barb.Update(engine, false);  // nothing stays of the time it decided
	EXPECT(barb.friendly == (std::set<int>{80}));
	EXPECT(!barb.frames.Has(81));
}

/* BARb's influence map gives a unit the full power of its type however little
 * of it is built, so it counts what the engine calls friendly, as before. */
void NewFramesAddNoPowerToTheInfluenceMap()
{
	const SSkirmishAICallback engine = Engine();
	units = {
		{.id = 93, .team = OWN_TEAM, .neutral = true, .beingBuilt = true},     // a turret just started
		{.id = 92, .team = ALLIED_TEAM, .neutral = true, .beingBuilt = true},  // an ally's fighter on the pad
		{.id = 91, .team = ALLIED_TEAM, .beingBuilt = true},                   // a turret past 5%
		{.id = 90, .team = OWN_TEAM},                                          // a finished turret
	};
	Barb barb;
	barb.Update(engine, true);
	EXPECT(barb.friendly == (std::set<int>{90, 91, 92, 93}));
	EXPECT(barb.CountedInInfluence() == (std::vector<int>{90, 91}));

	units[0].neutral = false;  // the turret passes 5%, the fighter is still on the pad
	barb.Update(engine, true);
	EXPECT(barb.CountedInInfluence() == (std::vector<int>{90, 91, 93}));
	units[1].neutral = units[1].beingBuilt = false;  // finished
	barb.Update(engine, true);
	EXPECT(barb.CountedInInfluence() == (std::vector<int>{90, 91, 92, 93}));
}

/* The policy points only at a unit among its inputs, so a new frame has to be
 * an input, a candidate to be helped and in BARb's list. */
void ThePolicyCanChooseToHelpANewFrame()
{
	const SSkirmishAICallback engine = Engine();
	for (const int owner : {OWN_TEAM, ALLIED_TEAM}) {
		units = {
			{.id = 50, .team = OWN_TEAM, .beingBuilt = true, .x = 100.f},
			{.id = 51, .team = owner, .neutral = true, .beingBuilt = true, .x = 200.f},
		};
		std::vector<int> candidates = EngineFriendly(engine);
		std::ranges::copy(FramesToHelp(engine, {}, 1500.f), std::back_inserter(candidates));
		std::vector<reason8::LiveUnit> live;
		for (const int id : UnitsAndFrames(engine)) {
			live.push_back({.id = id, .type = 0, .x = Find(id).x, .z = Find(id).z, .finished = false});
		}
		reason8::PolicyInputs inputs;
		reason8::EntitySlots slots;
		reason8::FillEntities(inputs, slots, 0.f, 0.f, live, {}, {});
		std::vector<float> logits(reason8::policy::TARGETS, reason8::policy::NEGATIVE);
		logits[0] = 1.f;  // the nearer frame, past 5%
		logits[1] = 3.f;  // the new one
		const reason8::TargetChoice choice = reason8::ScorePolicyTargets(
			"assist", logits, slots, candidates, std::vector<bool>(candidates.size(), false));
		EXPECT(choice.seen == 2);
		EXPECT(choice.chosen >= 0 && candidates[choice.chosen] == 51);
		Barb barb;
		barb.Update(engine, true);
		EXPECT(barb.friendly.contains(51));
	}
}

}  // namespace

int main()
{
	OwnAndAlliedNewFramesAreListed();
	OtherNeutralUnitsAreNeverListed();
	UnitsDroppedLaterPushNoFrameOut();
	OnlyFramesWithinTheRadiusCanBeHelped();
	DeadFramesAreNeitherHelpedNorGivenToBarb();
	TheLivingUnitsOfTheSideHaveItsNewFramesAndNoDeadUnit();
	AFrameStaysATargetWhenItsNeutralityEnds();
	BarbKeepsItsOwnListWhileThePolicyDoesNotDecide();
	NewFramesAddNoPowerToTheInfluenceMap();
	ThePolicyCanChooseToHelpANewFrame();
	if (failures != 0) {
		std::fprintf(stderr, "%d failed\n", failures);
		return EXIT_FAILURE;
	}
	std::printf("test_friendly_frames: all passed\n");
	return EXIT_SUCCESS;
}

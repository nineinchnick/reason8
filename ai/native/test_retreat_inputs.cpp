/* Tests of RetreatInputs.h: the learned retreat's inputs, against values
 * worked out by hand from tools/sql/learned_retreat. ai/native/test.sh
 * compiles and runs it before the library is built; the general's retreat
 * logs its rows with log_inputs on, which tools/learned_retreat_parity.py
 * compares with the queries' over the game's state export.
 *
 * GPL-2.0-or-later. */

#include "RetreatInputs.h"
#include "RetreatOrders.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace reason8::retreat;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		if (failures < 20) {
			std::fprintf(stderr, "test_retreat_inputs.cpp:%d: %s\n", line, what.c_str());
		}
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

void TestDispatch()
{
	struct Control final : reason8::ArmyControl {
		std::set<int> units{1, 2};
		bool accept = false;
		int calls = 0;
		const std::set<int>& Units() const override { return units; }
		std::vector<reason8::Gesture::Order> Give(const reason8::Gesture& gesture) override
		{
			++calls;
			return accept ? gesture.orders : std::vector<reason8::Gesture::Order>{};
		}
	} control;
	Orders orders;
	reason8::Gesture move;
	move.orders.push_back({1, 10.f, 20.f});
	const reason8::Gesture::Order base{1, 50.f, 70.f};
	EXPECT(orders.Start(control, move, 30).empty());
	EXPECT(!orders.Contains(1));
	EXPECT(orders.CoolingDown(1, 30) && orders.CoolingDown(1, 929) && !orders.CoolingDown(1, 930));
	orders.Forget(1);
	EXPECT(!orders.CoolingDown(1, 30));
	control.accept = true;
	orders.Start(control, move, 45);
	EXPECT(orders.MoveFailed(control, base, true, 46) < 0);
	EXPECT(orders.Contains(1) && control.calls == 2);
	EXPECT(orders.MoveFailed(control, base, false, 50) < 0);
	EXPECT(orders.Contains(1) && control.calls == 3);
	EXPECT(orders.MoveFailed(control, base, false, 60) == 45);
	EXPECT(!orders.Contains(1) && control.calls == 3);
	UnitHits hits;
	for (int frame = 75; frame < 960; frame += 15) {
		hits.Damaged(frame - 1, 10.f);
		EXPECT(hits.Hit(frame) && !orders.Contains(1) && orders.CoolingDown(1, frame));
	}
	EXPECT(!orders.CoolingDown(1, 960));
	orders.Start(control, move, 960);
	control.accept = false;
	EXPECT(orders.MoveFailed(control, base, false, 970) == 960);
	EXPECT(!orders.Contains(1) && orders.CoolingDown(1, 975));
	orders.Forget(1);
	EXPECT(!orders.CoolingDown(1, 975));

	control.accept = true;
	orders.Start(control, move, 990);
	EXPECT(orders.Contains(1));
	EXPECT(orders.Failed(1, 1010) == 990);
	EXPECT(!orders.Contains(1) && orders.CoolingDown(1, 1020));
	EXPECT(orders.Failed(1, 1021) < 0);

	// Synchronous rejection inside Give must enter active first so OrderRejected
	// sees the retreat, records the failure once, and starts the 30 s cooldown.
	struct RejectingControl final : reason8::ArmyControl {
		std::set<int> units{1};
		Orders* target = nullptr;
		int failedSince = -1;
		const std::set<int>& Units() const override { return units; }
		std::vector<reason8::Gesture::Order> Give(const reason8::Gesture& gesture) override
		{
			failedSince = target->Failed(gesture.orders[0].unitId, 1100);
			return {};
		}
	} rejecting;
	rejecting.target = &orders;
	EXPECT(orders.Start(rejecting, move, 1100).empty());
	EXPECT(rejecting.failedSince == 1100);
	EXPECT(!orders.Contains(1) && orders.CoolingDown(1, 1100) && !orders.CoolingDown(1, 2000));
}

void TestStandoffs()
{
	EXPECT(ReadMode(nullptr) == Mode::LEARNED && ReadMode("") == Mode::LEARNED);
	EXPECT(ReadMode("learned") == Mode::LEARNED && ReadMode("off") == Mode::OFF);
	EXPECT(ReadMode("standoff") == Mode::STANDOFF && ReadMode("posthit") == Mode::POSTHIT);
	EXPECT(ReadMode("other") == Mode::UNKNOWN);

	Standoffs steps;
	reason8::Gesture moves;
	Moment unit;
	unit.x = 300.f;
	unit.z = 400.f;
	steps.Add(moves, 1, 15, unit, {}, 1000.f, 1000.f);
	EXPECT(moves.orders.size() == 1 && steps.Count() == 0);
	EXPECT(moves.orders[0].x == 156.f && moves.orders[0].z == 208.f);
	steps.Accepted(1, 15);
	EXPECT(steps.Stepped(1, 15) && !steps.Stepped(1, 16));
	steps.Add(moves, 1, 314, unit, {}, 1000.f, 1000.f);
	EXPECT(moves.orders.size() == 1 && steps.Count() == 1);
	steps.Add(moves, 2, 314, unit, {}, 1000.f, 1000.f);
	steps.Add(moves, 1, 315, unit, {}, 1000.f, 1000.f);
	EXPECT(moves.orders.size() == 3);
	steps.Accepted(1, 315);
	steps.Forget(1);
	unit.x = 50.f;
	unit.z = 0.f;
	steps.Add(moves, 1, 316, unit, {}, 1000.f, 1000.f);
	EXPECT(moves.orders.size() == 4 && moves.orders.back().x == 0.f);
	unit.x = 0.f;
	steps.Add(moves, 3, 316, unit, {}, 1000.f, 1000.f);
	EXPECT(moves.orders.size() == 4);
	steps.Add(moves, 4, 316, unit, Homes{500.f, 0.f}, 100.f, 100.f);
	EXPECT(moves.orders.back().x == 100.f && steps.Count() == 2);
}

void TestCut()
{
	Cut cut;
	EXPECT(cut.Read(0.85f, "0.80") && cut.value == 0.80f && std::string(cut.source) == "option");
	EXPECT(cut.Read(0.80f, nullptr) && cut.value == 0.80f && std::string(cut.source) == "manifest");
	EXPECT(!cut.Read(0.80f, "nan"));
	EXPECT(!cut.Read(0.80f, "0.5x"));
}

bool Near(double a, double b)
{
	return std::abs(a - b) <= 1e-5 * std::max(1., std::abs(b));
}

std::size_t At(const char* name)
{
	for (std::size_t index = 0; index < INPUTS; ++index) {
		if (std::string(INPUT_NAMES[index]) == name) {
			return index;
		}
	}
	return INPUTS;
}

void Look(UnitHits& hits, int moment, int healthPercent)
{
	hits.Health(moment, healthPercent);
	hits.Second(moment);
}

void TestDamageAndEpisodes()
{
	UnitHits onlyHealth;
	EXPECT(onlyHealth.Empty());
	onlyHealth.Health(30, 100);
	EXPECT(!onlyHealth.Empty());
	onlyHealth.Forget(30 + RECENT_FRAMES + 1);
	EXPECT(onlyHealth.Empty());

	UnitHits hits;
	Look(hits, 0, 100);
	EXPECT(!hits.Hit(0));
	hits.Damaged(30, 7.f);  // the second before: out of the window (30, 60]
	hits.Damaged(31, 40.f);
	hits.Damaged(60, 10.f);
	hits.Damaged(61, 5.f);  // in the next second
	EXPECT(Near(hits.DamageIn(30, 60), 50.));
	EXPECT(hits.Hit(60));
	Look(hits, 60, 80);
	EXPECT(hits.FramesIntoEpisode(60) == 0);
	hits.Health(75, 79);
	Look(hits, 90, 78);
	EXPECT(hits.FramesIntoEpisode(90) == 30);
	EXPECT(hits.FramesIntoEpisode(105) == 45);  // between seconds: in the last second's fight
	EXPECT(std::isnan(hits.HealthBefore(90)));
	EXPECT(hits.HealthBefore(210) == 80.f);
	EXPECT(hits.HealthBefore(225) == 79.f);  // a half second reads the check 5 s before
	// a gap of exactly EPISODE_GAP frames goes on with the fight; one more starts a new one
	hits.Damaged(90 + EPISODE_GAP, 1.f);
	Look(hits, 90 + EPISODE_GAP, 70);
	EXPECT(hits.FramesIntoEpisode(90 + EPISODE_GAP) == 30 + EPISODE_GAP);
	const int later = 90 + 2 * EPISODE_GAP + SECOND_FRAMES;
	hits.Damaged(later, 1.f);
	Look(hits, later, 60);
	EXPECT(hits.FramesIntoEpisode(later) == 0);
	hits.Health(later + 15, 59);
	hits.Forget(later + 15 + RECENT_FRAMES);  // keeps what that moment reads
	EXPECT(hits.HealthBefore(later + 15 + RECENT_FRAMES) == 59.f);
	EXPECT(Near(hits.DamageIn(0, later), 0.));
	EXPECT(!hits.Empty());  // the fight is remembered
}

void TestAround()
{
	const std::vector<Neighbour> neighbours = {
		{1, 0, true, true, 100.f, 100.f, 50.f},     // the hit unit itself
		{2, 0, true, true, 500.f, 100.f, 60.f},     // own, 400 away
		{3, 1, true, true, 100.f, 700.f, 70.f},     // an ally's, 600 away: in
		{4, 1, true, true, 600.f, 600.f, 80.f},     // 707 away: out
		{5, 2, false, true, 100.f, 300.f, 200.f},   // an enemy in sight
		{6, 2, false, false, 300.f, 100.f, 300.f},  // an enemy defence in sight
	};
	const Around around = CountAround(1, 0, 100.f, 100.f, neighbours);
	EXPECT(Near(around.sideArmyMetal, 130.));
	EXPECT(Near(around.ownArmyMetal, 60.));
	EXPECT(around.sideArmyUnits == 2);
	EXPECT(Near(around.seenEnemyArmyMetal, 200.));
	EXPECT(around.seenEnemyArmyUnits == 1);
	EXPECT(Near(around.enemyDefenceMetal, 300.));
}

void TestExposure()
{
	const std::vector<Neighbour> neighbours = {
		{2, 0, true, true, 50.f, 0.f, 60.f, 300.f},
		{3, 0, true, false, 300.f, 400.f, 1000.f, 0.f, true},
		{4, 1, true, false, 10.f, 0.f, 1000.f, 0.f, true},
		{5, 2, false, true, 600.f, 0.f, 80.f, 600.f},
		{6, 2, false, false, 720.f, 0.f, 90.f, 600.f},
		{7, 2, false, false, 900.f, 0.f, 100.f, 1200.f},
	};
	const Around around = CountAround(1, 0, 0.f, 0.f, neighbours, 400.f);
	EXPECT(around.exposed);
	EXPECT(around.sideArmyUnits == 1 && around.sideArmyMetal == 60.);
	EXPECT(around.ownArmyMetal == 60.);
	EXPECT(around.enemyInRangeMetal == 180.);
	EXPECT(around.enemyNearRangeMetal == 270.);
	EXPECT(around.outrangedEnemyMetal == 80.);
	EXPECT(around.nearestEnemyClearance == 0.);
	EXPECT(around.ownCommanderDistance == 500.);
	const Row row = Inputs({}, {}, around, {});
	EXPECT(row[At("own_commander_distance")] == 350.f);
	const Around inside = CountAround(1, 0, 1.f, 0.f, {neighbours[3]});
	const Row missing = Inputs({}, {}, inside, {});
	EXPECT(missing[At("own_commander_distance")] == 9999.f);
	EXPECT(missing[At("nearest_enemy_clearance")] == -120.f);
	const Around approaching = CountAround(1, 0, 0.f, 0.f, {neighbours[4]});
	EXPECT(approaching.exposed && approaching.nearestEnemyClearance == 600.);
	const Around empty = CountAround(1, 0, 0.f, 0.f, {});
	EXPECT(!empty.exposed && empty.nearestEnemyClearance == 600. && empty.ownCommanderDistance == 9999.);
}

void TestRow()
{
	UnitType type;
	type.army = true;
	type.classIndex = 2;
	type.metal = 50.f;
	type.health = 400.f;
	type.speed = 60.f;
	type.range = 300.f;
	Moment moment;
	moment.frame = 3600;
	moment.x = 300.f;
	moment.z = 400.f;
	moment.healthPercent = 70;
	moment.healthBefore = 90.f;
	moment.damage1s = 40.;
	moment.damage5s = 80.;
	moment.framesIntoEpisode = 120;
	Around around;
	around.sideArmyMetal = 150.;
	around.ownArmyMetal = 100.;
	around.sideArmyUnits = 3;
	around.seenEnemyArmyMetal = 120.;
	around.seenEnemyArmyUnits = 2;
	around.enemyDefenceMetal = 80.;
	const Homes homes{0.f, 0.f, 300.f, 900.f};
	const Row row = Inputs(moment, type, around, homes);
	EXPECT(row[At("health_pct")] == 70.f);
	EXPECT(row[At("health_pct_5s_before")] == 90.f);
	EXPECT(Near(row[At("damage_1s_share")], 0.1));
	EXPECT(Near(row[At("damage_5s_share")], 0.2));
	EXPECT(row[At("minute")] == 2.f);
	EXPECT(row[At("frames_into_episode")] == 120.f);
	EXPECT(row[At("side_army_units")] == 3.f);
	EXPECT(Near(row[At("home_distance")], 500.));
	EXPECT(Near(row[At("front")], 0.5));  // 500 from its start and from the enemy's
	EXPECT(Near(row[At("seen_balance")], 200. / 400.));
	EXPECT(row[At("class_index")] == 2.f);

	moment.healthBefore = std::nanf("");
	const Row alone = Inputs(moment, type, Around(), Homes{300.f, 400.f, 300.f, 400.f});
	EXPECT(std::isnan(alone[At("health_pct_5s_before")]));
	EXPECT(std::isnan(alone[At("front")]));  // standing on both starts
	EXPECT(alone[At("seen_balance")] == 1.f);
	EXPECT(std::isnan(Inputs(moment, type, Around(), Homes{})[At("front")]));  // no enemy start

	type.health = 0.f;
	const Row unknown = Inputs(moment, type, around, homes);
	EXPECT(std::isnan(unknown[At("damage_1s_share")]));
	EXPECT(std::isnan(unknown[At("damage_5s_share")]));
}

void TestNames()
{
	std::vector<std::string> names(INPUT_NAMES.begin(), INPUT_NAMES.end());
	EXPECT(SameInputs(names));
	names.resize(LEGACY_INPUTS);
	EXPECT(SameInputs(names));
	std::swap(names[0], names[1]);
	EXPECT(!SameInputs(names));
	names.pop_back();
	EXPECT(!SameInputs(names));
}

}  // namespace

int main()
{
	TestDispatch();
	TestStandoffs();
	TestCut();
	TestDamageAndEpisodes();
	TestAround();
	TestExposure();
	TestRow();
	TestNames();
	if (failures > 0) {
		std::fprintf(stderr, "test_retreat_inputs: %d failed\n", failures);
		return 1;
	}
	std::printf("test_retreat_inputs: all passed\n");
	return 0;
}

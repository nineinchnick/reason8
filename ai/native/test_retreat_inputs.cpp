/* Tests of RetreatInputs.h: the learned retreat's inputs, against values
 * worked out by hand from tools/sql/learned_retreat. ai/native/test.sh
 * compiles and runs it before the library is built; the general's retreat
 * logs its rows with log_inputs on, which tools/learned_retreat_parity.py
 * compares with the queries' over the game's state export.
 *
 * GPL-2.0-or-later. */

#include "RetreatInputs.h"
#include "RetreatOrders.h"
#include "TacticalOfficer.h"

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

void TestOfficer()
{
	using namespace reason8;
	tactical::Policy policy;
	EXPECT(policy.Read("off") && !policy.enabled);
	EXPECT(!policy.Read("full.300.90.-30.60.10x"));
	EXPECT(!policy.Read("local.300.90.10.101.0"));
	EXPECT(policy.Read("local.300.90.0.0.0") && !policy.engage);
	EXPECT(policy.Read("full.300.90.-30.60.10") && policy.engage);
	const Gesture::Order own{1, 200.f, 100.f};
	const Gesture::Order haven{1, 0.f, 0.f};
	const auto empty = tactical::Observe(own, 300.f, {});
	EXPECT(!empty.PullBack(own, haven, 300.f, {}));
	EXPECT(!empty.Spacing(own, policy, 300.f, 1.f, true));
	EXPECT(empty.target == -1);

	std::vector<tactical::Neighbour> units{
		{1, 200, 100, 300, 500, true},
		{2, 100, 200, 200, 100, true},
		{3, 300, 100, 200, 100},
		{4, 200, 0, 200, 100},
		{5, 400, 100, 0, 100, false, tactical::TargetScore(policy, 100, 100, 50)},
	};
	const auto contact = tactical::Observe(own, 300.f, units);
	EXPECT(contact.friendly == 100 && contact.enemy == 200);
	EXPECT(contact.target == 5);
	units.back().score = tactical::TargetScore(policy, 100, 1, 0);
	EXPECT(tactical::Observe(own, 300.f, units).target == 3);
	const auto pullback = contact.PullBack(own, haven, 300.f, units);
	EXPECT(pullback && pullback->x < own.x && pullback->z > own.z);
	const auto spacing = contact.Spacing(own, policy, 300.f, 1.f, true);
	EXPECT(spacing && spacing->x == 30.f && spacing->z == 100.f);
	tactical::Orders orders;
	orders.Space(own, Gesture::Order{1, 263, 100});
	EXPECT(orders.move.orders.empty());
	orders.Space(own, Gesture::Order{1, 264, 100});
	orders.Space(haven, std::nullopt);
	EXPECT(orders.move.orders.size() == 2);
	orders.Focus(own, 5, 5);
	orders.Focus(own, -1, 5);
	EXPECT(orders.focus.empty());
	orders.Focus(own, 3, 5);
	orders.Focus({2, 0, 0}, 3, -1);
	orders.Focus({6, 0, 0}, 4, -1);
	EXPECT(orders.focus.size() == 2 && orders.focus.at(3).orders.size() == 2);
	EXPECT(orders.focus.at(4).target == 4);
}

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
	std::swap(names[0], names[1]);
	EXPECT(!SameInputs(names));
	names.pop_back();
	EXPECT(!SameInputs(names));
}

}  // namespace

int main()
{
	TestOfficer();
	TestDispatch();
	TestCut();
	TestDamageAndEpisodes();
	TestAround();
	TestRow();
	TestNames();
	if (failures > 0) {
		std::fprintf(stderr, "test_retreat_inputs: %d failed\n", failures);
		return 1;
	}
	std::printf("test_retreat_inputs: all passed\n");
	return 0;
}

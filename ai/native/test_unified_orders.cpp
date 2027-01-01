/* Tests of the unified player's gestures as orders to units (UnifiedOrders.h), for each of
 * the network's 28 actions, without the engine. ai/native/test.sh compiles and runs it.
 *
 * GPL-2.0-or-later. */

#include "UnifiedOrders.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using namespace reason8::unified;

int failures = 0;

bool Expect(bool condition, const char* what, int line)
{
	if (!condition) {
		std::fprintf(stderr, "test_unified_orders.cpp:%d: %s\n", line, what);
		++failures;
	}
	return condition;
}
#define EXPECT(condition) Expect((condition), #condition, __LINE__)

enum Type { COMMANDER = 101, BOT_LAB, SOLAR, PAWN, BUILDER, REZBOT, CORAK };
const std::vector<std::string> VOCABULARY
	= {"<UNK>", "armcom", "armlab", "armsolar", "armpw", "armck", "armrectr", "corak", "corlab"};  // no corlab in this game

const MapInfo MAP = {.width = 8000.f, .height = 8000.f, .id = 0};
constexpr int TEAM = 3;
constexpr int NEAR_ALLY = 4;
constexpr int FAR_ALLY = 5;

UnitBook TestBook()
{
	const std::vector<UnitType> types = {
		{COMMANDER, "armcom", false, 300.f, {BOT_LAB, SOLAR}},
		{BOT_LAB, "armlab", true, 100.f, {PAWN, BUILDER}},
		{SOLAR, "armsolar", true, 0.f, {}},
		{PAWN, "armpw", false, 0.f, {}},
		{BUILDER, "armck", false, 80.f, {SOLAR}},
		{REZBOT, "armrectr", false, 200.f, {}},
		{CORAK, "corak", false, 0.f, {}},
	};
	std::unordered_map<std::string, int> ids;
	for (std::size_t id = 1; id < VOCABULARY.size(); ++id) {
		ids[VOCABULARY[id]] = static_cast<int>(id);
	}
	return UnitBook(types, ids);
}

/* The rules of a flat map with a build grid of 16 and one place that is taken. */
class FlatMap : public GameRules {
public:
	std::unordered_map<int, bool> repeating;  // by factory
	std::vector<Point> taken;
	std::optional<Facing> onlyFacing;  // the one way a building fits

	bool IsAble(int type, Ability ability) const override
	{
		switch (ability) {
			case Ability::MOVE:
			case Ability::FIGHT:
			case Ability::PATROL:
			case Ability::GUARD: return type != SOLAR;
			case Ability::ATTACK: return type == PAWN || type == COMMANDER;
			case Ability::REPAIR:
			case Ability::RECLAIM: return type == COMMANDER || type == BUILDER || type == REZBOT;
			case Ability::RESURRECT: return type == REZBOT;
			case Ability::REPEAT: return type == BOT_LAB;
			case Ability::SELF_DESTRUCT: return true;
		}
		return false;
	}

	bool CanBuild(int type, int built) const override
	{
		return (type == COMMANDER && (built == BOT_LAB || built == SOLAR)) || (type == BUILDER && built == SOLAR)
			|| (type == BOT_LAB && (built == PAWN || built == BUILDER));
	}

	bool IsExtractor(int built) const override { return extractors.contains(built); }

	std::unordered_set<int> extractors;

	std::optional<Point> SiteAt(int, Point wanted, Facing facing, const Board&) const override
	{
		if (onlyFacing && facing != *onlyFacing) {
			return std::nullopt;
		}
		const Point site = {16.f * std::round(wanted.x / 16.f), 16.f * std::round(wanted.z / 16.f)};
		return std::ranges::find(taken, site) == taken.end() ? std::optional(site) : std::nullopt;
	}

	Point SidesOf(int, Facing) const override { return {80.f, 80.f}; }

	std::optional<bool> Repeats(int unitId) const override
	{
		const auto found = repeating.find(unitId);
		return found == repeating.end() ? std::nullopt : std::optional(found->second);
	}
};

SeenUnit Unit(int id, int type, Point place, int team = TEAM) { return {.id = id, .type = type, .team = team, .place = place}; }

// the units of the test, one of each kind
enum Id { COM = 1, LAB, SECOND_LAB, SOLAR_NEAR, SOLAR_FAR, PAWN_LEFT, PAWN_RIGHT, CK, REZ, ALLY_PAWN = 20, ALLY_FAR, FOE = 30, DOT, WRECK = 40, ROCK };

struct Table {
	UnitBook book = TestBook();
	FlatMap rules;
	Board board;
	Outputs outputs;
	Decision decision;

	Table()
	{
		board.own = {Unit(COM, COMMANDER, {4000.f, 4000.f}), Unit(LAB, BOT_LAB, {3000.f, 3000.f}),
			Unit(SECOND_LAB, BOT_LAB, {3200.f, 3000.f}), Unit(SOLAR_FAR, SOLAR, {4300.f, 4000.f}),
			Unit(SOLAR_NEAR, SOLAR, {4100.f, 4000.f}), Unit(PAWN_RIGHT, PAWN, {5000.f, 4000.f}),
			Unit(PAWN_LEFT, PAWN, {3000.f, 4000.f}), Unit(CK, BUILDER, {4000.f, 4200.f}), Unit(REZ, REZBOT, {4000.f, 3800.f})};
		board.allies = {Unit(ALLY_FAR, PAWN, {7000.f, 7000.f}, FAR_ALLY), Unit(ALLY_PAWN, PAWN, {4400.f, 4400.f}, NEAR_ALLY)};
		board.enemies = {Unit(FOE, CORAK, {4600.f, 4000.f}, 9)};
		board.blips.push_back({.id = DOT, .place = {4700.f, 4000.f}});
		outputs.built.assign(VOCABULARY.size(), 0.f);
		outputs.targetBuilding.assign(VOCABULARY.size(), 0.f);
		decision.point = {4000.f, 4000.f};
		decision.secondPoint = {4400.f, 4000.f};
		decision.radius = 200.f;
	}

	Plan Make(ActionKind action, std::vector<int> units, bool shift = false)
	{
		decision.action = action;
		decision.units = std::move(units);
		decision.shift = shift;
		return OrderPlanner(board, book, MAP, rules).Make(decision, outputs);
	}
};

const Target WRECK_TARGET = {.kind = TargetKind::FEATURE, .id = WRECK, .place = {4100.f, 4100.f}, .resurrectable = true};
const Target ROCK_TARGET = {.kind = TargetKind::FEATURE, .id = ROCK, .place = {4100.f, 4100.f}};
const Target FOE_TARGET = {.kind = TargetKind::ENEMY, .id = FOE, .type = CORAK, .place = {4600.f, 4000.f}};
const Target DOT_TARGET = {.kind = TargetKind::BLIP, .id = DOT, .place = {4700.f, 4000.f}};
const Target SOLAR_TARGET = {.kind = TargetKind::OWN, .id = SOLAR_NEAR, .type = SOLAR, .place = {4100.f, 4000.f}};
const Target PAWN_TARGET = {.kind = TargetKind::OWN, .id = PAWN_LEFT, .type = PAWN, .place = {3000.f, 4000.f}};
const Target ALLY_TARGET = {.kind = TargetKind::ALLY, .id = ALLY_PAWN, .type = PAWN, .place = {4400.f, 4400.f}};

std::vector<int> UnitsOf(const Plan& plan)
{
	std::vector<int> units;
	for (const Order& order : plan.orders) {
		units.push_back(order.unitId);
	}
	return units;
}

bool AllAre(const Plan& plan, OrderKind kind)
{
	return !plan.orders.empty() && std::ranges::all_of(plan.orders, [kind](const Order& order) { return order.kind == kind; });
}

/* A click on the ground: every selected unit that has the command goes there. */
void TestPlaces()
{
	const std::tuple<ActionKind, OrderKind, std::vector<int>> cases[] = {
		{ActionKind::MOVE, OrderKind::MOVE, {COM, PAWN_LEFT, REZ}},
		{ActionKind::FIGHT, OrderKind::FIGHT, {COM, PAWN_LEFT, REZ}},
		{ActionKind::PATROL, OrderKind::PATROL, {COM, PAWN_LEFT, REZ}},
		{ActionKind::ATTACK_GROUND, OrderKind::ATTACK_GROUND, {COM, PAWN_LEFT}},
		{ActionKind::AREA_ATTACK, OrderKind::ATTACK_AREA, {COM, PAWN_LEFT}},
		{ActionKind::AREA_REPAIR, OrderKind::REPAIR_AREA, {COM, REZ}},
		{ActionKind::AREA_RECLAIM, OrderKind::RECLAIM_AREA, {COM, REZ}},
		{ActionKind::AREA_RESURRECT, OrderKind::RESURRECT_AREA, {REZ}},
	};
	for (const auto& [action, kind, expected] : cases) {
		for (const bool shift : {false, true}) {
			Table table;
			const Plan plan = table.Make(action, {COM, SOLAR_NEAR, PAWN_LEFT, REZ}, shift);
			EXPECT(AllAre(plan, kind) && UnitsOf(plan) == expected);
			for (const Order& order : plan.orders) {
				EXPECT(order.queued == shift && order.place == table.decision.point);
				EXPECT(order.radius == (HasRadius(action) ? 200.f : 0.f));
			}
		}
	}
	Table table;
	const Plan nobody = table.Make(ActionKind::AREA_RESURRECT, {COM});
	EXPECT(nobody.IsEmpty() && !nobody.nothing.empty());
}

/* The units take their places on the line in the order they stand along it. */
void TestLines()
{
	for (const auto& [action, kind] : {std::pair(ActionKind::MOVE_FORMATION, OrderKind::MOVE),
			 std::pair(ActionKind::FIGHT_FORMATION, OrderKind::FIGHT)}) {
		Table table;
		const Plan plan = table.Make(action, {PAWN_RIGHT, PAWN_LEFT, COM, SOLAR_NEAR});
		EXPECT(AllAre(plan, kind));
		EXPECT((UnitsOf(plan) == std::vector<int>{PAWN_LEFT, COM, PAWN_RIGHT}));
		EXPECT((plan.orders[0].place == Point{3600.f, 4000.f} && plan.orders[1].place == Point{4000.f, 4000.f}
			&& plan.orders[2].place == Point{4400.f, 4000.f}));
		const Plan alone = table.Make(action, {COM});
		EXPECT(alone.orders.size() == 1 && alone.orders[0].place == table.decision.point);
	}
}

void TestBuildings()
{
	Table table;
	table.outputs.built = {9.f, 0.f, 3.f, 2.f, 8.f, 0.f, 0.f, 0.f, 7.f};
	// the likeliest a selected unit can build: no unit type, none the game lacks
	Plan plan = table.Make(ActionKind::BUILD_STRUCTURE, {COM, CK, PAWN_LEFT});
	EXPECT(AllAre(plan, OrderKind::BUILD) && plan.builtType == BOT_LAB && (UnitsOf(plan) == std::vector<int>{COM}));
	plan = table.Make(ActionKind::BUILD_STRUCTURE, {CK});
	EXPECT(plan.builtType == SOLAR && plan.orders[0].builtType == SOLAR && plan.orders[0].place == (Point{4000.f, 4000.f}));

	// a taken place is no order: the building goes nowhere the player did not choose
	table.rules.taken = {{4000.f, 4000.f}};
	plan = table.Make(ActionKind::BUILD_STRUCTURE, {CK});
	EXPECT(plan.IsEmpty() && plan.nothing == "the building cannot stand there");
	EXPECT(table.Make(ActionKind::BUILD_STRUCTURE, {PAWN_LEFT}).nothing == "no selected unit can build it");

	// it faces the middle of the map
	Table edge;
	edge.outputs.built[3] = 1.f;
	for (const auto& [place, facing] : {std::pair(Point{100.f, 4000.f}, Facing::EAST), std::pair(Point{7900.f, 4000.f}, Facing::WEST),
			 std::pair(Point{4000.f, 100.f}, Facing::SOUTH), std::pair(Point{4000.f, 7900.f}, Facing::NORTH)}) {
		edge.decision.point = place;
		EXPECT(edge.Make(ActionKind::BUILD_STRUCTURE, {CK}).orders[0].facing == facing);
	}
}

/* The cell of a building is drawn among those where the planner can order it, and blocked
 * cells leave the network's share of places off the screen as it is. */
void TestBuildCells()
{
	constexpr int offScreen = VP_GRID * VP_GRID;
	constexpr int draws = 2000;
	const Camera view = {.place = {4000.f, 4000.f}};
	Table table;
	table.outputs.built[3] = 1.f;
	table.outputs.pointOffset.assign(VP_OFF_VALUES, 0.5f);
	table.outputs.pointGrid.assign(VP_CELLS, RULED_OUT);
	Random random(5);
	const auto draw = [&](float temperature) {
		return SampleBuildCell(table.outputs, SOLAR, view, MAP, table.rules, table.board, temperature, random);
	};
	const auto siteOf = [&](int cell) {
		return *FlatMap().SiteAt(SOLAR, ViewportPoint(cell, table.outputs.pointOffset, view, MAP), Facing::SOUTH, table.board);
	};

	// half of the places are off the screen, and nearly all others on a blocked cell
	table.outputs.pointGrid[offScreen] = 5.f;
	table.outputs.pointGrid[40] = 5.f;
	table.outputs.pointGrid[41] = 0.f;
	table.rules.taken = {siteOf(40)};
	int outside = 0;
	for (int index = 0; index < draws; ++index) {
		const int cell = draw(1.f);
		outside += cell == offScreen;
		EXPECT(cell == offScreen || cell == 41);
	}
	EXPECT(std::abs(outside - draws / 2) < 150);
	table.outputs.pointGrid[40] = 6.f;
	EXPECT(draw(0.f) == 41);

	// the only possible cells blocked: the draw stands, and the planner refuses it
	table.rules.taken = {siteOf(40), siteOf(41)};
	EXPECT(draw(0.f) == 40);

	// blocked cells carry zero probability even at extreme temperature
	table.outputs.pointGrid.assign(VP_CELLS, 0.f);
	table.outputs.pointGrid[offScreen] = -1e9f;
	table.rules.taken.clear();
	for (int cell = 0; cell < offScreen; ++cell) {
		if (cell != 41) {
			table.rules.taken.push_back(siteOf(cell));
		}
	}
	for (int index = 0; index < 1000; ++index) {
		EXPECT(draw(1000.f) == 41);
	}

	// both ask for the same facing, whatever side of the map's middle the cell is on
	table.rules.taken.clear();
	table.outputs.pointGrid.assign(VP_CELLS, 0.f);
	table.outputs.pointGrid[offScreen] = RULED_OUT;
	for (const Facing facing : {Facing::SOUTH, Facing::EAST, Facing::NORTH, Facing::WEST}) {
		table.rules.onlyFacing = facing;
		for (int index = 0; index < 50; ++index) {
			table.decision.point = ViewportPoint(draw(1.f), table.outputs.pointOffset, view, MAP);
			const Plan plan = table.Make(ActionKind::BUILD_STRUCTURE, {CK});
			EXPECT(plan.orders.size() == 1 && plan.orders[0].facing == facing);
		}
	}
}

/* A row of buildings: the first replaces the builder's orders, the rest queue up. */
void TestRows()
{
	Table table;
	table.outputs.built[3] = 1.f;
	table.decision.secondPoint = {4160.f, 4000.f};
	table.rules.taken = {{3920.f, 4000.f}};
	Plan plan = table.Make(ActionKind::BUILD_DRAG, {CK});
	EXPECT(AllAre(plan, OrderKind::BUILD));
	std::vector<float> columns;
	for (const Order& order : plan.orders) {
		columns.push_back(order.place.x);
		EXPECT(order.queued == (order.place.x != 3840.f));
	}
	EXPECT((columns == std::vector<float>{3840.f, 4000.f, 4080.f, 4160.f}));
	plan = table.Make(ActionKind::BUILD_DRAG, {CK}, true);
	EXPECT(std::ranges::all_of(plan.orders, &Order::queued));
	table.rules.taken = {{3840.f, 4000.f}, {3920.f, 4000.f}, {4000.f, 4000.f}, {4080.f, 4000.f}, {4160.f, 4000.f}};
	EXPECT(table.Make(ActionKind::BUILD_DRAG, {CK}).nothing == "the building cannot stand there");
}

void TestFactories()
{
	Table table;
	table.outputs.built = {0.f, 0.f, 9.f, 9.f, 1.f, 2.f, 0.f, 0.f, 0.f};
	Plan plan = table.Make(ActionKind::PRODUCE_UNIT, {LAB, SECOND_LAB, COM}, true);
	EXPECT(AllAre(plan, OrderKind::PRODUCE) && plan.builtType == BUILDER);
	EXPECT((UnitsOf(plan) == std::vector<int>{LAB, SECOND_LAB}) && plan.orders[0].queued);

	// the button shows the first factory's state and turns it over for all
	table.rules.repeating = {{LAB, false}, {SECOND_LAB, true}};
	plan = table.Make(ActionKind::FACTORY_REPEAT, {PAWN_LEFT, SECOND_LAB, LAB});
	EXPECT(AllAre(plan, OrderKind::SET_REPEAT) && (UnitsOf(plan) == std::vector<int>{LAB, SECOND_LAB}));
	EXPECT(plan.orders[0].repeats && plan.orders[1].repeats);
	table.rules.repeating[LAB] = true;
	EXPECT(!table.Make(ActionKind::FACTORY_REPEAT, {LAB}).orders[0].repeats);
	EXPECT(table.Make(ActionKind::FACTORY_REPEAT, {PAWN_LEFT}).IsEmpty());
}

/* A command at a target goes to the likeliest one it can be given for. */
void TestTargets()
{
	const std::tuple<ActionKind, OrderKind, int, std::vector<Target>> cases[] = {
		{ActionKind::ATTACK_TARGET, OrderKind::ATTACK_UNIT, FOE, {WRECK_TARGET, SOLAR_TARGET, ALLY_TARGET, FOE_TARGET, DOT_TARGET}},
		{ActionKind::ATTACK_TARGET, OrderKind::ATTACK_UNIT, DOT, {DOT_TARGET, FOE_TARGET}},
		{ActionKind::REPAIR_TARGET, OrderKind::REPAIR_UNIT, ALLY_PAWN, {FOE_TARGET, ROCK_TARGET, ALLY_TARGET}},
		{ActionKind::GUARD_TARGET, OrderKind::GUARD, PAWN_LEFT, {FOE_TARGET, PAWN_TARGET}},
		{ActionKind::RESURRECT_TARGET, OrderKind::RESURRECT_FEATURE, WRECK, {ROCK_TARGET, SOLAR_TARGET, WRECK_TARGET}},
		{ActionKind::RECLAIM_TARGET, OrderKind::RECLAIM_FEATURE, ROCK, {ALLY_TARGET, DOT_TARGET, ROCK_TARGET}},
		{ActionKind::RECLAIM_TARGET, OrderKind::RECLAIM_UNIT, FOE, {FOE_TARGET}},
		{ActionKind::RECLAIM_OWN_BUILDING, OrderKind::RECLAIM_UNIT, SOLAR_NEAR, {PAWN_TARGET, WRECK_TARGET, SOLAR_TARGET}},
	};
	for (const auto& [action, kind, target, targets] : cases) {
		Table table;
		table.decision.targets = targets;
		const Plan plan = table.Make(action, {COM, REZ});
		EXPECT(AllAre(plan, kind) && plan.orders[0].target == target);
		table.decision.targets.clear();
		EXPECT(table.Make(action, {COM, REZ}).nothing == "no target for it");
	}

	// no unit is told to guard or repair itself
	Table table;
	table.decision.targets = {PAWN_TARGET};
	EXPECT((UnitsOf(table.Make(ActionKind::GUARD_TARGET, {PAWN_LEFT, PAWN_RIGHT})) == std::vector<int>{PAWN_RIGHT}));
	EXPECT(table.Make(ActionKind::GUARD_TARGET, {PAWN_LEFT}).IsEmpty());
}

/* The network names no unit or teammate for these: the library adds none. */
void TestWhatTheNetworkDoesNotSay()
{
	for (const ActionKind action : {ActionKind::AREA_GUARD, ActionKind::SHARE_UNITS, ActionKind::OTHER_SPECIAL}) {
		Table table;
		table.outputs.targetBuilding[3] = 1.f;
		table.decision.targets = {ALLY_TARGET, SOLAR_TARGET};
		const Plan plan = table.Make(action, {CK, COM});
		EXPECT(plan.IsEmpty() && plan.nothing.starts_with("the network does not"));
	}
}

/* AREA_RECLAIM_TYPE reclaims every own static building of the predicted type inside the
 * circle in deterministic distance/id order, ignoring other types, outside buildings,
 * non-own units, and self-reclaim (tracking queued state per reclaimer). */
void TestAreaReclaimType()
{
	Table table;
	table.board.own.push_back(Unit(31, SOLAR, {4080.f, 4000.f}));
	table.board.own.push_back(Unit(32, SOLAR, {4020.f, 4000.f}));
	table.board.own.push_back(Unit(45, SOLAR, {4000.f, 4050.f}));  // tied at dist 50
	table.board.own.push_back(Unit(44, SOLAR, {4000.f, 3950.f}));  // lower id wins tie
	table.board.allies.push_back(Unit(34, SOLAR, {4010.f, 4000.f}, NEAR_ALLY));  // ally, not own
	table.decision.point = {4000.f, 4000.f};
	table.decision.radius = 200.f;
	table.outputs.targetBuilding[3] = 5.f;  // SOLAR
	const Plan plan = table.Make(ActionKind::AREA_RECLAIM_TYPE, {CK, PAWN_LEFT});
	// Existing SOLAR_NEAR is at 100, SOLAR_FAR at 300 (outside radius); 32@20, 44@50, 45@50, 31@80.
	EXPECT(plan.orders.size() == 5);
	EXPECT(AllAre(plan, OrderKind::RECLAIM_UNIT));
	EXPECT(plan.orders[0].unitId == CK && plan.orders[0].target == 32 && !plan.orders[0].queued);
	EXPECT(plan.orders[1].unitId == CK && plan.orders[1].target == 44 && plan.orders[1].queued);
	EXPECT(plan.orders[2].unitId == CK && plan.orders[2].target == 45 && plan.orders[2].queued);
	EXPECT(plan.orders[3].unitId == CK && plan.orders[3].target == 31 && plan.orders[3].queued);
	EXPECT(plan.orders[4].unitId == CK && plan.orders[4].target == SOLAR_NEAR && plan.orders[4].queued);

	// Shift queues the first order as well.
	const Plan shifted = table.Make(ActionKind::AREA_RECLAIM_TYPE, {CK}, true);
	EXPECT(shifted.orders.size() == 5 && shifted.orders[0].queued);

	// Absent predicted type MUST return empty even when another own static building stands inside the circle.
	table.decision.point = {3000.f, 3000.f};  // LAB stands here, no SOLAR inside radius
	const Plan wrongTypeAbsent = table.Make(ActionKind::AREA_RECLAIM_TYPE, {CK});
	EXPECT(wrongTypeAbsent.IsEmpty() && !wrongTypeAbsent.nothing.empty());

	// Per-reclaimer queued state when a static reclaimer skips itself as the nearest target.
	enum TurretType { STATIC_TURRET = 301 };
	const std::vector<UnitType> types = {
		{BUILDER, "armck", false, 100.f, {}},
		{STATIC_TURRET, "armnanotc", true, 200.f, {}},
	};
	const std::unordered_map<std::string, int> vocab = {{"armck", 1}, {"armnanotc", 2}};
	class TurretRules : public FlatMap {
	public:
		bool IsAble(int type, Ability ability) const override
		{
			return ability == Ability::RECLAIM && (type == BUILDER || type == STATIC_TURRET);
		}
	};
	const UnitBook book(types, vocab);
	TurretRules rules;
	Board board;
	board.own = {Unit(1, BUILDER, {4000.f, 4100.f}), Unit(2, STATIC_TURRET, {4000.f, 4000.f}),
		Unit(3, STATIC_TURRET, {4050.f, 4000.f})};
	Outputs outputs;
	outputs.targetBuilding = {0.f, 0.f, 9.f};  // STATIC_TURRET
	Decision decision;
	decision.action = ActionKind::AREA_RECLAIM_TYPE;
	decision.units = {1, 2};
	decision.point = {4000.f, 4000.f};
	decision.radius = 200.f;
	decision.shift = false;
	const Plan selfSkip = OrderPlanner(board, book, MAP, rules).Make(decision, outputs);
	// Target 2 (dist 0): builder 1 reclaims 2 (queued=false); turret 2 skips itself.
	// Target 3 (dist 50): builder 1 queues 3 (queued=true); turret 2's first order is NOT queued (queued=false).
	EXPECT(selfSkip.orders.size() == 3);
	EXPECT(selfSkip.orders[0].unitId == 1 && selfSkip.orders[0].target == 2 && !selfSkip.orders[0].queued);
	EXPECT(selfSkip.orders[1].unitId == 1 && selfSkip.orders[1].target == 3 && selfSkip.orders[1].queued);
	EXPECT(selfSkip.orders[2].unitId == 2 && selfSkip.orders[2].target == 3 && !selfSkip.orders[2].queued);
}

void TestTheRest()
{
	Table table;
	EXPECT(AllAre(table.Make(ActionKind::STOP, {PAWN_LEFT, LAB}, true), OrderKind::STOP));
	EXPECT(!table.Make(ActionKind::STOP, {PAWN_LEFT}, true).orders[0].queued);  // a stop clears the queue
	EXPECT(AllAre(table.Make(ActionKind::WAIT, {PAWN_LEFT, LAB}), OrderKind::WAIT));
	const Plan end = table.Make(ActionKind::SELF_DESTRUCT, {LAB, PAWN_LEFT});
	EXPECT(AllAre(end, OrderKind::SELF_DESTRUCT) && (UnitsOf(end) == std::vector<int>{LAB, PAWN_LEFT}));

	const Plan ping = table.Make(ActionKind::PING, {});
	EXPECT(ping.ping == table.decision.point && ping.orders.empty());
}

/* Whatever the network answers, the units ordered are among the player's selected ones,
 * and a gesture that orders nothing says why. */
void TestEveryActionStaysWithTheSelection()
{
	const std::vector<int> selected = {COM, LAB, PAWN_LEFT, REZ, 777};
	for (int action = 0; action < ACTION_KINDS; ++action) {
		Table table;
		table.outputs.built[3] = table.outputs.targetBuilding[3] = 1.f;
		table.rules.repeating[LAB] = false;
		table.decision.targets = {FOE_TARGET, WRECK_TARGET, SOLAR_TARGET, ALLY_TARGET};
		const Plan plan = table.Make(static_cast<ActionKind>(action), selected);
		EXPECT(plan.IsEmpty() != plan.nothing.empty());
		for (const Order& order : plan.orders) {
			EXPECT(std::ranges::find(selected, order.unitId) != selected.end() && order.unitId != 777);
		}
	}
}

/* An extractor build uses the network's pointed metal spot; a dragged extractor row
 * builds on eligible spots inside the Area-Mex circle (radius Distance(point, end) +
 * ExtractorRadius()); own extractors are only targeted for a higher-output upgrade
 * (e.g. T2 moho over T1 mex), never same-type or downgrade. */
void TestExtractorMetalSpotPointer()
{
	enum MexType { MEX_BUILDER = 201, T1_MEX, T2_MEX };
	const std::vector<UnitType> types = {
		{MEX_BUILDER, "armack", false, 150.f, {T1_MEX, T2_MEX}},
		{T1_MEX, "armmex", true, 0.f, {}, 0.001f},
		{T2_MEX, "armmoho", true, 0.f, {}, 0.004f},
	};
	const std::unordered_map<std::string, int> vocab = {{"armack", 1}, {"armmex", 2}, {"armmoho", 3}};
	class MexRules : public FlatMap {
	public:
		bool IsAble(int type, Ability ability) const override
		{
			return type == MEX_BUILDER && (ability == Ability::MOVE || ability == Ability::REPAIR);
		}
		bool CanBuild(int type, int built) const override
		{
			return type == MEX_BUILDER && (built == T1_MEX || built == T2_MEX);
		}
		bool IsExtractor(int built) const override { return built == T1_MEX || built == T2_MEX; }
		float ExtractorRadius() const override { return 80.f; }
	};
	const UnitBook book(types, vocab);
	MexRules rules;
	Board board;
	board.own = {Unit(1, MEX_BUILDER, {4000.f, 4200.f}), Unit(2, T1_MEX, {4096.f, 4000.f})};
	Outputs outputs;
	outputs.built = {0.f, 0.f, 9.f, 0.f};  // T1_MEX
	Decision decision;
	decision.units = {1};
	decision.point = {4000.f, 4000.f};
	decision.secondPoint = {4496.f, 4000.f};  // circle radius = 496 + 80 = 576
	decision.targets = {
		{.kind = TargetKind::OWN, .id = 2, .type = T1_MEX, .place = {4096.f, 4000.f}},
		{.kind = TargetKind::METAL_SPOT, .id = 0, .place = {4224.f, 4000.f}},
		{.kind = TargetKind::METAL_SPOT, .id = 1, .place = {4000.f, 4560.f}},  // off-axis inside circle (dist 560)
		{.kind = TargetKind::METAL_SPOT, .id = 2, .place = {4576.f, 4000.f}},  // exact radius (dist 576)
		{.kind = TargetKind::METAL_SPOT, .id = 3, .place = {4592.f, 4000.f}},  // outside circle (dist 592)
	};
	decision.action = ActionKind::BUILD_STRUCTURE;
	const Plan singleT1 = OrderPlanner(board, book, MAP, rules).Make(decision, outputs);
	EXPECT(singleT1.orders.size() == 1 && singleT1.orders[0].place == (Point{4224.f, 4000.f}));
	decision.action = ActionKind::BUILD_DRAG;
	const Plan dragT1 = OrderPlanner(board, book, MAP, rules).Make(decision, outputs);
	EXPECT(dragT1.orders.size() == 3 && dragT1.orders[0].place == (Point{4000.f, 4560.f})
		&& dragT1.orders[1].place == (Point{4224.f, 4000.f}) && dragT1.orders[2].place == (Point{4576.f, 4000.f})
		&& !dragT1.orders[0].queued && dragT1.orders[1].queued && dragT1.orders[2].queued);
	// Dragging an extractor across a circle with no eligible spot returns an empty plan (no grid fallback).
	decision.point = {4000.f, 4000.f};
	decision.secondPoint = {4100.f, 4000.f};  // radius = 180 < 224
	const Plan emptyDragT1 = OrderPlanner(board, book, MAP, rules).Make(decision, outputs);
	EXPECT(emptyDragT1.orders.empty() && !emptyDragT1.nothing.empty());
	// Single extractor build with no eligible metal target returns empty instead of raw-point fallback.
	decision.action = ActionKind::BUILD_STRUCTURE;
	decision.targets = {{.kind = TargetKind::OWN, .id = 2, .type = T1_MEX, .place = {4096.f, 4000.f}}};
	const Plan emptySingleT1 = OrderPlanner(board, book, MAP, rules).Make(decision, outputs);
	EXPECT(emptySingleT1.orders.empty() && emptySingleT1.nothing == "no metal spot in view");
	// Switching built choice to T2_MEX makes the own T1_MEX a valid upgrade target.
	decision.secondPoint = {4500.f, 4000.f};
	outputs.built = {0.f, 0.f, 0.f, 9.f};  // T2_MEX
	decision.action = ActionKind::BUILD_STRUCTURE;
	const Plan upgradeT2 = OrderPlanner(board, book, MAP, rules).Make(decision, outputs);
	EXPECT(upgradeT2.orders.size() == 1 && upgradeT2.orders[0].place == (Point{4096.f, 4000.f}));
	// A pending extractor upgrade queued at the same snapped site hides it from duplicate upgrades
	// without suppressing a nearby second T1_MEX within extraction radius.
	board.pendingExtractors = {{4096.f, 4000.f}};
	decision.targets = {
		{.kind = TargetKind::OWN, .id = 2, .type = T1_MEX, .place = {4096.3f, 3999.8f}},
	};
	const Plan dupUpgradeT2 = OrderPlanner(board, book, MAP, rules).Make(decision, outputs);
	EXPECT(dupUpgradeT2.orders.empty() && dupUpgradeT2.nothing == "no metal spot in view");
	decision.targets.push_back({.kind = TargetKind::OWN, .id = 3, .type = T1_MEX, .place = {4160.f, 4000.f}});
	const Plan nearbyUpgradeT2 = OrderPlanner(board, book, MAP, rules).Make(decision, outputs);
	EXPECT(nearbyUpgradeT2.orders.size() == 1 && nearbyUpgradeT2.orders[0].place == (Point{4160.f, 4000.f}));
	decision.targets.resize(1);
	board.pendingExtractors.clear();
	// chosenBuiltId forces OrderPlanner to build the sampled type instead of argmax.
	decision.chosenBuiltId = 3;  // T2_MEX
	outputs.built = {0.f, 0.f, 9.f, 1.f};  // argmax is T1_MEX, sampled is T2_MEX
	const Plan chosenT2 = OrderPlanner(board, book, MAP, rules).Make(decision, outputs);
	EXPECT(chosenT2.orders.size() == 1 && chosenT2.builtType == T2_MEX && chosenT2.orders[0].place == (Point{4096.f, 4000.f}));
	// SampleBuiltChoice draws only among legal static/mobile options for the selected units.
	Random rng(11);
	int sawT1 = 0;
	int sawT2 = 0;
	outputs.built = {IMPOSSIBLE - 1000.f, IMPOSSIBLE - 1000.f, 1.f, 1.f};
	for (int i = 0; i < 60; ++i) {
		const int picked = SampleBuiltChoice(board, book, rules, decision.units, outputs.built, true, 1.f, rng);
		EXPECT(picked == 2 || picked == 3);
		sawT1 += picked == 2;
		sawT2 += picked == 3;
	}
	EXPECT(sawT1 > 5 && sawT2 > 5);
}

}  // namespace

int main()
{
	TestPlaces();
	TestLines();
	TestBuildings();
	TestBuildCells();
	TestExtractorMetalSpotPointer();
	TestRows();
	TestFactories();
	TestTargets();
	TestWhatTheNetworkDoesNotSay();
	TestAreaReclaimType();
	TestTheRest();
	TestEveryActionStaysWithTheSelection();
	if (failures > 0) {
		std::fprintf(stderr, "test_unified_orders: %d checks failed\n", failures);
		return 1;
	}
	std::puts("test_unified_orders: ok");
	return 0;
}

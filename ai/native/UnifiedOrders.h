/* Reason8 unified player: a gesture as orders to units, as the game's own interface
 * turns a player's click or drag into them (ADR 0006). Where the network gives no
 * answer, or one the game does not allow, nothing is ordered: the player chooses
 * again. Only a building's facing is added, which the network does not say and the
 * engine needs. What the engine allows is asked through GameRules. Knows nothing of
 * the engine. GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_ORDERS_H
#define REASON8_UNIFIED_ORDERS_H

#include "UnifiedContract.h"
#include "UnifiedDecision.h"
#include "UnifiedState.h"
#include "UnifiedView.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace reason8::unified {

enum class Ability { MOVE, FIGHT, PATROL, ATTACK, REPAIR, RECLAIM, RESURRECT, GUARD, REPEAT, SELF_DESTRUCT };

/* The engine's numbers for the way a building faces. */
enum class Facing { SOUTH = 0, EAST = 1, NORTH = 2, WEST = 3 };

/* What the engine allows and only it can tell. */
class GameRules {
public:
	virtual ~GameRules() = default;

	virtual bool IsAble(int type, Ability ability) const = 0;
	virtual bool CanBuild(int type, int builtType) const = 0;
	virtual bool IsExtractor(int builtType) const { (void)builtType; return false; }
	/* The map's extractor radius (Map_getExtractorRadius), in map units. */
	virtual float ExtractorRadius() const { return 0.f; }
	/* The place on the build grid under `wanted`; nullopt when the building cannot stand
	 * there as far as the team knows, with what is on the `board`. */
	virtual std::optional<Point> SiteAt(int builtType, Point wanted, Facing facing, const Board& board) const = 0;
	/* The sides of a building, in map units, as it stands with that facing. */
	virtual Point SidesOf(int builtType, Facing facing) const = 0;
	/* Whether a factory repeats its queue now; nullopt when it has no such setting. */
	virtual std::optional<bool> Repeats(int unitId) const = 0;
};

enum class OrderKind {
	MOVE,
	FIGHT,
	PATROL,
	ATTACK_UNIT,
	ATTACK_GROUND,
	ATTACK_AREA,
	BUILD,
	PRODUCE,
	SET_REPEAT,
	REPAIR_UNIT,
	REPAIR_AREA,
	RECLAIM_UNIT,
	RECLAIM_FEATURE,
	RECLAIM_AREA,
	RESURRECT_FEATURE,
	RESURRECT_AREA,
	GUARD,
	STOP,
	WAIT,
	SELF_DESTRUCT,
};

/* One command to one unit. */
struct Order {
	OrderKind kind = OrderKind::STOP;
	int unitId = 0;
	bool queued = false;  // added to the unit's orders instead of replacing them
	Point place = {};
	float radius = 0.f;
	int target = 0;  // a unit or a feature
	int builtType = 0;
	Facing facing = Facing::SOUTH;
	bool repeats = false;

	bool operator==(const Order&) const = default;
};

struct Plan {
	std::vector<Order> orders;
	std::optional<Point> ping;
	int builtType = 0;    // of what is built or produced
	std::string nothing;  // why nothing is given, when nothing is

	bool IsEmpty() const { return orders.empty() && !ping; }
};

/* Draws one legal building or unit vocabulary id at `temperature` among options the
 * selected units can actually build or produce. Returns 0 when none is legal. */
inline int SampleBuiltChoice(const Board& board, const UnitBook& book, const GameRules& rules,
	std::span<const int> selectedUnits, std::span<const float> builtScores, bool isBuilding, float temperature,
	Random& random)
{
	const std::unordered_set<int> selected(selectedUnits.begin(), selectedUnits.end());
	std::unordered_set<int> builderTypes;
	for (const SeenUnit& unit : board.own) {
		if (selected.contains(unit.id)) {
			builderTypes.insert(unit.type);
		}
	}
	if (builderTypes.empty()) {
		return 0;
	}
	std::vector<int> legalIds;
	std::vector<float> legalScores;
	for (std::size_t id = 1; id < builtScores.size(); ++id) {
		if (builtScores[id] <= IMPOSSIBLE) {
			continue;
		}
		const std::optional<int> type = book.TypeOf(static_cast<int>(id));
		if (!type || book.Of(*type).isStatic != isBuilding) {
			continue;
		}
		if (std::ranges::any_of(builderTypes, [&](int builder) { return rules.CanBuild(builder, *type); })) {
			legalIds.push_back(static_cast<int>(id));
			legalScores.push_back(builtScores[id]);
		}
	}
	if (legalIds.empty()) {
		return 0;
	}
	return legalIds[DrawCategory(legalScores, temperature, random)];
}

/* Towards the middle of the map, along the longer way there, as the game's own
 * interface faces a player's first building. */
inline Facing FacingAt(Point place, const MapInfo& map)
{
	const float x = map.width / 2.f - place.x;
	const float z = map.height / 2.f - place.z;
	if (std::abs(x) > std::abs(z)) {
		return x > 0.f ? Facing::EAST : Facing::WEST;
	}
	return z > 0.f ? Facing::SOUTH : Facing::NORTH;
}

/* Draws the point grid's cell for a building that is no extractor among the cells of the
 * viewport where it can stand, as the game shows a player the blueprint in green or red
 * before the click. Whether the place is in the viewport at all is drawn first, from the
 * network's own scores: blocked cells must not push the building off the screen. When it
 * can stand in none of them, returns the cell drawn first, which OrderPlanner refuses. */
inline int SampleBuildCell(const Outputs& outputs, int builtType, const Camera& view, const MapInfo& map,
	const GameRules& rules, const Board& board, float temperature, Random& random)
{
	constexpr int viewportCells = VP_GRID * VP_GRID;
	const int drawn = static_cast<int>(DrawCategory(outputs.pointGrid, temperature, random));
	if (drawn >= viewportCells) {
		return drawn;
	}
	std::vector<int> legalCells;
	std::vector<float> legalScores;
	legalCells.reserve(viewportCells);
	legalScores.reserve(viewportCells);
	for (int cell = 0; cell < viewportCells; ++cell) {
		const float score = outputs.pointGrid[cell];
		if (score <= IMPOSSIBLE) {
			continue;
		}
		const Point place = ViewportPoint(cell, outputs.pointOffset, view, map);
		if (rules.SiteAt(builtType, place, FacingAt(place, map), board)) {
			legalCells.push_back(cell);
			legalScores.push_back(score);
		}
	}
	return legalCells.empty() ? drawn : legalCells[DrawCategory(legalScores, temperature, random)];
}

class OrderPlanner {
public:
	OrderPlanner(const Board& board, const UnitBook& book, const MapInfo& map, const GameRules& rules)
		: board(board), book(book), map(map), rules(rules)
	{
	}

	Plan Make(const Decision& decision, const Outputs& outputs)
	{
		plan = {};
		Dispatch(decision, outputs);
		if (plan.IsEmpty() && plan.nothing.empty()) {
			plan.nothing = "no selected unit can";
		}
		return std::move(plan);
	}

private:
	void Dispatch(const Decision& decision, const Outputs& outputs)
	{
		switch (decision.action) {
			case ActionKind::MOVE: return ToPlace(OrderKind::MOVE, Ability::MOVE, decision);
			case ActionKind::MOVE_FORMATION: return InLine(OrderKind::MOVE, Ability::MOVE, decision);
			case ActionKind::FIGHT: return ToPlace(OrderKind::FIGHT, Ability::FIGHT, decision);
			case ActionKind::FIGHT_FORMATION: return InLine(OrderKind::FIGHT, Ability::FIGHT, decision);
			case ActionKind::PATROL: return ToPlace(OrderKind::PATROL, Ability::PATROL, decision);
			case ActionKind::ATTACK_GROUND: return ToPlace(OrderKind::ATTACK_GROUND, Ability::ATTACK, decision);
			case ActionKind::AREA_ATTACK: return ToPlace(OrderKind::ATTACK_AREA, Ability::ATTACK, decision);
			case ActionKind::AREA_REPAIR: return ToPlace(OrderKind::REPAIR_AREA, Ability::REPAIR, decision);
			case ActionKind::AREA_RECLAIM: return ToPlace(OrderKind::RECLAIM_AREA, Ability::RECLAIM, decision);
			case ActionKind::AREA_RESURRECT: return ToPlace(OrderKind::RESURRECT_AREA, Ability::RESURRECT, decision);
			case ActionKind::BUILD_STRUCTURE: return Build(decision, outputs);
			case ActionKind::BUILD_DRAG: return BuildRow(decision, outputs);
			case ActionKind::PRODUCE_UNIT: return Produce(decision, outputs);
			case ActionKind::FACTORY_REPEAT: return ToggleRepeat(decision);
			case ActionKind::ATTACK_TARGET: return AtTarget(Ability::ATTACK, decision);
			case ActionKind::REPAIR_TARGET: return AtTarget(Ability::REPAIR, decision);
			case ActionKind::RECLAIM_TARGET: return AtTarget(Ability::RECLAIM, decision);
			case ActionKind::RECLAIM_OWN_BUILDING: return AtTarget(Ability::RECLAIM, decision);
			case ActionKind::RESURRECT_TARGET: return AtTarget(Ability::RESURRECT, decision);
			case ActionKind::GUARD_TARGET: return AtTarget(Ability::GUARD, decision);
			case ActionKind::STOP: return ToAll({.kind = OrderKind::STOP}, decision);
			case ActionKind::WAIT: return ToAll({.kind = OrderKind::WAIT, .queued = decision.shift}, decision);
			case ActionKind::SELF_DESTRUCT:
				return ToAble(Ability::SELF_DESTRUCT, {.kind = OrderKind::SELF_DESTRUCT, .queued = decision.shift}, decision);
			case ActionKind::PING: plan.ping = decision.point; return;
			case ActionKind::AREA_RECLAIM_TYPE: return ReclaimTypeInArea(decision, outputs);
			case ActionKind::AREA_GUARD: plan.nothing = "the network does not say whom to guard in a circle"; return;
			case ActionKind::SHARE_UNITS: plan.nothing = "the network does not say who gets the units"; return;
			case ActionKind::OTHER_SPECIAL: plan.nothing = "the network does not say which special command"; return;
		}
	}

	void ToPlace(OrderKind kind, Ability ability, const Decision& decision)
	{
		ToAble(ability,
			{.kind = kind, .queued = decision.shift, .place = decision.point,
				.radius = HasRadius(decision.action) ? decision.radius : 0.f},
			decision);
	}

	/* A line drawn with the mouse: its middle is the gesture's point and one end the
	 * second. The units spread over it in the order they stand along it, so that
	 * their ways do not cross. */
	void InLine(OrderKind kind, Ability ability, const Decision& decision)
	{
		const Point end = decision.secondPoint;
		const Point start = OtherEnd(decision);
		const Point along = {end.x - start.x, end.z - start.z};
		std::vector<const SeenUnit*> units;
		for (const SeenUnit* unit : Selected(decision)) {
			if (rules.IsAble(unit->type, ability)) {
				units.push_back(unit);
			}
		}
		std::ranges::sort(units, {}, [along](const SeenUnit* unit) {
			return std::pair(unit->place.x * along.x + unit->place.z * along.z, unit->id);
		});
		for (std::size_t index = 0; index < units.size(); ++index) {
			const float share = units.size() == 1 ? 0.5f : static_cast<float>(index) / (units.size() - 1);
			plan.orders.push_back({.kind = kind, .unitId = units[index]->id, .queued = decision.shift,
				.place = map.Clamp({start.x + share * along.x, start.z + share * along.z})});
		}
	}

	void Build(const Decision& decision, const Outputs& outputs)
	{
		const std::vector<const SeenUnit*> builders = ChooseBuilt(decision, outputs, true);
		if (builders.empty()) {
			return;
		}
		Point wanted = decision.point;
		if (rules.IsExtractor(plan.builtType)) {
			const std::optional<Point> spot = PointedMetalSite(decision);
			if (!spot) {
				plan.nothing = "no metal spot in view";
				return;
			}
			wanted = *spot;
		}
		const Facing facing = FacingAt(wanted, map);
		const std::optional<Point> site = rules.SiteAt(plan.builtType, wanted, facing, board);
		if (!site) {
			plan.nothing = "the building cannot stand there";
			return;
		}
		for (const SeenUnit* builder : builders) {
			plan.orders.push_back({.kind = OrderKind::BUILD, .unitId = builder->id, .queued = decision.shift,
				.place = *site, .builtType = plan.builtType, .facing = facing});
		}
	}

	/* A row of buildings side by side, as the game's build menu lays them along a
	 * dragged line: what cannot stand in it is left out. For extractors, place on every
	 * eligible metal spot inside the Area-Mex circle centered at decision.point with
	 * radius Distance(point, secondPoint) + ExtractorRadius(), ordered along the drag. */
	void BuildRow(const Decision& decision, const Outputs& outputs)
	{
		const std::vector<const SeenUnit*> builders = ChooseBuilt(decision, outputs, true);
		if (builders.empty()) {
			return;
		}
		const Point start = OtherEnd(decision);
		const Point end = decision.secondPoint;
		if (rules.IsExtractor(plan.builtType)) {
			std::vector<Point> spots;
			const float radius = Distance(decision.point, end) + rules.ExtractorRadius();
			for (const Target& target : decision.targets) {
				if (!IsEligibleMetalTarget(target)) {
					continue;
				}
				if (Distance(target.place, decision.point) > radius) {
					continue;
				}
				if (std::ranges::none_of(spots, [&](Point seen) { return Distance(seen, target.place) < 16.f; })) {
					spots.push_back(target.place);
				}
			}
			const Point along = {end.x - start.x, end.z - start.z};
			std::ranges::sort(spots, {}, [along](Point place) {
				return std::tuple(place.x * along.x + place.z * along.z, place.x, place.z);
			});
			if (spots.empty()) {
				plan.nothing = "no metal spot inside the drag";
				return;
			}
			bool queued = decision.shift;
			for (Point wanted : spots) {
				const Facing facing = FacingAt(wanted, map);
				const std::optional<Point> site = rules.SiteAt(plan.builtType, wanted, facing, board);
				if (!site) {
					continue;
				}
				for (const SeenUnit* builder : builders) {
					plan.orders.push_back({.kind = OrderKind::BUILD, .unitId = builder->id, .queued = queued,
						.place = *site, .builtType = plan.builtType, .facing = facing});
				}
				queued = true;
			}
			if (plan.orders.empty()) {
				plan.nothing = "the building cannot stand there";
			}
			return;
		}
		const Facing facing = FacingAt(decision.point, map);
		const Point sides = rules.SidesOf(plan.builtType, facing);
		const float length = std::max(std::abs(end.x - start.x) / sides.x, std::abs(end.z - start.z) / sides.z);
		const int steps = static_cast<int>(length);
		bool queued = decision.shift;
		for (int step = 0; step <= steps; ++step) {
			const float share = steps == 0 ? 0.f : step / length;
			const Point wanted = {start.x + share * (end.x - start.x), start.z + share * (end.z - start.z)};
			const std::optional<Point> site = rules.SiteAt(plan.builtType, wanted, facing, board);
			if (!site) {
				continue;
			}
			for (const SeenUnit* builder : builders) {
				plan.orders.push_back({.kind = OrderKind::BUILD, .unitId = builder->id, .queued = queued,
					.place = *site, .builtType = plan.builtType, .facing = facing});
			}
			queued = true;
		}
		if (plan.orders.empty()) {
			plan.nothing = "the building cannot stand there";
		}
	}

	void Produce(const Decision& decision, const Outputs& outputs)
	{
		for (const SeenUnit* factory : ChooseBuilt(decision, outputs, false)) {
			// shift with a factory's build button asks for five
			plan.orders.push_back({.kind = OrderKind::PRODUCE, .unitId = factory->id, .queued = decision.shift,
				.builtType = plan.builtType});
		}
	}

	/* The button shows the state of the first selected factory and turns it over for all. */
	void ToggleRepeat(const Decision& decision)
	{
		std::optional<bool> now;
		for (const SeenUnit* unit : Selected(decision)) {
			const std::optional<bool> repeats
				= rules.IsAble(unit->type, Ability::REPEAT) ? rules.Repeats(unit->id) : std::nullopt;
			if (!repeats) {
				continue;
			}
			now = now.value_or(*repeats);
			plan.orders.push_back({.kind = OrderKind::SET_REPEAT, .unitId = unit->id, .repeats = !*now});
		}
	}

	/* Reclaims every own static building of the network's predicted type that stands
	 * inside the circle (e.g. clearing old wind turbines to make room for an AFUS).
	 * Chooses the predicted type first so another building inside the circle is never
	 * reclaimed in its place. */
	void ReclaimTypeInArea(const Decision& decision, const Outputs& outputs)
	{
		std::vector<const SeenUnit*> reclaimers;
		for (const SeenUnit* unit : Selected(decision)) {
			if (rules.IsAble(unit->type, Ability::RECLAIM)) {
				reclaimers.push_back(unit);
			}
		}
		if (reclaimers.empty()) {
			return;
		}
		int chosenType = 0;
		float best = IMPOSSIBLE;
		for (std::size_t id = 1; id < outputs.targetBuilding.size(); ++id) {
			const std::optional<int> type = book.TypeOf(static_cast<int>(id));
			if (outputs.targetBuilding[id] > best && type && book.Of(*type).isStatic) {
				best = outputs.targetBuilding[id];
				chosenType = *type;
			}
		}
		if (chosenType == 0) {
			plan.nothing = "no building type to reclaim";
			return;
		}
		std::vector<const SeenUnit*> targets;
		for (const SeenUnit& unit : board.own) {
			if (unit.type == chosenType && Distance(unit.place, decision.point) <= decision.radius) {
				targets.push_back(&unit);
			}
		}
		std::ranges::sort(targets, {}, [&](const SeenUnit* unit) {
			return std::pair(Distance(unit->place, decision.point), unit->id);
		});
		std::unordered_set<int> started;
		for (const SeenUnit* target : targets) {
			for (const SeenUnit* reclaimer : reclaimers) {
				if (reclaimer->id == target->id) {
					continue;
				}
				const bool queued = decision.shift || !started.insert(reclaimer->id).second;
				plan.orders.push_back({.kind = OrderKind::RECLAIM_UNIT, .unitId = reclaimer->id, .queued = queued,
					.place = target->place, .target = target->id});
			}
		}
		if (plan.orders.empty()) {
			plan.nothing = "no building of that type inside the circle";
		}
	}

	/* The command at the likeliest target it can be given for. */
	void AtTarget(Ability ability, const Decision& decision)
	{
		for (const Target& target : decision.targets) {
			const std::optional<OrderKind> kind = KindAt(decision.action, target);
			if (!kind) {
				continue;
			}
			ToAble(ability, {.kind = *kind, .queued = decision.shift, .place = target.place, .target = target.id}, decision);
			if (!plan.orders.empty()) {
				return;
			}
		}
		plan.nothing = "no target for it";
	}

	std::optional<OrderKind> KindAt(ActionKind action, const Target& target) const
	{
		const bool isFriendly = target.kind == TargetKind::OWN || target.kind == TargetKind::ALLY;
		const bool isFeature = target.kind == TargetKind::FEATURE;
		const auto when = [](bool holds, OrderKind kind) { return holds ? std::optional(kind) : std::nullopt; };
		if (action == ActionKind::ATTACK_TARGET) {
			return when(target.kind == TargetKind::ENEMY || target.kind == TargetKind::BLIP, OrderKind::ATTACK_UNIT);
		}
		if (action == ActionKind::REPAIR_TARGET) {
			return when(isFriendly, OrderKind::REPAIR_UNIT);
		}
		if (action == ActionKind::GUARD_TARGET) {
			return when(isFriendly, OrderKind::GUARD);
		}
		if (action == ActionKind::RESURRECT_TARGET) {
			return when(isFeature && target.resurrectable, OrderKind::RESURRECT_FEATURE);
		}
		if (action == ActionKind::RECLAIM_OWN_BUILDING) {
			return when(target.kind == TargetKind::OWN && book.Of(target.type).isStatic, OrderKind::RECLAIM_UNIT);
		}
		if (action == ActionKind::RECLAIM_TARGET) {
			return isFeature ? std::optional(OrderKind::RECLAIM_FEATURE)
							 : when(target.kind == TargetKind::ENEMY || target.kind == TargetKind::OWN, OrderKind::RECLAIM_UNIT);
		}
		return std::nullopt;
	}

	void ToAll(const Order& order, const Decision& decision)
	{
		for (const SeenUnit* unit : Selected(decision)) {
			plan.orders.push_back(order);
			plan.orders.back().unitId = unit->id;
		}
	}

	/* A unit without the command ignores the click, and none is sent at itself. */
	void ToAble(Ability ability, const Order& order, const Decision& decision)
	{
		const bool isAtUnit = order.kind == OrderKind::ATTACK_UNIT || order.kind == OrderKind::REPAIR_UNIT
			|| order.kind == OrderKind::RECLAIM_UNIT || order.kind == OrderKind::GUARD;
		for (const SeenUnit* unit : Selected(decision)) {
			if (rules.IsAble(unit->type, ability) && !(isAtUnit && order.target == unit->id)) {
				plan.orders.push_back(order);
				plan.orders.back().unitId = unit->id;
			}
		}
	}

	/* Sets the chosen (or likeliest) type that a selected unit can build, a building or a
	 * unit, and returns the units that can. */
	std::vector<const SeenUnit*> ChooseBuilt(const Decision& decision, const Outputs& outputs, bool isBuilding)
	{
		const std::vector<const SeenUnit*> units = Selected(decision);
		std::unordered_set<int> types;
		for (const SeenUnit* unit : units) {
			types.insert(unit->type);
		}
		if (decision.chosenBuiltId > 0) {
			const std::optional<int> type = book.TypeOf(decision.chosenBuiltId);
			if (type && book.Of(*type).isStatic == isBuilding
				&& std::ranges::any_of(types, [&](int builder) { return rules.CanBuild(builder, *type); })) {
				plan.builtType = *type;
			}
		}
		if (plan.builtType == 0) {
			float best = IMPOSSIBLE;
			for (std::size_t id = 1; id < outputs.built.size(); ++id) {
				const std::optional<int> type = book.TypeOf(static_cast<int>(id));
				if (outputs.built[id] > best && type && book.Of(*type).isStatic == isBuilding
					&& std::ranges::any_of(types, [&](int builder) { return rules.CanBuild(builder, *type); })) {
					best = outputs.built[id];
					plan.builtType = *type;
				}
			}
		}
		if (plan.builtType == 0) {
			plan.nothing = "no selected unit can build it";
			return {};
		}
		std::vector<const SeenUnit*> builders;
		std::ranges::copy_if(units, std::back_inserter(builders),
			[this](const SeenUnit* unit) { return rules.CanBuild(unit->type, plan.builtType); });
		return builders;
	}

	bool IsEligibleMetalTarget(const Target& target) const
	{
		if (target.kind == TargetKind::METAL_SPOT) {
			return true;
		}
		if (target.kind == TargetKind::OWN && target.type != plan.builtType) {
			const UnitTraits& existing = book.Of(target.type);
			if (!existing.isExtractor || book.Of(plan.builtType).extractsMetal <= existing.extractsMetal) {
				return false;
			}
			const Point snapped = {std::floor((target.place.x + 4.f) / 8.f) * 8.f,
				std::floor((target.place.z + 4.f) / 8.f) * 8.f};
			return std::ranges::none_of(board.pendingExtractors, [&](Point pending) {
				const Point pendingSnapped
					= {std::floor((pending.x + 4.f) / 8.f) * 8.f, std::floor((pending.z + 4.f) / 8.f) * 8.f};
				return pendingSnapped == snapped;
			});
		}
		return false;
	}

	/* The likeliest free metal spot (or lower-tier own extractor to upgrade) the network pointed at. */
	std::optional<Point> PointedMetalSite(const Decision& decision) const
	{
		for (const Target& target : decision.targets) {
			if (IsEligibleMetalTarget(target)) {
				return target.place;
			}
		}
		return std::nullopt;
	}

	Point OtherEnd(const Decision& decision) const
	{
		return map.Clamp({2.f * decision.point.x - decision.secondPoint.x, 2.f * decision.point.z - decision.secondPoint.z});
	}

	std::vector<const SeenUnit*> Selected(const Decision& decision) const
	{
		const std::unordered_set<int> selected(decision.units.begin(), decision.units.end());
		std::vector<const SeenUnit*> units;
		for (const SeenUnit& unit : board.own) {
			if (selected.contains(unit.id)) {
				units.push_back(&unit);
			}
		}
		return units;
	}

	const Board& board;
	const UnitBook& book;
	const MapInfo& map;
	const GameRules& rules;
	Plan plan;
};

}  // namespace reason8::unified

#endif  // REASON8_UNIFIED_ORDERS_H

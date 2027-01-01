/* Reason8 unified player: the board, the rules and the commands of the player, read
 * from and sent to the engine. It shows the player only what its team sees
 * (docs/reference/recoil-traps.md). GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_ENGINE_H
#define REASON8_UNIFIED_ENGINE_H

#include "EnemyUnits.h"
#include "FriendlyFrames.h"
#include "Governor.h"
#include "LiveEntities.h"
#include "OwnOrders.h"
#include "PlacesAndTargets.h"
#include "UnifiedGround.h"
#include "UnifiedMetal.h"
#include "UnifiedOrders.h"
#include "UnifiedState.h"
#include "UnifiedView.h"

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"
#include "Sim/Units/CommandAI/Command.h"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace reason8::unified {

/* Every unit type of the game, as the samples' state export describes them. */
inline std::vector<UnitType> ReadUnitTypes(const SSkirmishAICallback* engine, int ai)
{
	const int metal = engine->getResourceByName(ai, "Metal");
	std::vector<int> ids(std::max(0, engine->getUnitDefs(ai, nullptr, 0)));
	engine->getUnitDefs(ai, ids.data(), static_cast<int>(ids.size()));
	std::vector<UnitType> types;
	for (int id : ids) {
		UnitType type{.id = id, .name = {}, .buildOptions = {}};
		const char* name = engine->UnitDef_getName(ai, id);
		type.name = name == nullptr ? "" : name;
		type.isStatic = engine->UnitDef_getSpeed(ai, id) <= 0.f && !engine->UnitDef_isAbleToFly(ai, id);
		type.extractsMetal = std::max(0.f, engine->UnitDef_getExtractsResource(ai, id, metal));
		type.buildSpeed = engine->UnitDef_getBuildSpeed(ai, id);
		type.buildOptions.resize(std::max(0, engine->UnitDef_getBuildOptions(ai, id, nullptr, 0)));
		engine->UnitDef_getBuildOptions(ai, id, type.buildOptions.data(), static_cast<int>(type.buildOptions.size()));
		types.push_back(std::move(type));
	}
	return types;
}

/* Reads what the team sees. */
class BoardReader {
public:
	BoardReader(const SSkirmishAICallback* engine, int ai)
		: engine(engine), ai(ai), team(engine->SkirmishAI_getTeamId(ai)), metal(engine->getResourceByName(ai, "Metal")),
		  energy(engine->getResourceByName(ai, "Energy")), alliancesAreMutual(AlliancesAreMutual(engine, ai))
	{
	}

	Board Read(int frame, const DyingUnits& dying)
	{
		Board board;
		board.frame = frame;
		board.economy
			= {.metal = ReadResource(metal), .energy = ReadResource(energy), .wind = engine->Map_getCurWind(ai)};
		for (int id : LivingFriendlyUnitsAndFrames(engine, ai, frame, dying)) {
			const SeenUnit unit = ReadUnit(id);
			(unit.team == team ? board.own : board.allies).push_back(unit);
		}
		for (int id : EnemyUnitsInRadarAndLos(engine, ai, engine->Unit_getMax(ai), alliancesAreMutual)) {
			if (!IsAliveEnemy(engine, ai, id, frame, dying)) {
				continue;
			}
			if (!InSight(engine, ai, id)) {
				board.blips.push_back({.id = id, .place = PlaceOf(id)});
				continue;
			}
			if (!IsGaiaInSight(engine, ai, id)) {
				board.enemies.push_back(ReadUnit(id));
			}
		}
		ReadFeatures(board);
		return board;
	}

	Point PlaceOf(int unitId) const
	{
		float position[3] = {};
		engine->Unit_getPos(ai, unitId, position);
		return {position[0], position[2]};
	}

private:
	SeenUnit ReadUnit(int id) const
	{
		const float most = engine->Unit_getMaxHealth(ai, id);
		const int unitTeam = engine->Unit_getTeam(ai, id);
		const int queueLen = unitTeam == team && engine->Unit_getCurrentCommands != nullptr
			? std::max(0, engine->Unit_getCurrentCommands(ai, id))
			: 0;
		return {
			.id = id,
			.type = engine->Unit_getDef(ai, id),
			.team = unitTeam,
			.place = PlaceOf(id),
			// an aircraft shot down has less than none while it falls
			.health = most > 0.f ? std::max(0.f, engine->Unit_getHealth(ai, id) / most) : 0.f,
			.built = engine->Unit_isBeingBuilt(ai, id) ? engine->Unit_getBuildProgress(ai, id) : 1.f,
			.queueLen = queueLen,
		};
	}

	Economy::Resource ReadResource(int resource) const
	{
		return {
			.stored = engine->Economy_getCurrent(ai, resource),
			.storage = engine->Economy_getStorage(ai, resource),
			.income = engine->Economy_getIncome(ai, resource),
			.expense = engine->Economy_getUsage(ai, resource),
			.excess = engine->Economy_getExcess(ai, resource),
		};
	}

	/* One without metal is nothing to the network. */
	void ReadFeatures(Board& board)
	{
		for (int id : FeaturesInSight()) {
			const FeatureType& type = TypeOf(engine->Feature_getDef(ai, id));
			if (type.metal <= 0.f && !type.isVent) {
				continue;
			}
			float position[3] = {};
			engine->Feature_getPosition(ai, id, position);
			const Point place = {position[0], position[2]};
			if (type.isVent) {
				board.vents.push_back(place);
			}
			if (type.metal > 0.f) {
				board.features.push_back({.id = id, .place = place, .metal = type.metal,
					.resurrectable = engine->Feature_getResurrectDef(ai, id) >= 0});
			}
		}
	}

	/* The engine lists the features the team can see, as many as there is room for, and
	 * never says how many there are: a full list may have been cut off. */
	std::span<const int> FeaturesInSight()
	{
		if (featureIds.empty()) {
			featureIds.resize(1024);
		}
		while (true) {
			const int room = static_cast<int>(featureIds.size());
			const int listed = engine->getFeatures(ai, featureIds.data(), room);
			if (listed < room) {
				return std::span(featureIds).first(std::max(0, listed));
			}
			featureIds.resize(2 * featureIds.size());
		}
	}

	struct FeatureType {
		float metal = 0.f;
		bool isVent = false;
	};

	const FeatureType& TypeOf(int featureType)
	{
		const auto [known, isNew] = featureTypes.try_emplace(featureType);
		if (isNew && featureType >= 0) {
			known->second = {.metal = engine->FeatureDef_getContainedResource(ai, featureType, metal),
				.isVent = engine->FeatureDef_isGeoThermal(ai, featureType)};
		}
		return known->second;
	}

	const SSkirmishAICallback* engine;
	int ai;
	int team;
	int metal;
	int energy;
	bool alliancesAreMutual;
	std::unordered_map<int, FeatureType> featureTypes;
	std::vector<int> featureIds;  // room for the engine's list
};

/* The rules of the engine and of the game for a player's orders. */
class EngineRules : public GameRules {
public:
	EngineRules(const SSkirmishAICallback* engine, int ai, const std::vector<UnitType>& types, const KnownGround& ground)
		: engine(engine), ai(ai), metal(engine->getResourceByName(ai, "Metal")), ground(ground), spots(ReadMetalSpots())
	{
		bool hasExtractor = false;
		for (const UnitType& type : types) {
			buildOptions[type.id] = {type.buildOptions.begin(), type.buildOptions.end()};
			if (type.isStatic) {
				staticDefs.insert(type.id);
			}
			if (type.extractsMetal > 0.f) {
				extractorDefs.insert(type.id);
				const BuildingShape shape = ShapeOf(type.id, Facing::SOUTH);
				const Point half = shape.HalfSides();
				const float minHalf = std::min(half.x, half.z);
				if (!hasExtractor || minHalf < extractorHalf) {
					extractorHalf = minHalf;
					extractorShape = shape;
					hasExtractor = true;
				}
			}
		}
	}

	bool IsAble(int type, Ability ability) const override
	{
		switch (ability) {
			case Ability::MOVE: return engine->UnitDef_isAbleToMove(ai, type);
			case Ability::FIGHT: return engine->UnitDef_isAbleToFight(ai, type);
			case Ability::PATROL: return engine->UnitDef_isAbleToPatrol(ai, type);
			case Ability::ATTACK: return engine->UnitDef_isAbleToAttack(ai, type);
			case Ability::REPAIR: return engine->UnitDef_isAbleToRepair(ai, type);
			case Ability::RECLAIM: return engine->UnitDef_isAbleToReclaim(ai, type);
			case Ability::RESURRECT: return engine->UnitDef_isAbleToResurrect(ai, type);
			case Ability::GUARD: return engine->UnitDef_isAbleToGuard(ai, type);
			case Ability::REPEAT: return engine->UnitDef_isAbleToRepeat(ai, type);
			case Ability::SELF_DESTRUCT: return engine->UnitDef_isAbleToSelfD(ai, type);
		}
		return false;
	}

	bool CanBuild(int type, int builtType) const override
	{
		const auto options = buildOptions.find(type);
		return options != buildOptions.end() && options->second.contains(builtType);
	}

	bool IsExtractor(int type) const override { return extractorDefs.contains(type); }
	float ExtractorRadius() const override { return spots.ExtractorRadius(); }

	/* Own queued and in-flight extractor build sites (used to prevent duplicate
	 * placements on free spots and duplicate T2 upgrades on standing T1 extractors). */
	std::vector<Point> PendingExtractorSites(const Board& board, std::span<const Point> inFlight = {}) const
	{
		std::vector<Point> pendingSites;
		for (const Point& pending : inFlight) {
			pendingSites.push_back({OnBuildGrid(pending.x), OnBuildGrid(pending.z)});
		}
		if (engine->Unit_getCurrentCommands != nullptr && engine->Unit_CurrentCommand_getId != nullptr
			&& engine->Unit_CurrentCommand_getParams != nullptr) {
			for (const SeenUnit& unit : board.own) {
				const int commands = engine->Unit_getCurrentCommands(ai, unit.id);
				for (int index = 0; index < commands; ++index) {
					const int cmdId = engine->Unit_CurrentCommand_getId(ai, unit.id, index);
					if (cmdId >= 0 || !IsExtractor(-cmdId)) {
						continue;
					}
					float params[4] = {};
					if (engine->Unit_CurrentCommand_getParams(ai, unit.id, index, params, 4) >= 3) {
						pendingSites.push_back({OnBuildGrid(params[0]), OnBuildGrid(params[2])});
					}
				}
			}
		}
		return pendingSites;
	}

	/* Unclaimed metal spots: no own, allied, or seen-enemy extractor within the map's
	 * extractor radius (matching MetalSpots::Takes), no own, allied, or seen-enemy
	 * standing static building overlapping the spot's footprint, and none of the
	 * already-collected `pendingSites` (queued + in-flight extractor blueprints). */
	std::vector<Point> FreeMetalSpotsFromPending(const Board& board, std::span<const Point> pendingSites) const
	{
		const float claimRadius = spots.ExtractorRadius();
		std::vector<Point> claimed(pendingSites.begin(), pendingSites.end());
		struct BlockedBox {
			Point place;
			Point half;
		};
		std::vector<BlockedBox> coveredBoxes;
		for (const std::vector<SeenUnit>* units : {&board.own, &board.allies, &board.enemies}) {
			for (const SeenUnit& unit : *units) {
				if (IsExtractor(unit.type)) {
					claimed.push_back({OnBuildGrid(unit.place.x), OnBuildGrid(unit.place.z)});
				} else if (staticDefs.contains(unit.type)) {
					const Facing facing = engine->Unit_getBuildingFacing != nullptr
						? static_cast<Facing>(std::clamp(engine->Unit_getBuildingFacing(ai, unit.id), 0, 3))
						: Facing::SOUTH;
					const BuildingShape shape = ShapeOf(unit.type, facing);
					const Point half = shape.HalfSides();
					const Point snapped = SiteFor(shape, unit.place);
					coveredBoxes.push_back({snapped, {half.x + extractorHalf, half.z + extractorHalf}});
				}
			}
		}
		std::vector<Point> freeSpots;
		for (const MetalSpot& spot : spots.All()) {
			const bool takenByExtractor = std::ranges::any_of(
				claimed, [&](Point place) { return Distance(spot.place, place) <= claimRadius; });
			const Point snappedSpot = SiteFor(extractorShape, spot.place);
			const bool coveredByStatic = std::ranges::any_of(coveredBoxes, [&](const BlockedBox& box) {
				return std::abs(snappedSpot.x - box.place.x) < box.half.x
					&& std::abs(snappedSpot.z - box.place.z) < box.half.z;
			});
			if (!takenByExtractor && !coveredByStatic) {
				freeSpots.push_back(spot.place);
			}
		}
		return freeSpots;
	}

	std::vector<Point> FreeMetalSpots(const Board& board, std::span<const Point> inFlight = {}) const
	{
		return FreeMetalSpotsFromPending(board, PendingExtractorSites(board, inFlight));
	}

	/* Own queued and in-flight building blueprint positions (matching the green ghosts
	 * BAR shows on screen so the viewport grid reflects pending placements). */
	std::vector<Point> QueuedBuildSites(const Board& board, std::span<const Point> inFlight = {}) const
	{
		std::vector<Point> sites;
		const auto addUnique = [&](Point raw) {
			const Point snapped = {OnBuildGrid(raw.x), OnBuildGrid(raw.z)};
			if (std::ranges::find(sites, snapped) == sites.end()) {
				sites.push_back(snapped);
			}
		};
		for (const Point& pending : inFlight) {
			addUnique(pending);
		}
		if (engine->Unit_getCurrentCommands != nullptr && engine->Unit_CurrentCommand_getId != nullptr
			&& engine->Unit_CurrentCommand_getParams != nullptr) {
			for (const SeenUnit& unit : board.own) {
				const int commands = engine->Unit_getCurrentCommands(ai, unit.id);
				for (int index = 0; index < commands; ++index) {
					const int cmdId = engine->Unit_CurrentCommand_getId(ai, unit.id, index);
					if (cmdId >= 0) {
						continue;
					}
					float params[4] = {};
					if (engine->Unit_CurrentCommand_getParams(ai, unit.id, index, params, 4) >= 3) {
						addUnique({params[0], params[2]});
					}
				}
			}
		}
		return sites;
	}

	std::optional<Point> SiteAt(int builtType, Point wanted, Facing facing, const Board& board) const override
	{
		const BuildingShape shape = ShapeOf(builtType, facing);
		const Point site = SiteFor(shape, wanted);
		if (IsExtractor(builtType) && !spots.Takes(site, ExtractorsOf(board))) {
			return std::nullopt;
		}
		return IsPossibleAt(builtType, shape, site, facing, board) ? std::optional(site) : std::nullopt;
	}

	Point SidesOf(int builtType, Facing facing) const override
	{
		const Point half = ShapeOf(builtType, facing).HalfSides();
		return {2.f * half.x, 2.f * half.z};
	}

	std::optional<bool> Repeats(int unitId) const override
	{
		const int commands = engine->Unit_getSupportedCommands(ai, unitId);
		for (int index = 0; index < commands; ++index) {
			if (engine->Unit_SupportedCommand_getId(ai, unitId, index) != CMD_REPEAT) {
				continue;
			}
			// the state first, then its names
			std::vector<const char*> values(
				std::max(0, engine->Unit_SupportedCommand_getParams(ai, unitId, index, nullptr, 0)));
			engine->Unit_SupportedCommand_getParams(ai, unitId, index, values.data(), static_cast<int>(values.size()));
			return !values.empty() && values.front() != nullptr && std::strcmp(values.front(), "1") == 0;
		}
		return std::nullopt;
	}

private:
	MetalSpots ReadMetalSpots() const
	{
		std::vector<short> amounts(std::max(0, engine->Map_getResourceMapRaw(ai, metal, nullptr, 0)));
		engine->Map_getResourceMapRaw(ai, metal, amounts.data(), static_cast<int>(amounts.size()));
		constexpr int squaresToOne = static_cast<int>(METAL_SQUARE / GROUND_SQUARE);
		return {amounts, engine->Map_getWidth(ai) / squaresToOne, engine->Map_getExtractorRadius(ai, metal)};
	}

	/* Where the side's extractors stand. */
	std::vector<Point> ExtractorsOf(const Board& board) const
	{
		std::vector<Point> places;
		for (const std::vector<SeenUnit>* units : {&board.own, &board.allies}) {
			for (const SeenUnit& unit : *units) {
				if (IsExtractor(unit.type)) {
					places.push_back({OnBuildGrid(unit.place.x), OnBuildGrid(unit.place.z)});
				}
			}
		}
		return places;
	}

	BuildingShape ShapeOf(int type, Facing facing) const
	{
		BuildingShape shape = {
			.columns = std::max(1, engine->UnitDef_getXSize(ai, type)),
			.rows = std::max(1, engine->UnitDef_getZSize(ai, type)),
			.mostSlant = engine->UnitDef_getMaxHeightDif(ai, type),
			.leastDepth = engine->UnitDef_getMinWaterDepth(ai, type),
			.mostDepth = engine->UnitDef_getMaxWaterDepth(ai, type),
			.waterline = engine->UnitDef_getWaterline(ai, type),
			.floats = engine->UnitDef_isFloater(ai, type),
			.levelsGround = engine->UnitDef_isLevelGround(ai, type),
			.needsVent = engine->UnitDef_isNeedGeo(ai, type),
		};
		if (facing == Facing::EAST || facing == Facing::WEST) {
			std::swap(shape.columns, shape.rows);
		}
		return shape;
	}

	/* The engine's own answer shows craters and levelled sites out of sight, so it
	 * counts only for a site the team sees. Whether something stands on another is
	 * found out when the builder gets there, as for a person. */
	bool IsPossibleAt(int builtType, const BuildingShape& shape, Point site, Facing facing, const Board& board) const
	{
		if (!ground.SeesSite(shape, site)) {
			return ground.Carries(shape, site, board.vents);
		}
		float position[3] = {site.x, ground.HeightAt(site), site.z};
		return engine->Map_isPossibleToBuildAt(ai, builtType, position, static_cast<int>(facing));
	}

	const SSkirmishAICallback* engine;
	int ai;
	int metal;
	const KnownGround& ground;
	MetalSpots spots;
	BuildingShape extractorShape = {.columns = 4, .rows = 4};
	float extractorHalf = METAL_SQUARE;
	std::unordered_set<int> staticDefs;
	std::unordered_set<int> extractorDefs;
	std::unordered_map<int, std::unordered_set<int>> buildOptions;  // by unit type
};

/* Sends the player's orders, each through the struct of its own topic. Every one goes
 * out now or not at all. */
class OrderSender {
public:
	OrderSender(const SSkirmishAICallback* engine, int ai, const KnownGround& ground) : engine(engine), ai(ai), ground(ground) {}

	bool Send(const Order& order) const
	{
		const int unit = order.unitId;
		const short options = order.queued ? UNIT_COMMAND_OPTION_SHIFT_KEY : 0;
		float position[3] = {order.place.x, 0.f, order.place.z};
		if (HasPosition(order.kind)) {
			position[1] = ground.HeightAt(order.place);
		}
		switch (order.kind) {
			case OrderKind::MOVE:
				return Give(COMMAND_UNIT_MOVE, SMoveUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, position});
			case OrderKind::FIGHT:
				return Give(COMMAND_UNIT_FIGHT, SFightUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, position});
			case OrderKind::PATROL:
				return Give(COMMAND_UNIT_PATROL, SPatrolUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, position});
			case OrderKind::ATTACK_UNIT:
				return Give(COMMAND_UNIT_ATTACK, SAttackUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, order.target});
			case OrderKind::ATTACK_GROUND: return GiveCustom(unit, options, CMD_ATTACK, position, 3);
			case OrderKind::ATTACK_AREA:
				return Give(COMMAND_UNIT_ATTACK_AREA,
					SAttackAreaUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, position, order.radius});
			case OrderKind::BUILD:
				return Give(COMMAND_UNIT_BUILD,
					SBuildUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, order.builtType, position,
						static_cast<int>(order.facing)});
			case OrderKind::PRODUCE:
				return Give(COMMAND_UNIT_BUILD,
					SBuildUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, order.builtType, nullptr,
						UNIT_COMMAND_BUILD_NO_FACING});
			case OrderKind::SET_REPEAT:
				return Give(
					COMMAND_UNIT_SET_REPEAT, SSetRepeatUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, order.repeats});
			case OrderKind::REPAIR_UNIT:
				return Give(COMMAND_UNIT_REPAIR, SRepairUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, order.target});
			case OrderKind::REPAIR_AREA: {
				float circle[4] = {position[0], position[1], position[2], order.radius};
				return GiveCustom(unit, options, CMD_REPAIR, circle, 4);
			}
			case OrderKind::RECLAIM_UNIT:
				return Give(COMMAND_UNIT_RECLAIM_UNIT,
					SReclaimUnitUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, order.target});
			case OrderKind::RECLAIM_FEATURE:
				return Give(COMMAND_UNIT_RECLAIM_FEATURE,
					SReclaimFeatureUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, order.target});
			case OrderKind::RECLAIM_AREA:
				return Give(COMMAND_UNIT_RECLAIM_AREA,
					SReclaimAreaUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, position, order.radius});
			case OrderKind::RESURRECT_FEATURE:
				// Unlike for a reclaim, the engine does not move a feature's id past the units' ids.
				return Give(COMMAND_UNIT_RESURRECT,
					SResurrectUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, engine->Unit_getMax(ai) + order.target});
			case OrderKind::RESURRECT_AREA:
				return Give(COMMAND_UNIT_RESURRECT_AREA,
					SResurrectAreaUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, position, order.radius});
			case OrderKind::GUARD:
				return Give(COMMAND_UNIT_GUARD, SGuardUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, order.target});
			case OrderKind::STOP: return Give(COMMAND_UNIT_STOP, SStopUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT});
			case OrderKind::WAIT: return Give(COMMAND_UNIT_WAIT, SWaitUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT});
			case OrderKind::SELF_DESTRUCT:
				return Give(COMMAND_UNIT_SELF_DESTROY, SSelfDestroyUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT});
		}
		return false;
	}

	/* A fight to a place it cannot reach keeps a construction turret at work, as the
	 * game's widget for it does for people. Upkeep: it spends no action. */
	bool KeepAtWork(int turret, Point place, const MapInfo& map) const
	{
		const auto [x, z] = TurretFightPlace(place.x, place.z, map.width, map.height);
		float position[3] = {x, ground.HeightAt({x, z}), z};
		return Give(COMMAND_UNIT_FIGHT, SFightUnitCommand{turret, NO_GROUP, META_OPTION, NO_TIMEOUT, position});
	}

	bool Ping(Point place) const
	{
		float position[3] = {place.x, ground.HeightAt(place), place.z};
		return SendPlayerPing(ai, position);
	}

private:
	static constexpr int NO_GROUP = -1;
	static constexpr int NO_TIMEOUT = INT_MAX;

	static bool HasPosition(OrderKind kind)
	{
		return kind == OrderKind::MOVE || kind == OrderKind::FIGHT || kind == OrderKind::PATROL
			|| kind == OrderKind::ATTACK_GROUND || kind == OrderKind::ATTACK_AREA || kind == OrderKind::BUILD
			|| kind == OrderKind::REPAIR_AREA || kind == OrderKind::RECLAIM_AREA || kind == OrderKind::RESURRECT_AREA;
	}

	template <typename Command>
	bool Give(int topic, const Command& command) const
	{
		return SendPlayerCommand(ai, topic, &command);
	}

	/* The commands the interface has no struct of their own for. */
	bool GiveCustom(int unit, short options, int commandId, float* parameters, int count) const
	{
		return Give(COMMAND_UNIT_CUSTOM,
			SCustomUnitCommand{unit, NO_GROUP, options, NO_TIMEOUT, commandId, parameters, count});
	}

	const SSkirmishAICallback* engine;
	int ai;
	const KnownGround& ground;
};

}  // namespace reason8::unified

#endif  // REASON8_UNIFIED_ENGINE_H

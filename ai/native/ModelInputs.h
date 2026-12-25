/* Reason8 builder model inputs: the parts that need no engine. The library
 * computes every input of the builder model as the decision table defines it
 * (docs/reference/context-dataset.md, "The inputs"); this file holds the rules
 * that are plain bookkeeping, so that test_next_order.cpp can test them: the
 * order history, the unit types, and the rounding of the state export.
 * GPL-2.0-or-later. */

#ifndef REASON8_MODEL_INPUTS_H
#define REASON8_MODEL_INPUTS_H

#include "Choice.h"
#include "Model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace reason8 {

/* The answer before the first, as the table names it (reason8.models.ngram.START). */
inline const char* const START_ANSWER = "<start>";
/* The type of the units of no listed type (reason8.context.table.OTHER). */
inline const char* const OTHER_TYPE = "other";
/* An order this many frames or fewer after an order of the same answer is part of its
 * step (reason8.openings.dataset.STEP_FRAMES, ADR 0016). */
constexpr int STEP_FRAMES = 6;

/* A unit name without its faction prefix: armlab and corlab are both lab
 * (reason8.openings.extract.unit_role). */
inline std::string UnitType(const std::string& unit)
{
	if (unit.starts_with("arm") || unit.starts_with("cor") || unit.starts_with("leg")) {
		return unit.substr(3);
	}
	return unit;
}

/* The type of a unit among `types`, OTHER_TYPE when it is none of them
 * (reason8.context.table.role_expression). */
inline std::string TypeOf(const std::string& unit, const std::set<std::string>& types)
{
	const std::string type = UnitType(unit);
	return types.contains(type) ? type : OTHER_TYPE;
}

/* The faction of a unit, by its name's prefix; "" for none. */
inline std::string FactionOf(const std::string& unit)
{
	const std::string prefix = unit.substr(0, 3);
	if (prefix == "arm") return "Armada";
	if (prefix == "cor") return "Cortex";
	if (prefix == "leg") return "Legion";
	return "";
}

/* Whether `defId` is the id of one of the game's `unitDefinitionCount` unit types: the
 * engine numbers them 1 to unitDefinitionCount. BARb's IsValidUnitDefId takes 0 to
 * unitDefinitionCount - 1 instead, so its GetCircuitDefSafe drops the last type. */
inline bool IsUnitDefId(int defId, int unitDefinitionCount)
{
	return defId >= 1 && defId <= unitDefinitionCount;
}

/* A value as the state export writes it (reason8_state_export.lua): with
 * `decimals` digits after the point, as Lua's string.format("%.<n>f") rounds,
 * or with decimals < 0 as "%d" writes a number: cut to a whole number. */
inline double ExportRounded(double value, int decimals)
{
	if (decimals < 0) {
		return static_cast<double>(static_cast<long long>(value));
	}
	char text[64];
	std::snprintf(text, sizeof(text), "%.*f", decimals, value);
	return std::strtod(text, nullptr);
}

/* The team's economy as the table has it: the eight values of a resource line
 * of the state export, rounded as it writes them. */
struct Economy {
	static constexpr int SIZE = 8;
	static const char* const* Names()
	{
		static const char* const names[SIZE] = {"metal", "metal_storage", "metal_income", "metal_expense",
			"energy", "energy_storage", "energy_income", "energy_expense"};
		return names;
	}
	/* Decimals of each value in the export ("%d,%d,%.1f,%.1f,%d,%d,%.0f,%.0f"). */
	static const int* Decimals()
	{
		static const int decimals[SIZE] = {-1, -1, 1, 1, -1, -1, 0, 0};
		return decimals;
	}

	int frame = -1;  // -1: not read yet
	double values[SIZE] = {};
};

/* Minimum metal cost for an unfinished structure to count as heavy
 * (reason8.context.factory_state.HEAVY_METAL_COST). */
constexpr double HEAVY_METAL_COST = 1000.0;

struct UnfinishedStructure {
	double metalCost = 0.0;
	int buildPercent = 0;  // snapshot-rounded integer in [0, 100]
};

struct UnfinishedBuildScalars {
	double metalRemaining = 0.0;
	int heavyCount = 0;
	double metalSeconds = 0.0;
};

/* Compute the three unfinished-structure v5 scalars identically to
 * reason8.context.factory_state.unfinished_structure_scalars. */
inline UnfinishedBuildScalars ComputeUnfinishedScalars(
	const std::vector<UnfinishedStructure>& structures, double metalIncome)
{
	UnfinishedBuildScalars result;
	for (const UnfinishedStructure& structure : structures) {
		const int buildPercent = std::clamp(structure.buildPercent, 0, 100);
		if (buildPercent >= 100) {
			continue;
		}
		const double cost = std::max<double>(structure.metalCost, 0.0);
		result.metalRemaining += cost * (1.0 - static_cast<double>(buildPercent) / 100.0);
		if (cost >= HEAVY_METAL_COST) {
			++result.heavyCount;
		}
	}
	const double safeIncome = std::max<double>(std::isfinite(metalIncome) ? metalIncome : 0.0, 1.0);
	result.metalSeconds = result.metalRemaining / safeIncome;
	return result;
}

/* Mobile unit metal-cost bucket thresholds for global awareness scalars
 * (reason8.context.global_awareness). */
constexpr double MOBILE_HEAVY_METAL_COST = 500.0;
constexpr double MOBILE_T3_METAL_COST = 3000.0;

struct GlobalAwarenessUnit {
	bool isEnemy = false;  // true: ENEMY, false: ALLY (OWN units excluded)
	bool inSight = false;
	bool moves = false;
	bool canFly = false;
	bool isArmed = false;
	double metalCost = 0.0;
};

struct GlobalAwarenessScalars {
	int enemySeenMobileLight = 0;
	int enemySeenMobileHeavy = 0;
	int enemySeenMobileT3 = 0;
	int enemySeenAir = 0;
	int enemySeenDefense = 0;
	double enemySeenMetal = 0.0;
	int enemyRadarCount = 0;
	int allyMobileLight = 0;
	int allyMobileHeavy = 0;
	int allyMobileT3 = 0;
	int allyAir = 0;
	double allyCombatMetal = 0.0;

	void Fill(Inputs& inputs) const
	{
		inputs.Set("enemy_seen_mobile_light", enemySeenMobileLight);
		inputs.Set("enemy_seen_mobile_heavy", enemySeenMobileHeavy);
		inputs.Set("enemy_seen_mobile_t3", enemySeenMobileT3);
		inputs.Set("enemy_seen_air", enemySeenAir);
		inputs.Set("enemy_seen_defense", enemySeenDefense);
		inputs.Set("enemy_seen_metal", enemySeenMetal);
		inputs.Set("enemy_radar_count", enemyRadarCount);
		inputs.Set("ally_mobile_light", allyMobileLight);
		inputs.Set("ally_mobile_heavy", allyMobileHeavy);
		inputs.Set("ally_mobile_t3", allyMobileT3);
		inputs.Set("ally_air", allyAir);
		inputs.Set("ally_combat_metal", allyCombatMetal);
	}
};

/* Compute the 12 player-level global map awareness scalars identically to
 * reason8.context.global_awareness.global_awareness_scalars. */
inline GlobalAwarenessScalars ComputeGlobalAwarenessScalars(const std::vector<GlobalAwarenessUnit>& units)
{
	GlobalAwarenessScalars result;
	for (const GlobalAwarenessUnit& unit : units) {
		const double cost = std::max<double>(unit.metalCost, 0.0);
		if (unit.isEnemy) {
			if (!unit.inSight) {
				++result.enemyRadarCount;
				continue;
			}
			result.enemySeenMetal += cost;
			if (unit.canFly) {
				++result.enemySeenAir;
			} else if (unit.moves) {
				if (cost < MOBILE_HEAVY_METAL_COST) {
					++result.enemySeenMobileLight;
				} else if (cost < MOBILE_T3_METAL_COST) {
					++result.enemySeenMobileHeavy;
				} else {
					++result.enemySeenMobileT3;
				}
			}
			if (!unit.moves && unit.isArmed) {
				++result.enemySeenDefense;
			}
		} else {
			if (unit.canFly) {
				++result.allyAir;
			} else if (unit.moves) {
				if (cost < MOBILE_HEAVY_METAL_COST) {
					++result.allyMobileLight;
				} else if (cost < MOBILE_T3_METAL_COST) {
					++result.allyMobileHeavy;
				} else {
					++result.allyMobileT3;
				}
			}
			if (unit.moves || unit.isArmed) {
				result.allyCombatMetal += cost;
			}
		}
	}
	return result;
}

/* Enemy bombers and gunships in sight, by their distance from the builder
 * (reason8.context.global_awareness.strike_air_scalars). */
constexpr double STRIKE_AIR_NEAR = 2000.0;
constexpr double STRIKE_AIR_FAR = 4000.0;
constexpr double NO_STRIKE_AIR_DISTANCE = 20000.0;  // none in sight, or farther than this
constexpr const char* STRIKE_AIR_DISTANCE = "enemy_strike_air_distance";

/* Whether a unit type is a bomber or a gunship. BAR puts fighters, scouts and
 * transports in other unit groups than these. A carrier's drones are left out:
 * they come and go with the carrier. */
inline bool IsStrikeAir(bool canFly, const std::string& unitGroup, const std::string& name)
{
	return canFly && (unitGroup == "weapon" || unitGroup == "emp" || unitGroup == "sub")
		&& name.find("drone") == std::string::npos;
}

struct StrikeAirScalars {
	double distance = NO_STRIKE_AIR_DISTANCE;  // of the nearest
	int withinNear = 0;
	int withinFar = 0;

	/* One in sight, (dx, dz) from the builder. */
	void See(double dx, double dz)
	{
		const double away = std::hypot(dx, dz);
		distance = std::min(distance, away);
		withinNear += away < STRIKE_AIR_NEAR ? 1 : 0;
		withinFar += away < STRIKE_AIR_FAR ? 1 : 0;
	}

	void Fill(Inputs& inputs) const
	{
		inputs.Set(STRIKE_AIR_DISTANCE, distance);
		inputs.Set("enemy_strike_air_within_2000", withinNear);
		inputs.Set("enemy_strike_air_within_4000", withinFar);
	}
};

/* The team's earlier orders, the model's and BARb's, for the order history of
 * the next decision. Each order counts once (a decision of the bot is one
 * order; a player's drag counts each building); a run of orders of one answer
 * at most STEP_FRAMES apart is one step. */
class OrderHistory {
public:
	void Record(int unitId, const std::string& answer, int frame)
	{
		if (answer == "stay_idle") {
			return;
		}
		// context_v4 records unit and feature reclaims under "reclaim" in previous_1 and ordered_reclaim
		const std::string recorded = answer == "reclaim_unit" ? "reclaim" : answer;
		const bool continues = recorded == lastAnswer && frame - lastFrame <= STEP_FRAMES;
		if (!continues) {
			++steps;
			previousStep = recorded;
		}
		lastAnswer = recorded;
		lastFrame = frame;
		++orders;
		++byAnswer[recorded];
		builderPrevious[unitId] = recorded;
	}

	int Orders() const { return orders; }
	int Steps() const { return steps; }

	/* The history inputs of the next decision, for the builder `unitId`:
	 * step_idx, decision_index, previous_1, builder_previous, and
	 * ordered_<type> for each of `types` and each job. */
	void Fill(Inputs& inputs, int unitId, const std::set<std::string>& types) const
	{
		inputs.Set("step_idx", steps);
		inputs.Set("decision_index", orders);
		inputs.Set("previous_1", previousStep);
		const auto previous = builderPrevious.find(unitId);
		inputs.Set("builder_previous", previous == builderPrevious.end() ? START_ANSWER : previous->second);
		std::map<std::string, int> ordered;
		for (const std::string& type : types) {
			ordered[type] = 0;
		}
		for (const std::string& job : Jobs()) {
			ordered[job] = 0;
		}
		for (const auto& [answer, count] : byAnswer) {
			ordered[IsJob(answer) ? answer : TypeOf(answer, types)] += count;
		}
		for (const auto& [name, count] : ordered) {
			inputs.Set("ordered_" + name, count);
		}
	}

private:
	int orders = 0;
	int steps = 0;
	std::string lastAnswer;
	int lastFrame = -1000;
	std::string previousStep = START_ANSWER;
	std::map<std::string, int> byAnswer;
	std::unordered_map<int, std::string> builderPrevious;
};

}  // namespace reason8

#endif  // REASON8_MODEL_INPUTS_H

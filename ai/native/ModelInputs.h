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

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <tuple>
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
	const std::string prefix = unit.substr(0, 3);
	return prefix == "arm" || prefix == "cor" || prefix == "leg" ? unit.substr(3) : unit;
}

/* The type of a unit among `types`, OTHER_TYPE when it is none of them
 * (reason8.context.table.role_expression). */
inline std::string TypeOf(const std::string& unit, const std::set<std::string>& types)
{
	const std::string type = UnitType(unit);
	return types.count(type) > 0 ? type : OTHER_TYPE;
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

/* Whether `defId` is the id of one of the game's `defCount` unit types: the
 * engine numbers them 1 to defCount. BARb's IsValidUnitDefId takes 0 to
 * defCount - 1 instead, so its GetCircuitDefSafe drops the last type. */
inline bool IsUnitDefId(int defId, int defCount)
{
	return defId >= 1 && defId <= defCount;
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

/* The team's earlier orders, the model's and BARb's, for the order history of
 * the next decision. Each order counts once (a decision of the bot is one
 * order; a player's drag counts each building); a run of orders of one answer
 * at most STEP_FRAMES apart is one step. */
class OrderHistory {
public:
	void Record(int unitId, const std::string& answer, int frame)
	{
		const bool continues = answer == lastAnswer && frame - lastFrame <= STEP_FRAMES;
		if (!continues) {
			++steps;
			previousStep = answer;
		}
		lastAnswer = answer;
		lastFrame = frame;
		++orders;
		++byAnswer[answer];
		builderPrevious[unitId] = answer;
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

/* What the team has queued, the decision table's "queued" group
 * (reason8.context.queued): the units of each type in the queues of the team's
 * factories, their sum and that of the construction units, the finished
 * factories on repeat with a queue and those with an empty one, and the
 * structures of each type in the queues of its other builders, each once
 * however many builders have it (by type and place). A queue is counted
 * as the engine holds it, the unit under construction included. The types are
 * those of the policy's factory_queued_<type> and construction_queued_<type>
 * inputs (QueuedTypes), every other type counting as OTHER_TYPE. */
inline const char* const FACTORY_QUEUED = "factory_queued_";
inline const char* const CONSTRUCTION_QUEUED = "construction_queued_";
inline const char* const FACTORY_QUEUED_TOTAL = "factory_queued_total";
inline const char* const FACTORY_QUEUED_CONSTRUCTORS = "factory_queued_constructors";
inline const char* const FACTORIES_ON_REPEAT = "factories_on_repeat";
inline const char* const FACTORIES_EMPTY = "factories_empty";

/* The types of the queued inputs among a policy's input names. */
struct QueuedTypes {
	std::set<std::string> factory;
	std::set<std::string> construction;
	bool read = false;  // whether the policy reads any queued input, totals included

	/* Takes `name` if it is a per-type queued input; returns whether it did. */
	bool Take(const std::string& name)
	{
		const std::string factoryPrefix = FACTORY_QUEUED, constructionPrefix = CONSTRUCTION_QUEUED;
		if (name == FACTORY_QUEUED_TOTAL || name == FACTORY_QUEUED_CONSTRUCTORS
			|| name == FACTORIES_ON_REPEAT || name == FACTORIES_EMPTY) {
			read = true;
			return false;
		}
		if (name.compare(0, factoryPrefix.size(), factoryPrefix) == 0) {
			factory.insert(name.substr(factoryPrefix.size()));
			read = true;
			return true;
		}
		if (name.compare(0, constructionPrefix.size(), constructionPrefix) == 0) {
			construction.insert(name.substr(constructionPrefix.size()));
			read = true;
			return true;
		}
		return false;
	}
};

/* A build order of a queue: the unit it builds, whether that unit is a
 * construction unit (builder kind CONSTRUCTION), and where a structure goes. */
struct QueuedUnit {
	std::string unit;
	bool constructor = false;
	float x = 0.f;
	float z = 0.f;
};

class QueuedCounts {
public:
	explicit QueuedCounts(const QueuedTypes& types) : types(types) {}

	/* A factory of the team with the build orders of its queue; `finished`
	 * when it is no longer under construction, `repeat` when it is on repeat. */
	void AddFactory(const std::vector<QueuedUnit>& queue, bool finished, bool repeat)
	{
		for (const QueuedUnit& order : queue) {
			++factory[TypeOf(order.unit, types.factory)];
			if (order.constructor) {
				++constructors;
			}
		}
		total += static_cast<int>(queue.size());
		if (finished) {
			onRepeat += repeat && !queue.empty() ? 1 : 0;
			empty += queue.empty() ? 1 : 0;
		}
	}

	/* A builder of the team that is not a factory, with its queue's build
	 * orders: a structure another builder has queued already is not counted
	 * again. */
	void AddBuilder(const std::vector<QueuedUnit>& builds)
	{
		for (const QueuedUnit& order : builds) {
			// rounded half to even, as the state export's "%.0f" rounds the table's places
			const auto place = std::make_tuple(
				order.unit, static_cast<long>(std::nearbyint(order.x)), static_cast<long>(std::nearbyint(order.z)));
			if (planned.insert(place).second) {
				++construction[TypeOf(order.unit, types.construction)];
			}
		}
	}

	/* Sets every queued input, 0 for the types nothing is queued of. */
	void Fill(Inputs& inputs) const
	{
		for (const std::string& type : types.factory) {
			const auto found = factory.find(type);
			inputs.Set(FACTORY_QUEUED + type, found == factory.end() ? 0 : found->second);
		}
		for (const std::string& type : types.construction) {
			const auto found = construction.find(type);
			inputs.Set(CONSTRUCTION_QUEUED + type, found == construction.end() ? 0 : found->second);
		}
		inputs.Set(FACTORY_QUEUED_TOTAL, total);
		inputs.Set(FACTORY_QUEUED_CONSTRUCTORS, constructors);
		inputs.Set(FACTORIES_ON_REPEAT, onRepeat);
		inputs.Set(FACTORIES_EMPTY, empty);
	}

private:
	const QueuedTypes& types;
	std::map<std::string, int> factory, construction;
	std::set<std::tuple<std::string, long, long>> planned;  // the structures counted
	int total = 0, constructors = 0, onRepeat = 0, empty = 0;
};

}  // namespace reason8

#endif  // REASON8_MODEL_INPUTS_H

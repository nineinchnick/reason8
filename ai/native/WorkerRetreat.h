/* Optional worker death-risk models and builder task handoff. GPL-2.0-or-later. */
#pragma once

#include "ArmyTrees.h"
#include "ControlSetup.h"
#include "RetreatInputs.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace circuit {
class CCircuitAI;
class CCircuitUnit;
class IUnitTask;
}
namespace springai {
class AIFloat3;
}

namespace reason8::retreat {

inline constexpr std::array WORKER_ROLES = {"commander", "ground", "rezbot", "air"};
constexpr int FIRST_WORKER_CLASS = 7;

struct WorkerRetreat {
	ArmyTrees commander, builders;
	std::map<std::string, float> cuts;
	std::map<std::string, UnitType> types;

	static std::optional<WorkerRetreat> Read(const Json::Value& entry, const Json::Value& trees,
		const Json::Value& units, const Json::Value& classes)
	{
		if (!entry.isMember("workers") && !trees.isMember("workers") && !units.isMember("workers")) {
			return std::nullopt;
		}
		const auto& settings = entry["workers"];
		const auto& models = settings["models"];
		const auto& cuts = settings["cuts"];
		const auto& documents = trees["workers"];
		const auto& workers = units["workers"];
		if (settings["format"] != "reason8.worker-retreat/1" || !SameNames(entry["inputs"], INPUT_NAMES)
			|| !models.isObject() || models.size() != WORKER_ROLES.size() || !cuts.isObject()
			|| !documents.isObject() || documents.size() != 2 || !workers.isObject() || workers.empty()
			|| !units["units"].isObject()) {
			throw std::invalid_argument("incomplete worker retreat bundle");
		}
		WorkerRetreat result;
		ReadModel(documents, "commander", result.commander);
		ReadModel(documents, "builders", result.builders);
		for (std::size_t index = 0; index < WORKER_ROLES.size(); ++index) {
			const char* role = WORKER_ROLES[index];
			if (models[role] != (index == 0 ? "commander" : "builders")) {
				throw std::invalid_argument(std::string("wrong worker model for ") + role);
			}
		}
		for (const auto& name : workers.getMemberNames()) {
			const auto& row = workers[name];
			const auto& general = classes[name];
			const auto role = std::ranges::find(WORKER_ROLES, row["role"].asString());
			if (role == WORKER_ROLES.end() || units["units"].isMember(name)
				|| general["class"] != (role == WORKER_ROLES.begin() ? "commander" : "builder")) {
				throw std::invalid_argument("invalid worker role for " + name);
			}
			for (const char* key : {"metal", "health", "speed", "range"}) {
				const auto& value = row[key];
				if (!value.isNumeric() || !(value.asDouble() >= 0. && value.asDouble() <= std::numeric_limits<float>::max())) {
					throw std::invalid_argument("invalid worker " + std::string(key) + " for " + name);
				}
			}
			if (row["health"].asFloat() <= 0.f || row["speed"].asFloat() <= 0.f
				|| !general["metal"].isNumeric() || general["metal"].asDouble() != row["metal"].asDouble()
				|| !general["range"].isNumeric() || general["range"].asDouble() != row["range"].asDouble()) {
				throw std::invalid_argument("inconsistent worker values for " + name);
			}
			result.types[name] = {
				.army = false, .defence = false,
				.classIndex = FIRST_WORKER_CLASS + static_cast<int>(role - WORKER_ROLES.begin()),
				.metal = row["metal"].asFloat(), .health = row["health"].asFloat(),
				.speed = row["speed"].asFloat(), .range = row["range"].asFloat(),
			};
			if (cuts.isMember(*role)) {
				const auto& cut = cuts[*role];
				if (!cut.isNumeric() || !(cut.asDouble() <= 1. && cut.asFloat() > 0.f)) {
					throw std::invalid_argument("invalid worker cut for " + name);
				}
				result.cuts[*role] = cut.asFloat();
			}
		}
		if (result.cuts.size() != cuts.size()) {
			throw std::invalid_argument("worker cut without a matching role");
		}
		return result;
	}

	static const char* Role(const UnitType& type) { return WORKER_ROLES.at(type.classIndex - FIRST_WORKER_CLASS); }

	float Risk(const UnitType& type, const Row& row) const
	{
		return (type.classIndex == FIRST_WORKER_CLASS ? commander : builders).Probability(row);
	}

private:
	static void ReadModel(const Json::Value& documents, const char* name, ArmyTrees& trees)
	{
		// JsonCpp would coerce booleans and fractional node indices to integers.
		for (const auto& tree : documents[name]["trees"]) {
			for (const char* field : {"feature", "left", "right", "default_left"}) {
				for (const auto& value : tree[field]) {
					const bool integer = value.type() == Json::intValue || value.type() == Json::uintValue;
					if (std::string_view(field) == "default_left" ? !value.isBool() : !integer) {
						throw std::invalid_argument(std::string("invalid worker tree ") + field);
					}
				}
			}
		}
		std::string error;
		if (!trees.Read(documents[name], error) || !SameInputs(trees.Inputs()) || trees.Name() != name) {
			throw std::invalid_argument(std::string("invalid worker model ") + name + ": " + error);
		}
	}
};

class WorkerOrders {
public:
	virtual ~WorkerOrders() = default;
	virtual bool OwnsTask(int unitId, const circuit::IUnitTask* task) const = 0;
	virtual void LeaveWork(circuit::CCircuitUnit* unit) = 0;
	virtual bool CanStand(circuit::CCircuitUnit* unit, springai::AIFloat3& place) = 0;
};

class WorkerMoves {
public:
	WorkerMoves(circuit::CCircuitAI* circuit, WorkerOrders& orders);
	~WorkerMoves();
	WorkerMoves(const WorkerMoves&) = delete;
	WorkerMoves& operator=(const WorkerMoves&) = delete;

	void Enable(const std::unordered_map<int, UnitType>& types);
	bool Enabled(circuit::CCircuitUnit* unit) const;
	bool Owns(int id, const circuit::IUnitTask* task) const;
	void Check(circuit::CCircuitUnit* unit, int life, const UnitHits& history, int moment);
	void Trigger(circuit::CCircuitUnit* unit, int life, int moment, const UnitHits& history);
	void Update(int frame);
	bool Dispatched(int id, int frame, bool accepted);
	bool MoveFailed(int id);
	void MoveFinished(int id);
	void ShotFinished(int id, int frame);
	bool Returning(int id) { return cancelWait.erase(id) != 0; }
	void Working(int id);
	void Forget(int id);
	void HandBack();

private:
	class Task;
	struct Worker {
		int id;
		int life;
		const char* role;
		int handledThrough = -1;  // overlapping hit windows must not start a second move for the same damage
		bool disarmed = false;
		bool returning = false;
	};
	bool Reachable(circuit::CCircuitUnit* unit, springai::AIFloat3& destination);
	void Send(Task& task, circuit::CCircuitUnit* unit);
	bool Delivered(Task& task, circuit::CCircuitUnit* unit, int frame);
	void FollowShot(Task& task, circuit::CCircuitUnit* unit, int frame);
	void Retry(Task& task, circuit::CCircuitUnit* unit);
	void End(int id, const char* outcome, bool stop);
	void Log(const Worker& worker, const char* stage) const;
	bool Current(circuit::CCircuitUnit* unit) const;

	circuit::CCircuitAI* circuit;
	WorkerOrders& orders;
	int ai;
	std::unordered_map<int, const char*> enabled;
	std::map<int, Worker> workers;
	std::map<int, Task*> active;
	std::vector<Task*> released;
	std::set<int> cancelWait;
};

}  // namespace reason8::retreat

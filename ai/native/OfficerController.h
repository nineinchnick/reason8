/* One command owner for each accepted ground assignment. GPL-2.0-or-later. */
#pragma once

#include "ArmyControl.h"
#include "OfficerModel.h"

#include <map>
#include <random>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <vector>

struct SSkirmishAICallback;

namespace reason8 {

class OfficerController {
public:
	struct Frame {
		int number;
		std::span<const int> friends;
		std::span<const int> enemies;
	};
	struct Dispatch {
		int unit;
		bool repair;
		bool replaced;
	};

	bool Load(int id, const std::string& folder, std::string& error);
	bool Owns(int unit) const { return orders.contains(unit); }
	bool Committed(int unit) const;
	bool Submitting() const { return submitting; }
	void Assign(int unit, int frame, const OfficerAssignment& task);
	void Forget(int unit);
	void ObserveQueues(int frame, const ArmyControl& control);
	void Damaged(const UnitDamage& damage);
	void Resolved(int unit, int frame, const char* outcome);
	std::vector<Dispatch> Update(const Frame& frame, ArmyControl& control);

private:
	struct Type {
		bool fighter = false, moves = false, commander = false, factory = false, extractor = false;
		float metal = 0, speed = 0, range = 0, repair = 0;
	};
	struct History {
		OfficerPoint position;
		float health = 0;
	};
	struct Queue {
		int frame = -1;
		std::vector<float> commands;
		std::optional<OfficerPoint> heading;
	};
	struct Order {
		int frame;
		OfficerAssignment task;
		int pending = -1;
		bool tactical = false;
	};
	struct Tile {
		OfficerPoint front;
		int count = 0;
		float friendly = 0, hostile = 0, reach = 0;
	};
	struct Crew {
		int id;
		OfficerPoint position;
		float power;
	};

	void Observe(const Frame& frame);
	OfficerMember Member(int unit, int frame);
	using Batches = std::map<std::tuple<OfficerTiming, Gesture::Command, bool>, Gesture>;
	void Run(const std::vector<int>& ids, const Frame& frame, Batches& batches);
	void Send(const Gesture& gesture, OfficerTiming timing, const Frame& frame,
		ArmyControl& control, std::vector<Dispatch>& sent);
	OfficerPoint Position(int unit) const;
	int Ground(OfficerPoint point) const;
	void Log(const std::string& message) const;

	const SSkirmishAICallback* engine = nullptr;
	int ai = -1;
	bool logInputs = false;
	OfficerModel model;
	std::mt19937 timingDraws;
	int columns = 0, rows = 0;
	std::vector<float> passable;
	std::vector<int> regions;
	std::map<int, Type> types;
	std::map<int, Order> orders;
	std::map<int, History> history;
	std::map<int, Queue> queues;
	std::vector<float> commands;
	std::map<int, Tile> tiles;
	std::map<int, int> seen, radar;
	std::set<int> visible, blips;
	std::vector<Crew> crews;
	std::set<int> damaged;
	std::map<int, std::set<int>> threats;
	std::set<int> changedTiles;
	bool submitting = false;
	OfficerAssignment damage;
};

}  // namespace reason8

/* Retreat dispatch and recovery. GPL-2.0-or-later. */
#ifndef REASON8_RETREAT_ORDERS_H
#define REASON8_RETREAT_ORDERS_H

#include "ArmyControl.h"
#include "GeneralInputs.h"

#include <cmath>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>

namespace reason8::retreat {

struct Cut {
	float value = 0.80f;
	const char* source = "manifest";

	bool Read(float manifest, const char* option)
	{
		source = "manifest";
		value = manifest;
		if (option != nullptr && *option != '\0') {
			char* end = nullptr;
			value = std::strtof(option, &end);
			if (end == option || *end != '\0') {
				return false;
			}
			source = "option";
		}
		return std::isfinite(value) && value > 0.f && value <= 1.f;
	}
};

class Orders {
public:
	std::vector<Gesture::Order> Start(ArmyControl& control, const Gesture& gesture, int frame)
	{
		for (const auto& order : gesture.orders) {
			active.emplace(order.unitId, Entry{frame});
		}
		auto accepted = control.Give(gesture);
		std::unordered_set<int> given;
		given.reserve(accepted.size());
		for (const auto& order : accepted) {
			given.insert(order.unitId);
		}
		for (const auto& order : gesture.orders) {
			if (!given.contains(order.unitId)) {
				Failed(order.unitId, frame);
			}
		}
		return accepted;
	}

	/* A failure while the governor holds the move belongs to an older
	 * command. Once dispatched, allow one retry at base before releasing. */
	int MoveFailed(ArmyControl& control, const Gesture::Order& base, bool held, int frame)
	{
		auto found = active.find(base.unitId);
		if (held || found == active.end()) {
			return -1;
		}
		if (!found->second.retried) {
			found->second.retried = true;
			Gesture retry;
			retry.orders.push_back(base);
			if (!control.Give(retry).empty()) {
				return -1;
			}
		}
		return Failed(base.unitId, frame);
	}

	int Failed(int unitId, int frame)
	{
		const int since = End(unitId);
		if (since >= 0) {
			resumeAt[unitId] = frame + general::TICK_FRAMES;
		}
		return since;
	}

	bool CoolingDown(int unitId, int frame) const
	{
		const auto found = resumeAt.find(unitId);
		return found != resumeAt.end() && frame < found->second;
	}

	int Forget(int unitId)
	{
		resumeAt.erase(unitId);
		return End(unitId);
	}

	bool Contains(int unitId) const { return active.contains(unitId); }

	int End(int unitId)
	{
		auto entry = active.extract(unitId);
		return entry.empty() ? -1 : entry.mapped().since;
	}

	long Count() const { return static_cast<long>(active.size()); }

	/* The units are others' to command from `frame` on: those still out stay in
	 * Count, and their time away ends. */
	void Stop(int frame) { stoppedAt = frame; }

	long Frames(int frame) const
	{
		const int until = stoppedAt < 0 ? frame : stoppedAt;
		long frames = 0;
		for (const auto& item : active) {
			frames += until - item.second.since;
		}
		return frames;
	}

private:
	struct Entry {
		int since;
		bool retried = false;
	};
	std::unordered_map<int, Entry> active;
	std::unordered_map<int, int> resumeAt;
	int stoppedAt = -1;
};

}  // namespace reason8::retreat

#endif  // REASON8_RETREAT_ORDERS_H

/* Retreat dispatch and recovery. GPL-2.0-or-later. */
#ifndef REASON8_RETREAT_ORDERS_H
#define REASON8_RETREAT_ORDERS_H

#include "ArmyControl.h"
#include "GeneralInputs.h"
#include "RetreatInputs.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace reason8::retreat {

enum class Mode { OFF, LEARNED, STANDOFF, POSTHIT, UNKNOWN };

inline Mode ReadMode(const char* option)
{
	const std::string_view value = option == nullptr ? "" : option;
	if (value.empty() || value == "learned") {
		return Mode::LEARNED;
	}
	if (value == "standoff") {
		return Mode::STANDOFF;
	}
	if (value == "posthit") {
		return Mode::POSTHIT;
	}
	return value == "off" ? Mode::OFF : Mode::UNKNOWN;
}

class Standoffs {
public:
	void Add(Gesture& moves, int unitId, int frame, const Moment& unit, const Homes& homes, float width, float depth) const
	{
		const auto found = lastStep.find(unitId);
		if (found != lastStep.end() && frame - found->second < 10 * SECOND_FRAMES) {
			return;
		}
		const float dx = homes.ownX - unit.x, dz = homes.ownZ - unit.z;
		const float distance = std::hypot(dx, dz);
		if (!(distance > 0.f)) {
			return;
		}
		const float scale = std::min(1.f, 240.f / distance);
		moves.orders.push_back({unitId, std::clamp(unit.x + scale * dx, 0.f, width),
			std::clamp(unit.z + scale * dz, 0.f, depth)});
	}

	void Accepted(int unitId, int frame)
	{
		lastStep[unitId] = frame;
		++count;
	}

	bool Stepped(int unitId, int frame) const
	{
		const auto found = lastStep.find(unitId);
		return found != lastStep.end() && found->second == frame;
	}

	void Forget(int unitId) { lastStep.erase(unitId); }
	long Count() const { return count; }

private:
	std::unordered_map<int, int> lastStep;
	long count = 0;
};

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

	long Frames(int frame) const
	{
		long frames = 0;
		for (const auto& item : active) {
			frames += frame - item.second.since;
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
};

}  // namespace reason8::retreat

#endif  // REASON8_RETREAT_ORDERS_H

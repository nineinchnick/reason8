/* Observations of one assigned group, in world units and replay frames. GPL-2.0-or-later. */
#ifndef REASON8_OFFICER_INPUTS_H
#define REASON8_OFFICER_INPUTS_H

#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <vector>

namespace reason8 {

struct OfficerPoint {
	float x = 0;
	float z = 0;
};

struct OfficerMember {
	OfficerPoint position;
	OfficerPoint displacement;
	float healthPercent = 0;
	float lostPercent = 0;
	float speed = 0;
	float weaponRange = 0;
	std::optional<OfficerPoint> order;
	std::optional<int> queueAgeFrames;
	std::optional<OfficerPoint> alliedFront;
	float friendlyMetal = 0;
	float hostileMetal = 0;
	float hostileRange = 0;
	std::optional<int> sightAgeFrames;
	std::optional<int> radarAgeFrames;
	std::optional<OfficerPoint> repair;
	float repairPower = 0;
	bool connected = false;
	float ground = 0;
	float route = 0;
	std::optional<int> governorDelayFrames;
};

struct OfficerAssignment {
	int cellX = 0;
	int cellZ = 0;
	std::optional<OfficerPoint> point;
	int ageFrames = 0;
	float commanderDamage = 0;
	float factoryDamage = 0;
	float extractorDamage = 0;
};

struct OfficerInputs {
	static constexpr float cellSize = 1024;
	static constexpr int features = 31;

	std::vector<float> units;
	OfficerPoint center;
	OfficerPoint goal;
	bool precise = false;

	static OfficerInputs Pack(const OfficerAssignment& task, std::span<const OfficerMember> members)
	{
		OfficerInputs inputs;
		if (members.empty()) {
			return inputs;
		}
		inputs.precise = task.point.has_value();
		inputs.goal = task.point.value_or(OfficerPoint{(task.cellX + 0.5f) * cellSize, (task.cellZ + 0.5f) * cellSize});
		for (const auto& member : members) {
			inputs.center.x += member.position.x;
			inputs.center.z += member.position.z;
		}
		inputs.center.x /= members.size();
		inputs.center.z /= members.size();
		inputs.units.reserve(features * members.size());
		for (const auto& member : members) {
			inputs.Append(task, member);
		}
		return inputs;
	}

private:
	void Append(const OfficerAssignment& task, const OfficerMember& member)
	{
		const auto position = member.position;
		const auto order = member.order.value_or(position);
		const auto front = member.alliedFront.value_or(position);
		const auto repair = member.repair.value_or(position);
		const std::array row{
			(position.x - center.x) / cellSize, (position.z - center.z) / cellSize,
			member.displacement.x / 100, member.displacement.z / 100,
			member.healthPercent / 100, member.lostPercent / 100, member.speed / 100, member.weaponRange / cellSize,
			(order.x - position.x) / cellSize, (order.z - position.z) / cellSize,
			float(member.order.has_value()), Age(member.queueAgeFrames),
			(front.x - position.x) / cellSize, (front.z - position.z) / cellSize,
			member.friendlyMetal / 1000, member.hostileMetal / 1000, member.hostileRange / cellSize,
			Age(member.sightAgeFrames), Age(member.radarAgeFrames),
			(repair.x - position.x) / cellSize, (repair.z - position.z) / cellSize,
			member.repairPower / 100, float(member.connected), member.ground, member.route,
			task.commanderDamage / 1000, task.factoryDamage / 1000, task.extractorDamage / 1000,
			Age(task.ageFrames), member.governorDelayFrames.value_or(0) / 30.f,
			float(member.governorDelayFrames.has_value()),
		};
		static_assert(row.size() == features);
		units.insert(units.end(), row.begin(), row.end());
	}

	static float Age(std::optional<int> frames)
	{
		return frames ? std::log1p(*frames / 30.f) : -1.f;
	}
};

}  // namespace reason8

#endif  // REASON8_OFFICER_INPUTS_H

/* Local choices for the general's ground units. GPL-2.0-or-later. */
#ifndef REASON8_TACTICAL_OFFICER_H
#define REASON8_TACTICAL_OFFICER_H

#include "ArmyControl.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string_view>

namespace reason8::tactical {

constexpr float MOVE_TOLERANCE = 64.f;
constexpr float CLEARANCE = 80.f;
constexpr float SUPPORT_RADIUS = 600.f;

struct Policy {
	bool enabled = false;
	bool engage = false;
	int pullback = 0;
	int spacing = 0;
	int healthWeight = 0;
	int metalWeight = 0;
	int repairWeight = 0;

	bool Read(std::string_view text)
	{
		*this = {};
		if (text.empty() || text == "off") {
			return true;
		}
		const bool full = text.starts_with("full.");
		if (!full && !text.starts_with("local.")) {
			return false;
		}
		text.remove_prefix(text.find('.') + 1);
		for (int* field : {&pullback, &spacing, &healthWeight, &metalWeight, &repairWeight}) {
			const auto end = text.find('.');
			const auto part = text.substr(0, end);
			const auto [next, error] = std::from_chars(part.data(), part.data() + part.size(), *field);
			if (error != std::errc{} || next != part.data() + part.size()
				|| (end == text.npos) != (field == &repairWeight)) {
				return false;
			}
			if (end != text.npos) {
				text.remove_prefix(end + 1);
			}
		}
		if (pullback < 0 || pullback > 600 || spacing < 50 || spacing > 110
			|| std::min({healthWeight, metalWeight, repairWeight}) < -100
			|| std::max({healthWeight, metalWeight, repairWeight}) > 100) {
			return false;
		}
		enabled = true;
		engage = full;
		return true;
	}
};

struct Neighbour {
	int id;
	float x, z;
	float range, metal;
	bool friendly = false;
	float score = 0.f;
};

inline float TargetScore(const Policy& policy, float health, float metal, float repairSpeed)
{
	return policy.healthWeight * std::log1p(health)
		+ policy.metalWeight * std::log1p(metal)
		+ policy.repairWeight * std::log1p(repairSpeed);
}

struct Contact {
	int target = -1;
	float distance = std::numeric_limits<float>::max();
	float enemyRange = 0.f;
	float x = 0.f, z = 0.f;
	float friendly = 0.f, enemy = 0.f;
	float supportX = 0.f, supportZ = 0.f;
	float clearance = std::numeric_limits<float>::max();

	bool Safe() const { return clearance > CLEARANCE; }

	std::optional<Gesture::Order> PullBack(const Gesture::Order& own, const Gesture::Order& haven,
		float length, std::span<const Neighbour> neighbours) const
	{
		if (Safe() || length <= 0.f) {
			return std::nullopt;
		}
		const float towardX = friendly > 0.f ? supportX / friendly : haven.x - own.x;
		const float towardZ = friendly > 0.f ? supportZ / friendly : haven.z - own.z;
		const float scale = std::max(1.f, std::hypot(towardX, towardZ));
		// Check the midpoint as well: a safe endpoint can be across a second threat.
		constexpr float diagonal = 0.70710678f;
		constexpr std::array<std::array<float, 2>, 8> directions{{
			{1, 0}, {diagonal, diagonal}, {0, 1}, {-diagonal, diagonal},
			{-1, 0}, {-diagonal, -diagonal}, {0, -1}, {diagonal, -diagonal},
		}};
		float best = -std::numeric_limits<float>::infinity();
		std::optional<Gesture::Order> destination;
		for (const auto& [dx, dz] : directions) {
			float margin = std::numeric_limits<float>::max();
			for (const auto& other : neighbours) {
				if (other.friendly || other.range <= 0.f) {
					continue;
				}
				for (const float step : {length / 2.f, length}) {
					const float xGap = own.x + step * dx - other.x;
					const float zGap = own.z + step * dz - other.z;
					margin = std::min(margin, std::sqrt(xGap * xGap + zGap * zGap) - other.range);
				}
			}
			const float score = margin + CLEARANCE * (dx * towardX + dz * towardZ) / scale;
			if (margin > clearance && score > best) {
				best = score;
				destination = Gesture::Order{own.unitId, own.x + length * dx, own.z + length * dz};
			}
		}
		return destination;
	}

	std::optional<Gesture::Order> Spacing(const Gesture::Order& own, const Policy& policy,
		float range, float health, bool ready) const
	{
		const float space = range * policy.spacing / 100.f;
		const bool pressured = health < 0.6f || enemy > friendly || !ready;
		if (distance <= 0.f || distance >= space || (!pressured && range <= enemyRange)) {
			return std::nullopt;
		}
		return Gesture::Order{own.unitId, x + (own.x - x) * space / distance, z + (own.z - z) * space / distance};
	}
};

inline Contact Observe(const Gesture::Order& own, float range, std::span<const Neighbour> neighbours)
{
	Contact contact;
	float best = -std::numeric_limits<float>::infinity();
	for (const auto& other : neighbours) {
		const float dx = other.x - own.x, dz = other.z - own.z;
		const float distance = std::sqrt(dx * dx + dz * dz);
		if (other.friendly) {
			if (other.id != own.unitId && distance <= SUPPORT_RADIUS) {
				contact.friendly += other.metal;
				contact.supportX += dx * other.metal;
				contact.supportZ += dz * other.metal;
			}
			continue;
		}
		if (other.range > 0.f) {
			contact.clearance = std::min(contact.clearance, distance - other.range);
			if (distance <= SUPPORT_RADIUS) {
				contact.enemy += other.metal;
			}
			if (distance < contact.distance) {
				contact.x = other.x;
				contact.z = other.z;
				contact.distance = distance;
				contact.enemyRange = other.range;
			}
		}
		if (distance <= range && (other.score > best || (other.score == best && other.id < contact.target))) {
			best = other.score;
			contact.target = other.id;
		}
	}
	return contact;
}

struct Orders {
	Gesture move;
	std::map<int, Gesture> focus;

	void Space(const Gesture::Order& desired, const std::optional<Gesture::Order>& current)
	{
		if (current && std::hypot(desired.x - current->x, desired.z - current->z) < MOVE_TOLERANCE) {
			return;
		}
		move.orders.push_back(desired);
	}

	void Focus(const Gesture::Order& own, int target, int current)
	{
		if (target < 0 || target == current) {
			return;
		}
		auto& group = focus[target];
		group.command = Gesture::Command::ATTACK;
		group.target = target;
		group.orders.push_back(own);
	}
};

}  // namespace reason8::tactical
#endif

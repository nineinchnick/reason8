/* Local choices for the general's ground units. GPL-2.0-or-later. */
#ifndef REASON8_TACTICAL_OFFICER_H
#define REASON8_TACTICAL_OFFICER_H

#include "ArmyControl.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>

namespace reason8::tactical {

struct Policy {
	bool enabled = false;
	bool engage = false;
	int pullback = 0;
	int recovery = 0;
	int spacing = 0;
	int focus = 0;

	bool Read(const char* option)
	{
		*this = {};
		if (!option || !*option || std::string(option) == "off") {
			return true;
		}
		std::istringstream input(option);
		std::string mode;
		std::getline(input, mode, '.');
		char a, b, c;
		if ((mode != "local" && mode != "full") || !(input >> pullback >> a >> recovery >> b >> spacing >> c >> focus)
			|| !input.eof() || a != '.' || b != '.' || c != '.' || pullback < 100 || pullback > 600
			|| recovery < 30 || recovery > 95 || spacing < 50 || spacing > 110 || focus < 0 || focus > 100) {
			return false;
		}
		enabled = true;
		engage = mode == "full";
		return true;
	}
};

struct Contact {
	int target = -1;
	float distance = std::numeric_limits<float>::max();
	float targetHealth = std::numeric_limits<float>::max();
	float targetFraction = 1.f;
	float enemyRange = 0.f;
	float x = 0.f, z = 0.f;
	float friendly = 0.f, enemy = 0.f;
	float supportX = 0.f, supportZ = 0.f;
	float clearance = std::numeric_limits<float>::max();

	bool Safe() const { return clearance > 80.f; }

	bool PullBack(const Policy& policy, Gesture::Order& order) const
	{
		if (Safe() || distance < 1.f) {
			return false;
		}
		float dx = (order.x - x) / distance, dz = (order.z - z) / distance;
		if (friendly > 0.f) {
			const float sx = supportX / friendly, sz = supportZ / friendly;
			if (sx * dx + sz * dz > 0.f) {
				dx += sx / policy.pullback;
				dz += sz / policy.pullback;
			}
		}
		const float scale = policy.pullback / std::hypot(dx, dz);
		order.x += scale * dx;
		order.z += scale * dz;
		return true;
	}

	Gesture::Command Choose(const Policy& policy, float range, float health, bool ready, Gesture::Order& order) const
	{
		const float space = range * policy.spacing / 100.f;
		const bool pressured = health < 0.6f || enemy > friendly || !ready;
		if (distance < space && (pressured || range > enemyRange) && distance > 0.f) {
			order.x = x + (order.x - x) * space / distance;
			order.z = z + (order.z - z) * space / distance;
			return Gesture::Command::MOVE;
		}
		if (ready && target >= 0 && targetFraction * 100.f <= policy.focus) {
			return Gesture::Command::ATTACK;
		}
		order.x = x;
		order.z = z;
		return Gesture::Command::ATTACK_MOVE;
	}
};

}  // namespace reason8::tactical
#endif

/* Reason8 player's steps with the army orders network (ArmyOrders.h): when the
 * player decides, whether it reorders and which main target it picks.
 * GPL-2.0-or-later. */

#ifndef REASON8_ORDERS_STEPS_H
#define REASON8_ORDERS_STEPS_H

#include "GeneralInputs.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <vector>

namespace reason8::general {

/* The player's step, as the network trained on (reason8.army.general_data.STEP_FRAMES). */
constexpr int STEP_FRAMES = 5 * SECOND;
/* Map units between the centres of two main targets that make a target change, the
 * missions contract's: a main target this near the last one is the same target. */
constexpr float TARGET_CHANGE = 1500.f;
/* The chance of a reorder above which the player reorders: the network's most likely
 * answer, whose rate of reorders matches players' on held-out steps. */
constexpr float REORDER_CHANCE = 0.5f;

/* The step at or after `frame`: an event on a step's frame belongs to that step. */
constexpr int StepAt(int frame)
{
	return (frame + STEP_FRAMES - 1) / STEP_FRAMES * STEP_FRAMES;
}

/* When the player decides with an orders network (05_moments.sql with step_frames):
 * every STEP_FRAMES, each step with the kinds of the events of the step before it. An
 * event becomes known when the AI hears of it, at or after its frame: it counts in the
 * step it is known by, which is later than the training's when it is heard late. */
class StepClock {
public:
	/* An event of the moment kind `kind` known at `known`, which happened at `frame`. */
	void Heard(int kind, int frame, int known)
	{
		// the training's first step holds the events after frame 0, not those on it
		if (kind < 0 || kind >= static_cast<int>(MOMENT_KIND_NAMES.size()) || frame <= 0) {
			return;
		}
		const int at = std::max(frame, known);
		waiting[std::max(StepAt(at), STEP_FRAMES)] |= 1u << kind;
	}

	/* Whether the player decides at `frame`, and the step's kinds. */
	bool Due(int frame, unsigned& kinds)
	{
		kinds = 0;
		if (frame < STEP_FRAMES || frame % STEP_FRAMES != 0) {
			return false;
		}
		for (auto stretch = waiting.begin(); stretch != waiting.end() && stretch->first <= frame;) {
			kinds |= stretch->second;
			stretch = waiting.erase(stretch);
		}
		return true;
	}

private:
	std::map<int, unsigned> waiting;
};

/* The threats the player has yet to size. The training sizes a threat at the first
 * step at or after its first event and dates its big fight there (04_events.sql,
 * `threat_sizes`). The player measures only at a step it has reached: a threat heard
 * of after its step, or whose first event moved before a step already passed, is
 * measured at the next step and still dated by its first event's step. */
class StepSizes {
public:
	struct Due {
		long news = -1;  // the threat news that opened it
		int frame = 0;   // its first event, as known now
		float x = 0.f, z = 0.f;
		bool own = false;
	};

	void Opened(const Due& threat) { waiting.push_back(threat); }

	/* A threat whose first event moved to `frame` in (`x`, `z`): sized from there if it
	 * still waits. Whether it waits. */
	bool Moved(long news, int frame, float x, float z)
	{
		for (Due& threat : waiting) {
			if (threat.news == news) {
				threat.frame = frame;
				threat.x = x;
				threat.z = z;
				return true;
			}
		}
		return false;
	}

	/* The threats the step at `frame` sizes, in the order they opened: none off a step. */
	std::vector<Due> Take(int frame)
	{
		std::vector<Due> due;
		if (frame % STEP_FRAMES != 0) {
			return due;
		}
		std::erase_if(waiting, [&](const Due& threat) {
			if (StepAt(threat.frame) > frame) {
				return false;
			}
			due.push_back(threat);
			return true;
		});
		return due;
	}

private:
	std::vector<Due> waiting;
};

/* What the player does at a step. */
struct OrdersStep {
	float reorderChance = 0.f;
	bool reorder = false;
	int mainTarget = -1;  // the cell, -1 for none yet
	bool targetChange = false;
};

/* Map units between the centres of two cells of the grid. */
inline float CellDistance(int from, int to)
{
	const int columns = from % SIDE - to % SIDE, rows = from / SIDE - to / SIDE;
	return static_cast<float>(CELL * std::hypot(columns, rows));
}

/* The cell `plan`'s probabilities give to `draw`, a number in [0, 1): the first whose
 * running sum of probabilities passes it. -1 when the plan has no cell. */
inline int DrawnCell(std::span<const float> plan, double draw)
{
	double highest = -std::numeric_limits<double>::infinity();
	for (const float value : plan) {
		highest = std::isfinite(value) ? std::max(highest, static_cast<double>(value)) : highest;
	}
	if (!std::isfinite(highest)) {
		return -1;
	}
	double sum = 0.;
	for (const float value : plan) {
		sum += std::isfinite(value) ? std::exp(value - highest) : 0.;
	}
	double running = 0.;
	int last = -1;
	for (int cell = 0; cell < static_cast<int>(plan.size()); ++cell) {
		if (!std::isfinite(plan[static_cast<std::size_t>(cell)])) {
			continue;
		}
		last = cell;
		running += std::exp(plan[static_cast<std::size_t>(cell)] - highest) / sum;
		if (draw < running) {
			return cell;
		}
	}
	return last;  // a draw the rounding of the sum left past the last cell
}

/* The player's step from the network's answers: it reorders when the chance passes
 * REORDER_CHANCE, and then draws its main target from the plan's probabilities
 * (`draw` in [0, 1)). The main target changes when the drawn cell lies over
 * TARGET_CHANGE from the current one, `current` (-1 for none). Without a reorder the
 * current main target stays. */
inline OrdersStep ChooseStep(float whenLogit, std::span<const float> plan, int current, double draw)
{
	OrdersStep step;
	// compared before the log's rounding to float, which takes a chance just over one
	// half to one half
	const double chance = 1. / (1. + std::exp(-static_cast<double>(whenLogit)));
	step.reorderChance = static_cast<float>(chance);
	step.reorder = chance > REORDER_CHANCE;
	step.mainTarget = current;
	if (!step.reorder) {
		return step;
	}
	const int cell = DrawnCell(plan, draw);
	if (cell < 0) {
		step.reorder = false;
		return step;
	}
	step.targetChange = current < 0 || CellDistance(cell, current) > TARGET_CHANGE;
	step.mainTarget = cell;
	return step;
}

/* A number in [0, 1) from 53 bits of a 64-bit generator's output, the same on every
 * compiler, unlike the standard library's distributions. */
inline double UnitInterval(std::uint64_t bits)
{
	return static_cast<double>(bits >> 11) * 0x1.0p-53;
}

}  // namespace reason8::general

#endif  // REASON8_ORDERS_STEPS_H

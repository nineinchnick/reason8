/* Reason8 factory counts: how many units the bot's factory order makes, as
 * many as a player's order of that unit type makes, and the commands that
 * queue them, without the engine. GPL-2.0-or-later.
 *
 * A player's order in a factory queues one unit, 5 with shift, 20 with ctrl;
 * players order construction units one at a time and fighters by the five.
 * The models learned which orders players give, not how many units each
 * makes, so one unit per order would make the players' share of orders
 * instead of their share of units. The table (reason8/factory_counts.txt in
 * the AI's folder, from ai/Reason8/factory_counts.json) gives, per unit type
 * and phase of the game, the mean units a player's order made; the bot draws
 * a whole number with that mean and queues it as a player clicks it: one
 * ctrl-click for each 20, one shift-click for each 5, a click for each unit
 * left. */

#ifndef REASON8_FACTORY_COUNTS_H
#define REASON8_FACTORY_COUNTS_H

#include <algorithm>
#include <cmath>
#include <istream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace reason8 {

/* The engine's options of a factory's build command: shift queues 5 units,
 * ctrl 20 (CFactoryCAI). */
constexpr short FACTORY_BY_FIVE = 32;
constexpr short FACTORY_BY_TWENTY = 64;
/* A right click takes units out of the queue instead: with ctrl and shift as
 * many as 100, and never more than it has. */
constexpr short FACTORY_TAKE_HUNDRED = 16 | FACTORY_BY_FIVE | FACTORY_BY_TWENTY;
/* The most units one factory order makes: a mean above it, or one that is not
 * a number, in a damaged table is taken as this (the export keeps them below
 * it), so that the draw and the clicks stay small. */
constexpr double MAX_FACTORY_UNITS = 100.0;

/* `value` as a mean of units: at least 1, at most MAX_FACTORY_UNITS, 1 when it
 * is not a number. */
inline double BoundedUnits(double value)
{
	return std::isfinite(value) ? std::clamp<double>(value, 1, MAX_FACTORY_UNITS) : 1.0;
}

class FactoryCounts {
public:
	/* Reads the table: a line "phases <end of each phase in seconds>", then
	 * "<unit> <mean per phase>" lines; '#' starts a comment. Returns the unit
	 * types read. */
	int Load(std::istream& in)
	{
		phases.clear();
		means.clear();
		std::string line;
		while (std::getline(in, line)) {
			if (line.empty() || line[0] == '#') {
				continue;
			}
			std::istringstream fields(line);
			std::string name;
			fields >> name;
			std::vector<double> values;
			double value = 0.0;
			while (fields >> value) {
				values.push_back(name == "phases" ? value : BoundedUnits(value));
			}
			if (name == "phases") {
				phases = values;
			} else if (!name.empty() && !values.empty()) {
				means[name] = values;
			}
		}
		return static_cast<int>(means.size());
	}

	/* The mean units a player's order for `unit` made at `seconds` into the
	 * game: the phase it falls in, the last one after it; 1 for a unit type the
	 * table does not have. */
	double Mean(const std::string& unit, double seconds) const
	{
		const auto found = means.find(unit);
		if (found == means.end()) {
			return 1.0;
		}
		std::size_t phase = 0;
		while (phase + 1 < phases.size() && seconds >= phases[phase]) {
			++phase;
		}
		const std::vector<double>& values = found->second;
		return BoundedUnits(values[std::min(phase, values.size() - 1)]);
	}

	int Units() const { return static_cast<int>(means.size()); }

private:
	std::vector<double> phases;
	std::unordered_map<std::string, std::vector<double>> means;
};

/* A whole number of units with mean `mean`: the whole part, and one more with
 * the probability of the fraction. `uniform` is a random number in [0, 1). */
inline int DrawUnits(double mean, double uniform)
{
	const double bounded = BoundedUnits(mean);
	const double whole = std::floor(bounded);
	return static_cast<int>(whole) + (uniform < bounded - whole ? 1 : 0);
}

/* The build commands that queue `units` in a factory as a player clicks
 * them, by their options: one ctrl-click (20 units) for each 20, one
 * shift-click (5) for each 5 left, a plain click for each unit left. */
inline std::vector<short> FactoryClicks(int units)
{
	std::vector<short> clicks;
	for (; units >= 20; units -= 20) {
		clicks.push_back(FACTORY_BY_TWENTY);
	}
	for (; units >= 5; units -= 5) {
		clicks.push_back(FACTORY_BY_FIVE);
	}
	for (; units > 0; --units) {
		clicks.push_back(0);
	}
	return clicks;
}

/* How many FACTORY_TAKE_HUNDRED clicks on a unit type take all its `units` out
 * of a factory's queue. */
inline int ClicksToTakeOut(int units) { return (std::max(units, 0) + 99) / 100; }

}  // namespace reason8

#endif  // REASON8_FACTORY_COUNTS_H

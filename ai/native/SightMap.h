/* Reason8: the team's sight map as the engine keeps it, read at one moment,
 * and the squares of the state export's coverage grid it shows, for the
 * general's inputs and the army's memory alike. Apart from the engine, so the
 * native tests drive it; TeamSight.h reads it from the engine.
 *
 * GPL-2.0-or-later. */

#pragma once

#include "GeneralInputs.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace reason8 {

/* What the export's Spring.GetPositionLosState reads. BARb's copy is refreshed
 * only with its threat map and asks for sonar under water, which the export's
 * sight does not. Under the game's global sight the export sees every square
 * and this map only what the team's units see; games are played without it. */
class SightMap {
public:
	/* Makes room for a map of `width` by `depth` cells of `square` map units and
	 * returns it, to be filled row by row with the engine's counts. */
	std::span<int> Reset(int width, int depth, float square)
	{
		columns = width;
		rows = depth;
		cell = square;
		cells.resize(static_cast<std::size_t>(width) * depth);
		return cells;
	}

	/* Whether (x, z) is in sight; a place past the map's edge reads the edge, as
	 * the engine's does. */
	bool InSight(float x, float z) const
	{
		if (cells.empty()) {
			return false;
		}
		return cells[Index(Column(x), Row(z))] > 0;
	}

private:
	int Column(float x) const { return std::clamp(static_cast<int>(x / cell), 0, columns - 1); }

	int Row(float z) const { return std::clamp(static_cast<int>(z / cell), 0, rows - 1); }

	std::size_t Index(int column, int row) const { return static_cast<std::size_t>(row) * columns + column; }

	std::vector<int> cells;
	int columns = 0;
	int rows = 0;
	float cell = 8.f;
};

/* Which squares of `coverage` the team has in sight, row by row: `sight` at each
 * square's middle, as the export samples them. */
inline std::vector<bool> SquaresInSight(const SightMap& sight, const general::Coverage& coverage)
{
	std::vector<bool> seen(static_cast<std::size_t>(coverage.Squares()));
	for (int index = 0; index < coverage.Squares(); ++index) {
		float x = 0.f, z = 0.f;
		coverage.Centre(index, x, z);
		seen[static_cast<std::size_t>(index)] = sight.InSight(x, z);
	}
	return seen;
}

}  // namespace reason8

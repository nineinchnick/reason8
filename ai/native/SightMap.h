/* Reason8: the team's sight map as the engine keeps it, read at one moment,
 * and the squares of the state export's coverage grid it shows, for the
 * general's inputs and the army's memory alike. Apart from the engine, so the
 * native tests drive it; TeamSight.h reads it from the engine.
 *
 * GPL-2.0-or-later. */

#pragma once

#include "GeneralInputs.h"

#include <algorithm>
#include <array>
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

	/* Whether every cell under the ground from (x - half, z - half) to (x + half,
	 * z + half) is in sight. */
	bool AllInSight(float x, float z, float half) const
	{
		if (cells.empty()) {
			return false;
		}
		for (int row = Row(z - half); row <= Row(z + half); ++row) {
			for (int column = Column(x - half); column <= Column(x + half); ++column) {
				if (cells[Index(column, row)] <= 0) {
					return false;
				}
			}
		}
		return true;
	}

	/* Whether no cell under that ground is in sight. */
	bool NoneInSight(float x, float z, float half) const
	{
		if (cells.empty()) {
			return true;
		}
		for (int row = Row(z - half); row <= Row(z + half); ++row) {
			for (int column = Column(x - half); column <= Column(x + half); ++column) {
				if (cells[Index(column, row)] > 0) {
					return false;
				}
			}
		}
		return true;
	}

	/* The cells AllInSight reads for (x, z) and `half`: first column, first row,
	 * last column, last row. */
	std::array<int, 4> CellsUnder(float x, float z, float half) const
	{
		return {Column(x - half), Row(z - half), Column(x + half), Row(z + half)};
	}

	float Cell() const { return cell; }

private:
	int Column(float x) const { return std::clamp(static_cast<int>(x / cell), 0, columns - 1); }

	int Row(float z) const { return std::clamp(static_cast<int>(z / cell), 0, rows - 1); }

	std::size_t Index(int column, int row) const { return static_cast<std::size_t>(row) * columns + column; }

	std::vector<int> cells;
	int columns = 0;
	int rows = 0;
	float cell = 8.f;
};

/* Half the side of the ground a structure of `xSquares` by `zSquares` engine squares
 * (8 map units each) could stand on, turned either way: half its longer side, in map
 * units. */
inline float FootprintHalf(int xSquares, int zSquares)
{
	return static_cast<float>(std::max(xSquares, zSquares) * 4);
}

/* Whether a unit with its middle at `middleHeight` and of `radius` is under water
 * as the engine decides it (CSolidObject::UpdatePhysicalState): its top below the
 * water, whose level the engine keeps at 0 on every map. */
inline bool UnderWater(float middleHeight, float radius)
{
	return middleHeight + radius < 0.f;
}

/* Whether the team sees the whole ground a structure stood on, `half` around
 * (x, z): in `sight`, and for one under water in `sonar` too, where the engine
 * shows a unit under water only (CLosHandler::InLos); `sonar` null when the game
 * shows units under water by sight alone (requireSonarUnderWater off). BARb's
 * old test asked for sonar from 40 map units under water at one point. */
inline bool GroundSeen(const SightMap& sight, const SightMap* sonar, float x, float z, float half, bool underWater)
{
	if (!sight.AllInSight(x, z, half)) {
		return false;
	}
	return !underWater || sonar == nullptr || sonar->AllInSight(x, z, half);
}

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

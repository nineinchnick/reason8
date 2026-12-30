/* Reason8 way out order: which of a stuck builder's ways out to ask the
 * engine's path finder for first, without the engine. GPL-2.0-or-later.
 *
 * What a path costs the engine depends on how far around the search has to go.
 * A goal just behind a wall or a cliff makes it go through most of the ground
 * the builder can get to, 50 to 90 ms late in a long game, while a goal in the
 * open next to it takes a fraction of a millisecond. Any of the ways shows
 * that the builder gets out, so the order they are asked for in changes what
 * the answer costs and not the answer.
 *
 * This only guesses: it knows neither wrecks, nor the enemy's structures, nor
 * what became of the ground out of the team's sight. The engine's paths still
 * decide. */

#ifndef REASON8_WAY_OUT_ORDER_H
#define REASON8_WAY_OUT_ORDER_H

#include "FactoryExit.h"
#include "NextOrder.h"
#include "PlacesAndTargets.h"
#include "SightMap.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <optional>
#include <span>
#include <vector>

namespace reason8 {

/* How far from the builder the walk goes along x and z: to the goals. */
constexpr int WALK_SQUARES = static_cast<int>(WAY_OUT_GOAL_DISTANCE / EXIT_SQUARE_SIZE);

/* The squares of 8 map units around a builder that structures keep its middle
 * off. */
class SquaresAround {
public:
	explicit SquaresAround(const MapPoint& middle)
		: middle{.x = SquareOf(middle.x), .z = SquareOf(middle.z)} {}

	Square Middle() const { return middle; }

	bool Holds(const Square& square) const
	{
		return std::abs(square.x - middle.x) <= WALK_SQUARES && std::abs(square.z - middle.z) <= WALK_SQUARES;
	}

	std::size_t Index(const Square& square) const
	{
		return static_cast<std::size_t>(square.z - middle.z + WALK_SQUARES) * SIDE
			+ (square.x - middle.x + WALK_SQUARES);
	}

	/* A structure stands there, in the way of units `unitWidth` squares wide.
	 * (x, z) is the middle of its model, as the engine tells it: OnBuildGrid finds
	 * the place it was built on, unless the model lies 4 map units or more off it.
	 * An open yard counts as closed. Both can only make for a worse guess. */
	void Block(float x, float z, int xSquares, int zSquares, int facing, int unitWidth)
	{
		if (!std::isfinite(x) || !std::isfinite(z)) {
			return;
		}
		const Footprint structure = FootprintAt(OnBuildGrid(x), OnBuildGrid(z), xSquares, zSquares, facing);
		const int half = unitWidth / 2;
		const int left = std::max(SquareOf(structure.x - structure.halfX) - half, middle.x - WALK_SQUARES);
		const int right = std::min(SquareOf(structure.x + structure.halfX - 1.f) + half, middle.x + WALK_SQUARES);
		const int top = std::max(SquareOf(structure.z - structure.halfZ) - half, middle.z - WALK_SQUARES);
		const int bottom = std::min(SquareOf(structure.z + structure.halfZ - 1.f) + half, middle.z + WALK_SQUARES);
		for (int z = top; z <= bottom; ++z) {
			for (int x = left; x <= right; ++x) {
				blocked.set(Index({x, z}));
			}
		}
	}

	bool IsBlocked(const Square& square) const { return blocked[Index(square)]; }

	static constexpr int SIDE = 2 * WALK_SQUARES + 1;
	using Squares = std::bitset<SIDE * SIDE>;

private:
	static int SquareOf(float place)
	{
		return std::isfinite(place) ? static_cast<int>(std::floor(place / EXIT_SQUARE_SIZE)) : 0;
	}

	Square middle;
	Squares blocked;
};

/* The map's ground when the game began, which every player knows. */
struct StartGround {
	std::vector<float> cornerHeights;  // row by row, one more each way than there are squares
	std::vector<float> slopes;         // by block

	/* It in place of `now`'s heights and slopes. Not complete when it was never
	 * read. */
	Ground In(const Ground& now) const
	{
		Ground ground = now;
		ground.slopes = slopes;
		if (cornerHeights.size() != static_cast<std::size_t>(now.width + 1) * (now.height + 1)) {
			ground.cornerHeight = nullptr;
			return ground;
		}
		ground.cornerHeight = [this, columns = now.width + 1](int x, int z) {
			return cornerHeights[static_cast<std::size_t>(z) * columns + x];
		};
		return ground;
	}
};

/* Whether the ground carries a unit of `move` as far as its player can know: as
 * it is `now` where the team sees the whole block of the square, which is what
 * the engine judges a slope by, and as it was at the start elsewhere. The engine
 * tells an AI of craters and levelled sites out of sight too, and shows a person
 * none of them. */
inline bool CarriesAsKnown(const Ground& now, const Ground& atStart, const SightMap& sight, const MoveClass& move,
	const Square& square)
{
	constexpr float INSIDE_BLOCK = EXIT_SQUARE_SIZE - 1.f;
	const float middleX = static_cast<float>(square.x / 2 * 2 + 1) * EXIT_SQUARE_SIZE;
	const float middleZ = static_cast<float>(square.z / 2 * 2 + 1) * EXIT_SQUARE_SIZE;
	const Ground& known = sight.AllInSight(middleX, middleZ, INSIDE_BLOCK) ? now : atStart;
	return known.Complete() && known.Carries(move, square.x, square.z);
}

inline std::optional<float> RetreatHeight(const Ground& now, const Ground& atStart, const SightMap& sight,
	const MoveClass* move, const MapPoint& place)
{
	if (!(place.x >= 0.f && place.x <= now.width * EXIT_SQUARE_SIZE
		&& place.z >= 0.f && place.z <= now.height * EXIT_SQUARE_SIZE)) {
		return std::nullopt;
	}
	const Square square{static_cast<int>(place.x / EXIT_SQUARE_SIZE), static_cast<int>(place.z / EXIT_SQUARE_SIZE)};
	const Ground& known = sight.AllInSight(place.x, place.z, EXIT_SQUARE_SIZE) ? now : atStart;
	if (!known.Complete() || (move && !CarriesAsKnown(now, atStart, sight, *move, square))) {
		return std::nullopt;
	}
	return known.cornerHeight(square.x, square.z);
}

/* `ways` with the one at `index` moved to the front, the others in the order
 * they were in. */
inline void PutFirst(WaysOut& ways, std::size_t index)
{
	std::rotate(ways.begin(), ways.begin() + index, ways.begin() + index + 1);
}

/* The way whose end the builder walks to in the fewest steps from the middle of
 * `around`, over squares that `carries(square)` it and no structure is on. None
 * when the walk gets to none of them. */
template <typename Carries>
std::optional<std::size_t> NearestWayOut(const SquaresAround& around, const WaysOut& ways, Carries&& carries)
{
	const auto endsAt = [&](const Square& square) -> std::optional<std::size_t> {
		const MapPoint place{(static_cast<float>(square.x) + 0.5f) * EXIT_SQUARE_SIZE,
			(static_cast<float>(square.z) + 0.5f) * EXIT_SQUARE_SIZE};
		const auto way = std::ranges::find_if(ways, [&](const WayOut& out) { return place.IsWithin(out.radius, out.goal); });
		return way == ways.end() ? std::nullopt : std::optional<std::size_t>(way - ways.begin());
	};
	constexpr std::array<Square, 4> STEPS{{{0, 1}, {1, 0}, {0, -1}, {-1, 0}}};
	SquaresAround::Squares seen;
	std::vector<Square> reached{around.Middle()};
	seen.set(around.Index(around.Middle()));
	for (std::size_t next = 0; next < reached.size(); ++next) {
		const Square square = reached[next];
		if (const std::optional<std::size_t> way = endsAt(square)) {
			return way;
		}
		for (const Square& step : STEPS) {
			const Square ahead{square.x + step.x, square.z + step.z};
			if (!around.Holds(ahead) || seen[around.Index(ahead)]) {
				continue;
			}
			seen.set(around.Index(ahead));
			if (!around.IsBlocked(ahead) && carries(ahead)) {
				reached.push_back(ahead);
			}
		}
	}
	return std::nullopt;
}

}  // namespace reason8

#endif  // REASON8_WAY_OUT_ORDER_H

/* Reason8 unified player: the ground as the team knows it, and whether a building can
 * stand on it: as it is where the team sees it, and as it was when the game began
 * elsewhere. The engine tells an AI of craters and levelled sites out of sight, and
 * shows a person none of them (docs/reference/recoil-traps.md).
 * GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_GROUND_H
#define REASON8_UNIFIED_GROUND_H

#include "SightMap.h"
#include "TeamSight.h"
#include "UnifiedView.h"

#include "ExternalAI/Interface/SSkirmishAICallback.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace reason8::unified {

/* A side of the engine's ground squares, in map units. */
constexpr float GROUND_SQUARE = 8.f;

/* What a building asks of the ground, turned the way it will face. */
struct BuildingShape {
	int columns = 1;  // of ground squares
	int rows = 1;
	float mostSlant = 0.f;  // between a square of its site and the height it is built at
	float leastDepth = 0.f;
	float mostDepth = 0.f;
	float waterline = 0.f;
	bool floats = false;
	bool levelsGround = true;
	bool needsVent = false;

	Point HalfSides() const { return {columns * GROUND_SQUARE / 2.f, rows * GROUND_SQUARE / 2.f}; }
};

/* The place on the build grid that the engine moves a building ordered at `place` to
 * (CGameHelper::Pos2BuildPos). */
inline Point SiteFor(const BuildingShape& shape, Point place)
{
	constexpr float grid = 2.f * GROUND_SQUARE;
	const auto snap = [](float coordinate, int squares) {
		const bool isOdd = (squares & 2) != 0;  // its middle is the middle of a grid square
		return isOdd ? std::floor(coordinate / grid) * grid + GROUND_SQUARE
					 : std::floor((coordinate + GROUND_SQUARE) / grid) * grid;
	};
	return {snap(place.x, shape.columns), snap(place.z, shape.rows)};
}

class KnownGround {
public:
	/* Reads the ground of the game's start, so make it before the first frame: an AI
	 * that takes over later never saw it, and does not know the ground out of sight. */
	KnownGround(const SSkirmishAICallback* engine, int ai)
		: engine(engine), ai(ai), columns(engine->Map_getWidth(ai)), rows(engine->Map_getHeight(ai))
	{
		if (engine->Game_getCurrentFrame(ai) > 0) {
			return;
		}
		std::vector<float> corners(std::max(0, engine->Map_getCornersHeightMap(ai, nullptr, 0)));
		engine->Map_getCornersHeightMap(ai, corners.data(), static_cast<int>(corners.size()));
		if (corners.size() == static_cast<std::size_t>(columns + 1) * (rows + 1)) {
			startCorners = std::move(corners);
		}
	}

	/* The height at a place; 0, the water's level, for one the team does not know. */
	float HeightAt(Point place) const
	{
		return Sight().InSight(place.x, place.z) ? engine->Map_getElevationAt(ai, place.x, place.z)
												 : StartHeightAt(place).value_or(0.f);
	}

	/* Whether the team sees the whole site of a building. */
	bool SeesSite(const BuildingShape& shape, Point site) const
	{
		return Sight().AllInSight(site.x, site.z, FootprintHalf(shape.columns, shape.rows));
	}

	/* Whether the ground carries a building as far as the team knows, by the engine's
	 * own test of a site (CGameHelper::TestUnitBuildSquare). */
	bool Carries(const BuildingShape& shape, Point site, std::span<const Point> vents) const
	{
		const int left = static_cast<int>(site.x / GROUND_SQUARE) - shape.columns / 2;
		const int top = static_cast<int>(site.z / GROUND_SQUARE) - shape.rows / 2;
		if (left < 0 || top < 0 || left + shape.columns > columns || top + shape.rows > rows) {
			return false;
		}
		if (shape.needsVent && !HasVent(shape, site, vents)) {
			return false;
		}
		const std::optional<float> level = BuildHeight(shape, site);
		if (!level) {
			return true;
		}
		// Most sites out of sight are so as a whole, and need no look at the sight of each corner.
		const SightMap* seen = &Sight();
		if (seen->NoneInSight(site.x, site.z, FootprintHalf(shape.columns, shape.rows))) {
			seen = nullptr;
		}
		for (int row = top; row < top + shape.rows; ++row) {
			// neighbouring squares share two corners: each is read once a row
			CornerPair west = CornersAt(seen, left, row);
			for (int column = left; column < left + shape.columns; ++column) {
				const CornerPair east = CornersAt(seen, column + 1, row);
				const std::optional<float> ground = MeanOf(west, east);
				if (ground && !SquareCarries(shape, *level, *ground)) {
					return false;
				}
				west = east;
			}
		}
		return true;
	}

private:
	static bool HasVent(const BuildingShape& shape, Point site, std::span<const Point> vents)
	{
		const Point half = shape.HalfSides();
		return std::ranges::any_of(vents, [&](Point vent) {
			return std::abs(vent.x - site.x) < half.x - GROUND_SQUARE / 2.f
				&& std::abs(vent.z - site.z) < half.z - GROUND_SQUARE / 2.f;
		});
	}

	static bool SquareCarries(const BuildingShape& shape, float level, float ground)
	{
		const bool isFlat = std::abs(level - ground) <= shape.mostSlant || (shape.floats && ground <= 0.f);
		return isFlat && ground >= -shape.mostDepth && ground <= -shape.leastDepth;
	}

	/* The height a building is set at, which every square of its site is compared with. */
	std::optional<float> BuildHeight(const BuildingShape& shape, Point site) const
	{
		if (!shape.levelsGround) {
			const std::optional<float> height = Sight().InSight(site.x, site.z)
				? std::optional(engine->Map_getElevationAt(ai, site.x, site.z))
				: StartHeightAt(site);
			return height && shape.floats ? std::max(0.f, *height) : height;
		}
		const std::optional<float> height
			= SquareHeight(static_cast<int>((site.x - GROUND_SQUARE / 2.f) / GROUND_SQUARE),
				static_cast<int>((site.z - GROUND_SQUARE / 2.f) / GROUND_SQUARE));
		return height && *height < 0.f && shape.floats ? -shape.waterline : height;
	}

	/* The heights of the upper and the lower corner on one side of a ground square. */
	struct CornerPair {
		std::optional<float> upper;
		std::optional<float> lower;
	};

	/* The middle of a ground square: the mean of its four corners, each gated by sight. */
	std::optional<float> SquareHeight(int column, int row) const
	{
		const SightMap& seen = Sight();
		return MeanOf(CornersAt(&seen, column, row), CornersAt(&seen, column + 1, row));
	}

	static std::optional<float> MeanOf(const CornerPair& west, const CornerPair& east)
	{
		if (!west.upper || !east.upper || !west.lower || !east.lower) {
			return std::nullopt;
		}
		return (*west.upper + *east.upper + *west.lower + *east.lower) / 4.f;
	}

	/* `seen` is null where nothing is in sight. */
	CornerPair CornersAt(const SightMap* seen, int column, int row) const
	{
		return {.upper = CornerHeight(seen, column, row), .lower = CornerHeight(seen, column, row + 1)};
	}

	std::optional<float> CornerHeight(const SightMap* seen, int column, int row) const
	{
		const float x = column * GROUND_SQUARE;
		const float z = row * GROUND_SQUARE;
		if (seen != nullptr && seen->InSight(x, z)) {
			return engine->Map_getElevationAt(ai, x, z);
		}
		return startCorners.empty() ? std::nullopt : std::optional(StartCorner(column, row));
	}

	/* Within a square the engine's ground is two triangles, not a smooth surface. */
	std::optional<float> StartHeightAt(Point place) const
	{
		if (startCorners.empty()) {
			return std::nullopt;
		}
		const float x = std::clamp(place.x / GROUND_SQUARE, 0.f, static_cast<float>(columns));
		const float z = std::clamp(place.z / GROUND_SQUARE, 0.f, static_cast<float>(rows));
		const int column = std::min(static_cast<int>(x), columns - 1);
		const int row = std::min(static_cast<int>(z), rows - 1);
		const float across = x - column;
		const float down = z - row;
		const float right = StartCorner(column + 1, row);
		const float below = StartCorner(column, row + 1);
		if (across + down < 1.f) {
			const float corner = StartCorner(column, row);
			return corner + across * (right - corner) + down * (below - corner);
		}
		const float corner = StartCorner(column + 1, row + 1);
		return corner + (1.f - across) * (below - corner) + (1.f - down) * (right - corner);
	}

	float StartCorner(int column, int row) const
	{
		return startCorners[static_cast<std::size_t>(row) * (columns + 1) + column];
	}

	/* What the team sees this frame. */
	const SightMap& Sight() const
	{
		if (const int frame = engine->Game_getCurrentFrame(ai); frame != sightFrame) {
			ReadSightMap(engine, ai, sight);
			sightFrame = frame;
		}
		return sight;
	}

	const SSkirmishAICallback* engine;
	int ai;
	int columns;  // of ground squares
	int rows;
	std::vector<float> startCorners;  // row by row, one more each way than there are squares
	mutable SightMap sight;
	mutable std::optional<int> sightFrame;
};

}  // namespace reason8::unified

#endif  // REASON8_UNIFIED_GROUND_H

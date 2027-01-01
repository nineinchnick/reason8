/* Reason8 unified player: the map's metal spots and whether the game takes an extractor
 * ordered at a place, by the rules of the game's own gadgets
 * (luarules/gadgets/cmd_mex_denier.lua and common/upgets/api_resource_spot_finder.lua).
 * It says yes or no to the player's place and never moves it. Knows nothing of the
 * engine. GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_METAL_H
#define REASON8_UNIFIED_METAL_H

#include "UnifiedView.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace reason8::unified {

/* A side of the metal map's squares, in map units. */
constexpr float METAL_SQUARE = 16.f;

/* Squares with metal that touch, corners included. */
struct MetalSpot {
	/* The middles of the first and the last square with metal of one row. */
	struct Row {
		float z = 0.f;
		float left = 0.f;
		float right = 0.f;
	};
	std::vector<Row> rows;  // from the top down
	Point place;            // the middle of the rectangle around it
};

class MetalSpots {
public:
	/* `metal` is the engine's metal map, `columns` squares to a row. */
	MetalSpots(std::span<const short> metal, int columns, float extractorRadius)
		: metal(metal), columns(columns), rowCount(columns > 0 ? static_cast<int>(metal.size()) / columns : 0),
		  extractorRadius(extractorRadius), visited(metal.size())
	{
		for (int row = 1; row < rowCount - 1; ++row) {
			for (int column = 1; column < columns - 1; ++column) {
				if (IsNew(column, row)) {
					spots.push_back(SpotFrom(column, row));
				}
			}
		}
		// On a map with one that large, metal is everywhere and the game drops the rule.
		const float widest = extractorRadius * 6.f;
		isEverywhere = std::ranges::any_of(spots, [widest](const MetalSpot& spot) {
			const auto [left, right] = SidesOf(spot);
			return right - left > widest || spot.rows.back().z - spot.rows.front().z > widest;
		});
		this->metal = {};
		visited = {};
	}

	/* Whether an extractor at `site` gets all the metal of the spot nearest to it, and
	 * none of the side's extractors, whose places are `standing`, is on that spot. One
	 * exactly at `site` is what the order upgrades. */
	bool Takes(Point site, std::span<const Point> standing) const
	{
		if (isEverywhere) {
			return true;
		}
		const auto spot = std::ranges::min_element(
			spots, {}, [site](const MetalSpot& candidate) { return Distance(candidate.place, site); });
		return spot != spots.end() && Reaches(site, *spot) && std::ranges::none_of(standing, [&](Point extractor) {
			return extractor != site && Distance(extractor, spot->place) <= extractorRadius;
		});
	}

	const std::vector<MetalSpot>& All() const { return spots; }
	float ExtractorRadius() const { return extractorRadius; }

private:
	bool Reaches(Point site, const MetalSpot& spot) const
	{
		const float reach = extractorRadius + METAL_SQUARE;
		return std::ranges::all_of(spot.rows, [&](const MetalSpot::Row& row) {
			return Distance(site, {row.left, row.z}) < reach && Distance(site, {row.right, row.z}) < reach;
		});
	}

	/* The game leaves the squares along the map's edge out. */
	bool IsNew(int column, int row) const
	{
		return column > 0 && row > 0 && column < columns - 1 && row < rowCount - 1 && metal[IndexOf(column, row)] > 0
			&& !visited[IndexOf(column, row)];
	}

	MetalSpot SpotFrom(int column, int row)
	{
		std::vector<std::pair<int, int>> squares{{column, row}};
		visited[IndexOf(column, row)] = true;
		for (std::size_t next = 0; next < squares.size(); ++next) {
			const auto [x, z] = squares[next];
			for (int below = z - 1; below <= z + 1; ++below) {
				for (int beside = x - 1; beside <= x + 1; ++beside) {
					if (IsNew(beside, below)) {
						visited[IndexOf(beside, below)] = true;
						squares.emplace_back(beside, below);
					}
				}
			}
		}
		std::ranges::sort(squares, {}, [](const auto& square) { return std::pair(square.second, square.first); });
		MetalSpot spot;
		for (const auto& [x, z] : squares) {
			const Point middle = {(x + 0.5f) * METAL_SQUARE, (z + 0.5f) * METAL_SQUARE};
			if (spot.rows.empty() || spot.rows.back().z != middle.z) {
				spot.rows.push_back({middle.z, middle.x, middle.x});
			}
			spot.rows.back().right = middle.x;
		}
		const auto [left, right] = SidesOf(spot);
		spot.place = {(left + right) / 2.f, (spot.rows.front().z + spot.rows.back().z) / 2.f};
		return spot;
	}

	static std::pair<float, float> SidesOf(const MetalSpot& spot)
	{
		return {std::ranges::min(spot.rows, {}, &MetalSpot::Row::left).left,
			std::ranges::max(spot.rows, {}, &MetalSpot::Row::right).right};
	}

	std::size_t IndexOf(int column, int row) const { return static_cast<std::size_t>(row) * columns + column; }

	std::span<const short> metal;  // while the spots are found
	int columns;
	int rowCount;
	float extractorRadius;
	std::vector<bool> visited;
	std::vector<MetalSpot> spots;
	bool isEverywhere = false;
};

}  // namespace reason8::unified

#endif  // REASON8_UNIFIED_METAL_H

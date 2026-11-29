/* Reason8 site search: what the library needs to find a structure a site
 * when none is near the model's place, without the engine. GPL-2.0-or-later. */

#ifndef REASON8_SITE_SEARCH_H
#define REASON8_SITE_SEARCH_H

#include <cmath>
#include <limits>

namespace reason8 {

/* The sector of `sectors` (a map from a sector's index to a pointer to it, the
 * sectors where a structure can stand, as BARb's terrain keeps them for each
 * kind of structure; each has a `position` with SqDistance2D) nearest
 * `near`, with its distance; null when there is none, or when `ownIndex`, the
 * index of the sector `near` is in, is one of them. */
template <typename Sectors, typename Position>
auto NearestSector(const Sectors& sectors, int ownIndex, const Position& near, float& distance)
	-> decltype(sectors.begin()->second)
{
	if (sectors.empty() || sectors.count(ownIndex) > 0) {
		return nullptr;
	}
	decltype(sectors.begin()->second) nearest = nullptr;
	float best = std::numeric_limits<float>::max();
	for (const auto& [index, sector] : sectors) {
		const float squared = sector->position.SqDistance2D(near);
		if (squared < best) {
			best = squared;
			nearest = sector;
		}
	}
	distance = std::sqrt(best);
	return nearest;
}

}  // namespace reason8

#endif  // REASON8_SITE_SEARCH_H

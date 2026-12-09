/* Reason8 site search: what the library needs to find a structure a site
 * when none is near the model's place, without the engine. GPL-2.0-or-later. */

#ifndef REASON8_SITE_SEARCH_H
#define REASON8_SITE_SEARCH_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <iterator>
#include <tuple>
#include <vector>

namespace reason8 {

/* The sector of `sectors` (a map from a sector's index to a pointer to it, the
 * sectors where a structure can stand, as BARb's terrain keeps them for each
 * kind of structure; each has a `position` with SqDistance2D) nearest
 * `place`, with its distance; null when there is none, or when `ownIndex`, the
 * index of the sector `place` is in, is one of them. */
template <typename Sectors, typename Position>
auto NearestSector(const Sectors& sectors, int ownIndex, const Position& place, float& distance)
	-> decltype(sectors.begin()->second)
{
	if (sectors.empty() || sectors.count(ownIndex) > 0) {
		return nullptr;
	}
	decltype(sectors.begin()->second) nearest = nullptr;
	float best = std::numeric_limits<float>::max();
	for (const auto& [index, sector] : sectors) {
		const float squared = sector->position.SqDistance2D(place);
		if (squared < best) {
			best = squared;
			nearest = sector;
		}
	}
	distance = std::sqrt(best);
	return nearest;
}

/* How many places BARb's site finder examines within `radius`: it walks the
 * squares of its blocking map (16 map units) of a square around the centre,
 * up to (2 radius / 16)^2, testing the structure's mask, BARb's safe-build
 * check and the engine's at each. */
inline std::int64_t PositionsWithin(float radius)
{
	const std::int64_t side = static_cast<std::int64_t>(std::ceil(2.f * std::max(radius, 0.f) / 16.f));
	return std::max<std::int64_t>(1, side * side);
}

/* The radii a search out to `radius` runs at: from `first`, doubling, then
 * `radius` itself. Each is a search from the centre, so a site near the
 * centre is found by a small one at a small cost. BARb's site finder walks a
 * table of offsets sorted by distance, built once for the widest radius asked
 * so far; a ring walks the start of that table, so its site is the nearest
 * the whole search would find once the table has been built that wide (a
 * smaller table, before then, can order places at the same distance
 * differently). */
inline std::vector<float> SearchRings(float radius, float first)
{
	std::vector<float> rings;
	for (float ring = first; ring < radius; ring *= 2.f) {
		rings.push_back(ring);
	}
	rings.push_back(radius);
	return rings;
}

/* How much site search the library does, in places examined
 * (PositionsWithin): at most `perDecision` for one decision (or one order
 * placed again) and `perFrame` in one frame, so that builders whose
 * structures fit nowhere cannot stall the game. A search is charged before it
 * runs, at its largest. */
class SiteSearchBudget {
public:
	SiteSearchBudget(std::int64_t perDecision, std::int64_t perFrame) : perDecision(perDecision), perFrame(perFrame) {}

	/* A decision, or an order placed again, starts at `frame`. */
	void NewDecision(int frame)
	{
		Advance(frame);
		decisionPositions = 0;
	}

	/* Whether a search of `positions` may run at `frame`; charged when it may. */
	bool Take(int frame, std::int64_t positions)
	{
		Advance(frame);
		if (decisionPositions + positions > perDecision || framePositions + positions > perFrame) {
			++refused;
			return false;
		}
		decisionPositions += positions;
		framePositions += positions;
		charged += positions;
		return true;
	}

	int Refused() const { return refused; }
	std::int64_t Charged() const { return charged; }

private:
	void Advance(int frame)
	{
		if (frame != currentFrame) {
			currentFrame = frame;
			framePositions = 0;
		}
	}

	std::int64_t perDecision;
	std::int64_t perFrame;
	int currentFrame = -1;
	std::int64_t decisionPositions = 0;
	std::int64_t framePositions = 0;
	std::int64_t charged = 0;
	int refused = 0;
};

/* Searches that found no site, with where they started and how far they
 * looked, remembered for a while: the same builder asking again a few
 * seconds later, near enemies where nothing can be reached safely, finds none
 * either within that distance of about the same place. A search from further
 * than `reach` away, or a wider one (water beyond the first search for a
 * shipyard), still runs, the wider one only beyond the distance searched. Only
 * searches whose result does not depend on one order (places refused for it,
 * sites an earlier order of its batch took) are remembered. Entries are kept
 * by the structure type, the builder's mobility class (`mobileId`) and the
 * square of `cellSize` they start in, and expired ones are dropped, so a land
 * builder that cannot reach water does not block an amphibious or naval
 * builder trying the same place. */
class Unplaceable {
public:
	Unplaceable(float cellSize, int frames, float reach) : cellSize(cellSize), frames(frames), reach(reach) {}

	void Remember(int type, int mobileId, float x, float z, int frame, float radius)
	{
		if (++remembered % PRUNE_EVERY == 0) {
			Prune(frame);
		}
		std::vector<Failed>& failures = entries[Key(type, mobileId, x, z)];
		for (Failed& failed : failures) {
			if (Near(failed, x, z)) {
				failed.radius = frame < failed.until ? std::max(failed.radius, radius) : radius;
				failed.until = frame + frames;
				return;
			}
		}
		failures.push_back({x, z, radius, frame + frames});
	}

	/* How far a search for `type` by a builder of `mobileId` from within
	 * `reach` of (x, z) found nothing lately; 0 for none. */
	float SearchedWithout(int type, int mobileId, float x, float z, int frame) const
	{
		const auto found = entries.find(Key(type, mobileId, x, z));
		if (found == entries.end()) {
			return 0.f;
		}
		float radius = 0.f;
		for (const Failed& failed : found->second) {
			if (frame < failed.until && Near(failed, x, z)) {
				radius = std::max(radius, failed.radius);
			}
		}
		return radius;
	}

	std::size_t Size() const { return entries.size(); }

	/* Drops what expired by `frame`. */
	void Prune(int frame)
	{
		for (auto entry = entries.begin(); entry != entries.end();) {
			std::vector<Failed>& failures = entry->second;
			failures.erase(std::remove_if(failures.begin(), failures.end(),
				[frame](const Failed& failed) { return frame >= failed.until; }), failures.end());
			entry = failures.empty() ? entries.erase(entry) : std::next(entry);
		}
	}

private:
	static constexpr int PRUNE_EVERY = 256;

	struct Failed {
		float x;
		float z;
		float radius;
		int until;
	};

	bool Near(const Failed& failed, float x, float z) const
	{
		return (failed.x - x) * (failed.x - x) + (failed.z - z) * (failed.z - z) <= reach * reach;
	}

	std::tuple<int, int, int, int> Key(int type, int mobileId, float x, float z) const
	{
		return {type, mobileId, static_cast<int>(std::floor(x / cellSize)), static_cast<int>(std::floor(z / cellSize))};
	}

	float cellSize;
	int frames;
	float reach;
	int remembered = 0;
	std::map<std::tuple<int, int, int, int>, std::vector<Failed>> entries;
};

/* How a site search (RunSiteSearch) ended. */
enum class SearchEnd {
	FOUND,       // a ring found a site
	NONE,        // every ring ran and found none
	REFUSED,     // the budget refused a ring
	REMEMBERED,  // a search from about here found none within this lately: none ran
};

/* A site search for a structure of `type` by a builder of `mobileId` from
 * (x, z) out to `radius`: in rings (SearchRings from `firstRing`), each
 * charged to `budget` before it runs and run by `find(ring)`, which tells
 * whether it found a site. A search of `rememberFrom` or wider skips the rings
 * within the distance `unplaceable` remembers having searched for this
 * mobility class from about here, and is remembered when it finds nothing and
 * is `shared` (its result does not depend on one order). A search the budget
 * refused is never remembered. */
template <typename Find>
SearchEnd RunSiteSearch(SiteSearchBudget& budget, Unplaceable& unplaceable, int type, int mobileId, float x, float z,
	float radius, float firstRing, float rememberFrom, bool shared, int frame, Find&& find)
{
	const bool wide = radius >= rememberFrom;
	const float searched = wide ? unplaceable.SearchedWithout(type, mobileId, x, z, frame) : 0.f;
	if (searched >= radius) {
		return SearchEnd::REMEMBERED;
	}
	for (float ring : SearchRings(radius, firstRing)) {
		if (ring <= searched) {
			continue;
		}
		if (!budget.Take(frame, PositionsWithin(ring))) {
			return SearchEnd::REFUSED;
		}
		if (find(ring)) {
			return SearchEnd::FOUND;
		}
	}
	if (wide && shared) {
		unplaceable.Remember(type, mobileId, x, z, frame, radius);
	}
	return SearchEnd::NONE;
}

}  // namespace reason8

#endif  // REASON8_SITE_SEARCH_H

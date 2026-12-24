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
	if (sectors.empty() || sectors.contains(ownIndex)) {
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

/* A cell the policy scores is built on where BARb's site finder finds a site
 * within this of its centre: one square of BARb's blocking map, whose masks
 * keep a gap around structures that blow up and none between walls. */
constexpr float CELL_SITE_RADIUS = 16.f;
/* When no cell the policy scores can be built on, BARb's site finder searches
 * this far around its most likely place before widening. */
constexpr float POLICY_SITE_RADIUS = 400.f;
constexpr float SITE_SEARCH_RADIUS = 1600.f;
/* BARb's low-resolution loop for large masks needs at least one group of
 * eight blocking squares (GRID_RATIO_LOW * 2 * SQUARE_SIZE). */
constexpr float LOW_RES_MIN_RADIUS = 128.f;

/* Recoil reports two squares per BAR footprint cell. For footprints at
 * least six cells wide and deep, including advanced fusion plants and
 * experimental gantries, double reach and spacing together. */
inline float SiteSearchRadius(int xSize, int zSize, float sectorDistance = 0.f)
{
	if (sectorDistance + POLICY_SITE_RADIUS > SITE_SEARCH_RADIUS) {
		return POLICY_SITE_RADIUS;
	}
	return std::min(xSize, zSize) >= 2 * 6 ? 2 * SITE_SEARCH_RADIUS : SITE_SEARCH_RADIUS;
}

struct SiteMap {
	int width;
	int height;

	bool Contains(float x, float z) const
	{
		return x >= 0.f && z >= 0.f && x <= width && z <= height;
	}
};

struct SiteProbe {
	float dx;
	float dz;
	float radius;

	bool HighResolution() const { return radius < LOW_RES_MIN_RADIUS; }
};

/* A disk sixteen steps across its radius has 797 points. Even before
 * skipping its centre, 797 four-place probes plus the dense 400 search
 * and 64 ranked cells fit one tenth of a decision. Break ties by z then x. */
constexpr int SITE_STEPS = 16;

struct SiteOffset {
	int squared;
	int z;
	int x;
};

inline const std::vector<SiteOffset>& SiteOffsets()
{
	static const auto offsets = [] {
		std::vector<SiteOffset> result;
		for (int z = -SITE_STEPS; z <= SITE_STEPS; ++z) {
			for (int x = -SITE_STEPS; x <= SITE_STEPS; ++x) {
				const int squared = x * x + z * z;
				if (squared <= SITE_STEPS * SITE_STEPS) {
					result.push_back({squared, z, x});
				}
			}
		}
		std::ranges::stable_sort(result, {}, &SiteOffset::squared);
		return result;
	}();
	return offsets;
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
			std::erase_if(failures, [frame](const Failed& failed) { return frame >= failed.until; });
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
	FOUND,       // a probe found a site
	NONE,        // every probe ran and found none
	REFUSED,     // the budget refused a probe, or a search made within one
	REMEMBERED,  // a search from about here found none within this lately: none ran
};

/* A site search for a structure of `type` by a builder of `mobileId` from
 * (x, z) out to `radius`. Keep BARb's dense search near the centre, then
 * visit small patches in distance order without rescanning the inner area.
 * A refused search is never remembered. */
template <typename Find>
SearchEnd RunSiteSearch(SiteSearchBudget& budget, Unplaceable& unplaceable, int type, int mobileId, SiteMap map,
	float x, float z, float radius, float searchedRadius, bool shared, int frame, Find&& find)
{
	if (!map.Contains(x, z)) {
		return SearchEnd::NONE;
	}
	const bool wide = radius >= POLICY_SITE_RADIUS;
	const float remembered = wide ? unplaceable.SearchedWithout(type, mobileId, x, z, frame) : 0.f;
	const float searched = std::max(searchedRadius, remembered);
	if (searched >= radius) {
		return remembered >= radius ? SearchEnd::REMEMBERED : SearchEnd::NONE;
	}
	const int refusedBefore = budget.Refused();
	const float inner = std::min(radius, POLICY_SITE_RADIUS);
	if (searched < inner) {
		if (!budget.Take(frame, PositionsWithin(inner))) {
			return SearchEnd::REFUSED;
		}
		if (find(SiteProbe{.dx = 0.f, .dz = 0.f, .radius = inner})) {
			return SearchEnd::FOUND;
		}
		if (budget.Refused() != refusedBefore) {
			return SearchEnd::REFUSED;
		}
	}
	if (radius > inner) {
		const float span = radius > SITE_SEARCH_RADIUS
			? std::max(radius, 2 * SITE_SEARCH_RADIUS)
			: SITE_SEARCH_RADIUS;
		const float stride = span / SITE_STEPS;
		const float skip = std::max(inner, searched);
		for (const auto& [squared, stepZ, stepX] : SiteOffsets()) {
			const float distanceSquared = squared * stride * stride;
			if (distanceSquared > radius * radius) {
				break;
			}
			if (distanceSquared <= skip * skip) {
				continue;
			}
			const SiteProbe probe{.dx = stepX * stride, .dz = stepZ * stride, .radius = CELL_SITE_RADIUS};
			if (!map.Contains(x + probe.dx, z + probe.dz)) {
				continue;
			}
			if (!budget.Take(frame, PositionsWithin(probe.radius))) {
				return SearchEnd::REFUSED;
			}
			if (find(probe)) {
				return SearchEnd::FOUND;
			}
			if (budget.Refused() != refusedBefore) {
				return SearchEnd::REFUSED;
			}
		}
	}
	if (wide && shared) {
		unplaceable.Remember(type, mobileId, x, z, frame, radius);
	}
	return SearchEnd::NONE;
}

}  // namespace reason8

#endif  // REASON8_SITE_SEARCH_H

/* Reason8 site search: what the library needs to find a structure a site
 * when none is near the model's place, without the engine. GPL-2.0-or-later. */

#ifndef REASON8_SITE_SEARCH_H
#define REASON8_SITE_SEARCH_H

#include <cmath>
#include <limits>
#include <map>
#include <tuple>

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

/* How many wide site searches (BARb's site finder over more than a few
 * hundred: up to 40,000 places, each with its masks, the engine's check and
 * reachability) the library runs: at most `perDecision` for one decision and
 * `perFrame` in one frame, so that a builder whose structures fit nowhere
 * cannot stall the game with ten draws, five fallbacks and a batch of them. */
class SiteSearchBudget {
public:
	SiteSearchBudget(int perDecision, int perFrame) : perDecision(perDecision), perFrame(perFrame) {}

	/* A decision starts at `frame`. */
	void NewDecision(int frame)
	{
		Advance(frame);
		decisionSearches = 0;
	}

	/* Whether one more wide search may run at `frame`; counted when it may. */
	bool Take(int frame)
	{
		Advance(frame);
		if (decisionSearches >= perDecision || frameSearches >= perFrame) {
			++refused;
			return false;
		}
		++decisionSearches;
		++frameSearches;
		return true;
	}

	int Refused() const { return refused; }

private:
	void Advance(int frame)
	{
		if (frame != currentFrame) {
			currentFrame = frame;
			frameSearches = 0;
		}
	}

	int perDecision;
	int perFrame;
	int currentFrame = -1;
	int decisionSearches = 0;
	int frameSearches = 0;
	int refused = 0;
};

/* Structure types a wide search found no site for around a place, remembered
 * for a while: the same builder asking again a few seconds later, near
 * enemies where nothing can be reached safely, finds none either. A place is
 * known by the square of `cellSize` it is in. */
class Unplaceable {
public:
	Unplaceable(float cellSize, int frames) : cellSize(cellSize), frames(frames) {}

	void Remember(int type, float x, float z, int frame) { until[Key(type, x, z)] = frame + frames; }

	bool Recent(int type, float x, float z, int frame) const
	{
		const auto found = until.find(Key(type, x, z));
		return found != until.end() && frame < found->second;
	}

private:
	std::tuple<int, int, int> Key(int type, float x, float z) const
	{
		return {type, static_cast<int>(std::floor(x / cellSize)), static_cast<int>(std::floor(z / cellSize))};
	}

	float cellSize;
	int frames;
	std::map<std::tuple<int, int, int>, int> until;
};

}  // namespace reason8

#endif  // REASON8_SITE_SEARCH_H

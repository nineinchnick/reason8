/* Reason8 places and targets: where a structure the model ordered goes and
 * on what a job is done (ADR 0006), without the engine. GPL-2.0-or-later.
 *
 * The model decides what a builder does next; for an order that needs a
 * place or a target the library gathers the candidates the game allows, with
 * BARb's library answering the questions (can this site be built on, can the
 * builder get there, which metal spots are free, which features it sees),
 * and one of them is chosen. With the neural policy, the candidate it finds
 * most likely (NextOrder.cpp); with the trees, a PlacesAndTargets:
 * NearestStandIn, the usual metal spot first, otherwise the nearest
 * candidate. */

#ifndef REASON8_PLACES_AND_TARGETS_H
#define REASON8_PLACES_AND_TARGETS_H

#include <cmath>
#include <string>
#include <vector>

namespace reason8 {

/* What is chosen: a metal spot for an extractor, a site for any other
 * structure (a geothermal vent for a geothermal plant), or the unit or
 * feature a job is done on. */
enum class Pick { SPOT, SITE, TARGET };

inline const char* PickName(Pick pick)
{
	switch (pick) {
		case Pick::SPOT: return "spot";
		case Pick::SITE: return "site";
		case Pick::TARGET: return "target";
	}
	return "?";
}

/* One place or target the order could take. */
struct Candidate {
	int id = -1;           // a metal spot's index, a unit's or a feature's id; -1 for a site
	float x = 0.f;
	float z = 0.f;
	int usualRank = 0;     // a metal spot players of this position usually take: 1 for their first, 0 for none
	std::string what;      // what it is, for the log: a unit or feature name
	std::string kind;      // what it is, for the events: usual_spot, metal_spot, geothermal_vent, site, unit,
	                       // feature, under_construction
};

/* A coordinate of the place a structure was built on, from the coordinate
 * the engine tells an AI of it. The engine sets a structure down on
 * multiples of 16 map units, or 8 off them for a footprint of an odd number
 * of squares: a multiple of 8 either way. It tells an AI the middle of the
 * unit's model, which can lie off that place: by a fraction of a map unit
 * for the first-tier extractor of Cortex, not at all for Armada's. Rounding
 * finds the place while the middle is less than 4 map units off it. */
constexpr float BUILD_GRID = 8.f;

inline float OnBuildGrid(float coordinate)
{
	return std::round(coordinate / BUILD_GRID) * BUILD_GRID;
}

/* An extractor of the team or of an ally, at the place it was built on. */
struct StandingExtractor {
	float x = 0.f;
	float z = 0.f;
	float extracts = 0.f;  // what its type extracts: more for a higher tier
	bool own = false;      // the team's own, not an ally's
	bool finished = false;
};

/* What an order for an extractor does with a metal spot. */
enum class SpotUse {
	FREE,     // ordered at the spot's own place
	UPGRADE,  // ordered exactly on the team's own lesser extractor
	TAKEN,    // not ordered: the team's own extractor on it is no worse, or unfinished
};

/* What an order for an extractor that extracts `extracts` does with a metal
 * spot that has the extractors `standing` of the team's side on it, and for
 * an upgrade the extractor it goes on in `upgraded`: the team's own finished
 * one that extracts less. The game takes an extractor ordered exactly where
 * one of the side stands for its upgrade (it removes the old one when the new
 * one is finished), and refuses one ordered anywhere else on that spot. The
 * engine sets an extractor down some map units off the spot's own place, so
 * an upgrade ordered at the spot's place is refused. A spot with only an
 * ally's extractor on it is ordered on as one with none. */
inline SpotUse UseOfSpot(float extracts, const std::vector<StandingExtractor>& standing, const StandingExtractor*& upgraded)
{
	upgraded = nullptr;
	bool own = false;
	for (const StandingExtractor& extractor : standing) {
		own = own || extractor.own;
		if (extractor.own && extractor.finished && extractor.extracts < extracts
			&& (upgraded == nullptr || extractor.extracts < upgraded->extracts)) {
			upgraded = &extractor;
		}
	}
	return upgraded != nullptr ? SpotUse::UPGRADE : own ? SpotUse::TAKEN : SpotUse::FREE;
}

/* The order that needs a place or a target. */
struct PlaceRequest {
	std::string answer;    // the model's answer: a structure, or a job
	std::string builder;   // the builder's unit name
	std::string kind;      // its builder kind (Model.h)
	float x = 0.f;         // where the builder is
	float z = 0.f;
	int frame = 0;
};

/* Chooses among the candidates for an order. */
class PlacesAndTargets {
public:
	virtual ~PlacesAndTargets() = default;

	virtual std::string Name() const = 0;

	/* The index of the candidate chosen, -1 for none. */
	virtual int Choose(const PlaceRequest& request, Pick pick, const std::vector<Candidate>& candidates) = 0;
};

/* The stand-in until a model decides places and targets: for an extractor,
 * the metal spot players of the position usually take first among those
 * left, else the nearest; for anything else the nearest candidate. Ties go to
 * the first. */
class NearestStandIn final : public PlacesAndTargets {
public:
	std::string Name() const override { return "nearest"; }

	int Choose(const PlaceRequest& request, Pick pick, const std::vector<Candidate>& candidates) override
	{
		int chosen = -1;
		if (pick == Pick::SPOT) {
			for (std::size_t index = 0; index < candidates.size(); ++index) {
				const int rank = candidates[index].usualRank;
				if (rank > 0 && (chosen < 0 || rank < candidates[chosen].usualRank)) {
					chosen = static_cast<int>(index);
				}
			}
			if (chosen >= 0) {
				return chosen;
			}
		}
		float nearest = 0.f;
		for (std::size_t index = 0; index < candidates.size(); ++index) {
			const float dx = candidates[index].x - request.x;
			const float dz = candidates[index].z - request.z;
			const float distance = dx * dx + dz * dz;
			if (chosen < 0 || distance < nearest) {
				chosen = static_cast<int>(index);
				nearest = distance;
			}
		}
		return chosen;
	}
};

}  // namespace reason8

#endif  // REASON8_PLACES_AND_TARGETS_H

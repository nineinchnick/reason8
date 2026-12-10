/* Reason8 places and targets: where a structure the model ordered goes and
 * on what a job is done (ADR 0006), without the engine. GPL-2.0-or-later.
 *
 * The model decides what a builder does next; for an order that needs a
 * place or a target the library gathers the candidates the game allows, with
 * BARb's library answering the questions (can this site be built on, can the
 * builder get there, which metal spots are free, which features it sees),
 * and one of them is chosen. With the neural policy, the candidate it finds
 * most likely (NextOrder.cpp); where the policy sees none of the candidates,
 * and for an order placed again without the policy's places, a
 * PlacesAndTargets: NearestCandidate, the usual metal spot first, otherwise
 * the nearest candidate. */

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
	bool forAlly = false;  // a metal spot with an ally's extractor, which the order upgrades for the ally

	bool IsFeature() const { return kind == "feature"; }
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
	UPGRADE,  // ordered exactly on the lesser extractor of the team or of an ally
	TAKEN,    // not ordered: the extractor on it is no worse, or unfinished, or not the only one
};

/* What an order for an extractor that extracts `extracts` does with a metal
 * spot that has the extractors `standing` of the team's side on it, and for
 * an upgrade the extractor it goes on in `upgraded`: the only one on the
 * spot, finished and extracting less, the team's own or an ally's. The game
 * takes an extractor ordered exactly where one of the side stands for its
 * upgrade, and refuses one ordered anywhere else on a spot with an extractor
 * of the side. The engine sets an extractor down some map units off the
 * spot's own place, so an upgrade ordered at the spot's place is refused.
 *
 * When the new extractor is finished the game removes the old one and gives
 * its metal back; one built on an ally's extractor it hands to that ally as
 * soon as it is started, as it does a player's: players place one order for a
 * second-tier extractor in four on an ally's first-tier one. An unfinished
 * extractor cannot be built on, nor a spot with a second one (an upgrade
 * under way); one that is no worse could, and is left alone: the order would
 * gain nothing. */
inline SpotUse UseOfSpot(float extracts, const std::vector<StandingExtractor>& standing, const StandingExtractor*& upgraded)
{
	upgraded = nullptr;
	if (standing.empty()) {
		return SpotUse::FREE;
	}
	if (standing.size() > 1 || !standing.front().finished || standing.front().extracts >= extracts) {
		return SpotUse::TAKEN;
	}
	upgraded = &standing.front();
	return SpotUse::UPGRADE;
}

/* The extractor an order for one that extracts `extracts`, placed on an
 * ally's at (x, z), built for that ally, among the extractors `standing` of
 * the team's side: an ally's at that place that extracts as much; null for
 * none. The game hands an extractor started on an ally's to that ally before
 * the engine tells of the new unit, so the team is not told of the unit its
 * builder started, and its builder going idle would look like an order that
 * started nothing. */
inline const StandingExtractor* BuiltForAnAlly(float x, float z, float extracts, const std::vector<StandingExtractor>& standing)
{
	for (const StandingExtractor& extractor : standing) {
		if (!extractor.own && std::fabs(extractor.x - x) < BUILD_GRID / 2 && std::fabs(extractor.z - z) < BUILD_GRID / 2
			&& extractor.extracts >= extracts) {
			return &extractor;
		}
	}
	return nullptr;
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

/* The rule where the policy does not choose: for an extractor, the metal
 * spot players of the position usually take first among those left, else the
 * nearest; for anything else the nearest candidate. Ties go to the first. */
class NearestCandidate final : public PlacesAndTargets {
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

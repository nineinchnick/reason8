/* Reason8 live entities: the units, features and metal spots the neural
 * policy reads, from the game as the team has them, encoded as
 * reason8.policy.samples encodes them from the re-simulated replays.
 * GPL-2.0-or-later.
 *
 * The samples take the entities from the state export
 * (reason8.context.entities.GameEntities.at), so a unit that moves is where
 * the last snapshot (every SNAPSHOT_FRAMES) or unit line saw it, with its
 * health and build progress from the last snapshot, and a finished structure
 * is where it was created, its health unknown. From state format 8 the
 * export also writes every finished unit that moves each second
 * (POSITION_FRAMES), with its health, and a finished structure's health each
 * second in which it changed.
 * SeenPlaces keeps both in the game, and PlaceAsSeen gives a model the ones
 * of the format it was trained on (NetworkFile::EachSecond), so that the
 * network sees what it was trained on. This file needs no engine:
 * NextOrder.cpp reads the game and test_policy.cpp tests the rest. */

#ifndef REASON8_LIVE_ENTITIES_H
#define REASON8_LIVE_ENTITIES_H

#include "Policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace reason8 {

/* Frames between two snapshots of the state export (Reason8SnapshotFrames). */
constexpr int SNAPSHOT_FRAMES = 150;
/* Frames between two position lines of the export, from state format 8
 * (Reason8PositionFrames; a snapshot frame has the snapshot instead), and
 * between two health lines of its finished structures (Reason8HealthFrames). */
constexpr int POSITION_FRAMES = 30;
/* An extractor this close to a metal spot's middle is on it
 * (reason8.context.entities.SPOT_RADIUS: 5 squares of 16). */
constexpr float SPOT_RADIUS = 80.f;
/* The engine goes on listing a destroyed unit until its death script ends, a
 * frame to a few seconds; a unit the team saw destroyed is left out for at
 * most this long (matching ArmyState.h's DYING_FRAMES). The window is an
 * approximation, not an engine guarantee: a new unit the engine gives the
 * dead one's id within it stays hidden until the window ends, also when the
 * id was out of the listings in between. */
constexpr int DYING_FRAMES = 10 * 30;

/* Units whose destruction event arrived, while the engine may still list them
 * in getTeamUnits, getFriendlyUnits, getEnemyUnitsInRadarAndLos or
 * getNeutralUnits. */
class DyingUnits {
public:
	void Destroyed(int unitId, int frame) { dying[unitId] = frame; }

	void Forget(int unitId) { dying.erase(unitId); }

	bool IsDying(int unitId, int frame) const
	{
		const auto found = dying.find(unitId);
		return found != dying.end() && frame - found->second <= DYING_FRAMES;
	}

	/* Drops ids the engine no longer lists, or whose window has passed. */
	template <typename Set>
	void Prune(const Set& listed, int frame)
	{
		std::erase_if(dying, [&listed, frame](const auto& entry) {
			const auto& [unitId, destroyedAt] = entry;
			return !listed.contains(unitId) || frame - destroyedAt > DYING_FRAMES;
		});
	}

	/* Drops the records whose window had passed by `frame`. */
	void Expire(int frame)
	{
		std::erase_if(dying, [frame](const auto& entry) { return frame - entry.second > DYING_FRAMES; });
	}

	std::size_t Size() const { return dying.size(); }

private:
	std::unordered_map<int, int> dying;
};

/* The frame of a per-frame cache that holds nothing (frame -1 can occur during
 * AI initialization before frame 0). */
constexpr int NO_CACHED_FRAME = std::numeric_limits<int>::min();

/* Whether a friendly unit (own or allied) listed by the engine is still alive:
 * not marked destroyed and with positive health (a unit playing its death
 * script has health <= 0, and allied units have no UnitDestroyed event). */
inline bool IsAliveFriendly(int unitId, int frame, float health, const DyingUnits& dying)
{
	return !dying.IsDying(unitId, frame) && health > 0.f;
}

/* Whether an enemy unit listed by the engine is still alive: not marked
 * destroyed, and if in sight (health >= 0) with positive health. A radar-only
 * enemy has negative health (-1) and stays alive unless marked destroyed. */
inline bool IsAliveEnemy(int unitId, int frame, float health, const DyingUnits& dying)
{
	return !dying.IsDying(unitId, frame) && health != 0.f;
}

/* Recoil returns an owner for allies and units in sight. A crashing plane
 * can have negative health before UnitDestroyed, so health does not tell
 * a neutral radar contact from a visible aircraft. */
enum class NeutralContact { SKIP, RADAR, VISIBLE };

inline NeutralContact NeutralMapContact(int owner, int team, int gaia, bool destroyed)
{
	if (destroyed || owner == team || owner == gaia) {
		return NeutralContact::SKIP;
	}
	return owner < 0 ? NeutralContact::RADAR : NeutralContact::VISIBLE;
}

/* Whether a unit of the engine's neutral list belongs among the enemy the
 * team has in sight or on radar. The engine lists its allies' neutral units
 * whatever the team sees, so they are left out by the engine's own alliance
 * (`ownerAllied`, Game_isAllied of the owner's ally team), and Gaia's in
 * sight by their owner. A unit on radar only tells neither its owner (-1)
 * nor its ally team: it stays, as an enemy blip does. */
inline bool IsNeutralEnemy(bool ownerAllied, int owner, int gaia)
{
	return !ownerAllied && owner != gaia;
}

/* A unit as the team has it at the decision's state frame. */
struct LiveUnit {
	int id = -1;
	int defId = -1;       // the engine's unit def, -1 when the team cannot tell it
	int type = -1;        // index among the policy's unit types; the radar blip's for an enemy on radar only
	int side = policy::OWN;
	int task = -1;        // index of WORK_TASKS, -1 for a unit that never had work
	float x = 0.f;        // where the samples would have it
	float z = 0.f;
	int health = policy::HEALTH_UNKNOWN;  // percent, or unknown
	int build = 0;        // percent
	int ageFrames = 0;    // since its place was seen
	bool finished = true;
	bool inSight = true;  // an enemy in sight, not on radar only; true for the team's own and allies'
	bool moves = false;
};

struct LiveFeature {
	int id = -1;
	float x = 0.f;
	float z = 0.f;
	float metal = 0.f;   // left in it
	float energy = 0.f;
	int wreck = -1;      // the unit type it can be resurrected as, -1 for none
};

/* The replay exporter checks reclaimability and resources when an object
 * appears. Recoil exposes the definition's amounts and the fraction left,
 * so test the definition before scaling. A depleted wreck can still belong
 * in the inputs. */
struct FeatureContents {
	float metal;
	float energy;
	bool reclaimable;

	void AppendIfEligible(std::vector<LiveFeature>& features, LiveFeature feature, float left) const
	{
		if (!reclaimable || (metal <= 0.f && energy <= 0.f)) {
			return;
		}
		feature.metal = metal * left;
		feature.energy = energy * left;
		features.push_back(feature);
	}
};

struct LiveSpot {
	int index = -1;  // the metal spot's index in BARb's list
	float x = 0.f;
	float z = 0.f;
	float metal = 0.f;
	int state = policy::SPOT_FREE;
};

/* Which unit, feature or metal spot each slot of a decision's inputs holds,
 * and where: what the heads' pointers point at. */
struct EntitySlots {
	float centreX = 0.f;  // the builder, every offset's origin
	float centreZ = 0.f;
	int units = 0;
	int features = 0;
	int spots = 0;
	std::array<int, policy::MAX_UNITS> unitIds{};
	std::array<float, policy::MAX_UNITS * 2> unitPlaces{};
	std::array<int, policy::MAX_FEATURES> featureIds{};
	std::array<float, policy::MAX_FEATURES * 2> featurePlaces{};
	std::array<int, policy::MAX_SPOTS> spotIndices{};
	std::array<float, policy::MAX_SPOTS * 2> spotPlaces{};

	/* The slot of a unit or feature among the targets, -1 when the policy does not see it. */
	int TargetSlot(int id, bool isFeature) const
	{
		if (isFeature) {
			for (int slot = 0; slot < features; ++slot) {
				if (featureIds[slot] == id) {
					return policy::MAX_UNITS + slot;
				}
			}
			return -1;
		}
		for (int slot = 0; slot < units; ++slot) {
			if (unitIds[slot] == id) {
				return slot;
			}
		}
		return -1;
	}

	int SpotSlot(int index) const
	{
		for (int slot = 0; slot < spots; ++slot) {
			if (spotIndices[slot] == index) {
				return slot;
			}
		}
		return -1;
	}
};

/* The indices of the `limit` places nearest to (x, z), nearest first, ties in
 * their order (reason8.policy.samples._nearest): distances in 32 bits. */
template <typename Entity>
std::vector<int> Nearest(const std::vector<Entity>& entities, float x, float z, int limit)
{
	if (limit <= 0 || entities.empty()) {
		return {};
	}
	std::vector<float> squared(entities.size());
	for (std::size_t index = 0; index < entities.size(); ++index) {
		const float dx = entities[index].x - x;
		const float dz = entities[index].z - z;
		squared[index] = dx * dx + dz * dz;
	}
	std::vector<int> order(entities.size());
	std::iota(order.begin(), order.end(), 0);
	const auto nearer = [&](int a, int b) {
		return squared[a] < squared[b] || (squared[a] == squared[b] && a < b);
	};
	if (static_cast<int>(order.size()) > limit) {
		std::nth_element(order.begin(), order.begin() + limit, order.end(), nearer);
		order.resize(limit);
	}
	std::ranges::sort(order, nearer);
	return order;
}

/* Where `builderId` is among `units`, as (x, z), or `elsewhere` when it is not
 * among them. A builder on the move is seen where its last position line has
 * it, up to a second behind the game, and the samples measure every offset
 * from there: the builder itself is then at (0, 0). */
inline std::pair<float, float> PlaceAmong(const std::vector<LiveUnit>& units, int builderId,
	std::pair<float, float> elsewhere)
{
	const auto builder = std::ranges::find(units, builderId, &LiveUnit::id);
	return builder == units.end() ? elsewhere : std::pair{builder->x, builder->z};
}

/* The entities of a decision into `inputs` and `slots`, around the builder at
 * (centreX, centreZ), as reason8.policy.samples.game_samples encodes them. */
inline void FillEntities(PolicyInputs& inputs, EntitySlots& slots, float centreX, float centreZ,
	const std::vector<LiveUnit>& units, const std::vector<LiveFeature>& features, const std::vector<LiveSpot>& spots)
{
	slots.centreX = centreX;
	slots.centreZ = centreZ;
	const std::vector<int> nearestUnits = Nearest(units, centreX, centreZ, policy::MAX_UNITS);
	slots.units = static_cast<int>(nearestUnits.size());
	for (int slot = 0; slot < slots.units; ++slot) {
		const LiveUnit& unit = units[nearestUnits[slot]];
		slots.unitIds[slot] = unit.id;
		slots.unitPlaces[2 * slot] = unit.x;
		slots.unitPlaces[2 * slot + 1] = unit.z;
		inputs.unitsType[slot] = static_cast<std::int16_t>(unit.type);
		inputs.unitsSide[slot] = static_cast<std::int8_t>(unit.side);
		inputs.unitsTask[slot] = static_cast<std::int8_t>(unit.task);
		inputs.unitsDx[slot] = policy::Offset(unit.x - centreX);
		inputs.unitsDz[slot] = policy::Offset(unit.z - centreZ);
		inputs.unitsHealth[slot] = static_cast<std::uint8_t>(unit.health);
		inputs.unitsBuild[slot] = static_cast<std::uint8_t>(std::clamp(unit.finished ? 100 : unit.build, 0, 100));
		inputs.unitsAge[slot] = static_cast<std::uint8_t>(std::clamp(unit.ageFrames / 2, 0, 255));
		inputs.unitsFlags[slot] = static_cast<std::uint8_t>(policy::UNIT_PRESENT
			| (unit.finished ? policy::UNIT_FINISHED : 0) | (unit.inSight ? policy::UNIT_IN_SIGHT : 0)
			| (unit.moves ? policy::UNIT_MOVES : 0));
	}
	const std::vector<int> nearestFeatures = Nearest(features, centreX, centreZ, policy::MAX_FEATURES);
	slots.features = static_cast<int>(nearestFeatures.size());
	for (int slot = 0; slot < slots.features; ++slot) {
		const LiveFeature& feature = features[nearestFeatures[slot]];
		slots.featureIds[slot] = feature.id;
		slots.featurePlaces[2 * slot] = feature.x;
		slots.featurePlaces[2 * slot + 1] = feature.z;
		inputs.featuresDx[slot] = policy::Offset(feature.x - centreX);
		inputs.featuresDz[slot] = policy::Offset(feature.z - centreZ);
		inputs.featuresMetal[slot] = policy::ToHalf(std::max(feature.metal, 0.f));
		inputs.featuresEnergy[slot] = policy::ToHalf(std::max(feature.energy, 0.f));
		inputs.featuresWreck[slot] = static_cast<std::int16_t>(feature.wreck);
		inputs.featuresPresent[slot] = 1;
	}
	slots.spots = std::min(static_cast<int>(spots.size()), policy::MAX_SPOTS);
	for (int slot = 0; slot < slots.spots; ++slot) {
		const LiveSpot& spot = spots[slot];
		slots.spotIndices[slot] = spot.index;
		slots.spotPlaces[2 * slot] = spot.x;
		slots.spotPlaces[2 * slot + 1] = spot.z;
		inputs.spotsDx[slot] = policy::Offset(spot.x - centreX);
		inputs.spotsDz[slot] = policy::Offset(spot.z - centreZ);
		inputs.spotsMetal[slot] = policy::ToHalf(spot.metal);
		inputs.spotsState[slot] = static_cast<std::int8_t>(spot.state);
	}
}

/* Where the state export last saw each unit: the snapshots, every
 * SNAPSHOT_FRAMES, of the units that move or are being built, with health
 * and build progress; the unit lines with a place (created, idle), which
 * have none; and, kept apart for the models of state format 8, the position
 * lines of the finished units that move and the health of the finished
 * structures, every POSITION_FRAMES. */
class SeenPlaces {
public:
	struct Seen {
		int frame = -1;
		float x = 0.f;
		float z = 0.f;
		int healthFrame = -1;  // the last snapshot, -1 for none
		int health = policy::HEALTH_UNKNOWN;
		int build = 0;
		int positionFrame = -1;  // the last position line, or health line of a finished structure; -1 for none
		float positionX = 0.f;
		float positionZ = 0.f;
		int positionHealth = policy::HEALTH_UNKNOWN;
	};

	/* A snapshot at `frame`: the export writes floor(100 * health / max) and
	 * floor(100 * build progress). */
	void Snapshot(int unitId, int frame, float x, float z, int health, int build)
	{
		Seen& seen = places[unitId];
		seen.frame = frame;
		seen.x = x;
		seen.z = z;
		seen.healthFrame = frame;
		seen.health = health;
		seen.build = build;
	}

	/* A position line at `frame`, of a finished unit that moves: where, and
	 * floor(100 * health / max). Also a finished structure's health then: the
	 * export writes it when it changed, which leaves the same health known. */
	void Position(int unitId, int frame, float x, float z, int health)
	{
		Seen& seen = places[unitId];
		seen.positionFrame = frame;
		seen.positionX = x;
		seen.positionZ = z;
		seen.positionHealth = health;
	}

	/* A unit line with a place: where, but no health. */
	void Line(int unitId, int frame, float x, float z)
	{
		Seen& seen = places[unitId];
		if (frame >= seen.frame) {
			seen.frame = frame;
			seen.x = x;
			seen.z = z;
		}
	}

	const Seen* Find(int unitId) const
	{
		const auto found = places.find(unitId);
		return found == places.end() ? nullptr : &found->second;
	}

	void Forget(int unitId) { places.erase(unitId); }

	/* Forgets the units not in `present`: gone, or out of the team's sight and radar. */
	template <typename Set>
	void Retain(const Set& present)
	{
		std::erase_if(places, [&present](const auto& place) { return !present.contains(place.first); });
	}

	std::size_t Size() const { return places.size(); }

private:
	std::unordered_map<int, Seen> places;
};

/* A unit as the samples have it at `stateFrame`, from what the game says now
 * (`x`, `z`, health and build in percent) and what the export would have seen
 * (`seen`, null for nothing): a unit that moves is where it was last seen,
 * with the health and build progress of the last snapshot (unknown and 0
 * before the first); a structure is where it stands, its health unknown, and
 * one being built has the build progress of the last snapshot, or 0 when it is
 * the enemy's: the table reads structures' progress for the team and its
 * allies only (reason8.context.entities.GameEntities.at).
 *
 * For a model of state format 8 (`eachSecond`) a position line later than the
 * snapshot or unit line gives the place, one later than the snapshot the
 * health, and a finished structure has the health of its last health line;
 * one with no line yet (finished, or come into sight, since the last) has
 * `healthNow`: full health for the team's and its allies', as the table has
 * a structure from when it is finished, and what the game says for an enemy's
 * (HEALTH_UNKNOWN when it does not say). */
inline void PlaceAsSeen(LiveUnit& unit, int stateFrame, const SeenPlaces::Seen* seen, bool eachSecond = false,
	int healthNow = policy::HEALTH_UNKNOWN)
{
	unit.health = policy::HEALTH_UNKNOWN;
	unit.ageFrames = 0;
	const bool inSnapshot = seen != nullptr && seen->healthFrame >= 0;
	if (!unit.finished) {
		const bool hasProgress = unit.moves || unit.side != policy::ENEMY;
		unit.build = hasProgress && inSnapshot ? seen->build : 0;
	}
	if (!unit.moves && !unit.finished) {
		return;  // the samples have no place or health lines for it
	}
	if (!unit.moves) {
		const int health = seen != nullptr && seen->positionFrame >= 0 ? seen->positionHealth : healthNow;
		if (eachSecond && health != policy::HEALTH_UNKNOWN) {
			unit.health = std::clamp(health, 0, 100);
		}
		return;
	}
	if (seen == nullptr) {
		return;
	}
	int placeFrame = seen->frame;
	float x = seen->x;
	float z = seen->z;
	int healthFrame = seen->healthFrame;
	int health = seen->health;
	if (eachSecond && seen->positionFrame > placeFrame) {
		placeFrame = seen->positionFrame;
		x = seen->positionX;
		z = seen->positionZ;
	}
	if (eachSecond && seen->positionFrame > healthFrame) {
		healthFrame = seen->positionFrame;
		health = seen->positionHealth;
	}
	if (placeFrame < 0) {
		return;
	}
	unit.x = x;
	unit.z = z;
	unit.ageFrames = std::max(stateFrame - placeFrame, 0);
	if (healthFrame >= 0) {
		unit.health = std::clamp(health, 0, 100);
	}
}

/* An extractor on the map: whose it is, for the spots' states. */
struct Extractor {
	float x = 0.f;
	float z = 0.f;
	int state = policy::SPOT_OWN;  // SPOT_OWN, SPOT_ALLY or SPOT_ENEMY
};

/* Enemy extractors the team has seen in sight: remembered after they leave
 * sight and radar (matching reason8.context.entities.GameEntities.at and
 * team_views/spots.sql) until destroyed, reused by another unit, or their
 * place comes back into sight without them. */
class EnemyExtractors {
public:
	struct Entry {
		float x = 0.f;
		float z = 0.f;
		bool visible = true;
		int untilFrame = 0;  // frame it left sight
	};

	void Seen(int unitId, float x, float z)
	{
		Entry& entry = entries[unitId];
		entry.x = x;
		entry.z = z;
		entry.visible = true;
	}

	void LeftSight(int unitId, int frame)
	{
		const auto found = entries.find(unitId);
		if (found != entries.end() && found->second.visible) {
			found->second.visible = false;
			found->second.untilFrame = frame;
		}
	}

	/* Marks extractors not in `visibleIds` as having left sight at `frame`. */
	template <typename Set>
	void PresentInSight(const Set& visibleIds, int frame)
	{
		for (auto& [unitId, entry] : entries) {
			if (entry.visible && !visibleIds.contains(unitId)) {
				entry.visible = false;
				entry.untilFrame = frame;
			}
		}
	}

	void Forget(int unitId) { entries.erase(unitId); }

	/* Forgets remembered extractors out of sight since `before` or earlier
	 * whose place `inSight(x, z)` says the team sees again without them. */
	template <typename InSight>
	void ForgetGone(int before, InSight inSight)
	{
		for (auto entry = entries.begin(); entry != entries.end();) {
			const Entry& remembered = entry->second;
			const bool gone = !remembered.visible && remembered.untilFrame <= before
				&& inSight(remembered.x, remembered.z);
			entry = gone ? entries.erase(entry) : std::next(entry);
		}
	}

	void AppendTo(std::vector<Extractor>& extractors) const
	{
		for (const auto& [unitId, entry] : entries) {
			(void)unitId;
			extractors.push_back({entry.x, entry.z, policy::SPOT_ENEMY});
		}
	}

	std::size_t Size() const { return entries.size(); }

private:
	std::unordered_map<int, Entry> entries;
};

/* The team or an ally got `unitId`. The engine gives no destroyed unit, so what is
 * kept under the id of its destruction, or of an enemy's extractor, was of the unit
 * in other hands or of another that had the id. What was read earlier in the frame,
 * for each of `cachedFrames`, has the unit under its former owner. */
template <typename... Frames>
void BecameFriendly(int unitId, DyingUnits& dying, EnemyExtractors& enemyExtractors, Frames&... cachedFrames)
{
	dying.Forget(unitId);
	enemyExtractors.Forget(unitId);
	((cachedFrames = NO_CACHED_FRAME), ...);
}

/* An enemy came into sight. It can be a unit an ally lost to the enemy, which the engine
 * tells in no other way: what was read earlier in the frame, for each of `cachedFrames`,
 * then has it as the ally's. */
template <typename... Frames>
void EnemyCameIntoSight(Frames&... cachedFrames)
{
	((cachedFrames = NO_CACHED_FRAME), ...);
}

/* Each spot's state from the extractors within SPOT_RADIUS of it: the team's
 * own over an ally's over an enemy's, as the samples mark them. */
inline void MarkSpots(std::vector<LiveSpot>& spots, const std::vector<Extractor>& extractors)
{
	for (const int state : {policy::SPOT_ENEMY, policy::SPOT_ALLY, policy::SPOT_OWN}) {
		for (const Extractor& extractor : extractors) {
			if (extractor.state != state) {
				continue;
			}
			for (LiveSpot& spot : spots) {
				const float dx = extractor.x - spot.x;
				const float dz = extractor.z - spot.z;
				if (dx * dx + dz * dz <= SPOT_RADIUS * SPOT_RADIUS) {
					spot.state = state;
				}
			}
		}
	}
}

struct TargetChoice {
	int chosen = -1;      // index in candidates, or -1 if none seen
	int seen = 0;         // candidates present in the policy's slots
	int rank = 0;         // 1-based rank among all valid target slots
	float bestLogProbability = 0.f; // log-probability of the chosen candidate
};

/* Score target candidates using the policy's target-head logits.
 * "reclaim" and "resurrect" are strictly feature-only (slots MAX_UNITS..TARGETS-1);
 * "reclaim_unit", "repair", "assist", and "guard" are strictly unit-only (slots 0..MAX_UNITS-1). */
inline TargetChoice ScorePolicyTargets(const std::string& answer, const std::vector<float>& rawLogits,
	const EntitySlots& slots, const std::vector<int>& candidateIds, const std::vector<bool>& candidateIsFeature)
{
	TargetChoice result;
	const bool featureOnly = answer == "reclaim" || answer == "resurrect";
	std::vector<float> logits = rawLogits;
	const int limit = std::min(static_cast<int>(logits.size()), policy::TARGETS);
	for (int slot = 0; slot < limit; ++slot) {
		if ((slot >= policy::MAX_UNITS) != featureOnly) {
			logits[slot] = policy::NEGATIVE;
		}
	}
	const std::vector<float> logProbabilities = LogSoftmax(logits);
	for (std::size_t index = 0; index < candidateIds.size(); ++index) {
		if (candidateIsFeature[index] != featureOnly) {
			continue;
		}
		const int slot = slots.TargetSlot(candidateIds[index], featureOnly);
		if (slot < 0 || slot >= static_cast<int>(logProbabilities.size()) || !std::isfinite(logProbabilities[slot])) {
			continue;
		}
		++result.seen;
		if (result.chosen < 0 || logProbabilities[slot] > result.bestLogProbability) {
			result.chosen = static_cast<int>(index);
			result.bestLogProbability = logProbabilities[slot];
		}
	}
	if (result.chosen >= 0) {
		result.rank = 1;
		for (float other : logProbabilities) {
			result.rank += std::isfinite(other) && other > result.bestLogProbability ? 1 : 0;
		}
		if (answer == "reclaim_unit" && result.rank != 1) {
			// own structures are reclaimed only when they are the policy's #1 unit target,
			// never as a spillover after an enemy, ally, mobile or out-of-reach unit was filtered out
			result.chosen = -1;
			result.rank = 0;
			result.bestLogProbability = 0.f;
		}
	}
	return result;
}

}  // namespace reason8

#endif  // REASON8_LIVE_ENTITIES_H

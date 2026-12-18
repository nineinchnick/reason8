/* Reason8: what the general's team saw of each enemy unit, apart from the
 * engine: the stretches it was in sight, the commanders where last seen, the
 * enemies a sighting counted, and each moving enemy's last place. The
 * controller reads the engine and hands this the facts, so the native tests
 * drive these rules as the controller does.
 *
 * GPL-2.0-or-later. */

#pragma once

#include "ArmyState.h"
#include "ControlInputs.h"

#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace reason8 {

/* The enemy's stretches of sight, the commanders, the counted and the places. */
class EnemySightings {
public:
	struct Stretch {
		int from = 0, until = 0;  // the frames it entered and left sight
		float x = 0.f, z = 0.f;   // where it entered it
		int defId = -1;
	};
	struct Commander {
		int lastSeen = 0;
		bool inSight = false;
		float x = 0.f, z = 0.f;
	};

	/* An enemy came into the team's sight at (x, z): its stretch of sight
	 * begins, and a commander is where it is seen. */
	void Entered(int enemyId, int frame, float x, float z, int defId, bool commander)
	{
		stretches[enemyId].push_back({frame, std::numeric_limits<int>::max(), x, z, defId});
		if (commander) {
			commanders[enemyId] = {frame, true, x, z};
		}
	}

	/* Whether the enemy's latest stretch of sight is still open. */
	bool InSight(int enemyId) const
	{
		const auto found = stretches.find(enemyId);
		return found != stretches.end() && !found->second.empty()
			&& found->second.back().until == std::numeric_limits<int>::max();
	}

	/* The enemy left the team's sight: a sighting may count it again when it
	 * comes back. */
	void Left(int enemyId, int frame)
	{
		if (InSight(enemyId)) {
			stretches[enemyId].back().until = frame;
		}
		const auto seen = commanders.find(enemyId);
		if (seen != commanders.end() && seen->second.inSight) {
			seen->second.inSight = false;
			seen->second.lastSeen = frame;
		}
		counted.erase(enemyId);
	}

	/* The team saw the enemy destroyed at `frame`: its place goes, and a
	 * commander the team saw die is not remembered (08_knowledge.sql's
	 * commander_cells). */
	void Destroyed(int unitId, int frame)
	{
		places.erase(unitId);
		const auto found = commanders.find(unitId);
		if (found != commanders.end() && found->second.lastSeen >= frame - 1) {
			commanders.erase(found);
		}
	}

	/* Whether a sighting counts the enemy now: once a stretch of sight. */
	bool CountSighting(int enemyId) { return counted.insert(enemyId).second; }

	bool Counted(int enemyId) const { return counted.contains(enemyId); }

	/* An enemy's place of a position line or snapshot while in sight or on
	 * radar, where the export placed it; a commander in sight is there too. */
	void Placed(int enemyId, const control::Sample& place)
	{
		places[enemyId] = place;
		const auto seen = commanders.find(enemyId);
		if (seen != commanders.end() && seen->second.inSight) {
			seen->second.x = place.x;
			seen->second.z = place.z;
		}
	}

	/* Where a remembered enemy stands in the general's view: one that moves
	 * where the export last placed it while the team saw it, when no later
	 * than it went out of sight and radar, others where the memory has it. */
	control::Sample Where(const EnemyMemory::Remembered& seen) const
	{
		const auto placed = places.find(seen.unitId);
		if (seen.moves && placed != places.end() && placed->second.frame <= seen.until) {
			return placed->second;
		}
		return {.frame = seen.until, .x = control::ExportPlace(seen.x), .z = control::ExportPlace(seen.z)};
	}

	std::unordered_map<int, std::vector<Stretch>>& Stretches() { return stretches; }
	const std::map<int, Commander>& Commanders() const { return commanders; }

private:
	std::unordered_map<int, std::vector<Stretch>> stretches;  // the enemy in sight lately
	std::map<int, Commander> commanders;  // seen and not seen dying, by id: in order
	std::unordered_set<int> counted;  // enemies in sight a sighting looked at
	std::unordered_map<int, control::Sample> places;
};

}  // namespace reason8

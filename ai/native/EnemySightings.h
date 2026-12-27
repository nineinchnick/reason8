/* Reason8: what the general's team saw of each enemy unit, apart from the
 * engine: the stretches it was in sight, the commanders where last seen, the
 * enemies seen destroyed, the enemies a sighting counted, and each moving
 * enemy's last place. The controller reads the engine and hands this the
 * facts, so the native tests drive these rules as the controller does.
 *
 * This class alone decides which units are the enemy the team knows of. Every
 * way in, the engine's events of sight and its listings, goes through Admits:
 * no unit inside its destruction window, none the team or its allies own. Every
 * way out, a destruction or a unit becoming the team's or an ally's, goes
 * through Gone, or through Unshown when the engine ends a unit's sight without
 * telling. The controller keeps no copy of these rules.
 *
 * GPL-2.0-or-later. */

#pragma once

#include "ArmyState.h"
#include "ControlInputs.h"
#include "LiveEntities.h"

#include <algorithm>
#include <limits>
#include <map>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace reason8 {

/* Why an enemy leaves what the team knows of the enemy. */
enum class Departure {
	destroyed,  // the team saw it destroyed
	friendly,   // the team or an ally owns it now: given, captured or received
};

/* The enemy's stretches of sight, the commanders, the destroyed, the counted
 * and the places. */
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

	/* Whether a unit the engine tells or lists as the enemy's at `frame` is
	 * one: not a unit the team saw destroyed within its window, as the
	 * training counts a unit until its destruction and the engine goes on
	 * telling and listing a dying one, and not one the team or its allies own
	 * now. */
	bool Admits(int unitId, int frame) const { return !destroyed.IsDying(unitId, frame) && !friendly.contains(unitId); }

	/* The units of an engine listing that Admits. The controller asks at the
	 * engine's frame here and at the state frame, one earlier, elsewhere: a
	 * record is dropped only a window after its own passed, so that no
	 * question about an earlier frame finds it gone. */
	std::vector<int> Admitted(std::vector<int> listed, int frame)
	{
		destroyed.Expire(frame - DYING_FRAMES);
		std::erase_if(listed, [this, frame](int unitId) { return !Admits(unitId, frame); });
		return listed;
	}

	/* An enemy came into the team's sight at (x, z): its stretch of sight
	 * begins, and a commander is where it is seen. False for a unit Admits
	 * refuses: the engine can tell a destroyed one coming into sight again
	 * while its death script runs, and the training counts it no more. A
	 * refused unit that stays in sight is Readmitted once Admits takes it. */
	bool Entered(int enemyId, int frame, float x, float z, int defId, bool commander)
	{
		if (!Admits(enemyId, frame)) {
			refused.insert(enemyId);
			return false;
		}
		refused.erase(enemyId);
		if (InSight(enemyId)) {
			// the engine resets sight on a change of owner: a unit given from one
			// enemy to another in sight comes into it again without leaving it
			stretches[enemyId].back().until = frame;
		}
		stretches[enemyId].push_back({frame, std::numeric_limits<int>::max(), x, z, defId});
		if (commander) {
			commanders[enemyId] = {frame, true, x, z};
		}
		return true;
	}

	/* Whether the enemy's latest stretch of sight is still open. */
	bool InSight(int enemyId) const
	{
		const auto found = stretches.find(enemyId);
		return found != stretches.end() && !found->second.empty()
			&& found->second.back().until == std::numeric_limits<int>::max();
	}

	/* The frame the enemy's open stretch of sight began: what the team read of
	 * the unit before then is not known now (enemy_positions in
	 * reason8/army/sql/general/02_army.sql). None while it is out of sight, and
	 * for one that never came into it because it was built there. */
	std::optional<int> InSightSince(int enemyId) const
	{
		if (!InSight(enemyId)) {
			return std::nullopt;
		}
		return stretches.at(enemyId).back().from;
	}

	/* Where the general's view has the enemy in sight at `stateFrame`: at its
	 * last position line since it came into sight, before the first where it
	 * came into it (enemy_positions). One that was built in sight came into it
	 * nowhere: all its lines count, and before the first it has no place here. */
	std::optional<control::Sample> PlaceInSight(int enemyId, int stateFrame, const control::PositionLog& positions) const
	{
		const int since = InSightSince(enemyId).value_or(0);
		if (const control::Sample* line = positions.Between(enemyId, since, stateFrame + 1); line != nullptr) {
			return *line;
		}
		if (!InSight(enemyId)) {
			return std::nullopt;
		}
		const Stretch& entered = stretches.at(enemyId).back();
		return control::Sample{.frame = entered.from, .x = entered.x, .z = entered.z};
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
		refused.erase(enemyId);
	}

	/* The enemies whose stretch of sight is open that the engine shows in
	 * sight no more (`shownInSight(unitId)` is false), by id: their stretch
	 * ends at `frame`, as for one that Left, up to the time between two looks
	 * late. The engine tells a unit's leaving sight, its destruction in sight
	 * and its coming to the team or an ally. It tells neither that it deleted
	 * a unit nor that a unit out of the team's sight changed hands among the
	 * enemy, when it sets the sight anew without a word: a unit that moved out
	 * of sight in that frame is gone untold. Nothing else ends such a stretch.
	 * The unit may live, so what the team saw of it stays. A unit that was
	 * destroyed before it came into sight and kept its health (EnemyUnits.h's
	 * InSightDestroyed tells it not) ends here too, when the engine deletes
	 * it. */
	template <typename ShownInSight>
	std::vector<int> Unshown(ShownInSight shownInSight, int frame)
	{
		std::vector<int> found;
		for (const auto& [unitId, seen] : stretches) {
			if (InSight(unitId) && !shownInSight(unitId)) {
				found.push_back(unitId);
			}
		}
		std::ranges::sort(found);
		for (const int unitId : found) {
			Left(unitId, frame);
		}
		return found;
	}

	/* The units Entered refused that Admits takes at `frame`, by id: a new unit
	 * under the id of one destroyed within the window, or one an ally lost to
	 * the enemy, that came into sight while refused. The engine tells their
	 * coming into sight only once, so the controller enters them when it looks
	 * at the enemy in sight. */
	std::vector<int> Readmitted(int frame) const
	{
		std::vector<int> found;
		for (const int unitId : refused) {
			if (Admits(unitId, frame)) {
				found.push_back(unitId);
			}
		}
		std::ranges::sort(found);
		return found;
	}

	/* The unit leaves what the team knows of the enemy at `frame`: its
	 * stretch of sight ends there, and what was seen before stays, so the
	 * enemy army of a moment ago still has it. The engine tells no leaving
	 * sight for a unit that dies in it, nor for one that changes hands. Its
	 * place and its sighting go. A commander the team saw die is not
	 * remembered (08_knowledge.sql's commander_ends); one that becomes the
	 * team's or an ally's is no enemy commander at all. The engine tells no
	 * destruction of a unit that left the team's sight and radar earlier in the
	 * same frame: such a commander is remembered, as one that got away. */
	void Gone(int unitId, int frame, Departure why)
	{
		Left(unitId, frame);
		places.erase(unitId);
		switch (why) {
			case Departure::destroyed: {
				destroyed.Destroyed(unitId, frame);
				const auto found = commanders.find(unitId);
				if (found != commanders.end() && found->second.lastSeen >= frame - 1) {
					commanders.erase(found);
				}
				break;
			}
			case Departure::friendly:
				friendly.insert(unitId);
				commanders.erase(unitId);
				break;
		}
	}

	/* The team's and its allies' units now, from a look at them: each one not
	 * yet known as theirs is Gone as friendly at `frame`, and a unit no longer
	 * theirs can be the enemy's again. Returns the units that became theirs. A
	 * gain the engine told (UnitChanged) is Gone at once; the look catches
	 * the rest within a second, so the stretch of such a unit can run up to a
	 * second past its change of hands. */
	template <typename Units>
	std::vector<int> Owned(const Units& units, int frame)
	{
		std::vector<int> gained;
		std::unordered_set<int> now;
		for (const int unitId : units) {
			now.insert(unitId);
			if (!friendly.contains(unitId)) {
				Gone(unitId, frame, Departure::friendly);
				gained.push_back(unitId);
			}
		}
		friendly = std::move(now);
		return gained;
	}

	/* A unit of the team's was given away or destroyed, or an ally's came into
	 * sight as the enemy's: its id can be the enemy's again before the next look. */
	void Disowned(int unitId) { friendly.erase(unitId); }

	/* Whether the last look or a gain since had the unit as the team's or an ally's. */
	bool IsFriendly(int unitId) const { return friendly.contains(unitId); }

	/* Whether a sighting counts the enemy now: once a stretch of sight, and
	 * only a unit Admits. */
	bool CountSighting(int enemyId, int frame)
	{
		return Admits(enemyId, frame) && counted.insert(enemyId).second;
	}

	bool Counted(int enemyId) const { return counted.contains(enemyId); }

	/* An enemy's place of a position line or snapshot while in sight or on
	 * radar, where the export placed it; a commander in sight is there too. */
	void Placed(int enemyId, const control::Sample& place)
	{
		if (!Admits(enemyId, place.frame)) {
			return;
		}
		places[enemyId] = place;
		const auto seen = commanders.find(enemyId);
		if (seen != commanders.end() && seen->second.inSight) {
			seen->second.x = place.x;
			seen->second.z = place.z;
		}
	}

	/* Where a remembered enemy stands in the general's view: one that moves
	 * where the export last placed it while the team saw it, when that was
	 * within its last contact, others where the memory has it. On radar alone a
	 * unit is placed every 5 s only, so a short contact can pass without a place
	 * of its own, and the one kept is from an earlier contact, perhaps far away. */
	control::Sample Where(const EnemyMemory::Remembered& seen) const
	{
		const auto placed = places.find(seen.unitId);
		if (seen.moves && placed != places.end()
			&& placed->second.frame >= seen.from && placed->second.frame <= seen.until) {
			return placed->second;
		}
		return {.frame = seen.until, .x = control::ExportPlace(seen.x), .z = control::ExportPlace(seen.z)};
	}

	std::unordered_map<int, std::vector<Stretch>>& Stretches() { return stretches; }
	const std::map<int, Commander>& Commanders() const { return commanders; }

private:
	std::unordered_map<int, std::vector<Stretch>> stretches;  // the enemy in sight lately
	std::map<int, Commander> commanders;  // seen and not seen dying, by id: in order
	DyingUnits destroyed;  // left out of every view, as the training counts a unit until its destruction
	std::unordered_set<int> friendly;  // the team's and its allies' units: no enemy's
	std::unordered_set<int> counted;  // enemies in sight a sighting looked at
	std::unordered_set<int> refused;  // in sight since Entered refused them
	std::unordered_map<int, control::Sample> places;
};

}  // namespace reason8

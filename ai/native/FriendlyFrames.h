/* Reason8: the construction frames of the team and its allies that the engine
 * leaves out of its friendly list.
 *
 * BAR makes a new frame neutral until shortly after 5% of it is built (gadget
 * "Prevent Nanoframe Blocking Hax", which looks every 15 frames), and an
 * aircraft until its plant has finished it ("AirPlantParents"). The engine's
 * friendly list has no neutral units (unit_IsFriendly in Recoil's
 * AICallback.cpp), so the player would not see what its side has just started.
 * The neutral list holds those frames, whatever the team has in sight, among
 * the enemy's and Gaia's units in sight or on radar. A unit on radar only has
 * no ally team there (-1), so it never passes for a friendly one.
 *
 * GPL-2.0-or-later. */

#ifndef REASON8_FRIENDLY_FRAMES_H
#define REASON8_FRIENDLY_FRAMES_H

#include "LiveEntities.h"

#include "ExternalAI/Interface/SSkirmishAICallback.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <span>
#include <vector>

namespace reason8 {

/* `storage` with room for every unit the game can have. The engine cuts a list
 * off at the size it is given, before we can drop what we do not want of it. */
inline std::span<int> RoomForAllUnits(const SSkirmishAICallback* engine, int ai, std::vector<int>& storage)
{
	storage.resize(static_cast<std::size_t>(std::max(engine->Unit_getMax(ai), 0)));
	return storage;
}

/* Whether a unit of the engine's neutral list is a frame of the ally team
 * `allyTeam`. Finished neutral units, such as walls, closed turrets and
 * crashing aircraft, are not. */
inline bool IsFriendlyFrame(const SSkirmishAICallback* engine, int ai, int unitId, int allyTeam)
{
	return engine->Unit_getAllyTeam(ai, unitId) == allyTeam && engine->Unit_isBeingBuilt(ai, unitId);
}

/* Moves the friendly frames among the first `listed` neutral units of `ids` to
 * its front, in their order; returns how many. */
inline int KeepFriendlyFrames(const SSkirmishAICallback* engine, int ai, std::span<int> ids, int listed)
{
	const int allyTeam = engine->Game_getMyAllyTeam(ai);
	const std::span<int> neutral = ids.first(listed);
	const auto dropped = std::ranges::remove_if(
		neutral, [&](int unitId) { return !IsFriendlyFrame(engine, ai, unitId, allyTeam); });
	return static_cast<int>(neutral.size() - dropped.size());
}

/* Likewise those still alive: the engine calls a frame that was destroyed
 * "being built" for as long as it lists it. */
inline int KeepLiving(const SSkirmishAICallback* engine, int ai, int frame, const DyingUnits& dying,
	std::span<int> ids, int listed)
{
	const std::span<int> units = ids.first(listed);
	const auto dropped = std::ranges::remove_if(units, [&](int unitId) {
		return !IsAliveFriendly(unitId, frame, engine->Unit_getHealth(ai, unitId), dying);
	});
	return static_cast<int>(units.size() - dropped.size());
}

/* The neutral frames of the team and its allies, into `ids`; returns how many. */
inline int NeutralFriendlyFrames(const SSkirmishAICallback* engine, int ai, std::span<int> ids)
{
	return KeepFriendlyFrames(engine, ai, ids, engine->getNeutralUnits(ai, ids.data(), std::ssize(ids)));
}

/* The engine's friendly units, then the neutral frames of the team and its
 * allies, into `ids`; returns how many. No unit is in both lists. Dead ones
 * are among them for as long as the engine lists them. */
inline int FriendlyUnitsAndFrames(const SSkirmishAICallback* engine, int ai, std::span<int> ids)
{
	const int friendly = engine->getFriendlyUnits(ai, ids.data(), std::ssize(ids));
	return friendly + NeutralFriendlyFrames(engine, ai, ids.subspan(friendly));
}

/* The living units of the team and its allies, frames just started among them. */
inline std::vector<int> LivingFriendlyUnitsAndFrames(const SSkirmishAICallback* engine, int ai, int frame,
	const DyingUnits& dying)
{
	std::vector<int> units;
	const std::span<int> ids = RoomForAllUnits(engine, ai, units);
	units.resize(KeepLiving(engine, ai, frame, dying, ids, FriendlyUnitsAndFrames(engine, ai, ids)));
	return units;
}

/* The living frames that an order to help build can name within `radius` of
 * `position` besides the engine's friendly units there, found as BARb's
 * GetFriendlyUnitsIn finds those: by the distance in height too. Into `ids`;
 * returns how many. */
inline int FramesToHelpIn(const SSkirmishAICallback* engine, int ai, float* position, float radius, int frame,
	const DyingUnits& dying, std::span<int> ids)
{
	constexpr bool SPHERICAL = true;
	const int listed = engine->getNeutralUnitsIn(ai, position, radius, SPHERICAL, ids.data(), std::ssize(ids));
	return KeepLiving(engine, ai, frame, dying, ids, KeepFriendlyFrames(engine, ai, ids, listed));
}

/* The living frames added to BARb's own list of friendly units
 * (FriendlyFrames.patch). From that list BARb keeps the ground around allied
 * structures free, and an order to help build looks its target up there.
 *
 * BARb's influence map counts every unit of the list with the full power of
 * its type, built or not. It leaves out the units that Has names, and so
 * counts the ones it always did. */
class FramesForBarb {
public:
	/* The frames as they are now; none unless the policy is `deciding`. */
	std::span<const int> Read(
		const SSkirmishAICallback* engine, int ai, bool deciding, int frame, const DyingUnits& dying)
	{
		count = 0;
		if (!deciding || engine == nullptr) {
			return {};
		}
		const std::span<int> ids = RoomForAllUnits(engine, ai, storage);
		count = KeepLiving(engine, ai, frame, dying, ids, NeutralFriendlyFrames(engine, ai, ids));
		std::ranges::sort(ids.first(count));
		return Frames();
	}

	/* Whether the last Read gave the unit. */
	bool Has(int unitId) const { return std::ranges::binary_search(Frames(), unitId); }

private:
	std::span<const int> Frames() const { return std::span(storage).first(count); }

	std::vector<int> storage;
	int count = 0;
};

}  // namespace reason8

#endif  // REASON8_FRIENDLY_FRAMES_H

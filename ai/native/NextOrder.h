/* Reason8 next order: the bot, as one player, decides the next order for a
 * builder that has nothing to do, as a person notices an idle builder and
 * gives it something to do (ADR 0007), and gives the engine's commands for it
 * itself (ADR 0008). For BARb's AngelScript scripts. GPL-2.0-or-later. */

#ifndef REASON8_NEXT_ORDER_H
#define REASON8_NEXT_ORDER_H

#include "OwnOrders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

class asIScriptEngine;
namespace circuit {
class CCircuitAI;
class CCircuitUnit;
class IUnitTask;
}

namespace reason8 {

/* A unit after its idle event, as the state export and `bot check` read it. */
struct Idle {
	int since;     // the frame of its idle event
	int busyFrom;  // the frame of the first order since, -1 for none

	void Ordered(int frame)
	{
		if (busyFrom < 0) {
			busyFrom = frame;
		}
	}

	/* Whether it is idle in the state before `frame`. */
	bool CountsAt(int frame) const { return since < frame && (busyFrom < 0 || busyFrom >= frame); }
};

/* A commander fires its D-gun while it carries out an order of ours, with
 * BARb's own action (CDGunAction), as on BARb's builder tasks. That action
 * gives the engine a manual fire without shift, which clears the unit's queue:
 * what is left of the order is given again once the shot is over. */
constexpr int MANUAL_FIRE_COMMAND_ID = 105;
/* CDGunAction lets a shot expire after 5 s. The engine clears the queue even
 * for a shot that reaches it too late to fire. */
constexpr int D_GUN_EXPIRES_FRAMES = 5 * 30;

/* Decoy commanders and other armed builders have a manual weapon too. */
inline bool FiresDGun(bool isCommander, bool hasDGun)
{
	return isCommander && hasDGun;
}

/* A command in a unit's queue, with its first parameters. */
struct QueuedCommand {
	int id = 0;
	int parameterCount = 0;
	std::array<float, 3> parameters{};
};

inline bool HasDGunQueued(const std::vector<QueuedCommand>& queued)
{
	return std::ranges::find(queued, MANUAL_FIRE_COMMAND_ID, &QueuedCommand::id) != queued.end();
}

inline bool IsQueuedAs(const OwnOrder& order, const QueuedCommand& queued, int unitLimit)
{
	if (queued.id == 0 || queued.id != order.commandId) {
		return false;
	}
	const auto& parameters = queued.parameters;
	switch (order.command) {
		case Command::BUILD:
			return queued.parameterCount == 3 && SiteCommand{queued.id, parameters[0], parameters[2]}.Matches(order);
		case Command::HELP_BUILD:
		case Command::REPAIR:
		case Command::RECLAIM_UNIT:
		case Command::GUARD:
			return queued.parameterCount == 1 && parameters[0] == order.targetId;
		case Command::RECLAIM:
		case Command::RESURRECT:
			return queued.parameterCount == 1 && parameters[0] == unitLimit + order.targetId;
		case Command::FIGHT:
		case Command::WAIT:
			break;
	}
	return false;
}

/* The first order of a batch still in its unit's queue (0 for `first`), none
 * when the queue holds none of them. */
inline std::optional<std::size_t> FirstOrderQueued(const OwnOrder& first, const std::vector<OwnOrder>& batch,
	const std::vector<QueuedCommand>& queued, int unitLimit)
{
	for (std::size_t position = 0; position <= batch.size(); ++position) {
		const OwnOrder& order = position == 0 ? first : batch[position - 1];
		if (std::ranges::any_of(queued, [&](const auto& command) { return IsQueuedAs(order, command, unitLimit); })) {
			return position;
		}
	}
	return std::nullopt;
}

/* The order of a batch at `position`, 0 for the first. */
inline const OwnOrder& OrderAt(const OwnOrder& first, const std::vector<OwnOrder>& batch, std::size_t position)
{
	return position == 0 ? first : batch[position - 1];
}

/* The order of a batch that its builder is on. */
struct OrderUnderWay {
	std::optional<std::size_t> position;  // none when the queue shows none of them
	int resurrected = -1;  // the unit a resurrection made, while the builder repairs it
};

/* The first order still in the queue, or the resurrection before it. The
 * engine puts a repair of the new unit in the place of a finished
 * resurrection's command: no order has that command, and the next order of the
 * batch, perhaps far away, would pass for the one the builder is on. */
inline OrderUnderWay CurrentOrderOf(const OwnOrder& first, const std::vector<OwnOrder>& batch,
	const std::vector<QueuedCommand>& queued, int unitLimit)
{
	const std::optional<std::size_t> firstQueued = FirstOrderQueued(first, batch, queued, unitLimit);
	const OrderUnderWay asQueued{.position = firstQueued};
	if (queued.empty() || queued.front().id != EngineCommandId(Command::REPAIR, 0) || queued.front().parameterCount != 1
		|| (firstQueued.has_value() && IsQueuedAs(OrderAt(first, batch, *firstQueued), queued.front(), unitLimit))) {
		return asQueued;
	}
	for (std::size_t before = firstQueued.value_or(batch.size() + 1); before > 0; --before) {
		if (OrderAt(first, batch, before - 1).command == Command::RESURRECT) {
			return {.position = before - 1, .resurrected = static_cast<int>(queued.front().parameters[0])};
		}
	}
	return asQueued;
}

/* The ground a structure stands on, in map units. */
struct Footprint {
	float x = 0.f;
	float z = 0.f;
	float halfX = 0.f;
	float halfZ = 0.f;
};

/* The footprint of a structure of `xSquares` by `zSquares` engine squares (8 map
 * units each) that faces `facing`: east and west turn it on its side. */
inline Footprint FootprintAt(float x, float z, int xSquares, int zSquares, int facing)
{
	const bool sideways = facing % 2 == 1;
	return {.x = x, .z = z, .halfX = 4.f * static_cast<float>(sideways ? zSquares : xSquares),
		.halfZ = 4.f * static_cast<float>(sideways ? xSquares : zSquares)};
}

/* Whether two footprints share ground. Side by side they do not. */
inline bool Overlap(const Footprint& one, const Footprint& other)
{
	return std::abs(one.x - other.x) < one.halfX + other.halfX && std::abs(one.z - other.z) < one.halfZ + other.halfZ;
}

/* Where a builder stands, and how far from there the middle of a structure can
 * be for it to work on it. */
struct BuildReach {
	float x = 0.f;
	float z = 0.f;
	float range = 0.f;

	bool Covers(float structureX, float structureZ) const
	{
		return std::hypot(structureX - x, structureZ - z) <= range;
	}
};

/* Whether a builder whose build command for the site `ordered` is still queued
 * can be at work on a structure of that type on `standing`. The engine lets it
 * join any unfinished one whose footprint overlaps the site's, a teammate's too
 * (CBuilder::StartBuild). It keeps the command until the structure is at full
 * health, so a finished one that was damaged is repaired first
 * (CBuilder::UpdateBuild). A builder that was not at work on a finished one
 * there loses its command at once, and cannot be mistaken for one that is.
 *
 * That its site is in range is not enough. The engine lets a builder join a
 * structure that lies just out of its range, and then does nothing, neither
 * building nor dropping the command (CBuilder::UpdateBuild). */
inline bool IsWorkedOnFrom(const BuildReach& builder, const Footprint& ordered, const Footprint& standing,
	bool isUnfinished, bool isDamaged)
{
	return (isUnfinished || isDamaged) && builder.Covers(standing.x, standing.z) && Overlap(ordered, standing);
}

/* What is seen of a builder and the place or target of an order of its batch. */
struct WorkSeen {
	bool inReach = false;       // near enough, with a margin, to be working on a target
	bool inBuildRange = false;  // where the engine lets it build at the site
	bool needsWork = false;     // a structure there that it reaches is unfinished or damaged (IsWorkedOnFrom)
	bool clearsSite = false;    // it reclaims a feature that stands on the site
};

/* Whether a builder works on `order`. Standing near is enough for a job: its
 * target is there, and reclaiming one shows nothing until it is over. For a
 * structure it is not: the engine can refuse to start it without dropping the
 * command. A frame in range counts although it does not grow: the builder
 * waits for metal or energy. */
inline bool WorksOn(const OwnOrder& order, const WorkSeen& seen)
{
	if (!order.IsStructure()) {
		return seen.inReach;
	}
	return seen.clearsSite || (seen.needsWork && seen.inBuildRange);
}

/* Whether a builder works on the order it is on, `current` by CurrentOrderOf.
 * One it only happens to stand near while an earlier one is stuck does not
 * count. When its queue shows none of them, as when the game's Lua has moved
 * a site, any may be the one. */
template <typename See>
bool WorksOnCurrentOrder(const OwnOrder& first, const std::vector<OwnOrder>& batch, const OrderUnderWay& current,
	See&& see)
{
	const auto works = [&](const OwnOrder& order) { return WorksOn(order, see(order)); };
	if (current.position.has_value()) {
		return works(OrderAt(first, batch, *current.position));
	}
	return works(first) || std::ranges::any_of(batch, works);
}

/* A builder this far from where it got stuck is out of what held it: as far as
 * a unit has to get from its factory (FactoryExit.h), about 400 map units. */
constexpr float OUT_DISTANCE = SQUARES_OUT * EXIT_SQUARE_SIZE;
/* A place a builder got stuck on, and that it got stuck on the way at all, is
 * forgotten after this long, 4 min of game time: what was in its way may be
 * gone. One that is still walled in then costs one order of STUCK_FRAMES to
 * find out again. */
constexpr int STUCK_MEMORY_FRAMES = 8 * REFUSED_FRAMES;
/* Orders this close to each other are for the same place: one square of the
 * build grid. */
constexpr float SAME_PLACE_DISTANCE = 16.f;
/* A builder is walled in when the engine finds it no way to OUT_DISTANCE from
 * where it stands towards any of this many points around it. The first way out
 * ends the search. */
constexpr int WAYS_OUT_TRIED = 8;
/* Those points are twice as far away as it has to get: a nearer one could
 * itself lie behind the wall that is in the way. */
constexpr float WAY_OUT_GOAL_DISTANCE = 2.f * OUT_DISTANCE;
/* The most of those paths looked for in one frame, by all of a player's
 * builders together: half of one builder's, so that no frame does more however
 * many are walled in. A builder whose search is cut short waits a second for
 * the rest, against the 5 s between two decisions of one with nothing to do. */
constexpr int PATHS_PER_FRAME = WAYS_OUT_TRIED / 2;
/* A search goes on where it was cut short for this long: structures come and
 * go, and so do the ways between them. */
constexpr int WAY_OUT_SEARCH_FRAMES = NOTHING_WAIT_FRAMES;

/* How long a builder is taken for walled in after it got stuck on the way to
 * its work for the `times`-th time at one spot, though the engine finds it a
 * way out: not after the first time, when other work may do, then for
 * REFUSED_FRAMES, twice as long each time. */
inline int WalledInFrames(int times)
{
	if (times < 2) {
		return 0;
	}
	int frames = REFUSED_FRAMES;
	for (int time = 2; time < times && frames < STUCK_MEMORY_FRAMES; ++time) {
		frames *= 2;
	}
	return std::min(frames, STUCK_MEMORY_FRAMES);
}

/* A place on the map. */
struct MapPoint {
	float x = 0.f;
	float z = 0.f;

	bool IsWithin(float distance, const MapPoint& other) const
	{
		const float dx = x - other.x;
		const float dz = z - other.z;
		return dx * dx + dz * dz < distance * distance;
	}
};

/* A path to look for from a builder that got stuck: to within `radius` of
 * `goal`. */
struct WayOut {
	MapPoint goal;
	float radius = 0.f;
};
using WaysOut = std::array<WayOut, WAYS_OUT_TRIED>;

/* The ways out of `from`, in the order to try them. `onMap(point)` is the
 * nearest point on the map; `groundLeadsTo(way)` tells whether the ground alone,
 * without the structures on it, lets the builder take that way.
 *
 * The engine sets no limit to how many nodes a search for an AI goes through,
 * and one path took up to 145 ms. The radius lets the search end once it is
 * near enough to the goal, and a path that ends there is OUT_DISTANCE away. That
 * makes searches cheaper (16 ms at most over the same 4,966 queries) but bounds
 * neither where they end nor what they cost: one that never gets within the
 * radius still goes through all the ground the builder can get to. So the ways
 * that the ground keeps from getting that far come last: a builder that is not
 * walled in seldom needs them, and for one that is there is little ground to go
 * through. */
template <typename OnMap, typename GroundLeadsTo>
WaysOut WaysOutFrom(const MapPoint& from, OnMap&& onMap, GroundLeadsTo&& groundLeadsTo)
{
	WaysOut ways;
	for (int way = 0; way < WAYS_OUT_TRIED; ++way) {
		const float angle = 6.2831853f * static_cast<float>(way) / WAYS_OUT_TRIED;
		const MapPoint goal = onMap(MapPoint{from.x + WAY_OUT_GOAL_DISTANCE * std::cos(angle),
			from.z + WAY_OUT_GOAL_DISTANCE * std::sin(angle)});
		// one square less than what is left: the end must not fall short of OUT_DISTANCE
		const float left = std::hypot(goal.x - from.x, goal.z - from.z) - OUT_DISTANCE - EXIT_SQUARE_SIZE;
		ways[way] = {.goal = goal, .radius = std::max(left, 0.f)};
	}
	std::ranges::stable_partition(ways, [&](const WayOut& way) { return way.radius > 0.f && groundLeadsTo(way); });
	return ways;
}

/* The size of a unit that moves, and of the map it is on, in engine squares. */
struct UnitGround {
	int xSquares = 0;
	int zSquares = 0;
	int mapXSquares = 0;
	int mapZSquares = 0;

	/* The squares the engine marks as taken by the unit at `place`: around the
	 * corner of the square it is in, moved to lie on the map at its edges
	 * (CSolidObject::GetMapPosStatic). */
	Footprint At(const MapPoint& place) const
	{
		return FootprintAt(Middle(place.x, xSquares, mapXSquares), Middle(place.z, zSquares, mapZSquares), xSquares,
			zSquares, 0);
	}

private:
	static float Middle(float place, int squares, int mapSquares)
	{
		const int square = static_cast<int>(place / EXIT_SQUARE_SIZE);
		const int first = std::clamp(square - squares / 2, 0, std::max(mapSquares - squares, 0));
		return EXIT_SQUARE_SIZE * (static_cast<float>(first) + 0.5f * static_cast<float>(squares));
	}
};

/* Where a builder can be given work: anywhere, unless it got stuck. */
struct WorkArea {
	std::vector<MapPoint> refused{};   // it got stuck on orders there
	float refusedRadius = 0.f;
	std::vector<MapPoint> standing{};  // the places it can get to, when it is walled in
	float buildDistance = 0.f;
	/* False when the paths of the frame ran out before it was clear whether the
	 * builder is walled in: not to be given work until it is. */
	bool isKnown = true;
	UnitGround ground{};  // what the builder itself takes up
	/* Every place on the engine's paths from a builder that they show to be
	 * walled in, one square apart, its own first. Empty when there is a way out,
	 * and when no path was looked for: then nothing is known of where it can go. */
	std::vector<MapPoint> steps{};

	bool IsLimited() const { return !refused.empty(); }
	bool IsWalledIn() const { return !standing.empty(); }

	/* Whether it gets near enough to `place` to work on something of `radius`. */
	bool Reaches(const MapPoint& place, float radius) const
	{
		return !IsWalledIn() || AnyReaches(standing, place, radius);
	}

	/* Likewise to start a structure there, which it can do from any place on
	 * its way. */
	bool ReachesToStart(const MapPoint& place, float radius) const
	{
		return steps.empty() ? Reaches(place, radius) : AnyReaches(steps, place, radius);
	}

	/* Whether it can be given work on something of `radius` at `place`. */
	bool Allows(const MapPoint& place, float radius) const
	{
		return !IsRefused(place) && Reaches(place, radius);
	}

	/* Whether it can be told to start a structure of `radius`, ordered at `place`,
	 * that will stand on `site`. The engine starts none while a unit stands on
	 * the site, its builder too: it asks the builder to step aside and tries
	 * again (CBuilderCAI::ExecuteBuildCmd). One that is walled in needs a place
	 * to step to that is off the site and still in reach of it. */
	bool AllowsStart(const MapPoint& place, const Footprint& site, float radius) const
	{
		if (steps.empty()) {
			return Allows(place, radius);
		}
		return !IsRefused(place) && std::ranges::any_of(steps, [&](const MapPoint& step) {
			return ReachesFrom(step, {site.x, site.z}, radius) && !Overlap(ground.At(step), site);
		});
	}

private:
	bool IsRefused(const MapPoint& place) const
	{
		return std::ranges::any_of(refused, [&](const MapPoint& stuckOn) {
			return place.IsWithin(refusedRadius, stuckOn);
		});
	}

	bool AnyReaches(const std::vector<MapPoint>& places, const MapPoint& work, float radius) const
	{
		return std::ranges::any_of(places, [&](const MapPoint& from) { return ReachesFrom(from, work, radius); });
	}

	bool ReachesFrom(const MapPoint& from, const MapPoint& work, float radius) const
	{
		return WithinWorkReach(from.x, from.z, work.x, work.z, buildDistance, radius, 0.f);
	}
};

/* Adds the places on the straight line from `from` to `to`, no more than one
 * engine square apart: `to` among them, `from` not. */
inline void AddSteps(const MapPoint& from, const MapPoint& to, std::vector<MapPoint>& steps)
{
	const float distance = std::hypot(to.x - from.x, to.z - from.z);
	const int count = std::max(static_cast<int>(std::ceil(distance / EXIT_SQUARE_SIZE)), 1);
	for (int step = 1; step <= count; ++step) {
		const float share = static_cast<float>(step) / static_cast<float>(count);
		steps.push_back({std::lerp(from.x, to.x, share), std::lerp(from.z, to.z, share)});
	}
}

/* Whether a builder at `at` helps build the structure of `radius` under
 * construction at `frame`, which it does from up to `helpDistance` away. */
inline bool HelpsBuild(const WorkArea& area, const MapPoint& at, const MapPoint& frame, float radius,
	float helpDistance)
{
	return !(helpDistance < std::hypot(at.x - frame.x, at.z - frame.z)) && area.Allows(frame, radius);
}

/* A place whose build the engine refused, or that a builder got stuck on, is not
 * tried again within this. */
constexpr float REFUSED_PLACE_RADIUS = 48.f;
/* How far from the centre of a cell the site found in it can be: BARb's site
 * finder looks one square of 16 map units further than the one the centre is
 * in, along each axis. */
constexpr float CELL_SITE_EXTENT = 2.f * 16.f * 1.4142135f;

/* Whether `order` for a structure of `radius` can be given at `place`, to stand
 * on `site`: not near a place refused for it, and where its builder can start it. */
inline bool AllowsSite(const OwnOrder& order, const WorkArea& area, const MapPoint& place, const Footprint& site,
	float radius)
{
	return !RefusedNear(order, place.x, place.z, REFUSED_PLACE_RADIUS) && area.AllowsStart(place, site, radius);
}

/* How a search of an order's ranked cells went. */
struct CellSearch {
	std::optional<std::size_t> found{};  // the rank of the cell a site was found in
	int failed = 0;                      // the cells searched without finding one
};

/* The first of the order's ranked cells where `findSite(cell)` finds a site for
 * a structure of `radius`, among the `limit` best that its builder reaches. A
 * cell near a refused place is searched too: it can hold a site far enough from
 * that place, which AllowsSite tells. */
template <typename FindSite>
CellSearch SearchRankedCells(const OwnOrder& order, const WorkArea& area, float radius, int limit,
	FindSite&& findSite)
{
	CellSearch search;
	for (std::size_t rank = 0; rank < order.ranked.size() && search.failed < limit; ++rank) {
		const RankedPlace& cell = order.ranked[rank];
		if (!area.ReachesToStart({cell.x, cell.z}, radius + CELL_SITE_EXTENT)) {
			continue;
		}
		if (findSite(cell)) {
			search.found = rank;
			return search;
		}
		++search.failed;
	}
	return search;
}

/* The builders whose orders ended stuck, each until it gets OUT_DISTANCE away
 * from the spot. BARb's terrain knows no structures, so a builder behind a row
 * of them is offered the same places again and again. */
class StuckBuilders {
public:
	/* A builder that is to be given work. */
	struct Builder {
		int unitId = -1;
		MapPoint at;
		float buildDistance = 0.f;
		bool flies = false;  // nothing walls it in
		UnitGround ground{};
	};

	explicit StuckBuilders(float refusedRadius) : refusedRadius(refusedRadius) {}

	/* The builder at `at` got stuck on an order to work at `work`, `arrived`
	 * when it had come within reach of it: then nothing was in its way. */
	void GotStuck(int unitId, const MapPoint& at, const MapPoint& work, bool arrived, int frame)
	{
		Stay* known = Find(unitId, at, frame);
		if (known == nullptr) {
			known = &stays[unitId];
			known->spot = at;
		}
		Stay& stay = *known;
		stay.areaFrame.reset();
		stay.search = {};
		std::erase_if(stay.failures, [&](const Failure& failure) {
			return failure.work.IsWithin(SAME_PLACE_DISTANCE, work);
		});
		stay.failures.push_back({.work = work, .until = frame + STUCK_MEMORY_FRAMES});
		if (arrived) {
			return;
		}
		++stay.timesOnTheWay;
		stay.onTheWayUntil = frame + STUCK_MEMORY_FRAMES;
		stay.walledInUntil = frame + WalledInFrames(stay.timesOnTheWay);
	}

	/* The builder is gone, or its id is another unit's: what was known of it goes
	 * with it, the area worked out this frame too. */
	void Forget(int unitId) { stays.erase(unitId); }

	/* Where the builder can be given work, when it takes no search: it did not
	 * get stuck, or it was worked out this frame. Null otherwise. */
	const WorkArea* KnownArea(int unitId, int frame) const
	{
		const auto found = stays.find(unitId);
		if (found == stays.end()) {
			return &anywhere;
		}
		return found->second.areaFrame == frame ? &found->second.area : nullptr;
	}

	/* Where the builder can be given work. `waysFrom(from)` gives the ways out
	 * of `from` in the order to try them, asked for once a search, and
	 * `pathAlong(from, way)` the places the engine's path along one of them goes
	 * through, up to its end, none when there is no path. Valid until the builder is forgotten or gets stuck
	 * again, or the next frame. */
	template <typename WaysFrom, typename PathAlong>
	const WorkArea& AreaOf(const Builder& builder, int frame, WaysFrom&& waysFrom, PathAlong&& pathAlong)
	{
		Stay* stay = Find(builder.unitId, builder.at, frame);
		if (stay == nullptr) {
			return anywhere;
		}
		WorkArea& area = stay->area;
		if (stay->areaFrame == frame) {
			return area;
		}
		stay->areaFrame = frame;
		area = {.refusedRadius = refusedRadius, .buildDistance = builder.buildDistance, .ground = builder.ground};
		std::ranges::transform(stay->failures, std::back_inserter(area.refused), &Failure::work);
		if (builder.flies) {
			return area;
		}
		if (frame < stay->walledInUntil) {
			area.standing.assign(1, builder.at);
			return area;
		}
		area.isKnown = SearchWayOut(stay->search, builder.at, frame, waysFrom, pathAlong);
		if (area.isKnown) {
			area.standing = std::move(stay->search.places);
			area.steps = std::move(stay->search.steps);
			stay->search = {};
		}
		return area;
	}

private:
	struct Failure {
		MapPoint work;  // the place of an order it got stuck on
		int until = 0;  // when it is forgotten
	};

	/* The search for a way out, over as many frames as it takes. */
	struct WayOutSearch {
		MapPoint from;
		int began = 0;
		WaysOut ways{};
		int tried = 0;
		std::vector<MapPoint> places{};  // it gets to these; none left once there is a way out
		std::vector<MapPoint> steps{};   // on the way to them, likewise
	};

	struct Stay {
		MapPoint spot;  // where it first got stuck
		std::vector<Failure> failures{};
		int timesOnTheWay = 0;  // it got stuck out of reach of its work
		int onTheWayUntil = 0;  // when they are forgotten
		int walledInUntil = 0;  // taken for walled in whatever the engine's paths say
		WayOutSearch search;
		WorkArea area;  // worked out at `areaFrame`
		std::optional<int> areaFrame;
	};

	/* What is known of the builder, now at `at`; null when it did not get stuck
	 * here lately. */
	Stay* Find(int unitId, const MapPoint& at, int frame)
	{
		const auto found = stays.find(unitId);
		if (found == stays.end()) {
			return nullptr;
		}
		Stay& stay = found->second;
		std::erase_if(stay.failures, [&](const Failure& failure) { return frame >= failure.until; });
		if (frame >= stay.onTheWayUntil) {
			stay.timesOnTheWay = 0;
		}
		if (stay.failures.empty() || !at.IsWithin(OUT_DISTANCE, stay.spot)) {
			stays.erase(found);
			return nullptr;
		}
		return &stay;
	}

	/* Goes on with the search; false when the paths of this frame run out before
	 * it is over. A search that is over leaves in `places` those a walled in
	 * builder gets to, its own among them, and none when there is a way out. */
	template <typename WaysFrom, typename PathAlong>
	bool SearchWayOut(WayOutSearch& search, const MapPoint& at, int frame, WaysFrom&& waysFrom, PathAlong&& pathAlong)
	{
		if (search.tried == 0 || !at.IsWithin(STUCK_DISTANCE, search.from) || frame - search.began > WAY_OUT_SEARCH_FRAMES) {
			search = {.from = at, .began = frame, .places = {at}, .steps = {at}};
		}
		while (search.tried < WAYS_OUT_TRIED) {
			if (!TakePath(frame)) {
				return false;
			}
			if (search.tried == 0) {
				search.ways = waysFrom(search.from);
			}
			const std::vector<MapPoint> path = pathAlong(search.from, search.ways[search.tried]);
			++search.tried;
			if (path.empty()) {
				continue;
			}
			if (!path.back().IsWithin(OUT_DISTANCE, search.from)) {
				search.places.clear();
				search.steps.clear();
				return true;
			}
			search.places.push_back(path.back());
			MapPoint before = search.from;
			for (const MapPoint& waypoint : path) {
				AddSteps(before, waypoint, search.steps);
				before = waypoint;
			}
		}
		return true;
	}

	bool TakePath(int frame)
	{
		if (frame != pathsFrame) {
			pathsFrame = frame;
			paths = 0;
		}
		if (paths == PATHS_PER_FRAME) {
			return false;
		}
		++paths;
		return true;
	}

	float refusedRadius;
	std::unordered_map<int, Stay> stays;  // by builder
	WorkArea anywhere;
	int pathsFrame = -1;
	int paths = 0;  // looked for in that frame, for all builders
};

/* Whether a commander on `order` may look for a D-gun target. A shot replaces
 * the commands the governor still holds for the unit and those on their way,
 * so it waits until the order's own were seen in the queue. */
inline bool MayDGun(const OwnOrder& order, std::optional<std::size_t> firstQueued, bool dGunQueued, bool held)
{
	if (dGunQueued || held) {
		return false;
	}
	return order.command == Command::WAIT || (order.arrived && firstQueued.has_value());
}

/* How far a commander looks for a D-gun target during one order. */
enum class DGunReach {
	SIGHT,   // it walks up to an enemy it sees
	WEAPON,  // only to one in the weapon's range
	NONE,
};

/* The reach after a shot that took the queue. An enemy the commander cannot
 * get to stays in sight: without a limit, it would leave its work for it again
 * and again until each shot expires. */
inline DGunReach ReachAfterShot(DGunReach reach, bool wentOff)
{
	if (wentOff) {
		return DGunReach::SIGHT;
	}
	return reach == DGunReach::SIGHT ? DGunReach::WEAPON : DGunReach::NONE;
}

/* What the engine tells of a job's target. */
struct JobTarget {
	bool exists = false;
	bool ofTeam = false;
	bool beingBuilt = false;
	bool damaged = false;
	bool resurrectable = false;
};

/* Whether a job is still to be done, as when its target was a candidate
 * (JobTargets): the engine takes orders for targets that need nothing any more. */
inline bool IsJobLeft(Command command, const JobTarget& target)
{
	switch (command) {
		case Command::HELP_BUILD: return target.exists && target.beingBuilt;
		case Command::REPAIR: return target.exists && !target.beingBuilt && target.damaged;
		case Command::RECLAIM_UNIT:
		case Command::GUARD: return target.exists && target.ofTeam;
		case Command::RECLAIM: return target.exists;
		case Command::RESURRECT: return target.exists && target.resurrectable;
		case Command::BUILD:
		case Command::FIGHT:
		case Command::WAIT: return true;  // no target
	}
	return true;
}

/* One D-gun shot fired in the middle of an order, from the command given to
 * its end. */
class DGunShot {
public:
	enum class Step {
		NOTHING,
		WITHDRAW,    // the governor held it until it expired: take it back
		GIVE_AGAIN,  // it is over and cleared the queue
	};

	/* What is seen of the commander at one frame. */
	struct Seen {
		int frame = 0;
		bool held = false;       // the governor holds a command of it
		bool queued = false;     // the shot is in its queue
		bool reloading = false;  // the D-gun went off a moment ago
		std::optional<std::size_t> firstQueued = std::nullopt;  // the first order still in its queue
	};

	void Fired(int frame, std::size_t firstQueued)
	{
		*this = {};
		state = State::ON_ITS_WAY;
		firedFrame = frame;
		firstLeft = firstQueued;
	}

	/* The engine finished a manual fire of the unit, perhaps within the frame
	 * it arrived in. */
	void Finished(int frame)
	{
		if (state == State::ON_ITS_WAY) {
			Cleared(frame);
		}
	}

	bool Active() const { return state != State::NONE; }
	bool OnItsWay() const { return state == State::ON_ITS_WAY; }
	/* The engine took the shot: until the order is given again, an empty queue
	 * says nothing of the order. */
	bool ClearedQueue() const { return state == State::CLEARED_QUEUE; }
	/* Whether the ends of `order` wait for the shot. A wait has no command that
	 * replaces a shot still on its way, so it lasts until the shot is over. */
	bool Suspends(const OwnOrder& order) const
	{
		return ClearedQueue() || (Active() && order.command == Command::WAIT);
	}
	int ClearedFrame() const { return clearedFrame; }
	bool WentOff() const { return wentOff; }
	std::size_t FirstLeft() const { return firstLeft; }

	/* Called at every frame while Active. */
	Step Follow(const Seen& seen)
	{
		wentOff = wentOff || seen.reloading;
		if (seen.queued) {
			if (state == State::ON_ITS_WAY) {
				Cleared(seen.frame);
			}
			return Step::NOTHING;
		}
		if (state == State::CLEARED_QUEUE) {
			state = State::NONE;
			return Step::GIVE_AGAIN;
		}
		firstLeft = seen.firstQueued.value_or(firstLeft);  // the unit works on until the shot arrives
		if (seen.held) {
			return seen.frame - firedFrame < D_GUN_EXPIRES_FRAMES ? Step::NOTHING : Step::WITHDRAW;
		}
		if (letGoFrame < 0) {
			letGoFrame = seen.frame;
		}
		if (seen.frame - letGoFrame >= LOST_FRAMES) {
			state = State::NONE;  // the engine refused it, its target gone: the queue is as it was
		}
		return Step::NOTHING;
	}

private:
	enum class State { NONE, ON_ITS_WAY, CLEARED_QUEUE };

	void Cleared(int frame)
	{
		state = State::CLEARED_QUEUE;
		clearedFrame = frame;
	}

	State state = State::NONE;
	int firedFrame = 0;
	int letGoFrame = -1;
	int clearedFrame = 0;
	bool wentOff = false;
	std::size_t firstLeft = 0;
};

/* A shot that is over is no progress of the order it interrupted, nor is the
 * way the commander, now at (x, z), walked for it: the time without progress
 * goes on from where it stood when the shot took the queue. */
inline void LeaveOutShot(OwnOrder& order, const DGunShot& shot, int frame, float x, float z)
{
	order.progressFrame += frame - shot.ClearedFrame();
	order.lastX = x;
	order.lastZ = z;
}

/* Whether the bot stops the builder of an `order` that ended so: it still has
 * the order's command, unless the order was a wait, which has none. */
inline bool StopsBuilder(const OwnOrder& order, End end)
{
	return order.command != Command::WAIT
		&& (end == End::STUCK || end == End::TIMED_OUT || end == End::NOT_NEEDED);
}

/* Ends what an order's commands do to its builder: `withdraw` takes back the
 * orders the governor holds for it, `stop` gives it a stop. A held stop would
 * be withdrawn as well, so it comes second.
 *
 * Every end withdraws what the order gave. What comes next may give no command
 * for seconds (BARb's retreat looks for a path first, a wait has none), and
 * until then nothing replaces a held order: it would go out and send the
 * builder back to work.
 *
 * An order that gave no command, neither its own (`commandsSent`) nor a shot,
 * replaced nothing: what is held is the stop of an order before it, which the
 * builder still needs. */
template <typename Withdraw, typename Stop>
void EndCommands(const OwnOrder& order, bool commandsSent, const DGunShot& shot, End end, Withdraw withdraw, Stop stop)
{
	if (commandsSent || shot.OnItsWay()) {
		withdraw();
	}
	if (StopsBuilder(order, end)) {
		stop();
	}
}

/* The units an ended order counts towards the player's next reaction delay.
 * An order that ended at once took none of the player's attention: a job that
 * found nothing to do counts only the structures its batch finished. */
inline int AttentionUsed(const OwnOrder& first, const std::vector<OwnOrder>& batch, End end, int finishedSites,
	bool endedAtOnce)
{
	return endedAtOnce ? finishedSites : ReactionUnits(first, batch, end, finishedSites);
}

/* Registers, for the scripts of one AI, the global functions
 *
 *   bool Reason8ModelOrders()
 *       whether the model decides the next order for each idle builder for
 *       the whole game: whenever the AI's folder has the policy and it can
 *       be read; without it BARb decides
 *   IUnitTask@ Reason8GiveOrder(CCircuitUnit@ builder)
 *       consults the model (Model.h) about the idle builder or factory,
 *       masks, holds back the answers it could not carry out lately and
 *       chooses (Choice.h, OrderBook.h); chooses the place or target among
 *       those the game allows (PlacesAndTargets.h), drawing the choice again
 *       without an order that cannot be given; and returns the task that
 *       gives the engine's commands for it and follows it to its end
 *       (OwnOrders.h). The task is of BARb's player-controlled type, so
 *       BARb's managers leave the unit alone until the order ends; then the
 *       unit is idle in its manager again. When no answer reaches the
 *       threshold for the first order, the library can try answers in
 *       rank order before making the unit wait. For a later order this
 *       ends the batch. When the model has no answers for the unit, the
 *       function returns null and BARb decides for it
 *   void Reason8UsualSpot(float x, float z)
 *       a metal spot players of the AI's map and position usually take, in
 *       their order: extractors go there first
 *   void Reason8BarbOrdered(CCircuitUnit@ builder, IUnitTask@ task)
 *       BARb gave a unit the model has no answers for `task`: an order of the
 *       bot for the model's order history all the same, unless the unit keeps
 *       the task it is on
 *   void Reason8SetStart(const string& in position, const string& in role)
 *       the team's start position and its role, for the model's inputs
 *   void Reason8Seat(const string& in position, float x, float z, const string& in role)
 *       a start position of the AI's map and its role: the seats of the team,
 *       for sharing second-tier builders (SharingLive.h)
 *
 * The model is the neural policy (Policy.h, ADR 0006, ADR 0008), read from
 * reason8/policy.r8onnx in the AI's folder when the AI starts: it decides
 * the answer, its target, metal spot or place and facing, and whether another
 * order of the batch follows, from the decision table's inputs and the units,
 * features and metal spots the team has (LiveEntities.h). Without a readable
 * policy the library logs why and leaves every order to BARb. Every line goes
 * to the engine log with the prefix "Reason8 next order: team <id>: ". */
void RegisterNextOrder(asIScriptEngine* engine, circuit::CCircuitAI* circuit);

/* Frees the orders and the model of an AI. Called after the AI is deleted, whose
 * scripts are bound to them, and before ReleaseGovernor. */
void ReleaseNextOrder(int skirmishAIId);

/* Called on every frame of an AI before it handles it: the economy the model's
 * inputs read is that of the last whole second, as the state export has it. */
void NextOrderUpdate(int skirmishAIId, int frame);

/* Called with every idle event of an AI's own units: the idle build power of
 * the model's inputs. */
void NextOrderUnitIdle(int skirmishAIId, int unitId);

/* Called with every command-finished event of an AI's own units, before the
 * AI handles it, with the event's topic of the command: the command of an
 * order was with its unit. */
void NextOrderCommandFinished(int skirmishAIId, int unitId, int commandTopic);

/* Called with every unit-created event of an AI: what a build order of the
 * bot's started. */
void NextOrderUnitCreated(int skirmishAIId, int unitId, int builderId);

/* Finish the exact structure started at a planned site. A move requested by
 * BARb or a player only interrupts construction if it replaces the queue. */
void NextOrderUnitFinished(int skirmishAIId, int unitId);
/* True for a construction batch, including when a stale failure must be
 * ignored. Only unrelated tasks may use BARb's queue-replacing move. */
bool NextOrderRecoverBuild(int skirmishAIId, int unitId, float x, float y, float z, int deadline);
void NextOrderPlayerCommand(int skirmishAIId, int unitId, int topic);

/* Called with every unit-captured event of an AI, before the AI handles it:
 * the engine is moving one of its units to another team, given away or
 * captured, and the order of the unit ends as given, not destroyed. */
void NextOrderUnitCaptured(int skirmishAIId, int unitId);

/* Called with every unit-given event of an AI, before the AI handles it: a unit
 * is the team's now (`own`), or an ally's that was the enemy's. */
void NextOrderUnitGiven(int skirmishAIId, int unitId, bool own);

/* Called with every unit-destroyed event of an AI, before the AI handles it:
 * the engine keeps listing a destroyed unit while its death script runs. */
void NextOrderUnitDestroyed(int skirmishAIId, int unitId);

/* Called with every enemy-destroyed event of an AI, before the AI handles it:
 * the engine keeps listing a destroyed enemy while its death script runs. */
void NextOrderEnemyDestroyed(int skirmishAIId, int enemyId);

/* Called when an enemy enters or leaves the AI's ally team's sight: tracks
 * spotted enemy extractors on metal spots even after they leave sight. */
void NextOrderEnemyEnterLOS(int skirmishAIId, int enemyId);
void NextOrderEnemyLeaveLOS(int skirmishAIId, int enemyId);

namespace retreat {
class WorkerMoves;
}
retreat::WorkerMoves* NextOrderWorkers(int skirmishAIId);
bool LearnedWorkerRetreat(int skirmishAIId, circuit::CCircuitUnit* unit);
bool WorkerMoveFailed(int skirmishAIId, int unitId);

/* The frames of the team and its allies that the engine's friendly list leaves
 * out (FriendlyFrames.h), for BARb's own list of friendly units; valid until
 * the next call. None while the model does not decide: BARb, and BARbLimited
 * with it, then plays on the list it always had. */
std::span<const int> NextOrderFriendlyFrames(int skirmishAIId);

/* Whether that last list has the unit, for BARb's influence map to leave out. */
bool NextOrderAddedFrame(int skirmishAIId, int unitId);

}  // namespace reason8

#endif  // REASON8_NEXT_ORDER_H

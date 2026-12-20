/* Reason8 own orders: the commands the bot gives its builders and factories
 * itself (ADR 0008), and what it has to keep track of to give them, without
 * the engine. GPL-2.0-or-later.
 *
 * BARb's builder and factory managers used to do this silently: retry a site
 * the engine refused, notice a dead target, keep two builders off one job,
 * free a builder that got stuck. With the commands our own, each is handled
 * here: an order ends when its builder is idle again, when it makes no
 * progress for STUCK_FRAMES, or when a guard has lasted GUARD_FRAMES or its
 * factory is no longer the bottleneck (FactoryHelp.h); a build
 * that started nothing is placed again up to PLACE_ATTEMPTS times; a metal
 * spot, a site or a feature belongs to one builder's order at a time. */

#ifndef REASON8_OWN_ORDERS_H
#define REASON8_OWN_ORDERS_H

#include "PlacesAndTargets.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <unordered_map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace reason8 {

/* The stay_idle answer (the player leaves the builder or factory idle) and
 * the reclaim_unit answer (reclaim an own structure). A builder left idle
 * waits until the next look of the policy file's grid
 * (policy::LookGrid), when it is decided for again. */
inline const char* const STAY_IDLE_ANSWER = "stay_idle";
inline const char* const RECLAIM_UNIT_ANSWER = "reclaim_unit";
/* Two waits of the library's own, not answers of the policy: a builder whose
 * batch ended waits for the grid's first look (first_look), and one the
 * player orders at a look waits until the time drawn for the order within
 * the interval to the next look (order_later), when it is decided for. */
inline const char* const FIRST_LOOK_ANSWER = "first_look";
inline const char* const ORDER_LATER_ANSWER = "order_later";
/* At most this many builders waiting for a look are looked at in one frame: a
 * limit on the work of a frame, not on when the player looks. Looks are due
 * on the policy file's grid and checked every frame; a team that left
 * dozens idle at the same moment spreads their decisions over the next frames,
 * and the decision times count each look this limit held back
 * (`looks_held`). */
constexpr std::size_t STAY_LOOKS_PER_FRAME = 2;

/* BARb's idle task gives a unit no new task until this many frames after its
 * last one ended (CIdleTask::Update). */
constexpr int BARB_IDLE_HOLD_FRAMES = 20;

/* A wait can outlive the idle stretch that started it, even after its
 * deadline while BARb has yet to ask for the next order. */
struct LookTimer {
	int idleSince;
	int dueFrame;

	std::optional<int> DueFor(std::optional<int> since) const
	{
		return since == idleSince ? std::optional(dueFrame) : std::nullopt;
	}
};

/* A builder left idle whose look is due: since `frame`. */
struct DueLook {
	int frame = 0;
	int unitId = -1;
};

/* The builders of `due` looked at again now: the `limit` whose looks have
 * been due longest, ties by the lower unit id; the others wait for the next
 * check. */
inline std::vector<int> FirstLooks(std::vector<DueLook> due, std::size_t limit)
{
	std::ranges::sort(due, [](const DueLook& one, const DueLook& other) {
		return std::tie(one.frame, one.unitId) < std::tie(other.frame, other.unitId);
	});
	std::vector<int> chosen;
	for (std::size_t index = 0; index < due.size() && index < limit; ++index) {
		chosen.push_back(due[index].unitId);
	}
	return chosen;
}

/* The engine command an order is given as. */
enum class Command {
	BUILD,         // a unit by a factory, or a structure at a place
	HELP_BUILD,    // repair a structure under construction: help build it
	REPAIR,        // repair a damaged unit
	RECLAIM,       // reclaim a feature
	RECLAIM_UNIT,  // reclaim an own structure
	RESURRECT,     // resurrect a wreck
	GUARD,         // guard a factory or builder, which assists it
	FIGHT,         // fight next to its own place: a construction turret finds its own work
	WAIT,          // no command: the model chose nothing or stay_idle, decide again later
};

/* Recoil's AI bridge adds the unit limit for reclaim, but passes a targeted
 * resurrection straight through. Only the outgoing command uses this ID. */
inline int FeatureCommandTarget(Command command, int featureId, int unitLimit)
{
	if (featureId < 0) {
		return -1;
	}
	if (command == Command::RECLAIM) {
		return featureId;
	}
	if (command != Command::RESURRECT || unitLimit <= 0
			|| featureId > std::numeric_limits<int>::max() - unitLimit) {
		return -1;
	}
	return unitLimit + featureId;
}

inline const char* CommandName(Command command)
{
	switch (command) {
		case Command::BUILD: return "build";
		case Command::HELP_BUILD: return "help build";
		case Command::REPAIR: return "repair";
		case Command::RECLAIM: return "reclaim";
		case Command::RECLAIM_UNIT: return "reclaim unit";
		case Command::RESURRECT: return "resurrect";
		case Command::GUARD: return "guard";
		case Command::FIGHT: return "fight";
		case Command::WAIT: return "wait";
	}
	return "?";
}

/* How an order ended. */
enum class End {
	DONE,             // built, or the job's target is repaired, reclaimed, resurrected or gone
	UNFINISHED,       // the builder is idle with one or more structures unfinished
	INTERRUPTED,      // a replacement command removed queued sites
	NOTHING_STARTED,  // a build that started nothing: the engine refused the site
	STUCK,            // no progress for STUCK_FRAMES: stopped
	TIMED_OUT,        // a guard that lasted GUARD_FRAMES, a wait that was waited out
	NOT_NEEDED,       // a guard of a factory that is no longer the bottleneck (FactoryHelp.h)
	DESTROYED,        // the builder is gone
	GIVEN,            // the builder is another team's: given away (or captured)
	RETREATED,        // damaged under fire: handed off to BARb's retreat task
};

/* Whether the builder of an order that ended so is no longer the AI's. */
inline bool Gone(End end)
{
	return end == End::DESTROYED || end == End::GIVEN;
}

inline const char* EndName(End end)
{
	switch (end) {
		case End::DONE: return "done";
		case End::UNFINISHED: return "unfinished";
		case End::INTERRUPTED: return "interrupted";
		case End::NOTHING_STARTED: return "nothing started";
		case End::STUCK: return "stuck";
		case End::TIMED_OUT: return "timed out";
		case End::NOT_NEEDED: return "not needed";
		case End::DESTROYED: return "destroyed";
		case End::GIVEN: return "given";
		case End::RETREATED: return "retreated";
	}
	return "?";
}

/* Fallback health fraction below which a mobile builder abandons its own order
 * to retreat when BARb's per-unit threshold is unset. */
constexpr float DEFAULT_RETREAT_HEALTH = 0.8f;
/* Minimum health fraction below which a commander abandons its order or wait to
 * retreat, overriding BARb's lower per-unit config (0.6 in behaviour.json). */
constexpr float COMMANDER_RETREAT_HEALTH = 0.8f;

/* Effective retreat health threshold for a builder: falls back to
 * DEFAULT_RETREAT_HEALTH when BARb's per-unit threshold is unset (< 0), and
 * never lets a commander drop below COMMANDER_RETREAT_HEALTH. */
inline float EffectiveRetreatThreshold(bool isCommander, float unitRetreatThreshold)
{
	const float baseThreshold = unitRetreatThreshold >= 0.f ? unitRetreatThreshold : DEFAULT_RETREAT_HEALTH;
	return isCommander ? std::max(baseThreshold, COMMANDER_RETREAT_HEALTH) : baseThreshold;
}

/* Whether a damaged builder should abort its own order or wait and hand off to
 * BARb's retreat task: immobile units (turrets, factories) cannot retreat;
 * disarmed mobile builders always retreat; otherwise retreat once health drops
 * to or below EffectiveRetreatThreshold. */
inline bool ShouldRetreatOnDamage(bool mobile, float healthFraction, float unitRetreatThreshold, bool disarmed,
	bool isCommander = false)
{
	if (!mobile) {
		return false;
	}
	if (disarmed) {
		return true;
	}
	return healthFraction <= EffectiveRetreatThreshold(isCommander, unitRetreatThreshold);
}

/* Whether an idle, waiting, or already-working builder should proactively hand
 * off to BARb's retreat task outside a damage callback. Mirrors CRetreatTask's
 * exact recovery conditions so it never ping-pongs with BARb immediately
 * recovering the unit: skips builders at their haven when GetWorkerCount() <= 2
 * (unconditionally, as CRetreatTask::OnUnitIdle does), uses strict `<` against
 * BARb's `>=` recovery check, and outside enemy influence only keeps retreating
 * commanders strictly below threshold (matching CRetreatTask::Update). */
inline bool ShouldProactivelyRetreat(bool mobile, float healthFraction, float unitRetreatThreshold, bool disarmed,
	bool isCommander, bool inEnemyInfluence, bool atHavenWithFewWorkers)
{
	if (!mobile || atHavenWithFewWorkers) {
		return false;
	}
	const bool lowHealth = healthFraction < EffectiveRetreatThreshold(isCommander, unitRetreatThreshold);
	if (!disarmed && !lowHealth) {
		return false;
	}
	if (!inEnemyInfluence && (!isCommander || !lowHealth)) {
		return false;
	}
	return true;
}

/* A builder that has neither moved STUCK_DISTANCE nor worked for this long is
 * stuck: 20 s of game time, longer than a builder takes to turn and start. */
constexpr int STUCK_FRAMES = 20 * 30;
constexpr float STUCK_DISTANCE = 32.f;
/* A guard ends after a minute, as BARb's did, so that the bot decides again
 * for the builder instead of leaving it on one factory for the game. */
constexpr int GUARD_FRAMES = 60 * 30;
/* A builder for which the model chose nothing waits this long and is decided
 * for again: 5 s of game time. */
constexpr int NOTHING_WAIT_FRAMES = 5 * 30;
/* A rezbot, which only does jobs, can do something new only when a target
 * enters its reach, the JOB_RADIUS around it: each time in a row it can do
 * nothing it waits twice as long as the time before, from NOTHING_WAIT_FRAMES
 * up to this, and is decided for again at once when a target it did not have
 * enters its reach, looked for this often (a wide circle full of features). */
constexpr int REZBOT_WAIT_CAP_FRAMES = 60 * 30;
constexpr int REACH_CHECK_FRAMES = 6 * 30;

/* How long a rezbot waits the `times`-th time in a row it can do nothing (1
 * for the first). */
inline int RezbotWaitFrames(int times)
{
	int frames = NOTHING_WAIT_FRAMES;
	for (int time = 1; time < times && frames < REZBOT_WAIT_CAP_FRAMES; ++time) {
		frames *= 2;
	}
	return std::min(frames, REZBOT_WAIT_CAP_FRAMES);
}

/* Whether `now` holds a target that `before` did not: something entered the
 * reach of a rezbot since it began to wait. */
template <typename Set>
bool EnteredReach(const Set& before, const Set& now)
{
	return std::ranges::any_of(now, [&](const auto& target) { return !before.contains(target); });
}
/* A build that started nothing is given at most this many times, the place
 * chosen again each time without the ones refused: the engine drops a build
 * order now and then (BARb gives it twice) and a site can be blocked. */
constexpr int PLACE_ATTEMPTS = 3;
/* An order's commands reach its unit some frames after the library gives
 * them: the governor holds what does not fit the budget (Budget.h), for
 * seconds when the team is busy, and the engine applies an AI's command some
 * frames after it got it, 25 to 34 in the evaluation's games, which run as
 * fast as the machine plays them. An idle unit therefore says nothing of an
 * order whose command has not been seen with it (FollowCommands), or
 * finished by the engine (CommandFinished): the idle event is from before the
 * command. A command the game denies never shows
 * (the game's Lua denies an extractor on a spot where another stands
 * elsewhere): a unit that has no command this long after the governor let
 * its commands go is idle all the same, 3 s of game time. */
constexpr int LOST_FRAMES = 3 * 30;
/* A place or target the engine refused is not offered to the same order
 * again, and to no order for this long: 30 s of game time. */
constexpr int REFUSED_FRAMES = 30 * 30;

/* A place the policy scores for a structure, or a metal spot it scores for an
 * extractor, kept with the order so that a place the engine refuses can be
 * chosen again in the policy's order. */
struct RankedPlace {
	float x = 0.f;
	float z = 0.f;
	int spot = -1;         // a metal spot's index, -1 for a place
	float logProbability = 0.f;
	std::string what;      // how the policy got there, for the log
};

/* How the place or target of an order was chosen, for the events: what it
 * is (Candidate::kind, or "factory"), by what ("policy", "nearest_unseen",
 * "policy_cell", "site_near_policy", "nearest", ...), and the
 * numbers behind it; -1 where they do not apply. */
struct PlaceFacts {
	std::string what;
	std::string by;
	int rank = -1;            // the policy's rank of it, from 1
	float probability = -1.f;  // the policy's probability of it
	int seen = -1;            // candidates the policy sees
	int candidates = -1;      // candidates there were
	int cells = -1;           // cells tried that cannot be built on
	int usualRank = 0;        // a usual metal spot's rank, from 1
	double mean = -1.0;       // a factory order: the units players' orders of the type make
};

/* One order the bot gave a builder or factory. */
struct OwnOrder {
	int unitId = -1;
	std::string answer;  // the model's answer
	Command command = Command::WAIT;
	std::string built;   // BUILD: the unit or structure built
	int units = 1;       // BUILD in a factory: how many units it queues
	int targetId = -1;   // a unit or feature
	int spot = -1;       // an extractor's metal spot
	bool forAlly = false;  // an extractor ordered on an ally's: the ally's from its start
	float x = 0.f;       // the place, or the target's position
	float z = 0.f;
	float targetRadius = 0.f;  // target's build radius, for working-reach checks
	int facing = -1;
	Pick pick = Pick::TARGET;
	std::string place;   // how the place or target was chosen, for the log
	PlaceFacts placed;   // the same, for the events
	int givenFrame = 0;
	int commandId = 0;     // the engine's id of its command (EngineCommandId), 0 for none
	int letGoFrame = -1;   // when the governor held none of the commands last given any more
	bool arrived = false;  // its command, or one of its batch, was seen with its unit since
	bool olderCommand = false;  // a command like its own was with the unit before: not its own
	int untilFrame = -1;   // GUARD and WAIT: when it ends by itself
	int lookIdleSince = -1;  // the idle stretch a wait for a look belongs to
	float areaRadius = 0.f;  // RECLAIM, REPAIR, RESURRECT given on an area around (x, z); 0 for one target
	int attempts = 1;
	int searchRetries = 0;  // placings again the site search budget refused
	int startedUnit = -1;  // BUILD: what it started, once the engine created it
	float siteX = 0.f;     // structure centre after the engine snaps it to the build grid
	float siteZ = 0.f;
	bool finished = false;  // the engine finished this particular structure
	std::vector<RankedPlace> ranked;  // the policy's places or spots, most likely first
	std::vector<std::pair<float, float>> refused;  // places the engine refused for it

	// progress, for STUCK_FRAMES
	float lastX = 0.f;
	float lastZ = 0.f;
	int progressFrame = 0;

	bool IsBuild() const { return command == Command::BUILD; }
	bool IsStructure() const { return command == Command::BUILD && pick != Pick::TARGET; }
};

/* The queue can contain the original build coordinates or the snapped
 * centre. Units of the same type at different sites are distinct orders. */
struct SiteCommand {
	int id;
	float x;
	float z;
	bool shifted = false;

	bool Matches(const OwnOrder& order) const
	{
		return id < 0 && order.IsStructure() && id == order.commandId
			&& ((x == order.x && z == order.z) || (x == order.siteX && z == order.siteZ));
	}
};

/* A construction batch can begin with a job. Match that job's target or
 * the actual unstarted site before attempting to move around a blockage. */
inline bool RecoveryMatches(const OwnOrder& order, int command, const float* commandParameters,
	int count, int unitLimit)
{
	if (command != order.commandId || order.finished || order.startedUnit >= 0) {
		return false;
	}
	if (command < 0) {
		return count == 3 && SiteCommand{command, commandParameters[0], commandParameters[2]}.Matches(order);
	}
	if (count != 1 || order.targetId < 0) {
		return false;
	}
	switch (order.command) {
		case Command::HELP_BUILD:
		case Command::REPAIR:
		case Command::RECLAIM_UNIT: return commandParameters[0] == order.targetId;
		case Command::RECLAIM:
		case Command::RESURRECT: return commandParameters[0] == unitLimit + order.targetId;
		case Command::BUILD:
		case Command::GUARD:
		case Command::FIGHT:
		case Command::WAIT:
			break;
	}
	return false;
}

inline OwnOrder* StartedSite(OwnOrder& first, std::vector<OwnOrder>& batch, SiteCommand created,
	const SiteCommand* active = nullptr)
{
	// Unit_getPos reports the model centre. For a gantry it can be a
	// whole build square away. Prefer the actual builder's command.
	if (active && active->id == created.id) {
		created = *active;
	} else {
		created.x = OnBuildGrid(created.x);
		created.z = OnBuildGrid(created.z);
	}
	const auto matches = [&](const OwnOrder& order) {
		return order.startedUnit < 0 && created.Matches(order);
	};
	if (matches(first)) {
		return &first;
	}
	const auto found = std::ranges::find_if(batch, matches);
	return found == batch.end() ? nullptr : &*found;
}

/* A destroyed unit's id can be reused for a different site in this batch.
 * Only finish the site recorded for the latest creation of that id. */
struct StartedConstruction {
	int builderId;
	std::size_t position;  // 0 is the first order

	void Finish(OwnOrder& first, std::vector<OwnOrder>& batch, int unitId) const
	{
		if (position <= batch.size()) {
			OwnOrder& site = position == 0 ? first : batch[position - 1];
			if (site.startedUnit == unitId) {
				site.finished = true;
			}
		}
	}
};

struct Construction {
	int planned = 0;
	int started = 0;
	int finished = 0;

	void Count(const OwnOrder& order, std::optional<End> ally = std::nullopt)
	{
		if (order.IsStructure()) {
			++planned;
			started += order.startedUnit >= 0 || ally.has_value();
			finished += order.finished || ally == End::DONE;
		}
	}

	End Outcome(bool interrupted) const
	{
		if (finished == planned) {
			return End::DONE;
		}
		if (interrupted) {
			return End::INTERRUPTED;
		}
		return started > 0 ? End::UNFINISHED : End::NOTHING_STARTED;
	}
};

constexpr int MOVE_COMMAND_ID = 10;

/* A move in front of the builds can be temporary. Only a lone move
 * replacing sites we actually saw in this builder's queue interrupts them.
 * Track the ordered subsequence because the game can reject one site. */
struct ConstructionQueue {
	int size = -1;
	int headTag = -1;
	int remaining = 0;
	int deferredUntil = -1;
	bool interrupted = false;
	bool playerMove = false;

	/* Idle can arrive between deferred commands, even after the last was
	 * released but before it reached the engine. Use the existing lost-command
	 * grace period until we see that last site. */
	bool Pending(int frame, bool held) const { return held || frame < deferredUntil; }

	/* A move that expires on delivery is already gone when the engine
	 * reports its finish. Its topic survives, but its position does not. */
	const char* ReplacedByMove()
	{
		interrupted = true;
		return playerMove ? "player" : "unknown";
	}

	const char* Observe(const OwnOrder& first, const std::vector<OwnOrder>& batch,
		const std::vector<SiteCommand>& queued, bool held)
	{
		// A Shift move can become the sole command after the last build
		// finishes or is refused. It never replaced that build.
		if (remaining > 0 && !held && queued.size() == 1
			&& queued.front().id == MOVE_COMMAND_ID && !queued.front().shifted) {
			return ReplacedByMove();
		}
		playerMove = false;
		remaining = 0;
		std::size_t next = 0;
		for (const SiteCommand& command : queued) {
			if (command.id >= 0) {
				continue;
			}
			for (std::size_t index = next; index <= batch.size(); ++index) {
				if (command.Matches(index == 0 ? first : batch[index - 1])) {
					++remaining;
					next = index + 1;
					if (index == batch.size()) {
						deferredUntil = -1;  // the last Shift order arrived
					}
					break;
				}
			}
		}
		return nullptr;
	}
};

/* Whether no order of a batch may come after `order`: a guard never finishes
 * by itself, so an order queued after it would never be carried out, and it
 * only ends by its time (GUARD_FRAMES), which the library follows for the
 * order the builder is on first. A guard is therefore the first and only
 * order of its batch, never a later one (BatchTakes); so is a turret's fight
 * (TurretFightPlace), which never ends. */
inline bool EndsBatch(const OwnOrder& order)
{
	return order.command == Command::GUARD || order.command == Command::FIGHT
		|| order.command == Command::WAIT;
}

/* The command of a job a player gives on an area as well as on one target
 * (reason8.policy.samples.AREA_JOBS); none for any other answer. */
inline std::optional<Command> AreaCommand(const std::string& answer)
{
	if (answer == "reclaim") {
		return Command::RECLAIM;
	}
	if (answer == "repair") {
		return Command::REPAIR;
	}
	if (answer == "resurrect") {
		return Command::RESURRECT;
	}
	return std::nullopt;
}

/* The radius of an area drawn from the radius head: `uniform` in [0, 1)
 * picks a bin by its probability, as an answer is drawn, and the bin's
 * radius comes from `radii` (the policy file's area_radii). 0 when the head
 * and the radii do not match. */
inline float DrawRadius(const std::vector<float>& logits, const std::vector<float>& radii, float uniform)
{
	if (logits.empty() || logits.size() != radii.size()) {
		return 0.f;
	}
	const float largest = *std::ranges::max_element(logits);
	std::vector<double> weights;
	double total = 0.0;
	for (float logit : logits) {
		weights.push_back(std::exp(static_cast<double>(logit - largest)));
		total += weights.back();
	}
	double reached = 0.0;
	for (std::size_t bin = 0; bin < weights.size(); ++bin) {
		reached += weights[bin] / total;
		if (uniform < reached) {
			return radii[bin];
		}
	}
	return radii.back();  // rounding left the sum a little below one
}

/* A builder's move state, as the engine numbers them. */
enum class MoveState {
	HOLD_POSITION = 0,
	MANEUVER = 1,
	ROAM = 2,
};

/* What the engine's area repair asks of a unit in the area. */
struct AreaRepairTarget {
	bool damaged = false;      // below its full health
	bool beingBuilt = false;
	bool team = false;         // the builder's team's, not an ally's
	bool hasMoveDef = false;   // a unit that walks or sails, not a structure or an aircraft
};

/* Whether Recoil's repair on an area takes `target`
 * (CBuilderCAI::FindRepairTargetAndRepair): an allied unit below its full
 * health, finished for a builder able to repair, under construction for one
 * able to assist, which helps build it. It helps build an ally's only when it
 * roams, and a factory's new unit not when it holds its position. The engine
 * also skips a target another builder reclaims, one whose unit definition is
 * not repairable, and one only its own builder may build, which an AI is not
 * told. */
inline bool AreaRepairTakes(bool canRepair, bool canAssist, MoveState moveState, AreaRepairTarget target)
{
	if (!target.damaged) {
		return false;
	}
	if (!target.beingBuilt) {
		return canRepair;
	}
	if (!target.team && moveState != MoveState::ROAM) {
		return false;
	}
	if (target.hasMoveDef && moveState == MoveState::HOLD_POSITION) {
		return false;
	}
	return canAssist;
}

/* Whether `order` is a builder waiting for a look (left idle, waiting for its
 * first look, or for the time of its order), which ends in the frame it is
 * due, at most STAY_LOOKS_PER_FRAME a frame (FirstLooks). */
inline bool IsWaitForLook(const OwnOrder& order)
{
	return order.command == Command::WAIT
		&& (order.answer == STAY_IDLE_ANSWER || order.answer == FIRST_LOOK_ANSWER
			|| order.answer == ORDER_LATER_ANSWER);
}

/* A construction turret's fight goes to a place this far from it on each
 * axis, towards the middle of the map, as BAR's own widget for immobile
 * builders gives it: a fight ends once its builder is within 64 of the place,
 * and a turret cannot move, so a fight to a place about 70 away never ends,
 * while one to its own place would end each time it found nothing. */
constexpr float TURRET_FIGHT_OFFSET = 50.f;
/* The command option that lets a fight reclaim enemy units too (the
 * engine's META_KEY), as that widget gives it. */
constexpr short META_OPTION = 4;

/* The place of the fight of a turret at `x`, `z` on a map of `width` and
 * `height`. */
inline std::pair<float, float> TurretFightPlace(float x, float z, float width, float height)
{
	return {x > width / 2 ? x - TURRET_FIGHT_OFFSET : x + TURRET_FIGHT_OFFSET,
		z > height / 2 ? z - TURRET_FIGHT_OFFSET : z + TURRET_FIGHT_OFFSET};
}

/* Whether `order` may be queued as a later order of a batch. */
inline bool BatchTakes(const OwnOrder& order)
{
	return !EndsBatch(order);
}

/* How many units an order and the orders queued after it started, as the
 * reaction delays' batches count a player's (reason8/bot/reactions.py: the
 * units started between two looks): a factory order the units it queued, any
 * other order one, so that a builder's drag of five structures uses up five
 * of its batch, as a player's does. */
inline int UnitsStarted(const OwnOrder& first, const std::vector<OwnOrder>& batch)
{
	const auto units = [](const OwnOrder& order) {
		return order.command == Command::BUILD && order.pick == Pick::TARGET ? order.units : 1;
	};
	int started = units(first);
	for (const OwnOrder& queued : batch) {
		started += units(queued);
	}
	return started;
}

/* Only finished sites of a partial batch count towards the next reaction
 * delay. A retreat or a lost builder never schedules a wait. */
inline int ReactionUnits(const OwnOrder& first, const std::vector<OwnOrder>& batch, End end, int finishedSites)
{
	if (end == End::INTERRUPTED || end == End::UNFINISHED || end == End::STUCK) {
		return finishedSites;
	}
	if (end == End::DONE || ((end == End::TIMED_OUT || end == End::NOT_NEEDED) && first.command == Command::GUARD)) {
		return UnitsStarted(first, batch);
	}
	return 0;
}

/* Which order of a batch sets its builder's build priority, a state of the
 * builder in BAR rather than of an order: the first structure it builds (0
 * for `first`, 1 for the first queued after it, ...), -1 for none. A batch
 * that starts with a job and queues structures after it gets its priority
 * from the first of them, not a stale one from an earlier batch. */
inline int PriorityOrder(const OwnOrder& first, const std::vector<OwnOrder>& batch)
{
	const auto builds = [](const OwnOrder& order) { return order.command == Command::BUILD && order.pick != Pick::TARGET; };
	if (builds(first)) {
		return 0;
	}
	for (std::size_t index = 0; index < batch.size(); ++index) {
		if (builds(batch[index])) {
			return static_cast<int>(index) + 1;
		}
	}
	return -1;
}

/* The answers queued after the first order of each builder's batch, kept
 * until the first is carried out: then each enters the order history, as a
 * player's drag counts each order. One that was never sent (its target went,
 * or the batch was dropped) is forgotten and does not. */
class QueuedAnswers {
public:
	/* The builder's batch, its first chosen at `frame`, queued `answers`. */
	void Set(int unitId, int frame, std::vector<std::string> answers)
	{
		queued.erase(unitId);
		if (!answers.empty()) {
			queued[unitId] = {frame, std::move(answers)};
		}
	}

	/* `answer`, queued in the builder's batch, was not sent. */
	void Forget(int unitId, const std::string& answer)
	{
		const auto found = queued.find(unitId);
		if (found == queued.end()) {
			return;
		}
		std::vector<std::string>& answers = found->second.second;
		const auto position = std::ranges::find(answers, answer);
		if (position != answers.end()) {
			answers.erase(position);
		}
	}

	/* The builder's batch was dropped: none of it was sent. */
	void Drop(int unitId) { queued.erase(unitId); }

	/* The answers queued with the builder's order chosen at `frame`, taken
	 * out; none when its batch is another's. */
	std::vector<std::string> Take(int unitId, int frame)
	{
		const auto found = queued.find(unitId);
		if (found == queued.end() || found->second.first != frame) {
			return {};
		}
		std::vector<std::string> answers = std::move(found->second.second);
		queued.erase(found);
		return answers;
	}

private:
	std::unordered_map<int, std::pair<int, std::vector<std::string>>> queued;  // by unit: frame, answers
};

/* The sites the orders of each builder plan for structures, marked on BARb's
 * blocking map while planned: each marked once, however many orders of a
 * batch take it. Hand a site over when the structure appears. Release only
 * the remaining plans when the order ends.
 * `Def` is the structure's type. */
template <typename Def>
class PlannedSites {
public:
	struct Site {
		Def built;
		float x = 0.f;
		float z = 0.f;
		int facing = 0;
	};

	/* The builder's order plans `site`: true when it is new and is to be
	 * marked, false when the builder has it already. */
	bool Take(int unitId, const Site& site)
	{
		std::vector<Site>& planned = sites[unitId];
		for (const Site& other : planned) {
			if (other.built == site.built && other.x == site.x && other.z == site.z) {
				return false;
			}
		}
		planned.push_back(site);
		return true;
	}

	/* Use the planned facing to unmark exactly the cells that Take reserved. */
	std::optional<Site> Start(int unitId, Def built, float x, float z)
	{
		const auto found = sites.find(unitId);
		if (found == sites.end()) {
			return std::nullopt;
		}
		auto& planned = found->second;
		const auto match = std::ranges::find_if(planned, [&](const Site& site) {
			return site.built == built && site.x == x && site.z == z;
		});
		if (match == planned.end()) {
			return std::nullopt;
		}
		const Site started = *match;
		planned.erase(match);
		if (planned.empty()) {
			sites.erase(found);
		}
		return started;
	}

	/* The builder's order ended: its unstarted sites, to unmark. */
	std::vector<Site> Free(int unitId)
	{
		const auto found = sites.find(unitId);
		if (found == sites.end()) {
			return {};
		}
		std::vector<Site> freed = std::move(found->second);
		sites.erase(found);
		return freed;
	}

private:
	std::unordered_map<int, std::vector<Site>> sites;
};

/* Sets a flag for as long as it lives and clears it after, on every way out:
 * placing an order again by the nearest candidate (NextOrder.cpp, placingAgain)
 * must not leave the policy's later decisions placed by the nearest candidate. */
class ScopedFlag {
public:
	explicit ScopedFlag(bool& flag) : flag(flag) { flag = true; }
	~ScopedFlag() { flag = false; }
	ScopedFlag(const ScopedFlag&) = delete;
	ScopedFlag& operator=(const ScopedFlag&) = delete;

private:
	bool& flag;
};

/* Whether (x, z) is within `radius` of a place the engine refused for `order`. */
inline bool RefusedNear(const OwnOrder& order, float x, float z, float radius)
{
	for (const auto& [refusedX, refusedZ] : order.refused) {
		const float dx = refusedX - x;
		const float dz = refusedZ - z;
		if (dx * dx + dz * dz < radius * radius) {
			return true;
		}
	}
	return false;
}

/* How far from a target's centre a builder may stand while working on it:
 * Recoil checks `buildDistance + targetRadius` (the structure, unit or
 * feature's model radius), plus `margin` for 2D/3D elevation and turning
 * slack. Negative inputs are clamped to zero. */
inline float WorkReach(float buildDistance, float targetRadius, float margin)
{
	return std::max(0.f, buildDistance) + std::max(0.f, targetRadius) + std::max(0.f, margin);
}

/* Whether a builder at (builderX, builderZ) is within working reach of a
 * target of `targetRadius` centred at (targetX, targetZ). */
inline bool WithinWorkReach(float builderX, float builderZ, float targetX, float targetZ,
	float buildDistance, float targetRadius, float margin)
{
	const float reach = WorkReach(buildDistance, targetRadius, margin);
	const float deltaX = builderX - targetX;
	const float deltaZ = builderZ - targetZ;
	return deltaX * deltaX + deltaZ * deltaZ <= reach * reach;
}

/* Whether a builder at (builderX, builderZ) is within working reach of
 * `first` or any order in `batch`, using each order's stored position and
 * `targetRadius`. */
inline bool AnyOrderInWorkReach(const OwnOrder& first, const std::vector<OwnOrder>& batch,
	float builderX, float builderZ, float buildDistance, float margin)
{
	const auto isNear = [&](const OwnOrder& order) {
		return WithinWorkReach(builderX, builderZ, order.x, order.z, buildDistance, order.targetRadius, margin);
	};
	return isNear(first) || std::ranges::any_of(batch, isNear);
}

/* Whether `order`'s builder has made no progress for STUCK_FRAMES at `frame`:
 * it is at (x, z) and `working` tells whether it uses or makes resources (it
 * builds, repairs or reclaims). Moving or working is progress. */
inline bool Stuck(OwnOrder& order, int frame, float x, float z, bool working)
{
	const float dx = x - order.lastX;
	const float dz = z - order.lastZ;
	if (working || dx * dx + dz * dz > STUCK_DISTANCE * STUCK_DISTANCE) {
		order.lastX = x;
		order.lastZ = z;
		order.progressFrame = frame;
		return false;
	}
	return frame - order.progressFrame >= STUCK_FRAMES;
}

/* The engine's id of the command an order is given as, as the unit's queue
 * has it: for a build the negated id of the unit type built (`builtDefId`),
 * 0 for an order without a command. */
inline int EngineCommandId(Command command, int builtDefId)
{
	switch (command) {
		case Command::BUILD: return -builtDefId;
		case Command::HELP_BUILD:
		case Command::REPAIR: return 40;
		case Command::RECLAIM:
		case Command::RECLAIM_UNIT: return 90;
		case Command::RESURRECT: return 125;
		case Command::GUARD: return 25;
		case Command::FIGHT: return 16;
		case Command::WAIT: return 0;
	}
	return 0;
}

/* A build of any type, for IsCommandOf: the engine's command-finished event
 * tells a build without what it built. */
constexpr int ANY_BUILD = std::numeric_limits<int>::min();

/* The commands of `order` are given, as the engine's `commandId`: they are on
 * their way, nothing of them seen yet. */
inline void CommandsGiven(OwnOrder& order, int commandId)
{
	order.commandId = commandId;
	order.letGoFrame = -1;
	order.arrived = false;
	order.olderCommand = false;
}

/* Whether the engine's `commandId` is the command of `order` or of an order
 * queued after it. */
inline bool IsCommandOf(const OwnOrder& order, const std::vector<OwnOrder>& batch, int commandId)
{
	if (commandId == 0) {
		return false;
	}
	const auto matchesCommand = [commandId](const OwnOrder& given) {
		return given.commandId == commandId || (commandId == ANY_BUILD && given.commandId < 0);
	};
	return matchesCommand(order) || std::ranges::any_of(batch, matchesCommand);
}

/* Whether one of the commands `queued` with a unit is of `order` or its batch. */
inline bool HasCommandOf(const OwnOrder& order, const std::vector<OwnOrder>& batch, const std::vector<int>& queued)
{
	return std::ranges::any_of(queued, [&](int commandId) { return IsCommandOf(order, batch, commandId); });
}

/* The commands of `order` and its batch were all given just now, and the unit
 * has the commands `queued`, none of them theirs yet. One like theirs among
 * them is an older one (a stop the library sent takes as long to arrive as
 * any command, and the command it ends stays until then): it is not taken for
 * the order's, whose own is looked for once the older one is gone. */
inline void CommandsOnTheirWay(OwnOrder& order, const std::vector<OwnOrder>& batch, const std::vector<int>& queued)
{
	order.olderCommand = HasCommandOf(order, batch, queued);
}

/* Follows the commands of `order` and its batch on their way to the unit, at
 * every frame until they arrived: `held` tells whether the governor holds a
 * command of the unit, `queued` the ids of the commands the unit has. One of
 * the batch counts as well: a unit that works on a later order after the game
 * denied the first is on its order. */
inline void FollowCommands(OwnOrder& order, const std::vector<OwnOrder>& batch, int frame, bool held,
	const std::vector<int>& queued)
{
	if (order.letGoFrame < 0 && !held) {
		order.letGoFrame = frame;
	}
	const bool with = HasCommandOf(order, batch, queued);
	if (order.olderCommand) {
		order.olderCommand = with;
	} else if (with) {
		order.arrived = true;
	}
}

/* The engine finished a command `commandId` of the unit of `order` (ANY_BUILD
 * for a build): one of the order's was with the unit, however briefly, unless
 * it is the older one that was there before. */
inline void CommandFinished(OwnOrder& order, const std::vector<OwnOrder>& batch, int commandId)
{
	if (!order.olderCommand && IsCommandOf(order, batch, commandId)) {
		order.arrived = true;
	}
}

/* Whether the unit of `order`, which has no command and none held at `frame`,
 * is idle: its command was with it and is gone, or never showed LOST_FRAMES
 * after the governor let it go. */
inline bool IsLost(const OwnOrder& order, int frame)
{
	return order.arrived || (order.letGoFrame >= 0 && frame - order.letGoFrame >= LOST_FRAMES);
}

/* Metal spots, features and sites taken by the orders of the bot's builders,
 * so that one goes to one order at a time, and those the engine refused
 * lately. A spot or feature is known by its id, a site by its place. */
class Claims {
public:
	/* `unitId`'s order takes the spot or feature `id` of `pick`. */
	void Take(Pick pick, int id, int unitId) { taken[{pick, id}] = unitId; }

	/* `unitId`'s order plans a structure at (x, z) that covers `radius`. */
	void TakeSite(float x, float z, float radius, int unitId) { sites.push_back({x, z, radius, unitId}); }

	/* Whether another builder's order has the spot or feature. */
	bool TakenByOther(Pick pick, int id, int unitId) const
	{
		const auto found = taken.find({pick, id});
		return found != taken.end() && found->second != unitId;
	}

	/* Whether a structure of `radius` at (x, z) overlaps a site another
	 * builder's order plans. */
	bool SiteTakenByOther(float x, float z, float radius, int unitId) const
	{
		for (const Site& site : sites) {
			const float reach = radius + site.radius;
			const float dx = site.x - x;
			const float dz = site.z - z;
			if (site.unitId != unitId && dx * dx + dz * dz < reach * reach) {
				return true;
			}
		}
		return false;
	}

	/* Everything `unitId`'s order took is free again. */
	void Free(int unitId)
	{
		for (auto entry = taken.begin(); entry != taken.end();) {
			entry = entry->second == unitId ? taken.erase(entry) : std::next(entry);
		}
		for (auto site = sites.begin(); site != sites.end();) {
			site = site->unitId == unitId ? sites.erase(site) : std::next(site);
		}
	}

	/* The engine refused the spot or feature `id` at `frame`. */
	void Refused(Pick pick, int id, int frame) { refused[{pick, id}] = frame + REFUSED_FRAMES; }

	bool IsRefused(Pick pick, int id, int frame) const
	{
		const auto found = refused.find({pick, id});
		return found != refused.end() && frame < found->second;
	}

private:
	struct Site {
		float x;
		float z;
		float radius;
		int unitId;
	};
	std::map<std::pair<Pick, int>, int> taken;    // -> the builder whose order has it
	std::map<std::pair<Pick, int>, int> refused;  // -> until when
	std::vector<Site> sites;
};

}  // namespace reason8

#endif  // REASON8_OWN_ORDERS_H
